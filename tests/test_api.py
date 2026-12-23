import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from damage_detect.api import MAX_UPLOAD_BYTES, create_app

from .conftest import FakeDetector


def image_bytes(fmt="JPEG", size=(120, 100), exif_orientation=None):
    img = Image.new("RGB", size, "gray")
    buf = io.BytesIO()
    if exif_orientation is not None:
        exif = Image.Exif()
        exif[0x0112] = exif_orientation
        img.save(buf, format=fmt, exif=exif)
    else:
        img.save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture
def detector():
    return FakeDetector()


@pytest.fixture
def client(detector):
    return TestClient(create_app(detector))


def upload(client, path, data, name="car.jpg", mime="image/jpeg"):
    return client.post(path, files={"file": (name, data, mime)})


def test_health_reports_model_and_classes(client):
    body = client.get("/health").json()
    assert body["model_loaded"] is True
    assert "scratch" in body["classes"]


def test_index_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Vehicle Damage Detection" in r.text


def test_detect_returns_detections_and_summary(client):
    r = upload(client, "/detect", image_bytes())
    assert r.status_code == 200
    body = r.json()
    assert body["image"] == {"width": 120, "height": 100}
    assert body["detections"][0] == {"label": "scratch", "confidence": 0.91, "box": [10.0, 10.0, 60.0, 30.0]}
    assert body["summary"]["by_type"]["dent"]["count"] == 1
    assert "not an inspection decision" in body["disclaimer"]


def test_detect_without_damage(detector, client):
    detector.detections = []
    body = upload(client, "/detect", image_bytes()).json()
    assert body["detections"] == []
    assert body["summary"]["damage_found"] is False


def test_png_and_webp_are_accepted(client):
    assert upload(client, "/detect", image_bytes("PNG"), "car.png", "image/png").status_code == 200
    assert upload(client, "/detect", image_bytes("WEBP"), "car.webp", "image/webp").status_code == 200


def test_phone_photo_orientation_is_applied(detector, client):
    # 120x100 stored with "rotate 90°" (EXIF 6): the model must see the upright 100x120 picture.
    upload(client, "/detect", image_bytes(exif_orientation=6))
    assert detector.calls[-1] == (100, 120)


def test_annotated_image_is_a_jpeg(client):
    r = upload(client, "/detect/image", image_bytes())
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/jpeg"
    assert Image.open(io.BytesIO(r.content)).size == (120, 100)


@pytest.mark.parametrize(
    ("data", "status"),
    [
        (b"", 400),
        (b"definitely not an image", 415),
        (image_bytes()[:200], 415),  # truncated JPEG
    ],
)
def test_bad_uploads_are_rejected_clearly(client, data, status):
    r = upload(client, "/detect", data)
    assert r.status_code == status
    assert r.json()["detail"]


def test_unsupported_format_is_rejected(client):
    r = upload(client, "/detect", image_bytes("BMP"), "car.bmp", "image/bmp")
    assert r.status_code == 415
    assert "BMP" in r.json()["detail"]


def test_too_large_upload_is_rejected(client):
    r = upload(client, "/detect", b"\xff" * (MAX_UPLOAD_BYTES + 10))
    assert r.status_code == 413


def test_decompression_bomb_is_rejected(client):
    # A tiny PNG file that would decode to 50 megapixels.
    big = image_bytes("PNG", size=(10000, 5000))
    assert len(big) < MAX_UPLOAD_BYTES
    assert upload(client, "/detect", big, "bomb.png", "image/png").status_code == 413


def test_without_a_model_detect_answers_503():
    client = TestClient(create_app(None))
    assert client.get("/health").json()["model_loaded"] is False
    r = upload(client, "/detect", image_bytes())
    assert r.status_code == 503
    assert "DAMAGE_WEIGHTS" in r.json()["detail"]


def test_bad_upload_does_not_use_a_patched_image_open(client, monkeypatch):
    # Ultralytics patches Image.open to install a package when a file is unreadable.
    def patched(*args, **kwargs):
        raise AssertionError("patched Image.open was called")

    monkeypatch.setattr(Image, "open", patched)
    r = client.post("/detect", files={"file": ("x.jpg", b"not an image", "image/jpeg")})
    assert r.status_code == 415
