"""Web API: upload a vehicle photo, get the detected damage.

    GET  /            upload page (HTML)
    GET  /health      is a model loaded, which classes
    POST /detect      JSON: detections + per-type summary
    POST /detect/image  JPEG with the detections drawn on it

Run:  DAMAGE_WEIGHTS=weights/best.pt uvicorn damage_detect.api:app
"""

from __future__ import annotations

import io
import logging
import os
from importlib import resources

from fastapi import FastAPI, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse, Response
from PIL import Image, ImageOps, UnidentifiedImageError

from .model import Detector
from .report import annotate, summarize

log = logging.getLogger(__name__)

# Ultralytics replaces Image.open with a version that pip-installs a HEIC plugin when a file is not
# readable. A visitor's upload must never start an installation, so keep Pillow's own function
# (this module is imported before Ultralytics, which is only loaded together with the model).
_open_image = Image.open

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 40_000_000  # a decompression bomb is a small file that expands to a huge image
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
DISCLAIMER = ("Automated, assistive result from a portfolio model. It can miss damage or report false "
              "damage and is not an inspection decision.")


def load_image(data: bytes) -> Image.Image:
    """Validates and decodes an upload. Raises HTTPException with a clear message on bad input."""
    if not data:
        raise HTTPException(400, "empty file")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"file larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
    try:
        with _open_image(io.BytesIO(data)) as probe:
            fmt = probe.format
            if probe.width * probe.height > MAX_PIXELS:
                raise HTTPException(413, "image has too many pixels")
            probe.verify()  # catches truncated/corrupt files before full decoding
        image = _open_image(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError, SyntaxError) as e:
        raise HTTPException(415, "not a readable image") from e
    if fmt not in ALLOWED_FORMATS:
        raise HTTPException(415, f"unsupported format {fmt}; use JPEG, PNG or WEBP")
    # Phones store photos sideways plus an EXIF "rotate me" tag; without this the model would
    # see (and the boxes would be drawn on) a rotated picture.
    return ImageOps.exif_transpose(image).convert("RGB")


def create_app(detector: Detector | None) -> FastAPI:
    """App factory: the detector is passed in, so tests can use a fake one."""
    app = FastAPI(title="Vehicle Damage Detection", version="0.1.0")

    def require_detector() -> Detector:
        if detector is None:
            raise HTTPException(503, "no model loaded: set DAMAGE_WEIGHTS to a trained best.pt")
        return detector

    async def read_upload(file: UploadFile) -> Image.Image:
        # Read one byte past the limit: enough to know it is too big without reading all of it.
        return load_image(await file.read(MAX_UPLOAD_BYTES + 1))

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return resources.files("damage_detect").joinpath("static/index.html").read_text(encoding="utf-8")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model_loaded": detector is not None,
                "classes": list(detector.names) if detector else []}

    @app.post("/detect")
    async def detect(file: UploadFile) -> dict:
        model = require_detector()
        image = await read_upload(file)
        detections = model.predict(image)
        return {
            "image": {"width": image.width, "height": image.height},
            "detections": [
                {"label": d.label, "confidence": round(d.confidence, 3),
                 "box": [round(v, 1) for v in d.box]}
                for d in detections
            ],
            "summary": summarize(detections, image.size),
            "disclaimer": DISCLAIMER,
        }

    @app.post("/detect/image")
    async def detect_image(file: UploadFile, quality: int = Query(85, ge=30, le=95)) -> Response:
        model = require_detector()
        image = await read_upload(file)
        out = annotate(image, model.predict(image), list(model.names))
        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=quality)
        return Response(buf.getvalue(), media_type="image/jpeg")

    return app


def _default_detector() -> Detector | None:
    weights = os.environ.get("DAMAGE_WEIGHTS", "weights/best.pt")
    if not os.path.isfile(weights):
        log.warning("model weights %s not found; /detect will answer 503", weights)
        return None
    from .model import YoloDetector

    return YoloDetector(weights, conf=float(os.environ.get("DAMAGE_CONF", "0.25")))


app = create_app(_default_detector())
