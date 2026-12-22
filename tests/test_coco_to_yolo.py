import json

import pytest
from PIL import Image

from damage_detect.dataset.coco_to_yolo import class_names, coco_box_to_yolo, convert_split, main

# Categories deliberately out of order with a gap in the ids, as real exports can have.
COCO = {
    "categories": [{"id": 5, "name": "scratch"}, {"id": 1, "name": "dent"}],
    "images": [
        {"id": 2, "file_name": "b.jpg", "width": 200, "height": 100},
        {"id": 1, "file_name": "a.jpg", "width": 100, "height": 100},
    ],
    "annotations": [
        {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 20, 30, 40]},
        {"id": 2, "image_id": 1, "category_id": 5, "bbox": [90, 90, 50, 50]},   # runs off the image
        {"id": 3, "image_id": 1, "category_id": 5, "bbox": [150, 150, 10, 10]},  # fully outside
    ],
}


@pytest.fixture
def coco_dir(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    for img in COCO["images"]:
        Image.new("RGB", (img["width"], img["height"])).save(src / img["file_name"])
    (src / "ann.json").write_text(json.dumps(COCO))
    return src


def test_class_names_follow_category_id_order():
    assert class_names(COCO) == ["dent", "scratch"]


def test_box_is_normalized_to_centre_and_size():
    assert coco_box_to_yolo([10, 20, 30, 40], 100, 100) == pytest.approx((0.25, 0.4, 0.3, 0.4))


def test_box_running_off_the_image_is_clipped():
    # x 90..140 -> 90..100, y 90..140 -> 90..100
    assert coco_box_to_yolo([90, 90, 50, 50], 100, 100) == pytest.approx((0.95, 0.95, 0.1, 0.1))


def test_box_outside_or_degenerate_is_dropped():
    assert coco_box_to_yolo([150, 150, 10, 10], 100, 100) is None
    assert coco_box_to_yolo([10, 10, 0.5, 20], 100, 100) is None


def test_convert_split_writes_labels_and_images(coco_dir, tmp_path):
    out = tmp_path / "out"
    stats = convert_split(COCO, coco_dir, out, "train")

    assert stats.images == 2
    assert stats.boxes == 2
    assert stats.skipped_boxes == 1
    assert stats.images_without_boxes == 1
    assert stats.per_class == {"dent": 1, "scratch": 1}

    lines = (out / "labels/train/a.txt").read_text().splitlines()
    assert lines[0] == "0 0.250000 0.400000 0.300000 0.400000"  # dent -> class 0
    assert lines[1].startswith("1 ")                              # scratch (id 5) -> class 1
    assert (out / "labels/train/b.txt").read_text() == ""         # negative example kept
    assert (out / "images/train/a.jpg").exists()


def test_cli_writes_data_yaml(coco_dir, tmp_path, capsys):
    out = tmp_path / "out"
    main(["--out", str(out), "--split", "train", str(coco_dir / "ann.json"), str(coco_dir),
          "--split", "val", str(coco_dir / "ann.json"), str(coco_dir)])
    yaml = (out / "data.yaml").read_text()
    assert "train: images/train" in yaml
    assert "val: images/val" in yaml
    assert "  0: dent\n  1: scratch" in yaml
    assert "train: 2 images, 2 boxes (1 invalid skipped" in capsys.readouterr().out


def test_cli_rejects_splits_with_different_classes(coco_dir, tmp_path):
    other = dict(COCO, categories=[{"id": 1, "name": "dent"}])
    (coco_dir / "other.json").write_text(json.dumps(other))
    with pytest.raises(SystemExit, match="categories differ"):
        main(["--out", str(tmp_path / "out"), "--split", "train", str(coco_dir / "ann.json"), str(coco_dir),
              "--split", "val", str(coco_dir / "other.json"), str(coco_dir)])
