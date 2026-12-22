from PIL import Image

from damage_detect.model import Detection
from damage_detect.report import annotate, colour_for, summarize

from .conftest import NAMES


def test_annotate_draws_boxes_without_touching_the_input():
    img = Image.new("RGB", (100, 100), "white")
    out = annotate(img, [Detection("dent", 0.8, (20, 20, 80, 80))], NAMES)
    assert img.getpixel((20, 50)) == (255, 255, 255)  # original untouched
    assert out.getpixel((20, 50)) != (255, 255, 255)  # box edge drawn on the copy
    assert out.getpixel((50, 50)) == (255, 255, 255)  # inside the box stays visible


def test_annotate_accepts_non_rgb_images():
    out = annotate(Image.new("L", (50, 50)), [], NAMES)
    assert out.mode == "RGB"


def test_each_class_gets_a_stable_colour():
    assert colour_for("dent", NAMES) == colour_for("dent", NAMES)
    assert colour_for("dent", NAMES) != colour_for("scratch", NAMES)


def test_summary_groups_by_type():
    dets = [
        Detection("scratch", 0.9, (0, 0, 10, 10)),
        Detection("scratch", 0.6, (0, 0, 10, 20)),
        Detection("dent", 0.7, (0, 0, 50, 50)),
    ]
    s = summarize(dets, (100, 100))
    assert s["damage_found"] is True
    assert s["by_type"]["scratch"] == {"count": 2, "max_confidence": 0.9, "area_pct": 3.0}
    assert s["by_type"]["dent"]["area_pct"] == 25.0


def test_summary_without_damage():
    assert summarize([], (10, 10)) == {"damage_found": False, "by_type": {}}


def test_detection_area_of_inverted_box_is_zero():
    assert Detection("dent", 0.5, (10, 10, 5, 5)).area == 0.0
