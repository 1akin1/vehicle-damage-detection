import pytest
from PIL import Image

from damage_detect.evaluation.error_analysis import analyse, read_names, read_yolo_labels
from damage_detect.evaluation.matching import EvalStats, Labelled, iou, match_image
from damage_detect.model import Detection

from .conftest import FakeDetector


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)


def test_perfect_prediction_is_a_true_positive():
    stats = EvalStats()
    r = match_image([Labelled("dent", (0, 0, 10, 10))], [Labelled("dent", (1, 0, 10, 10), 0.9)], stats=stats)
    assert (r.tp, r.fp, r.fn) == (1, 0, 0)
    assert stats.precision("dent") == stats.recall("dent") == 1.0


def test_missed_and_invented_damage():
    stats = EvalStats()
    truth, preds = [Labelled("dent", (0, 0, 10, 10))], [Labelled("scratch", (50, 50, 60, 60), 0.8)]
    r = match_image(truth, preds, stats=stats)
    assert (r.tp, r.fp, r.fn) == (0, 1, 1)
    assert stats.fn["dent"] == 1 and stats.fp["scratch"] == 1
    assert not stats.confusion  # different places: not a confusion


def test_right_place_wrong_type_is_a_confusion():
    stats = EvalStats()
    truth, preds = [Labelled("dent", (0, 0, 10, 10))], [Labelled("scratch", (0, 0, 10, 10), 0.8)]
    r = match_image(truth, preds, stats=stats)
    assert r.confusions == [("dent", "scratch")]
    assert stats.confusion[("dent", "scratch")] == 1


def test_duplicate_prediction_counts_as_false_positive():
    truth = [Labelled("dent", (0, 0, 10, 10))]
    preds = [Labelled("dent", (0, 0, 10, 10), 0.9), Labelled("dent", (0, 0, 10, 9), 0.7)]
    r = match_image(truth, preds)
    assert (r.tp, r.fp, r.fn) == (1, 1, 0)


def test_most_confident_prediction_claims_the_box_first():
    truth = [Labelled("dent", (0, 0, 10, 10))]
    preds = [Labelled("scratch", (0, 0, 10, 10), 0.4), Labelled("dent", (0, 0, 10, 10), 0.9)]
    r = match_image(truth, preds)
    assert r.tp == 1 and r.confusions == []


def test_totals_with_no_data_are_zero():
    assert EvalStats().totals() == (0.0, 0.0)


def test_yolo_labels_round_trip_to_pixels(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("1 0.5 0.5 0.2 0.4\n\n")
    (lab,) = read_yolo_labels(f, ["dent", "scratch"], 200, 100)
    assert lab.label == "scratch"
    assert lab.box == pytest.approx((80, 30, 120, 70))
    assert read_yolo_labels(tmp_path / "missing.txt", ["dent"], 10, 10) == []


def test_analyse_writes_report_and_gallery(tmp_path):
    data = tmp_path / "data"
    (data / "images/test").mkdir(parents=True)
    (data / "labels/test").mkdir(parents=True)
    (data / "data.yaml").write_text("path: x\ntest: images/test\nnames:\n  0: dent\n  1: scratch\n")
    for name, label in [("good", "0 0.5 0.5 0.4 0.4"), ("bad", "1 0.2 0.2 0.1 0.1")]:
        Image.new("RGB", (100, 100)).save(data / f"images/test/{name}.jpg")
        (data / f"labels/test/{name}.txt").write_text(label + "\n")

    detector = FakeDetector([Detection("dent", 0.9, (30, 30, 70, 70))])  # same answer for every image
    out = tmp_path / "eval"
    stats = analyse(detector, data, "test", out)

    assert read_names(data) == ["dent", "scratch"]
    assert stats.tp["dent"] == 1      # "good" image
    assert stats.fn["scratch"] == 1   # "bad" image: scratch missed...
    assert stats.fp["dent"] == 1      # ...and a dent invented
    report = (out / "error_analysis.md").read_text(encoding="utf-8")
    assert "| dent | 1 | 1 | 0 | 50.0% | 100.0% |" in report
    assert "| bad.jpg |" in report and "| good.jpg |" not in report
    assert (out / "worst/bad.jpg").exists()
