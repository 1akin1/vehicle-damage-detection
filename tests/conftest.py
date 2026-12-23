import pytest

from damage_detect.model import Detection

NAMES = ["dent", "scratch", "tear", "shattered glass", "broken lamp", "missing part"]


class FakeDetector:
    """Stands in for the YOLO model: returns fixed detections, records what it was given."""

    names = NAMES

    def __init__(self, detections=None):
        self.detections = detections if detections is not None else [
            Detection("scratch", 0.91, (10, 10, 60, 30)),
            Detection("dent", 0.55, (50, 40, 90, 90)),
        ]
        self.calls = []

    def predict(self, image):
        self.calls.append(image.size)
        return list(self.detections)


@pytest.fixture
def fake_detector():
    return FakeDetector()
