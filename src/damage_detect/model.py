"""The detector interface and its YOLO implementation.

Everything else (web API, drawing, evaluation) depends only on the small `Detector` protocol,
not on Ultralytics. That keeps the heavy ML stack out of tests and CI, and would let the model
be swapped (another architecture, ONNX runtime) without touching the rest.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from PIL import Image


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    box: tuple[float, float, float, float]  # x0, y0, x1, y1 in pixels of the input image

    @property
    def area(self) -> float:
        x0, y0, x1, y1 = self.box
        return max(0.0, x1 - x0) * max(0.0, y1 - y0)


class Detector(Protocol):
    names: list[str]

    def predict(self, image: Image.Image) -> list[Detection]: ...


class YoloDetector:
    """Ultralytics YOLO model loaded from a trained weights file (best.pt)."""

    def __init__(self, weights: str | Path, conf: float = 0.25, iou: float = 0.5,
                 imgsz: int | None = None, device: str | None = None) -> None:
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")  # a server must not pip-install by itself
        try:
            from ultralytics import YOLO  # imported here: optional, heavy dependency
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise RuntimeError("the real model needs the ML extras: pip install -e .[ml]") from e
        if not Path(weights).is_file():
            raise FileNotFoundError(f"weights not found: {weights}")
        self._model = YOLO(str(weights))
        self.names = [self._model.names[i] for i in sorted(self._model.names)]
        # Default: the size it was trained with, stored in the weights file. A model trained at 960 would
        # lose the small damage again if photos were shrunk to 640 here.
        self.imgsz = imgsz or self._model.overrides.get("imgsz", 640)
        self.conf, self.iou, self.device = conf, iou, device

    def predict(self, image: Image.Image) -> list[Detection]:  # pragma: no cover - needs weights
        result = self._model.predict(image.convert("RGB"), conf=self.conf, iou=self.iou, imgsz=self.imgsz,
                                     device=self.device, verbose=False)[0]
        detections = [
            Detection(self.names[int(c)], float(p), tuple(float(v) for v in xyxy))
            for xyxy, p, c in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(),
                                  result.boxes.cls.tolist(), strict=True)
        ]
        return sorted(detections, key=lambda d: -d.confidence)
