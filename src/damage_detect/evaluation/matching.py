"""Match predicted boxes to ground-truth boxes and count the kinds of error.

For each image, predictions are taken from most to least confident; each one claims the
unmatched ground-truth box it overlaps most (IoU >= threshold):
    same class      -> true positive (TP)
    other class     -> confusion (right place, wrong damage type): counted as FP and FN
    no overlap      -> false positive (FP): damage reported where there is none
Ground-truth boxes nobody claimed are false negatives (FN): missed damage.
This is the greedy matching used by standard detection metrics (simplified: one threshold).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

Box = tuple[float, float, float, float]  # x0, y0, x1, y1


@dataclass(frozen=True)
class Labelled:
    label: str
    box: Box
    confidence: float = 1.0  # ground truth is certain


def iou(a: Box, b: Box) -> float:
    """Intersection over union of two boxes, 0..1."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


@dataclass
class ImageResult:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    confusions: list[tuple[str, str]] = field(default_factory=list)  # (true label, predicted label)

    @property
    def errors(self) -> int:
        return self.fp + self.fn


def match_image(truth: list[Labelled], preds: list[Labelled], iou_threshold: float = 0.5,
                stats: EvalStats | None = None) -> ImageResult:
    result = ImageResult()
    claimed = [False] * len(truth)
    for p in sorted(preds, key=lambda d: -d.confidence):
        best, best_iou = -1, iou_threshold
        for i, t in enumerate(truth):
            if not claimed[i]:
                overlap = iou(p.box, t.box)
                if overlap >= best_iou:
                    best, best_iou = i, overlap
        if best < 0:
            result.fp += 1
            if stats:
                stats.fp[p.label] += 1
            continue
        claimed[best] = True
        t = truth[best]
        if t.label == p.label:
            result.tp += 1
            if stats:
                stats.tp[p.label] += 1
        else:
            result.fp += 1
            result.fn += 1
            result.confusions.append((t.label, p.label))
            if stats:
                stats.fp[p.label] += 1
                stats.fn[t.label] += 1
                stats.confusion[(t.label, p.label)] += 1
    for i, t in enumerate(truth):
        if not claimed[i]:
            result.fn += 1
            if stats:
                stats.fn[t.label] += 1
    return result


@dataclass
class EvalStats:
    tp: Counter = field(default_factory=Counter)
    fp: Counter = field(default_factory=Counter)
    fn: Counter = field(default_factory=Counter)
    confusion: Counter = field(default_factory=Counter)  # (true, predicted) -> count

    def precision(self, label: str) -> float:
        d = self.tp[label] + self.fp[label]
        return self.tp[label] / d if d else 0.0

    def recall(self, label: str) -> float:
        d = self.tp[label] + self.fn[label]
        return self.tp[label] / d if d else 0.0

    def totals(self) -> tuple[float, float]:
        tp, fp, fn = sum(self.tp.values()), sum(self.fp.values()), sum(self.fn.values())
        return (tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn) if tp + fn else 0.0)
