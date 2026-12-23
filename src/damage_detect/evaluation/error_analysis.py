"""Error analysis on a YOLO-format split: where and how the model is wrong.

Writes <out>/error_analysis.md (per-class precision/recall, confusions, worst images) and
<out>/worst/*.jpg (ground truth in green, predictions in their class colour) so the mistakes
can be looked at, not just counted.

Usage:
    python -m damage_detect.evaluation.error_analysis --data data/vehide_yolo --split test \
        --weights weights/best.pt --out docs/eval
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from ..model import Detector
from ..report import annotate
from .matching import EvalStats, Labelled, match_image

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def read_yolo_labels(path: Path, names: list[str], width: int, height: int) -> list[Labelled]:
    """Reads 'class cx cy w h' lines back into pixel boxes. Missing file = no damage."""
    if not path.exists():
        return []
    out = []
    for line in path.read_text().split("\n"):
        if not line.strip():
            continue
        cls, cx, cy, w, h = line.split()
        cx, cy, w, h = float(cx) * width, float(cy) * height, float(w) * width, float(h) * height
        out.append(Labelled(names[int(cls)], (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)))
    return out


def read_names(data_dir: Path) -> list[str]:
    names, in_names = [], False
    for line in (data_dir / "data.yaml").read_text().splitlines():
        if line.startswith("names:"):
            in_names = True
        elif in_names and line.startswith("  "):
            names.append(line.split(":", 1)[1].strip())
        elif in_names:
            break
    return names


def analyse(detector: Detector, data_dir: Path, split: str, out: Path, iou_threshold: float = 0.5,
            worst: int = 12) -> EvalStats:
    names = read_names(data_dir)
    stats = EvalStats()
    per_image = []
    images = sorted(p for p in (data_dir / "images" / split).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    for path in images:
        image = Image.open(path).convert("RGB")
        truth = read_yolo_labels(data_dir / "labels" / split / f"{path.stem}.txt", names, *image.size)
        preds = [Labelled(d.label, d.box, d.confidence) for d in detector.predict(image)]
        result = match_image(truth, preds, iou_threshold, stats)
        per_image.append((result.errors, path, truth, preds, result))

    out.mkdir(parents=True, exist_ok=True)
    gallery = out / "worst"
    gallery.mkdir(exist_ok=True)
    per_image.sort(key=lambda r: (-r[0], r[1].name))
    worst_rows = []
    for errors, path, truth, preds, result in per_image[:worst]:
        if errors == 0:
            break
        save_comparison(path, truth, preds, names, gallery / f"{path.stem}.jpg")
        worst_rows.append((path.name, result))

    write_report(out / "error_analysis.md", stats, names, len(images), worst_rows, iou_threshold)
    return stats


def save_comparison(path: Path, truth: list[Labelled], preds: list[Labelled], names: list[str], dst: Path):
    from ..model import Detection

    image = annotate(Image.open(path), [Detection(p.label, p.confidence, p.box) for p in preds], names)
    draw = ImageDraw.Draw(image)
    for t in truth:
        draw.rectangle(t.box, outline="#00ff00", width=max(2, round(min(image.size) / 300)))
    image.thumbnail((1024, 1024))
    image.save(dst, quality=85)


def write_report(path: Path, stats: EvalStats, names: list[str], n_images: int, worst_rows, iou_threshold):
    p_all, r_all = stats.totals()
    lines = [
        "# Error analysis",
        "",
        f"{n_images} images, IoU threshold {iou_threshold}. "
        f"Overall precision {p_all:.1%}, recall {r_all:.1%}.",
        "",
        "| Class | TP | FP | FN | Precision | Recall |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for n in names:
        lines.append(f"| {n} | {stats.tp[n]} | {stats.fp[n]} | {stats.fn[n]} | "
                     f"{stats.precision(n):.1%} | {stats.recall(n):.1%} |")
    lines += ["", "## Most frequent confusions (right place, wrong type)", ""]
    if stats.confusion:
        lines += ["| True | Predicted | Count |", "|---|---|---:|"]
        lines += [f"| {t} | {p} | {c} |" for (t, p), c in stats.confusion.most_common(10)]
    else:
        lines.append("None.")
    lines += ["", "## Images with the most errors", "",
              "Green: ground truth. Coloured with confidence: predictions. Files in `worst/`.", "",
              "| Image | TP | FP | FN | Confusions |", "|---|---:|---:|---:|---|"]
    for name, r in worst_rows:
        conf = ", ".join(f"{t}→{p}" for t, p in r.confusions) or "-"
        lines.append(f"| {name} | {r.tp} | {r.fp} | {r.fn} | {conf} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - needs a trained model
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("docs/eval"))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    args = parser.parse_args(argv)

    from ..model import YoloDetector

    stats = analyse(YoloDetector(args.weights, conf=args.conf), args.data, args.split, args.out, args.iou)
    p, r = stats.totals()
    print(f"precision {p:.1%}  recall {r:.1%}  ->  {args.out / 'error_analysis.md'}")


if __name__ == "__main__":  # pragma: no cover
    main()
