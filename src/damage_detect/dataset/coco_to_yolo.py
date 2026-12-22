"""Convert COCO-format annotations (as shipped by CarDD) to the YOLO training layout.

COCO: one JSON per split; each box is [x_min, y_min, width, height] in pixels.
YOLO: one .txt per image; each line is "class cx cy w h", all normalized to 0..1,
      with class ids contiguous from 0.

Output:
    <out>/images/<split>/<file>      (copied or hard-linked)
    <out>/labels/<split>/<stem>.txt  (empty file = image without damage, still a useful negative)
    <out>/data.yaml                  (what Ultralytics needs to train)

Usage:
    python -m damage_detect.dataset.coco_to_yolo --out data/cardd_yolo \
        --split train CarDD_COCO/annotations/instances_train2017.json CarDD_COCO/train2017 \
        --split val   CarDD_COCO/annotations/instances_val2017.json   CarDD_COCO/val2017 \
        --split test  CarDD_COCO/annotations/instances_test2017.json  CarDD_COCO/test2017
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class SplitStats:
    images: int = 0
    boxes: int = 0
    skipped_boxes: int = 0
    images_without_boxes: int = 0
    per_class: Counter = field(default_factory=Counter)


def class_names(coco: dict) -> list[str]:
    """Category names ordered by COCO id; their position becomes the YOLO class id."""
    return [c["name"] for c in sorted(coco["categories"], key=lambda c: c["id"])]


def coco_box_to_yolo(box: list[float], img_w: int, img_h: int) -> tuple[float, float, float, float] | None:
    """[x, y, w, h] pixels -> (cx, cy, w, h) normalized. Clips to the image; None if nothing is left."""
    x, y, w, h = box
    x0, y0 = max(0.0, x), max(0.0, y)
    x1, y1 = min(float(img_w), x + w), min(float(img_h), y + h)
    if x1 - x0 < 1.0 or y1 - y0 < 1.0:  # degenerate or completely outside: an annotation error
        return None
    return ((x0 + x1) / 2 / img_w, (y0 + y1) / 2 / img_h, (x1 - x0) / img_w, (y1 - y0) / img_h)


def convert_split(coco: dict, image_dir: Path, out: Path, split: str, link: bool = False) -> SplitStats:
    id_to_class = {c["id"]: i for i, c in enumerate(sorted(coco["categories"], key=lambda c: c["id"]))}
    names = class_names(coco)
    by_image: dict[int, list[dict]] = defaultdict(list)
    for ann in coco["annotations"]:
        by_image[ann["image_id"]].append(ann)

    img_out = out / "images" / split
    lbl_out = out / "labels" / split
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    stats = SplitStats()
    for img in sorted(coco["images"], key=lambda i: i["id"]):  # sorted: deterministic output
        src = image_dir / img["file_name"]
        dst = img_out / Path(img["file_name"]).name
        if not dst.exists():
            if link:
                os.link(src, dst)
            else:
                shutil.copy2(src, dst)
        lines = []
        for ann in by_image.get(img["id"], []):
            yolo = coco_box_to_yolo(ann["bbox"], img["width"], img["height"])
            if yolo is None:
                stats.skipped_boxes += 1
                continue
            cls = id_to_class[ann["category_id"]]
            lines.append(f"{cls} " + " ".join(f"{v:.6f}" for v in yolo))
            stats.per_class[names[cls]] += 1
        (lbl_out / f"{dst.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        stats.images += 1
        stats.boxes += len(lines)
        stats.images_without_boxes += not lines
    return stats


def write_data_yaml(out: Path, names: list[str], splits: list[str]) -> Path:
    lines = [f"path: {out.resolve().as_posix()}"]
    for split in splits:
        lines.append(f"{split}: images/{split}")
    lines.append("names:")
    lines += [f"  {i}: {name}" for i, name in enumerate(names)]
    path = out / "data.yaml"
    path.write_text("\n".join(lines) + "\n")
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", action="append", nargs=3, required=True,
                        metavar=("NAME", "ANNOTATIONS_JSON", "IMAGE_DIR"))
    parser.add_argument("--link", action="store_true", help="hard-link images instead of copying")
    args = parser.parse_args(argv)

    names: list[str] | None = None
    split_names = []
    for name, ann_path, image_dir in args.split:
        coco = json.loads(Path(ann_path).read_text(encoding="utf-8"))
        if names is None:
            names = class_names(coco)
        elif class_names(coco) != names:
            raise SystemExit(f"split {name}: categories differ from the first split")
        stats = convert_split(coco, Path(image_dir), args.out, name, link=args.link)
        split_names.append(name)
        print(f"{name}: {stats.images} images, {stats.boxes} boxes "
              f"({stats.skipped_boxes} invalid skipped, {stats.images_without_boxes} images without damage)")
        for cls, n in sorted(stats.per_class.items(), key=lambda kv: -kv[1]):
            print(f"    {cls:<15} {n}")
    yaml_path = write_data_yaml(args.out, names or [], split_names)
    print(f"wrote {yaml_path}")


if __name__ == "__main__":
    main()
