"""Prepare VehiDE v2 for YOLO training, with a split that does not leak.

Why not use the train/val split that ships with the dataset? Its photos were assigned one by one,
so two photos of the same dent, taken seconds apart, often end up on both sides. The model would
then be graded on cars it has already seen. File names contain a timestamp
(DDMMYYYY_HHMMSSimageN.jpg), so photos are first grouped into series and whole series are split.

Images are hard-linked, not copied: no extra disk space, and the originals are not changed.

Usage:
    python -m damage_detect.dataset.prepare_vehide --src data --out data/vehide_yolo
"""

from __future__ import annotations

import argparse
import json
import random
import re
from datetime import datetime, timedelta
from pathlib import Path

from .coco_to_yolo import class_names, convert_split, write_data_yaml

TIMESTAMP = re.compile(r"(\d{8}_\d{6})image")
# Photos of several cars are interleaved and the same car can reappear after a couple of minutes,
# so a new series starts only after a long pause.
SERIES_GAP = timedelta(minutes=5)


def photo_time(file_name: str) -> datetime | None:
    match = TIMESTAMP.search(file_name)
    if not match:
        return None
    try:
        return datetime.strptime(match[1], "%d%m%Y_%H%M%S")
    except ValueError:  # digits that are not a real date
        return None


def merge(parts: list[tuple[str, dict]]) -> dict:
    """Joins COCO files into one. Ids restart at 1 in each file, so they are renumbered."""
    names = class_names(parts[0][1])
    merged: dict = {"categories": [], "images": [], "annotations": []}
    seen: set[str] = set()
    for folder, coco in parts:
        if class_names(coco) != names:
            raise ValueError(f"{folder}: categories differ from the first file")
        new_ids = {}
        for img in coco["images"]:
            stem = Path(img["file_name"]).stem
            if stem in seen:  # would overwrite the other image's label file
                raise ValueError(f"duplicate image name: {stem}")
            seen.add(stem)
            new_ids[img["id"]] = len(merged["images"]) + 1
            merged["images"].append(
                dict(img, id=new_ids[img["id"]], file_name=f"{folder}/{img['file_name']}"))
        merged["annotations"] += [dict(a, image_id=new_ids[a["image_id"]]) for a in coco["annotations"]]
    merged["categories"] = [dict(c, name=c["name"].replace("_", " ")) for c in parts[0][1]["categories"]]
    return merged


def photo_series(images: list[dict], gap: timedelta = SERIES_GAP) -> tuple[list[list[dict]], list[dict]]:
    """Returns (series, images without a timestamp)."""
    timed, untimed = [], []
    for img in images:
        t = photo_time(img["file_name"])
        if t is None:
            untimed.append(img)
        else:
            timed.append((t, img["file_name"], img))
    series: list[list[dict]] = []
    previous = None
    for t, _, img in sorted(timed, key=lambda x: x[:2]):
        if previous is None or t - previous > gap:
            series.append([])
        series[-1].append(img)
        previous = t
    return series, untimed


def split_images(images: list[dict], val: float = 0.1, test: float = 0.1, seed: int = 0) -> dict[str, list]:
    """Fills test, then val, with whole random series; everything else is train.

    Photos without a timestamp cannot be assigned to a series, so they are never used for grading.
    """
    series, untimed = photo_series(images)
    random.Random(seed).shuffle(series)
    splits: dict[str, list] = {"train": list(untimed), "val": [], "test": []}
    target = {"test": test * len(images), "val": val * len(images)}
    for group in series:
        for name in ("test", "val"):
            if len(splits[name]) + len(group) <= target[name]:
                splits[name] += group
                break
        else:
            splits["train"] += group
    return splits


def write_small_yaml(out: Path, train_files: list[str], size: int, seed: int = 0) -> Path:
    """data_small.yaml: a random part of train for quick trial runs, same val and test."""
    chosen = sorted(random.Random(seed).sample(sorted(train_files), min(size, len(train_files))))
    (out / "train_small.txt").write_text(
        "".join(f"./images/train/{name}\n" for name in chosen), encoding="utf-8")
    text = (out / "data.yaml").read_text(encoding="utf-8")
    path = out / "data_small.yaml"
    path.write_text(text.replace("train: images/train", "train: train_small.txt"), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--src", type=Path, required=True, help="folder with annotations/ and *_images/")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--small", type=int, default=3000, help="number of images in the trial train set")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    if args.out.exists() and any(args.out.iterdir()):
        # Files left from an earlier split could put one photo in two splits.
        raise SystemExit(f"{args.out} is not empty; choose another --out or delete it first")

    coco = merge([
        (f"{s}_images", json.loads((args.src / f"annotations/coco_{s}.json").read_text(encoding="utf-8")))
        for s in ("train", "val")
    ])
    splits = split_images(coco["images"], seed=args.seed)
    for name, images in splits.items():
        ids = {i["id"] for i in images}
        part = dict(coco, images=images, annotations=[a for a in coco["annotations"] if a["image_id"] in ids])
        stats = convert_split(part, args.src, args.out, name, link=True)
        print(f"{name}: {stats.images} images, {stats.boxes} boxes ({stats.skipped_boxes} invalid skipped)")
        for cls, n in stats.per_class.most_common():
            print(f"    {cls:<16} {n:>6}  {n / stats.boxes:.1%}")
    write_data_yaml(args.out, class_names(coco), list(splits))
    write_small_yaml(args.out, [Path(i["file_name"]).name for i in splits["train"]], args.small, args.seed)
    print(f"wrote {args.out / 'data.yaml'} and {args.out / 'data_small.yaml'}")


if __name__ == "__main__":
    main()
