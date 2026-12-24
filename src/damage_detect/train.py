"""Fine-tune a COCO-pretrained YOLO model on the converted dataset.

Settings are kept here (not only in the notebook) so that a run can be reproduced exactly.

Usage (needs a GPU in practice; see notebooks/train_colab.ipynb):
    python -m damage_detect.train --data data/vehide_yolo/data.yaml --model yolo11s.pt --epochs 100
"""

from __future__ import annotations

import argparse
from pathlib import Path

# Augmentation choices for damage photos:
# - fliplr: a dent on the left door looks like a dent on the right door -> on.
# - flipud: cars are never upside down in inspection photos -> off.
# - hsv: lighting and paint colour vary a lot between photos -> moderate.
# - mosaic: helps with small damage (scratches); switched off for the last epochs so the model
#   also sees whole, unmixed photos like the ones users upload.
TRAIN_DEFAULTS = dict(
    imgsz=640,
    batch=16,
    patience=20,       # stop when validation mAP has not improved for 20 epochs
    seed=0,
    deterministic=True,
    fliplr=0.5,
    flipud=0.0,
    hsv_h=0.015,
    hsv_s=0.5,
    hsv_v=0.4,
    degrees=5.0,
    mosaic=1.0,
    close_mosaic=10,
    plots=True,
)


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - needs a GPU and the dataset
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, required=True, help="data.yaml from prepare_vehide")
    parser.add_argument("--model", default="yolo11s.pt", help="pretrained starting point")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=TRAIN_DEFAULTS["batch"])
    parser.add_argument("--imgsz", type=int, default=TRAIN_DEFAULTS["imgsz"],
                        help="larger shows small damage better, but needs more memory and time")
    parser.add_argument("--patience", type=int, default=TRAIN_DEFAULTS["patience"])
    parser.add_argument("--freeze", type=int, default=0,
                        help="freeze the first N layers (10 = backbone); helps on very small datasets")
    parser.add_argument("--workers", type=int, default=8,
                        help="data loading processes (validation starts twice as many more); "
                             "use 2 on Windows if it fails with 'paging file is too small'")
    parser.add_argument("--project", default="runs")
    parser.add_argument("--name", default="vehide")
    parser.add_argument("--resume", action="store_true",
                        help="continue the interrupted run with this --project and --name, if any")
    parser.add_argument("--test-split", default="test",
                        help="split for the final evaluation; 'none' if there is no labelled test split")
    args = parser.parse_args(argv)

    from ultralytics import YOLO

    settings = dict(TRAIN_DEFAULTS, imgsz=args.imgsz, batch=args.batch, patience=args.patience,
                    workers=args.workers, freeze=args.freeze or None)
    # Absolute project path: a relative one is nested under runs/detect/ by Ultralytics.
    project = str(Path(args.project).resolve())
    weights = Path(project) / args.name / "weights"
    if args.resume and (weights / "last.pt").exists():
        model = YOLO(weights / "last.pt")
        # Ultralytics saves the epoch number for resuming and sets it to -1 when training is complete.
        if model.ckpt["epoch"] >= 0:
            model.train(resume=True)  # settings, optimizer and epoch come from the checkpoint
        else:
            print("training already finished, only evaluating")
    else:
        YOLO(args.model).train(data=str(args.data), epochs=args.epochs, project=project, name=args.name,
                               exist_ok=True, **settings)
    # Final, untouched numbers come from the test split, which played no part in training
    # or in choosing the best epoch (that used the validation split).
    if args.test_split == "none":
        print("no test split: the validation numbers above also chose the best epoch, so they are optimistic")
        return
    best = YOLO(weights / "best.pt")
    metrics = best.val(data=str(args.data), split=args.test_split, project=project,
                       name=f"{args.name}_test")
    print(f"{args.test_split} mAP50 {metrics.box.map50:.3f}  mAP50-95 {metrics.box.map:.3f}")


if __name__ == "__main__":  # pragma: no cover
    main()
