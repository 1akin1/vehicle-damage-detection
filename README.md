# Vehicle Damage Detection

Upload a photo of a car and get its visible damage located and classified: **scratch, dent,
tear, puncture, broken lamp, shattered glass, missing part**. A YOLO object detector fine-tuned on the
public VehiDE dataset, served by a small FastAPI web app with an upload page.

> **Honesty note.** This is an independent **portfolio project**, not a product of any company.
> The model is an **assistive tool**: it misses damage and reports false damage, and its output
> is not an inspection or insurance decision. VehiDE is for **non-commercial research
> and education** only; its images and annotations are not included in this repository.

## Results
<img width="1055" height="711" alt="Screenshot 2026-12-23 203819" src="https://github.com/user-attachments/assets/7020a8d1-2c3c-4580-9767-38dd6596c5b4" />

YOLO11s fine-tuned on all 10,898 training images in Google Colab (T4). The free GPU quota ended the
run during epoch 62 of 100. The best epoch on the validation split was 55, and the score had been flat since
about then. An earlier local trial (3,000 images, 30 epochs) is shown for comparison.

| Metric (test split: 1,362 images, 3,532 damages) | Local trial | **Current model** |
|---|---:|---:|
| mAP@0.5 | 0.273 | **0.406** |
| mAP@0.5:0.95 | 0.149 | **0.248** |
| Precision at confidence 0.25 | 53.8% | **53.5%** |
| Recall at confidence 0.25 | 15.9% | **29.8%** |

| Class (current model, confidence 0.25, IoU 0.5) | Precision | Recall |
|---|---:|---:|
| shattered glass | 75.3% | 67.2% |
| missing part | 67.2% | 60.2% |
| broken lamp | 58.1% | 40.9% |
| puncture | 42.6% | 32.0% |
| tear | 42.9% | 23.0% |
| scratch | 50.8% | 22.9% |
| dent | 47.8% | 20.8% |

It finds almost twice as much damage as the trial at the same precision, but still **misses about 70% of the
annotated damage**, and about half of what it reports is wrong. It is best at shattered glass and missing
parts, and weakest at dents, scratches and tears. Calling damage by the wrong type is rare by comparison:
most errors are damage that was not found at all.

The most frequent confusions and the images with the most errors are in
[docs/eval/error_analysis.md](docs/eval/error_analysis.md), written by the error-analysis tool.

## How it works

```
photo ──► validation ──► EXIF rotation ──► YOLO11s ──► boxes + classes + confidence
          (size, format,  (phone photos                     │
           pixel bomb)     are sideways)          ┌─────────┴──────────┐
                                                  ▼                    ▼
                                        JSON summary per type   annotated JPEG
```

| Endpoint | |
|---|---|
| `GET /` | upload page |
| `POST /detect` | JSON: every detection (label, confidence, box) + per-type count, max confidence, area % |
| `POST /detect/image` | the photo with labelled boxes |
| `GET /health` | whether a model is loaded, and its classes |

## Running it

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev,ml]"          # [ml] = Ultralytics + PyTorch (large download)
# put the trained model at weights\best.pt, then:
uvicorn damage_detect.api:app
```

Open http://localhost:8000. Without `weights/best.pt` the app still starts: `/health` reports
`model_loaded: false` and `/detect` answers 503 with an explanation.

Or with Docker (CPU-only PyTorch):

```powershell
docker build -t damage-detect .
docker run -p 8000:8000 -v ${PWD}/weights:/app/weights damage-detect
```

Tests do not need PyTorch or a model (`pip install -e ".[dev]"`, then `pytest`): the web app,
drawing and evaluation code only depend on a small `Detector` interface, and tests pass a fake.

## Training

Dataset: [VehiDE v2](https://www.kaggle.com/datasets/hendrichscullen/vehide-dataset-automatic-vehicle-damage-detection),
13,622 photos with 35,487 annotated damages. Unzip it into `data/`, then:

```powershell
python -m damage_detect.dataset.prepare_vehide --src data --out data/vehide_yolo
# quick trial on 3,000 training images:
python -m damage_detect.train --data data/vehide_yolo/data_small.yaml --batch 2 --workers 2 --epochs 30 --name trial --test-split none
```

| Split | Images | Damages |
|---|---:|---:|
| train | 10,898 | 28,483 |
| val | 1,362 | 3,472 |
| test | 1,362 | 3,532 |

The full training runs in Google Colab with [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb),
which also evaluates on the test split and runs the error analysis. Afterwards, download `best.pt`
into `weights/` and the report into `docs/eval/`. The example photos in `docs/eval/worst/` are
git-ignored: they are dataset images and can show licence plates.

## Design decisions ("why?")

- **Object detection, not classification.** "This car is damaged" is not useful to an inspector;
  *where* and *what* is. Boxes also make wrong answers visible, which builds (or rightly breaks) trust.
- **Transfer learning from COCO.** About 11,000 training images are too few to learn vision from scratch;
  a pretrained model already knows edges, reflections and car shapes.
- **YOLO11s.** The small variant: a compromise between accuracy and being trainable on a free GPU. Bigger variants are a one-word change in `train.py`.
- **Three splits, test only for reporting.** The best epoch is chosen on validation; reported numbers
  come from the test split, otherwise they would be optimistically biased. Each trained model is
  measured on it once, and no setting is changed because of the test result.
- **Own split instead of the dataset's.** VehiDE's train/val split assigns photos one by one, so
  photos of the same dent taken seconds apart land on both sides (about two thirds of the timestamped
  val photos were within 10 seconds of a chain of photos that includes train). The model would be graded
  on cars it has seen. `prepare_vehide.py` groups photos into series by the time in the file name
  (a new series after a 5-minute pause) and splits whole series. Scores are therefore not comparable
  with papers that use the original split.
- **Augmentation matched to the domain.** Horizontal flips yes (a left door looks like a right
  door), vertical flips no (cars are never upside down), moderate colour jitter for lighting
  and paint. See `TRAIN_DEFAULTS` in `src/damage_detect/train.py`.
- **Error analysis, not just one mAP number.** Per-class recall shows which damage it misses,
  the confusion list shows right-place-wrong-type mistakes (dent vs scratch is the classic one),
  and the gallery shows the worst images with truth vs prediction drawn on them.
- **Defensive upload handling.** Size limit, format allow-list, corrupt/truncated files rejected
  before decoding, and a pixel limit against decompression bombs (a tiny PNG that expands to a
  huge image). Phone photos are rotated by their EXIF tag; without that, the model would see
  sideways cars.
- **Heavy ML stack optional.** `ultralytics` (and PyTorch) is an extra, imported only when a real
  model is loaded, so CI runs in seconds and the code around the model stays testable.

## Code layout

```
src/damage_detect/
  dataset/coco_to_yolo.py      COCO JSON → YOLO labels + data.yaml, with box clipping
  dataset/prepare_vehide.py    VehiDE: merge, group photos into series, split without leakage
  model.py                     Detector interface + YOLO implementation
  report.py                    annotated image, per-type summary
  api.py, static/index.html    web API and upload page
  train.py                     fine-tuning with documented settings
  evaluation/                  IoU matching, per-class metrics, error analysis report
notebooks/train_colab.ipynb    training on Colab
tests/                         pytest, no GPU or model needed
```

## Known limitations

- Every VehiDE photo contains damage. The model never saw an undamaged car, so false alarms on
  clean cars are likely and the test split cannot measure them.
- Many VehiDE photos are close-ups taken for insurance claims, some with damage circled in marker pen:
  the model may partly rely on the marks. Performance on full-car inspection-lane photos is unknown.
- Series are inferred from timestamps. The same car photographed again much later could still be in
  two splits; photos without a timestamp are only used for training.
- Classes are unbalanced: about 40% of the annotations are scratches.
- Boxes, not masks: area % is the area of boxes, an overestimate for thin scratches.
- No severity estimate and no car-part localisation (which panel is damaged).
- Confidence scores are not calibrated probabilities.
- Non-commercial dataset terms: treat the trained weights as non-commercial too.

## Dataset citation

Huynh et al., "VehiDE Dataset: New dataset for Automatic vehicle damage detection in Car insurance",
KSE 2023, [doi:10.1109/KSE59128.2023.10299490](https://doi.org/10.1109/KSE59128.2023.10299490).
Annotations: CC BY-NC 4.0.
