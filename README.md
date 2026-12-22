# Vehicle Damage Detection

Upload a photo of a car and get its visible damage located and classified: **dent, scratch,
crack, glass shatter, lamp broken, tire flat**. A YOLO object detector fine-tuned on the public
CarDD dataset, served by a small FastAPI web app with an upload page.

> **Honesty note.** This is an independent **portfolio project**, not a product of any company.
> The model is an **assistive tool**: it misses damage and reports false damage, and its output
> is not an inspection or insurance decision. CarDD is licensed for **non-commercial research**
> only; its images are not included in this repository.

## Results

> Training has not been run yet. This section is filled in from `docs/eval/` after training
> (see [Training](#training)); no numbers are shown until they come from a real run.

| Metric (test split, never used for training or model selection) | Value |
|---|---|
| mAP@0.5 | _pending_ |
| mAP@0.5:0.95 | _pending_ |
| Precision / recall at confidence 0.25 | _pending_ |

Per-class precision/recall, the most frequent confusions and the images with the most errors
are in `docs/eval/error_analysis.md`, written by the error-analysis tool.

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

Done in Google Colab (free T4 GPU), with [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb):

1. Request CarDD at https://cardd-ustc.github.io and put `CarDD_release.zip` in Google Drive.
2. The notebook converts the COCO annotations to YOLO format
   (`damage_detect.dataset.coco_to_yolo`), fine-tunes YOLO11s (`damage_detect.train`),
   evaluates on the held-out test split and runs the error analysis.
3. Download `best.pt` into `weights/` and the report into `docs/eval/`.

## Design decisions ("why?")

- **Object detection, not classification.** "This car is damaged" is not useful to an inspector;
  *where* and *what* is. Boxes also make wrong answers visible, which builds (or rightly breaks) trust.
- **Transfer learning from COCO.** 4,000 images are far too few to learn vision from scratch;
  a pretrained model already knows edges, reflections and car shapes.
- **YOLO11s.** The small variant: trains in about an hour on a free GPU and answers in well
  under a second on CPU. Bigger variants are a one-word change in `train.py`.
- **Three splits, test used once.** The best epoch is chosen on validation; reported numbers come
  from the test split, otherwise they would be optimistically biased.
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
  dataset/coco_to_yolo.py      CarDD (COCO JSON) → YOLO labels + data.yaml, with box clipping
  model.py                     Detector interface + YOLO implementation
  report.py                    annotated image, per-type summary
  api.py, static/index.html    web API and upload page
  train.py                     fine-tuning with documented settings
  evaluation/                  IoU matching, per-class metrics, error analysis report
notebooks/train_colab.ipynb    training on Colab
tests/                         pytest, no GPU or model needed
```

## Known limitations

- CarDD photos are mostly close-ups from the internet: performance on full-car inspection-lane
  photos, at night or in rain, is unknown and likely lower.
- Boxes, not masks: area % is the area of boxes, an overestimate for thin scratches.
- No severity estimate and no car-part localisation (which panel is damaged).
- Confidence scores are not calibrated probabilities.
- Non-commercial dataset licence: the trained weights inherit that restriction.
