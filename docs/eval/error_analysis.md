# Error analysis

1362 images, IoU threshold 0.5. Overall precision 53.8%, recall 15.9%.

| Class | TP | FP | FN | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| broken lamp | 33 | 67 | 204 | 33.0% | 13.9% |
| missing part | 135 | 67 | 154 | 66.8% | 46.7% |
| dent | 41 | 49 | 474 | 45.6% | 8.0% |
| tear | 36 | 70 | 424 | 34.0% | 7.8% |
| puncture | 51 | 49 | 199 | 51.0% | 20.4% |
| scratch | 168 | 143 | 1427 | 54.0% | 10.5% |
| shattered glass | 97 | 36 | 89 | 72.9% | 52.2% |

## Most frequent confusions (right place, wrong type)

| True | Predicted | Count |
|---|---|---:|
| missing part | tear | 8 |
| puncture | tear | 7 |
| missing part | puncture | 7 |
| dent | scratch | 7 |
| missing part | broken lamp | 7 |
| scratch | dent | 6 |
| tear | broken lamp | 5 |
| scratch | shattered glass | 4 |
| tear | puncture | 4 |
| scratch | tear | 4 |

## Images with the most errors

Green: ground truth. Coloured with confidence: predictions. Files in `worst/`.

| Image | TP | FP | FN | Confusions |
|---|---:|---:|---:|---|
| 16102020_135240image783794.jpg | 0 | 2 | 19 | puncture→missing part |
| 06012020_113142image220017.jpg | 0 | 0 | 14 | - |
| 06012020_113200image784602.jpg | 1 | 0 | 14 | - |
| 21012020_094519image272518.jpg | 0 | 0 | 14 | - |
| 16102020_135752image169881.jpg | 1 | 1 | 12 | - |
| 05102020_141348image897688.jpg | 0 | 2 | 10 | - |
| 06012020_113142image50961.jpg | 1 | 0 | 12 | - |
| 06012020_113229image910143.jpg | 0 | 1 | 11 | - |
| 15012020_091855image164403.jpg | 1 | 0 | 12 | - |
| 26102020_084911image684891.jpg | 0 | 1 | 11 | - |
| 06012020_113027image953775.jpg | 0 | 1 | 10 | - |
| 06022020_083848image510474.jpg | 0 | 5 | 6 | missing part→tear |
