# Error analysis

1362 images, IoU threshold 0.5. Overall precision 53.5%, recall 29.8%.

| Class | TP | FP | FN | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| broken lamp | 97 | 70 | 140 | 58.1% | 40.9% |
| missing part | 174 | 85 | 115 | 67.2% | 60.2% |
| dent | 107 | 117 | 408 | 47.8% | 20.8% |
| tear | 106 | 141 | 354 | 42.9% | 23.0% |
| puncture | 80 | 108 | 170 | 42.6% | 32.0% |
| scratch | 365 | 354 | 1230 | 50.8% | 22.9% |
| shattered glass | 125 | 41 | 61 | 75.3% | 67.2% |

## Most frequent confusions (right place, wrong type)

| True | Predicted | Count |
|---|---|---:|
| puncture | tear | 13 |
| scratch | dent | 11 |
| tear | puncture | 11 |
| scratch | puncture | 9 |
| scratch | tear | 8 |
| missing part | puncture | 7 |
| missing part | broken lamp | 7 |
| missing part | tear | 4 |
| puncture | scratch | 4 |
| missing part | scratch | 4 |

## Images with the most errors

Green: ground truth. Coloured with confidence: predictions. Files in `worst/`.

| Image | TP | FP | FN | Confusions |
|---|---:|---:|---:|---|
| 16102020_135240image783794.jpg | 0 | 2 | 19 | puncture→tear |
| 21012020_094519image272518.jpg | 0 | 2 | 14 | - |
| 06012020_113142image220017.jpg | 0 | 0 | 14 | - |
| 16102020_135752image169881.jpg | 1 | 2 | 12 | missing part→puncture |
| 06012020_113200image784602.jpg | 2 | 0 | 13 | - |
| 15012020_091855image164403.jpg | 1 | 1 | 12 | - |
| 30012020_104537image786634.jpg | 0 | 3 | 10 | puncture→tear, tear→scratch |
| 06012020_113142image50961.jpg | 2 | 1 | 11 | - |
| 13012020_141330image618319.jpg | 0 | 3 | 9 | - |
| 16102020_135252image391184.jpg | 0 | 1 | 11 | - |
| 21012020_093443image74777.jpg | 0 | 6 | 6 | scratch→tear |
| 02122020_155559image862030.jpg | 0 | 3 | 8 | - |
