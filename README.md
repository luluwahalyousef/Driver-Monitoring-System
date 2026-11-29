# Driver Monitoring and Safety Violation Detection

Academic group project (ARTI 404 — Image Processing). This project uses YOLOv8n to detect five visual driver-safety cues in still images: Open Eye, Closed Eye, Cigarette, Phone, and Seatbelt. It does not establish drowsiness over time, phone use, smoking, non-use of a seatbelt, or real-time in-cabin safety violations.

## Results (original saved experiment)

| Metric | Held-out test |
|---|---:|
| Precision | 89.23% |
| Recall | 85.80% |
| Macro F1 | 87.29% |
| mAP@0.50 | 90.95% |
| mAP@0.50–0.95 | 65.89% |

The held-out test contained 1,538 images and 3,076 annotated objects. The weakest classes by AP@0.50 were Cigarette and Closed Eye. These are recorded results, not a new training run.

| Class | Precision | Recall | AP@0.50 | AP@0.50–0.95 |
|---|---:|---:|---:|---:|
| Open Eye | 91.41% | 93.71% | 97.13% | 75.81% |
| Closed Eye | 83.99% | 77.23% | 86.03% | 67.22% |
| Cigarette | 86.74% | 70.87% | 79.20% | 42.43% |
| Phone | 89.77% | 97.08% | 97.43% | 75.94% |
| Seatbelt | 94.25% | 90.11% | 94.98% | 68.07% |

## Dataset and model

Source: [DMS – Driver Monitoring System (habbas11, Kaggle)](https://www.kaggle.com/habbas11/dms-driver-monitoring-system/discussion). The project's original prepared split has 5,957 training, 2,389 validation, and 1,538 test images (9,884 total).

The raw dataset is not redistributed here. Obtain the original project dataset archive through the team or prepare an equivalent layout from the source dataset, observing its license. A different split will not reproduce the original scores.

Extract the project dataset so the following paths exist:
```
data/DMS_Dataset_Clean/
    data.yaml
    train/images/  train/labels/
    valid/images/  valid/labels/
    test/images/   test/labels/
models/best.pt
```

The group's original trained checkpoint is included at [`models/best.pt`](models/best.pt) in this private repository. The notebook deliberately performs evaluation rather than retraining.

## Getting started

1. Clone or download this repository and open a terminal in its root.
2. Create a Python environment (the original evaluation ran on Python 3.13).
3. Install dependencies:
   ```sh
   python -m pip install -r requirements.txt
   ```
4. Place the dataset and checkpoint in the paths listed above.
5. Open `Driver_Monitoring.ipynb` in Jupyter and run all cells in order. For Colab, first upload/clone this repository and set the working directory to its root. The notebook's first configuration cell is the only place paths need changing.

The notebook performs a dataset audit, preprocessing demonstrations, saved-checkpoint test and validation evaluation, macro F1, and confusion-matrix error analysis. Gaussian blur and CLAHE are demonstrations only, not the training preprocessing. An optional corrected annotation copy can be made without altering the original dataset. Inference results are written locally to `runs/`.

The original training configuration and 30-epoch training history are preserved in `results/`. The model was fine-tuned for 30 epochs using 640×640 inputs, batch size 16, GPU, and patience 10. No retraining was performed for this repository cleanup.

## Limitations and future work

The dataset includes some images outside vehicle cabins and does not provide independent evidence of real-time deployment. Identical or closely related frames could occur across splits; an optional exact-duplicate audit is included, but video-level/driver-level leakage and perceptual duplicates require additional study. Evaluate unseen drivers and sustained eye closure across consecutive frames before drawing deployment conclusions. The 500 tiny bounding-box boundary adjustments were demonstrated on a separate dataset copy; the original training and test data were not replaced.

## Project credit

Group 5 — ARTI 404 (Image Processing). Contributions belong to the original team. Repository visibility and redistribution of code, weights or images should follow the team's agreement and applicable dataset/model licenses.

