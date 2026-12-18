# Training report - Real-time Pothole & Crack Segmentation
Generated 2026-12-18 by `train_yolov8_seg.ipynb`.

## Model and training
- Model: **YOLOv8n-seg**, initialised from COCO-pretrained weights (`yolov8n-seg.pt`), not trained from scratch. Instance segmentation (masks), 2 classes: `pothole`, `crack`.
- Run name: `road_damage_yolov8n_seg`.
- Trained on: **Google Colab, Tesla T4**, image size 640, batch 16, cosine LR, seed 42.
- Epochs: up to 80, early-stopping patience 30. **80 epochs were run.**
- **Why training stopped:** Completed all 80 epochs (best epoch = 79); mask mAP50-95 changed by +0.008 over the last 10 epochs, so the curve had flattened.
- ONNX exports (static shape, opset 12, simplified): 320x320, 416x416, 640x640.

## Datasets, licences and why
| Dataset | Used for | Licence |
|---|---|---|
| Roboflow "Potholes Detection Segmentation" (project-uyrxf) | pothole masks (class 0) | CC BY 4.0 |
| DeepCrack (Liu et al., Neurocomputing 2019) | crack masks (class 1) | Non-commercial research/educational use only (per the dataset README) |
| CRACK500 (Yang et al., IEEE T-ITS 2019) | crack masks (class 1) | No licence stated by the authors; academic use, cite the paper |

Why these: only the Roboflow set has pothole masks ready for YOLOv8; the two crack sets provide pixel-accurate crack masks of real pavement. Crack masks were converted to polygons (small gaps closed, thickened by a few pixels so a 1-5 px crack has real area, specks removed) - checked visually in cell 7. Crack images were capped at 2x the number of pothole images (script default `--crack-ratio 2.0`) so cracks do not dominate.

## Split (done first, before training/augmentation)
70% / 20% / 10% = train / valid / test, **group-aware**: tiles cut from the same photo (DeepCrack has 537 tiles from only 159 photos) and Roboflow augmented copies always stay in the same split, so no near-duplicate of a test image is ever seen in training. Done per dataset so every split contains every dataset.

| split | images | pothole images | crack images | pothole inst. | crack inst. | roboflow / deepcrack / crack500 images |
|---|---|---|---|---|---|---|
| train | 638 | 210 | 428 | 564 | 750 | 210 / 61 / 367 |
| valid | 185 | 60 | 125 | 160 | 197 | 60 / 14 / 111 |
| test | 77 | 30 | 47 | 92 | 85 | 30 / 2 / 45 |

## Augmentation (training split only, applied on the fly)
Horizontal flip (0.5), mosaic (1.0, off for the last 10 epochs), scale (0.5), HSV colour jitter (h 0.015, s 0.5, v 0.4), brightness/contrast change (Albumentations, p=0.5), **motion blur** (Albumentations, kernel 3-11, p=0.35) because the phone moves while walking, small rotation (5 deg) and translation (0.1). Vertical flip is off: a phone is never upside down.

## Results on the held-out TEST split (77 images)
| imgsz | type | class | precision | recall | mAP@50 | mAP@50-95 |
|---|---|---|---|---|---|---|
| 640 | mask | all | 73.6% | 63.7% | 69.5% | 32.1% |
| 640 | mask | pothole | 74.5% | 68.5% | 75.4% | 38.5% |
| 640 | mask | crack | 72.6% | 58.8% | 63.5% | 25.7% |
| 640 | box | all | 74.2% | 64.8% | 72.7% | 40.1% |
| 640 | box | pothole | 75.2% | 69.6% | 78.9% | 40.1% |
| 640 | box | crack | 73.2% | 60.0% | 66.5% | 40.1% |
| 416 | mask | all | 71.3% | 69.7% | 70.6% | 31.9% |
| 416 | mask | pothole | 71.4% | 75.8% | 76.8% | 38.6% |
| 416 | mask | crack | 71.2% | 63.5% | 64.4% | 25.3% |
| 416 | box | all | 78.6% | 64.4% | 72.0% | 40.7% |
| 416 | box | pothole | 79.6% | 72.3% | 78.9% | 40.2% |
| 416 | box | crack | 77.6% | 56.5% | 65.1% | 41.1% |

Targets (at 640): mask mAP@50 >= 50% (strong > 65%). **Pothole: strong, above the 65% mark. Crack: meets the 50% target.**

### Per-class explanation
- **Pothole** is a compact, high-contrast blob with a clear boundary, so IoU>=0.5 masks are achievable.
- **Crack** is 1-15 px wide and long. IoU 0.5 on a thin shape is very sensitive: a 2 px boundary shift can halve the IoU. YOLOv8-seg also predicts masks from a 1/4-resolution prototype map (160x160 at 640, 104x104 at 416), so a 3 px crack is under one prototype pixel wide. mAP@50-95 is therefore expected to be much lower than mAP@50 for cracks.
- Confusion matrix (validation set): `confusion_matrix.png`. Test-set confusion matrix: `confusion_matrix_test.png`.

## Speed (FPS)
| key | device | imgsz | ms/frame (model) | FPS (model) | FPS (end-to-end) |
|---|---|---|---|---|---|
| gpu_320 | 0 | 320 | 11.0 | 90.6 | 74.4 |
| cpu_320 | cpu | 320 | 40.4 | 24.8 | 23.4 |
| gpu_416 | 0 | 416 | 11.8 | 84.4 | 70.4 |
| cpu_416 | cpu | 416 | 61.3 | 16.3 | 15.7 |
| gpu_640 | 0 | 640 | 11.5 | 86.8 | 71.8 |
| cpu_640 | cpu | 640 | 150.9 | 6.6 | 6.5 |

Measured in Colab on the test images. **TODO: add FPS measured on the deployed server and on the phone.**

## Severity thresholds (from train+valid mask-area fractions)
`{"pothole": {"minor_if_area_below": 0.00957, "severe_if_area_above": 0.05042, "median": 0.02033, "n": 724}, "crack": {"minor_if_area_below": 0.00652, "severe_if_area_above": 0.03589, "median": 0.01767, "n": 947}}`

## Honest limitations
- The test set comes from the same datasets as training. Real-road accuracy will be lower - see the real-road test in the README.
- Each image only has labels for its own class: pothole photos contain unlabeled cracks and crack tiles contain no potholes. The model may under-detect cracks in street-level pothole scenes.
- The datasets have different domains (street-level photos vs close-up pavement/concrete tiles, some with watermarks).
- The group-aware split removes the known duplicates but cannot detect near-duplicate frames in datasets that do not name them.

## Real road test (fill in after the walk)
TODO: distance walked, potholes/cracks passed, found, missed, false alerts.
