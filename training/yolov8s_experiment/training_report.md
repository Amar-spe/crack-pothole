# Training Report - Real-time Pothole & Crack Segmentation
Generated 2026-12-18 by `train_yolov8_seg.ipynb`.

## Model and Training
- Model: **YOLOv8s-seg** (`yolov8s-seg.pt`, COCO-pretrained, 2 classes: `pothole`, `crack`).
- Run: `road_damage_yolov8s_seg` on **Google Colab (Tesla T4)**, imgsz 640, batch 16, seed 42.
- Epochs: 80/80 (patience 30). **Why stopped:** Completed 80 epochs (best = 80); mask mAP50-95 delta +0.005 over last 10 epochs (curve flattened).
- ONNX exports (static, opset 12): 320x320, 416x416, 640x640.

## Datasets & Licences
| Dataset | Class | Licence |
|---|---|---|
| Roboflow Potholes Detection Segmentation (project-uyrxf) | pothole (0) | CC BY 4.0 |
| DeepCrack (Liu et al., 2019) | crack (1) | Non-commercial research/education |
| CRACK500 (Yang et al., 2019) | crack (1) | Academic use (no explicit licence) |

## Split (70/20/10 group-aware, before augmentation)
| split | images | pothole | crack | pothole inst | crack inst | roboflow / deepcrack / crack500 |
|---|---|---|---|---|---|---|
| train | 988 | 275 | 563 | 695 | 929 | 210 / 86 / 477 |
| valid | 221 | 78 | 143 | 163 | 227 | 60 / 4 / 139 |
| test | 117 | 39 | 78 | 81 | 188 | 30 / 18 / 60 |

## Augmentation (train split only)
Horizontal flip (0.5), mosaic (1.0, off last 10 epochs), scale (0.5), HSV jitter, Albumentations RandomBrightnessContrast (p=0.5), and MotionBlur (kernel 3-11, p=0.35).

## Test Split Results (117 images)
| imgsz | type | class | precision | recall | mAP@50 | mAP@50-95 |
|---|---|---|---|---|---|---|
| 640 | mask | all | 63.7% | 53.5% | 54.4% | 22.8% |
| 640 | mask | pothole | 73.0% | 66.6% | 66.0% | 29.9% |
| 640 | mask | crack | 54.4% | 40.4% | 42.8% | 15.6% |
| 640 | box | all | 63.1% | 52.2% | 55.2% | 30.3% |
| 640 | box | pothole | 72.7% | 65.7% | 66.7% | 35.9% |
| 640 | box | crack | 53.6% | 38.8% | 43.7% | 24.7% |
| 416 | mask | all | 63.2% | 49.9% | 53.4% | 24.6% |
| 416 | mask | pothole | 68.0% | 60.4% | 66.0% | 34.1% |
| 416 | mask | crack | 58.3% | 39.4% | 40.7% | 15.0% |
| 416 | box | all | 62.7% | 50.1% | 55.4% | 30.2% |
| 416 | box | pothole | 70.6% | 63.0% | 70.5% | 36.2% |
| 416 | box | crack | 54.9% | 37.2% | 40.2% | 24.2% |

Targets (at 640): mask mAP@50 >= 50%. **Pothole: strong (>65%). Crack: below 50% target.**

## Speed (FPS)
| key | device | imgsz | ms/frame | FPS (model) | FPS (e2e) |
|---|---|---|---|---|---|
| gpu_320 | 0 | 320 | 9.5 | 105.0 | 86.2 |
| cpu_320 | cpu | 320 | 79.6 | 12.6 | 12.2 |
| gpu_416 | 0 | 416 | 10.7 | 93.1 | 78.4 |
| cpu_416 | cpu | 416 | 123.7 | 8.1 | 8.0 |
| gpu_640 | 0 | 640 | 11.4 | 87.8 | 74.7 |
| cpu_640 | cpu | 640 | 343.8 | 2.9 | 2.9 |

## Severity Thresholds
`{"pothole": {"minor_if_area_below": 0.01127, "severe_if_area_above": 0.04883, "median": 0.02121, "n": 858}, "crack": {"minor_if_area_below": 0.01015, "severe_if_area_above": 0.04448, "median": 0.02275, "n": 1156}}`
