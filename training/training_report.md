# Training Report — `YOLOv8n-seg v2` (Multi-Dataset + Clean Negatives)

## Run Summary
- **Base Weights:** `yolov8n-seg.pt` (COCO pretrained, 3.39M params)
- **Where Trained:** Local NVIDIA GeForce RTX 3050 6GB Laptop GPU (`torch 2.6.0+cu124`, `ultralytics 8.4.246`)
- **Schedule:** `55` epochs completed (`imgsz=640`, `batch=16`, `cos_lr=True`, `close_mosaic=15`, `cls=0.8`, `patience=15`)
- **Augmentations (train only):** Horizontal flip (`0.5`), Mosaic (`1.0`, off last 15 epochs), Scale (`0.5`), HSV jitter, Albumentations `MotionBlur` (`blur_limit=(3,11), p=0.30`), `RandomBrightnessContrast` (`p=0.45`)

## Unified Dataset (`road_damage_v2`, Group-Aware 70/20/10 Split)
- **Sources:** Roboflow *Potholes Detection Segmentation* (`300`), Roboflow *Potholes and Roads Instance Segmentation* (`1,302` positives + `46` clean road negatives), HF `keremberke/pothole-segmentation` (`89`), DeepCrack (`451`), CRACK500 (`2,931`, capped at `2.0x` pothole images)
- **Splits:** `train=3607` (`46` clean road bg), `valid=1017`, `test=495`

## Held-Out Test Set Results (`495` Images, Never Seen in Training)
| Eval Size | Class | Precision | Recall | Mask mAP@50 | Mask mAP@50-95 |
|---|---|---:|---:|---:|---:|
| 640 | `all` | 67.6% | 55.8% | **59.7%** | 26.2% |
| 640 | `pothole` | 68.1% | 57.7% | **63.6%** | 30.5% |
| 640 | `crack` | 67.0% | 53.9% | **55.8%** | 21.8% |
| 416 (deployed) | `all` | 70.7% | 55.6% | **59.6%** | 26.1% |
| 416 (deployed) | `pothole` | 68.8% | 56.4% | **59.5%** | 28.2% |
| 416 (deployed) | `crack` | 72.7% | 54.8% | **59.7%** | 23.9% |

### Improvement vs `baseline_n` (v1) on the Same `495`-Image Test Split (`416px`)
- `pothole` Mask mAP@50: **43.3%** -> **59.5%** (**+16.2 pts**)
- `crack` Mask mAP@50: **52.2%** -> **59.7%** (**+7.5 pts**, Precision **62.5%** -> **72.7%**)
- Targets (`>= 50%` per-class Mask mAP@50): **PASS on both classes**.

## ONNX Export & Inference Speed
- `best_320.onnx` (13.04 MB): **53.6 FPS** CPU (18.67 ms)
- `best_416.onnx` (13.06 MB, deployed default): **28.8 FPS** CPU (34.7 ms)
- `best_640.onnx` (13.16 MB): **13.4 FPS** CPU (74.63 ms)

## Severity Thresholds (`weights/severity_thresholds.json`)
- `pothole`: `< 0.00195` (`minor`), `> 0.01826` (`severe`), else `moderate` (`n=2572`)
- `crack`: `< 0.0062` (`minor`), `> 0.0347` (`severe`), else `moderate` (`n=4185`)
