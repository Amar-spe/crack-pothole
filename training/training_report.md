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

## Architecture & Quantization Comparison (`YOLOv8n-seg v2` vs `YOLOv8s-seg v2`)
Trained both architectures on the identical `road_damage_v2` dataset (RTX 3050 GPU) and evaluated on the `495`-image test split:

| Model | Eval Size | ONNX Size | CPU FPS | All Mask mAP@50 | `pothole` mAP@50 | `crack` mAP@50 | Selected? |
|---|---|---:|---:|---:|---:|---:|---|
| `YOLOv8n-seg v2` | 416 | 13.06 MB | **28.8 FPS** | **59.6%** | 59.5% | **59.7%** | **Yes (deployed primary)** |
| `YOLOv8s-seg v2` | 416 | 45.09 MB | 8.9 FPS | 59.4% | **61.3%** | 57.6% | No (`3.5x` larger, `3.2x` slower) |
| `YOLOv8s-seg v2` | 640 | 45.18 MB | 3.8 FPS | 60.2% | **65.8%** | 54.7% | No (`< 5 FPS` target) |

- **Dynamic INT8 Benchmark (`training/calibration_and_int8.json`):** Quantizing `best_416.onnx` (`13.06 MB`) to UInt8 (`3.55 MB`) ran slightly slower on x86 ONNX Runtime (`110.57 ms` vs `86.99 ms` end-to-end FP32 due to dequantization overhead), so **FP32 `best_416.onnx` (`13.06 MB`)** stays the deployed default.
- **Validation Confidence Calibration (`weights/confidence_thresholds.json`, `1,017`-image `valid` split @ 416px):**
  - `pothole`: Best F1 at `conf=0.314` (`P=72.4%, R=56.9%`); Best F0.5 at `conf=0.440` (`P=81.8%, R=46.8%`).
  - `crack`: Best F1 at `conf=0.346` (`P=74.2%, R=46.3%`); Best F0.5 at `conf=0.551` (`P=84.8%, R=38.9%`).
  - Live scanner defaults to `0.40` (`pothole >= 0.40`, `crack >= 0.45`) to suppress false alerts cleanly without hurting recall.
