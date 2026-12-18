# Real-Time Pothole & Crack Detection

**BERAM PVT LTD — Machine Learning Assignment (Round 2)**

Real-time road pothole and crack instance segmentation system (`pothole`, `crack`). Live inference runs on the phone browser via **ONNX Runtime Web** inside a cross-origin-isolated Web Worker (`>= 5 FPS`), paired with a lightweight FastAPI server (`onnxruntime` + `numpy`, no PyTorch in production), two-layer deduplication, mask-area severity classification, and a live WebSocket Leaflet map dashboard.

## Live Links & Endpoints
- **Live Map Dashboard & Upload UI (`POST /predict`):** `/` *(deploy link added after Render sync)*
- **Live Phone Camera Scanner:** `/scanner` (COOP/COEP isolated for multi-threaded WASM)
- **Helper Ground-Truth Tally:** `/tally`
- **API Health:** `/health` | **OpenAPI Docs:** `/docs`

## Datasets & Licences
| Dataset | Class | Licence | Why Used |
|---|---|---|---|
| Roboflow *Potholes Detection Segmentation* (`project-uyrxf`) | `pothole` (0) | CC BY 4.0 | Polygon-ready street-level pothole masks; augmented duplicates collapsed per group before splitting |
| DeepCrack (Liu et al., Neurocomputing 2019) | `crack` (1) | Non-commercial research/educational use only | High-resolution pavement crack binary masks grouped by source photo |
| CRACK500 (Yang et al., IEEE T-ITS 2019) | `crack` (1) | Academic use (no explicit licence stated; cite paper) | Diverse real road crack patches; capped via `--crack-ratio 2.0` so cracks do not overwhelm potholes |

### Group-Aware Split (70% Train / 20% Val / 10% Test — Done First)
| Split | Images | Pothole Images | Crack Images | Pothole Inst. | Crack Inst. | Roboflow / DeepCrack / CRACK500 |
|---|---:|---:|---:|---:|---:|---|
| train | 638 | 210 | 428 | 564 | 750 | 210 / 61 / 367 |
| valid | 185 | 60 | 125 | 160 | 197 | 60 / 14 / 111 |
| test | 77 | 30 | 47 | 92 | 85 | 30 / 2 / 45 |

## Model, Training & Test Results
- **Architecture:** `YOLOv8n-seg` (`yolov8n-seg.pt`, COCO-pretrained, 2 classes: `pothole`, `crack`)
- **Environment:** Google Colab Tesla T4 GPU, `imgsz=640`, `batch=16`, `epochs=80` (best epoch `79`, cosine LR, curve flattened `+0.008` mAP@50-95 over last 10 epochs)
- **Augmentations (train only):** Horizontal flip (`0.5`), mosaic (`1.0`, disabled last 10 epochs), scale (`0.5`), HSV jitter, Albumentations `RandomBrightnessContrast` (`p=0.5`), and `MotionBlur` (`kernel 3–11, p=0.35`)
- **Deployed ONNX Size:** `416x416` primary (`best_416.onnx`, higher test Mask mAP@50 than `640` and `16.3 FPS` Colab CPU) with automatic fallback to `320x320` (`best_320.onnx`) if phone FPS dips below `5`.

### Held-Out Test Set Mask Metrics (77 Images — Never Seen in Training)
| Eval Size | Class | Precision | Recall | Mask mAP@50 | Mask mAP@50-95 |
|---|---|---:|---:|---:|---:|
| 640x640 | `all` | 73.6% | 63.7% | **69.5%** | 32.1% |
| 640x640 | `pothole` | 74.5% | 68.5% | **75.4%** | 38.5% |
| 640x640 | `crack` | 72.6% | 58.8% | **63.5%** | 25.7% |
| 416x416 | `all` | 71.3% | 69.7% | **70.6%** | 31.9% |
| 416x416 | `pothole` | 71.4% | 75.8% | **76.8%** | 38.6% |
| 416x416 | `crack` | 71.2% | 63.5% | **64.4%** | 25.3% |

> Why `crack` mAP@50-95 is lower than `pothole`: cracks are thin (1–15 px wide) on a 1/4-resolution segmentation prototype grid, so a 1–2 px boundary shift reduces strict IoU@0.75–0.95 sharply even when Mask mAP@50 (`64.4%` at 416) exceeds the 50% target.

### Measured Inference Speed (Colab PyTorch Baseline)
| Profile | Device | Size | Latency | Model FPS | End-to-End FPS |
|---|---|---:|---:|---:|---:|
| `gpu_320` | 0 | 320 | 11.0 ms | 90.6 | 74.4 |
| `cpu_320` | cpu | 320 | 40.4 ms | 24.8 | 23.4 |
| `gpu_416` | 0 | 416 | 11.8 ms | 84.4 | 70.4 |
| `cpu_416` | cpu | 416 | 61.3 ms | 16.3 | 15.7 |
| `gpu_640` | 0 | 640 | 11.5 ms | 86.8 | 71.8 |
| `cpu_640` | cpu | 640 | 150.9 ms | 6.6 | 6.5 |

- **Deployed Phone FPS:** *Pending H3 live phone measurement*

### Severity Thresholds (`weights/severity_thresholds.json`)
Computed from `train + valid` mask-area ratios (`mask_pixels / frame_pixels`, 33rd/66th percentiles):
- `pothole`: `< 0.00957` = `minor`, `> 0.05042` = `severe`, else `moderate`
- `crack`: `< 0.00652` = `minor`, `> 0.03589` = `severe`, else `moderate`

## Training Artifacts
- Weights: [weights/best.pt](weights/best.pt), [weights/best_320.onnx](weights/best_320.onnx), [weights/best_416.onnx](weights/best_416.onnx), [weights/best_640.onnx](weights/best_640.onnx)
- Plots & Report: [training/results.png](training/results.png), [training/val_predictions.jpg](training/val_predictions.jpg), [training/training_report.md](training/training_report.md)

## Real Road Test (>= 500 m)
*Pending daylight road walk (`H4`).*

## Local Setup & Tests
```bash
uv venv .venv --python 3.11
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
cp .env.example .env
.venv/Scripts/python.exe -m uvicorn app.main:app --reload --port 8000
```
Run test suites:
```bash
.venv/Scripts/python.exe -m pytest -v
node --test tests/test_client_tracker.mjs tests/test_report_queue.mjs
```
