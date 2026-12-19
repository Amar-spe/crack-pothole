# Real-Time Pothole & Crack Detection

**BERAM PVT LTD — Machine Learning Assignment (Round 2)**

Real-time road pothole and crack instance segmentation system (`pothole`, `crack`). Live inference runs on the phone browser via **ONNX Runtime Web** inside a cross-origin-isolated Web Worker (`>= 5 FPS`), paired with a lightweight FastAPI server (`onnxruntime` + `numpy`, no PyTorch in production), two-layer deduplication, mask-area severity classification, OpenCV Haar privacy blur, IndexedDB offline queueing, and a live WebSocket Leaflet map dashboard.

## Live Links & Endpoints
- **Live Map Dashboard & Upload UI (`POST /predict`):** https://beram-crack-pothole.onrender.com/
- **Live Phone Camera Scanner:** https://beram-crack-pothole.onrender.com/scanner (COOP/COEP isolated for multi-threaded WASM)
- **Helper Ground-Truth Tally:** https://beram-crack-pothole.onrender.com/tally
- **Exports:** `/reports/export.geojson` & `/reports/export.csv`
- **API Health:** `/health` | **OpenAPI Docs:** `/docs`
- **Demo Video (Real Road Walk):** [demo/demo_video.mp4](demo/demo_video.mp4)

## Datasets & Licences
| Dataset | Class | Licence | Why Used |
|---|---|---|---|
| Roboflow *Potholes Detection Segmentation* (`project-uyrxf`) | `pothole` (0) | CC BY 4.0 | Polygon-ready street-level pothole masks; augmented duplicates collapsed per group before splitting |
| Roboflow *Potholes and Roads Instance Segmentation* | `pothole` (0) + `road` (neg) | CC BY 4.0 | Diverse street pothole polygons + 46 verified clean-road negative images (`train` only) to curb false positives |
| Hugging Face `keremberke/pothole-segmentation` | `pothole` (0) | MIT / Roboflow CC BY 4.0 | Additional COCO-format pothole polygons |
| DeepCrack (Liu et al., Neurocomputing 2019) | `crack` (1) | Non-commercial research/educational use only | High-resolution pavement crack binary masks grouped by source photo |
| CRACK500 (Yang et al., IEEE T-ITS 2019) | `crack` (1) | Academic use (no explicit licence stated; cite paper) | Diverse real road crack patches; capped via `--crack-ratio 2.0` so cracks do not overwhelm potholes |

### Group-Aware Split (70% Train / 20% Val / 10% Test — Done First)
| Split | Images | Pothole Img | Crack Img | Clean Road BG | Pothole Inst. | Crack Inst. | RF / HF / DeepCrack / CRACK500 |
|---|---:|---:|---:|---:|---:|---:|---|
| train | 3607 | 1185 | 2376 | 46 | 2572 | 4185 | 1122 / 63 / 319 / 2057 |
| valid | 1017 | 338 | 679 | 0 | 838 | 1275 | 320 / 18 / 96 / 583 |
| test | 495 | 168 | 327 | 0 | 364 | 535 | 160 / 8 / 36 / 291 |

## Model, Training & Test Results
- **Architecture:** `YOLOv8n-seg` (`yolov8n-seg.pt`, COCO-pretrained, 2 classes: `pothole`, `crack`)
- **Environment:** NVIDIA GeForce RTX 3050 6GB GPU (`torch 2.6.0+cu124`), `imgsz=640`, `batch=16`, `epochs=55`, cosine LR, `close_mosaic=15`, `cls=0.8`
- **Augmentations (train only):** Horizontal flip (`0.5`), mosaic (`1.0`, disabled last 15 epochs), scale (`0.5`), HSV jitter, Albumentations `RandomBrightnessContrast` (`p=0.45`), and `MotionBlur` (`kernel 3–11, p=0.30`)
- **Deployed ONNX Size:** `416x416` primary (`best_416.onnx`, 13.06 MB, **28.8 FPS** CPU ONNX Runtime) with automatic fallback to `320x320` (`best_320.onnx`, **53.6 FPS** CPU) if phone FPS dips below `5`.

### Held-Out Test Set Mask Metrics (495 Images — Never Seen in Training)
| Eval Size | Class | Precision | Recall | Mask mAP@50 | Mask mAP@50-95 |
|---|---|---:|---:|---:|---:|
| 640x640 | `all` | 67.6% | 55.8% | **59.7%** | 26.2% |
| 640x640 | `pothole` | 68.1% | 57.7% | **63.6%** | 30.5% |
| 640x640 | `crack` | 67.0% | 53.9% | **55.8%** | 21.8% |
| 416x416 | `all` | 70.7% | 55.6% | **59.6%** | 26.1% |
| 416x416 | `pothole` | 68.8% | 56.4% | **59.5%** | 28.2% |
| 416x416 | `crack` | 72.7% | 54.8% | **59.7%** | 23.9% |

> Why `crack` mAP@50-95 is lower than `pothole`: cracks are thin (1–15 px wide) on a 1/4-resolution segmentation prototype grid, so a 1–2 px boundary shift reduces strict IoU@0.75–0.95 sharply even when Mask mAP@50 (`59.7%` at 416) exceeds the 50% target.

### Measured Inference Speed
| Profile | Device | Size | Latency | Model FPS | End-to-End FPS |
|---|---|---:|---:|---:|---:|
| `cpu_onnx_320` | cpu (onnxruntime) | 320 | 18.67 ms | 53.6 | 46.1 |
| `cpu_onnx_416` | cpu (onnxruntime) | 416 | 34.7 ms | 28.8 | 26.5 |
| `cpu_onnx_640` | cpu (onnxruntime) | 640 | 74.63 ms | 13.4 | 12.9 |
| `rtx3050_pt_416` | cuda:0 (RTX 3050 6GB) | 416 | 4.07 ms | 245.6 | 138.6 |

### Model Size vs Speed Comparison (`YOLOv8n-seg v2` vs `YOLOv8s-seg v2` on 495-Image Test Split)
| Model | Eval Size | ONNX Size | CPU FPS | All Mask mAP@50 | `pothole` mAP@50 | `crack` mAP@50 | Decision |
|---|---|---:|---:|---:|---:|---:|---|
| `YOLOv8n-seg v2` | 416x416 | 13.06 MB | **28.8 FPS** | **59.6%** | 59.5% | **59.7%** | **Deployed primary** (fastest + highest `416` mAP & Precision) |
| `YOLOv8s-seg v2` | 416x416 | 45.09 MB | 8.9 FPS | 59.4% | 61.3% | 57.6% | Too heavy (`3.5x` MB, `3.2x` slower) for same `416` mAP |
| `YOLOv8s-seg v2` | 640x640 | 45.18 MB | 3.8 FPS | 60.2% | **65.8%** | 54.7% | Below 5 FPS mobile budget |

- **Deployed Phone FPS:** *Pending H3 live phone measurement*

### Severity Thresholds (`weights/severity_thresholds.json`)
Computed from `train` polygon mask-area ratios (`mask_pixels / frame_pixels`, 33rd/66th percentiles):
- `pothole`: `< 0.00195` = `minor`, `> 0.01826` = `severe`, else `moderate`
- `crack`: `< 0.0062` = `minor`, `> 0.0347` = `severe`, else `moderate`

## Training Artifacts
- Weights: [weights/best.pt](weights/best.pt), [weights/best_320.onnx](weights/best_320.onnx), [weights/best_416.onnx](weights/best_416.onnx), [weights/best_640.onnx](weights/best_640.onnx)
- Plots & Report: [training/results.png](training/results.png), [training/confusion_matrix.png](training/confusion_matrix.png), [training/val_predictions.jpg](training/val_predictions.jpg), [training/training_report.md](training/training_report.md)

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
