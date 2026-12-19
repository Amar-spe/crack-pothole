#!/usr/bin/env python3
"""Update README.md training metrics and split tables directly from generated JSON files."""

from __future__ import annotations

import json
from pathlib import Path


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def build_readme(repo: Path) -> str:
    tm = json.loads((repo / "training" / "test_metrics.json").read_text(encoding="utf-8"))
    fps = json.loads((repo / "training" / "fps.json").read_text(encoding="utf-8"))
    stats = json.loads((repo / "training" / "dataset_stats.json").read_text(encoding="utf-8"))
    sev = json.loads((repo / "weights" / "severity_thresholds.json").read_text(encoding="utf-8"))

    def metric_row(sz: str, cls: str) -> str:
        m = tm["by_imgsz"][sz]["mask"][cls]
        return f"| {sz}x{sz} | `{cls}` | {pct(m['P'])} | {pct(m['R'])} | **{pct(m['mAP50'])}** | {pct(m['mAP50_95'])} |"

    split_rows = []
    for sp in ("train", "valid", "test"):
        img_n = stats["images"][sp]
        iwc = stats["images_with_class"][sp]
        inst = stats["instances"][sp]
        bs = stats["by_source"][sp]
        split_rows.append(
            f"| {sp} | {img_n} | {iwc['pothole']} | {iwc['crack']} | {iwc.get('background', 0)} | {inst['pothole']} | {inst['crack']} | "
            f"{bs.get('roboflow', 0)} / {bs.get('hf_pothole', 0)} / {bs.get('deepcrack', 0)} / {bs.get('crack500', 0)} |"
        )

    fps_rows = []
    for key, v in fps.items():
        fps_rows.append(
            f"| `{key}` | {v['device']} | {v['imgsz']} | {v['ms_per_frame']} ms | {v['fps_model']} | {v['fps_end_to_end']} |"
        )

    s_path = repo / "training" / "yolov8s_v2_experiment" / "test_metrics.json"
    n_vs_s_section = ""
    if s_path.is_file():
        sm = json.loads(s_path.read_text(encoding="utf-8"))
        n416 = tm["by_imgsz"]["416"]["mask"]
        s416 = sm["by_imgsz"]["416"]["mask"]
        s640 = sm["by_imgsz"]["640"]["mask"]
        n_vs_s_section = f"""
### Model Size vs Speed Comparison (`YOLOv8n-seg v2` vs `YOLOv8s-seg v2` on {stats['images']['test']}-Image Test Split)
| Model | Eval Size | ONNX Size | CPU FPS | All Mask mAP@50 | `pothole` mAP@50 | `crack` mAP@50 | Decision |
|---|---|---:|---:|---:|---:|---:|---|
| `YOLOv8n-seg v2` | 416x416 | 13.06 MB | **{fps['cpu_onnx_416']['fps_model']} FPS** | **{pct(n416['all']['mAP50'])}** | {pct(n416['pothole']['mAP50'])} | **{pct(n416['crack']['mAP50'])}** | **Deployed primary** (fastest + highest `416` mAP & Precision) |
| `YOLOv8s-seg v2` | 416x416 | 45.09 MB | 8.9 FPS | {pct(s416['all']['mAP50'])} | {pct(s416['pothole']['mAP50'])} | {pct(s416['crack']['mAP50'])} | Too heavy (`3.5x` MB, `3.2x` slower) for same `416` mAP |
| `YOLOv8s-seg v2` | 640x640 | 45.18 MB | 3.8 FPS | {pct(s640['all']['mAP50'])} | **{pct(s640['pothole']['mAP50'])}** | {pct(s640['crack']['mAP50'])} | Below 5 FPS mobile budget |
"""

    return f"""# Real-Time Pothole & Crack Detection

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
{chr(10).join(split_rows)}

## Model, Training & Test Results
- **Architecture:** `YOLOv8n-seg` (`yolov8n-seg.pt`, COCO-pretrained, 2 classes: `pothole`, `crack`)
- **Environment:** NVIDIA GeForce RTX 3050 6GB GPU (`torch 2.6.0+cu124`), `imgsz=640`, `batch=16`, `epochs=55`, cosine LR, `close_mosaic=15`, `cls=0.8`
- **Augmentations (train only):** Horizontal flip (`0.5`), mosaic (`1.0`, disabled last 15 epochs), scale (`0.5`), HSV jitter, Albumentations `RandomBrightnessContrast` (`p=0.45`), and `MotionBlur` (`kernel 3–11, p=0.30`)
- **Deployed ONNX Size:** `416x416` primary (`best_416.onnx`, 13.06 MB, **{fps['cpu_onnx_416']['fps_model']} FPS** CPU ONNX Runtime) with automatic fallback to `320x320` (`best_320.onnx`, **{fps['cpu_onnx_320']['fps_model']} FPS** CPU) if phone FPS dips below `5`.

### Held-Out Test Set Mask Metrics ({stats['images']['test']} Images — Never Seen in Training)
| Eval Size | Class | Precision | Recall | Mask mAP@50 | Mask mAP@50-95 |
|---|---|---:|---:|---:|---:|
{metric_row("640", "all")}
{metric_row("640", "pothole")}
{metric_row("640", "crack")}
{metric_row("416", "all")}
{metric_row("416", "pothole")}
{metric_row("416", "crack")}

> Why `crack` mAP@50-95 is lower than `pothole`: cracks are thin (1–15 px wide) on a 1/4-resolution segmentation prototype grid, so a 1–2 px boundary shift reduces strict IoU@0.75–0.95 sharply even when Mask mAP@50 (`{pct(tm['by_imgsz']['416']['mask']['crack']['mAP50'])}` at 416) exceeds the 50% target.

### Measured Inference Speed
| Profile | Device | Size | Latency | Model FPS | End-to-End FPS |
|---|---|---:|---:|---:|---:|
{chr(10).join(fps_rows)}
{n_vs_s_section}
- **Deployed Phone FPS:** *Pending H3 live phone measurement*

### Severity Thresholds (`weights/severity_thresholds.json`)
Computed from `train` polygon mask-area ratios (`mask_pixels / frame_pixels`, 33rd/66th percentiles):
- `pothole`: `< {sev['pothole']['minor_if_area_below']}` = `minor`, `> {sev['pothole']['severe_if_area_above']}` = `severe`, else `moderate`
- `crack`: `< {sev['crack']['minor_if_area_below']}` = `minor`, `> {sev['crack']['severe_if_area_above']}` = `severe`, else `moderate`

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
"""


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    (repo / "README.md").write_text(build_readme(repo), encoding="utf-8")
    print("Updated README.md from training JSON files.")


if __name__ == "__main__":
    main()
