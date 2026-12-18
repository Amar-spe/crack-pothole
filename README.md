# Real-Time Pothole & Crack Detection

**BERAM PVT LTD — Machine Learning Assignment (Round 2)**

Real-time road pothole and crack instance segmentation system (`pothole`, `crack`) running on-phone via ONNX Runtime Web, paired with a lightweight FastAPI backend (`onnxruntime` + `numpy`, zero PyTorch runtime overhead), GPS reporting, two-layer deduplication, and a live WebSocket map dashboard.

## Status (In Progress — P1 Skeleton)
- **Training Pipeline:** [scripts/prepare_dataset.py](scripts/prepare_dataset.py) & [notebooks/train_yolov8_seg.ipynb](notebooks/train_yolov8_seg.ipynb)
- **Backend API:** [app/main.py](app/main.py) (`GET /health` live; `/predict`, `/reports`, scanner & map dashboard arriving in P2–P5)
- **Live URL:** *Pending Render Blueprint deploy (H2)*

## Datasets & Licences
| Dataset | Class | Licence |
|---|---|---|
| Roboflow *Potholes Detection Segmentation* (`project-uyrxf`) | `pothole` | CC BY 4.0 |
| DeepCrack (Liu et al., Neurocomputing 2019) | `crack` | Non-commercial research/educational use only |
| CRACK500 (Yang et al., IEEE T-ITS 2019) | `crack` | Academic use; no explicit licence stated (cite paper) |

## Local Setup
```bash
uv venv .venv --python 3.11
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
cp .env.example .env
.venv/Scripts/python.exe -m uvicorn app.main:app --reload --port 8000
```

Verify health endpoint:
```bash
curl http://localhost:8000/health
```

## Deployment (Render Free Docker Blueprint)
Configured in [render.yaml](render.yaml) + [Dockerfile](Dockerfile) with `healthCheckPath: /health`.
