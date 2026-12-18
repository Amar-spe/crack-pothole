# Project Progress Log

## STATUS 0
- **STATUS 0** | 2026-12-18 12:56 IST | 21.06h left
- **DONE:** Pre-flight passed; committed `prepare_dataset.py` and `train_yolov8_seg.ipynb` separately; parameterized `MODEL_WEIGHTS="yolov8n-seg.pt"` & `RUN_NAME`; added static opset-12 ONNX export (`320/416/640`) and test mAP eval (`640/416`); pushed to `origin/main`.
- **HOW:** `scripts/prepare_dataset.py`, `notebooks/train_yolov8_seg.ipynb` | commits `511f9ac`, `a243db7`, `5b74593`
- **WHY:** `yolov8n-seg` hits >= 5 FPS on phone CPU/WASM; multi-size ONNX & eval lets us pick 320 vs 416 from real phone FPS + mAP.
- **VERIFIED BY:** `py_compile`, zero `yolov8s`/`s-seg` grep matches, `ast.parse` on all 11 code cells, `git push origin main` green.
- **NEXT:** P1 (FastAPI skeleton, `/health`, `Dockerfile`, `render.yaml`) -> P2 phone FPS spike first.
- **NEED FROM ME:** Execute **H1** now (export Roboflow YOLOv8 `.zip` + run Colab notebook).
- **RISKS:** Google Drive CRACK500 quota error in Colab (handled gracefully by fallback to DeepCrack + manual upload option).

## Ideas (Parked)
- Live FPS counter + auto-lower inference size when FPS < 5
- Temporal smoothing of masks
- Per-class confidence thresholds chosen on VALIDATION set
- Replay-video test harness + hard-negative frames from dry-run walk
- GitHub Actions running `pytest`
