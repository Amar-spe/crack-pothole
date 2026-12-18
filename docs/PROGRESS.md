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

## STATUS 1
- **STATUS 1** | 2026-12-18 13:01 IST | 20.98h left
- **DONE:** Built FastAPI skeleton (`app/config.py`, `app/main.py` with `/health`), runtime/train `requirements*.txt` (no torch in runtime), slim `Dockerfile`, `render.yaml` Blueprint (`region: singapore`), `.env.example`, `README.md` stub, `pyproject.toml`, and `tests/test_health.py`; pushed to `origin/main`.
- **HOW:** `app/config.py`, `app/main.py`, `Dockerfile`, `render.yaml`, `requirements*.txt`, `tests/test_health.py` | commits `6ea615d`, `90dbe3a`, `9756736`, `d12ea46`
- **WHY:** Runtime-only image avoids torch/ultralytics bloat (<512 MB RAM); `RENDER_EXTERNAL_URL` auto-populates CORS; `pyproject.toml` ensures reproducible `pytest` imports.
- **VERIFIED BY:** `.venv\Scripts\python.exe -m pytest -v` (3/3 passed in 0.75s) + staged secret scan clean.
- **NEXT:** **P2 Phone FPS Spike FIRST** (camera + vendored `onnxruntime-web` Worker + COCO `yolov8n-seg` ONNX at 320 & 416 + COOP/COEP headers + live FPS counter).
- **NEED FROM ME:** Execute **H2** (connect `Amar-spe/crack-pothole` in Render Blueprint, deploy, and reply with the live `https://*.onrender.com` URL).
- **RISKS:** Render free Docker build time (~3–5 min) or missing system lib for `cv2` (mitigated with `libglib2.0-0` + `libgomp1` and early deploy now).

## Ideas (Parked)
- Live FPS counter + auto-lower inference size when FPS < 5
- Temporal smoothing of masks
- Per-class confidence thresholds chosen on VALIDATION set
- Replay-video test harness + hard-negative frames from dry-run walk
- GitHub Actions running `pytest`
