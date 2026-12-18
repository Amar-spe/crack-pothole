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

## STATUS 2a (P2 Phone FPS Spike)
- **STATUS 2a** | 2026-12-18 13:13 IST | 20.77h left
- **DONE:** Vendored `onnxruntime-web@1.20.1`; exported COCO `yolov8n-seg` ONNX (`320` & `416`, opset 12, static) as clearly-labeled FPS stand-in; built Python & JS decoders (`app/inference.py`, `yolo_seg_decoder.js`), ORT Web Worker (`ort_worker.js`), SW (`sw.js`), COOP/COEP `/scanner` UI with live FPS/GPS/wakeLock/safety banner; pushed to `origin/main`.
- **HOW:** `app/inference.py`, `app/static/js/*`, `app/static/scanner.html`, `app/static/models/bench/*`, `tests/test_decoder_parity.py` | commits `9b796c2`, `4074cb1`, `a2f9391`, `8e8cee3`
- **WHY:** Benchmarking phone WASM/WebGPU FPS at `320` vs `416` first guarantees >= 5 FPS architecture before building full reporting/dashboard; COOP/COEP isolated to `/scanner` keeps map tiles unblocked on `/`.
- **VERIFIED BY:** `.venv\Scripts\python.exe -m pytest -v` (7/7 passed: Python & JS decoders match Ultralytics ONNX on 3 fixture images at 320/416, COOP/COEP headers verified).
- **NEXT:** Build **P2 Vertical Slice** (`POST /reports`, SQLite/Postgres persistence, WebSocket Leaflet dashboard without refresh) while you test `/scanner` on your phone.
- **NEED FROM ME:** **H3:** Once Render finishes deploying `8e8cee3` (or once H2 Blueprint is live), open `https://<your-render-url>/scanner` on your phone and tell me your **phone model**, **COI status**, and **FPS at 320 & 416** (WASM vs WebGPU).
- **RISKS:** Some budget Android browsers throttle WASM threads without COI or lack WebGPU; if `< 5 FPS` at 320, we also have laptop-tunnel fallback ready.

## STATUS 2b (P2 Vertical Slice)
- **STATUS 2b** | 2026-12-18 13:17 IST | 20.70h left
- **DONE:** Built SQLite/Postgres store (`app/storage.py`), severity classifier (`app/severity.py`), Haversine/temporal dedupe (`app/dedupe.py`), upload/rate/admin guards (`app/security.py`), WebSocket manager (`app/realtime.py`), `POST /reports`, `GET /reports/{id}/image`, `/ws/reports`, and live Leaflet map dashboard (`/`). Tagged `v0.1-slice` locally (holding push for 1h cadence).
- **HOW:** `app/storage.py`, `app/severity.py`, `app/dedupe.py`, `app/security.py`, `app/realtime.py`, `app/main.py`, `app/static/dashboard.html` | commits `b3e1ebe`, `1342e3e`, `9434ceb`
- **WHY:** Postgres `BYTEA` / SQLite stores photos durably without relying on Render's ephemeral disk; WebSocket + 6s polling fallback survives cold starts & mobile drops.
- **VERIFIED BY:** `.venv\Scripts\python.exe -m pytest -v` (13/13 passed in 6.13s, including WS push, idempotency, spatial-temporal dedupe, and admin token auth); live on `http://127.0.0.1:8000/`.
- **NEXT:** **P3** (client multi-frame IoU/centroid tracker + `node:test` sequence tests + cold-start retry queue + latency instrumentation).
- **NEED FROM ME:** Keep running Colab **H1** and Render **H2** (next `git push` queued for ~14:15 IST per your 1h push cadence).
- **RISKS:** `scanner.html` keeps live auto-reporting locked off until P4 loads trained pothole/crack weights (no COCO false reporting).

## Ideas (Parked)
- Live FPS counter + auto-lower inference size when FPS < 5
- Temporal smoothing of masks
- Per-class confidence thresholds chosen on VALIDATION set
- Replay-video test harness + hard-negative frames from dry-run walk
- GitHub Actions running `pytest`
