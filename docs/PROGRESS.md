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

## STATUS 3 (P3 Correctness)
- **STATUS 3** | 2026-12-18 13:24 IST | 20.59h left
- **DONE:** Built client multi-frame IoU+centroid tracker (`client_tracker.js`, N=3/M=6 confirm, K=8 close), cold-start retry queue (`report_queue.js` preserving `idempotency_key`), ingest latency telemetry (`detected_at -> received_at`), and auto-downshift (`416 -> 320` if FPS < 5); added `node:test` & `pytest` suites. Holding `git push` until ~14:15 IST per 1h push cadence.
- **HOW:** `app/static/js/client_tracker.js`, `app/static/js/report_queue.js`, `app/static/scanner.html`, `app/main.py`, `tests/test_client_tracker.mjs`, `tests/test_report_queue.mjs`, `tests/test_p3_correctness.py` | commits `d54064f`, `17f3a1b`, `24b7e19`
- **WHY:** IoU + normalized centroid fallback prevents thin cracks from splitting tracks under handheld walking jitter; exponential-backoff retry queue survives 60s Render cold starts without double-posting.
- **VERIFIED BY:** `node --test` (5/5 passed: 20-frame single-report, 2-object, 2-frame flicker, multi-class, 503 cold-start retry) + `pytest -v` (14/14 passed in 6.20s).
- **NEXT:** **P5 (`POST /predict` + Upload UI)** & **P6 (field-test tooling)** locally while Colab runs, then **P4** immediately when `training_outputs.zip` arrives.
- **NEED FROM ME:** Keep Colab **H1** running & check Render **H2/H3** phone FPS; drop `training_outputs.zip` here when Colab finishes.
- **RISKS:** Real-road GPS accuracy can be 5–15 m; visual tracker is primary dedupe layer with `(8m, 10s)` server backup.

## STATUS 5 (P5 /predict + Upload UI)
- **STATUS 5** | 2026-12-18 13:30 IST | 20.49h left
- **DONE:** Added `POST /predict` endpoint returning exact JSON (`detections`, `image`, `inference_ms`, `model`, optional `latitude`/`longitude`), 5 MB/JPEG/PNG/rate guards, fail-closed `503` when trained weights are absent, and **Upload Image (/predict)** tab on dashboard rendering polygons, labels, confidence, and severity. Holding `git push` for 1h cadence (~14:15 IST).
- **HOW:** `app/main.py`, `app/static/dashboard.html`, `tests/test_predict_api.py` | commits `682d421`, `82a4844`
- **WHY:** Strict `503` when trained model is absent prevents ever returning COCO objects as fake pothole predictions; polygon canvas rendering works identically in upload and live views.
- **VERIFIED BY:** `pytest -v` (17/17 passed in 7.33s) + `node --test` (5/5 passed).
- **NEXT:** **P6** (field-test `/tally` helper route, audio/haptic cue on detection, `FIELD_TEST.md` generator, `data/field_test/` exporter) locally while Colab finishes, then **P4** immediately when `training_outputs.zip` arrives.
- **NEED FROM ME:** Let Colab **H1** finish (~25–35 min) and deploy **H2** on Render (`Amar-spe/crack-pothole`) when ready so you can test phone FPS (**H3**).
- **RISKS:** `/predict` stays in `503` safety mode until P4 loads trained `best_*.onnx` weights.

## STATUS 6 (P6 Field-Test Tooling)
- **STATUS 6** | 2026-12-18 14:09 IST | 19.84h left
- **DONE:** Built `/tally` helper ground-truth counter + DB persistence (`tallies` table), Web Audio + vibration cues on detection in `/scanner` (with mute button), `scripts/export_field_test.py` (GeoJSON + JPEGs for startup seeding), and `scripts/generate_field_test_report.py` (`docs/FIELD_TEST.md`). Holding `git push` for ~14:15 IST 1h window.
- **HOW:** `app/static/tally.html`, `app/storage.py`, `app/main.py`, `app/static/scanner.html`, `scripts/export_field_test.py`, `scripts/generate_field_test_report.py`, `tests/test_tally_and_field_export.py` | commits `c3d4500`, `95a1f69`
- **WHY:** Separate `/tally` route keeps the walker from tapping a phone near traffic; audio/haptic cue avoids looking down at the screen while walking.
- **VERIFIED BY:** `node --test` (5/5 passed) + `pytest -v` (19/19 passed in 6.71s); `uvicorn` live on `http://127.0.0.1:8000`.
- **NEXT:** **P4** (swap in `training_outputs.zip` as soon as you share it) -> **P7** (`docs/DATASETS.md`, `docs/EXPLAIN.md`, `docs/DEMO_SCRIPT.md`, `scripts/check_submission.py`) -> 1h `git push`.
- **NEED FROM ME:** Confirm whether Colab Cells 10–16 produced `training_outputs.zip` (check `Downloads` or `MyDrive/beram_pothole/`). If Cell 10–16 didn't run after Cell 9 errored, run the Cell 9 recovery snippet + Cells 10–16 now!
- **RISKS:** Make sure `results.png` and `confusion_matrix.png` are inside `training_outputs.zip` before P4.

## STATUS 4 (P4 Trained Model Swap)
- **STATUS 4** | 2026-12-18 14:52 IST | 19.12h left
- **DONE:** Unpacked `training_outputs.zip` into `weights/`, `app/static/models/`, and `training/`; generated `training/results.png` from 80-epoch `results.csv`; synced `README.md` from `test_metrics.json` (`416`: pothole `76.8%` / crack `64.4%` Mask mAP@50; `640`: `75.4%` / `63.5%`); armed `LIVE ROAD DAMAGE MODE` on `/scanner` & `/predict`. Held locally for 1h push cadence (~15:45 IST).
- **HOW:** `weights/*`, `app/static/models/best_{320,416}.onnx`, `training/*`, `scripts/plot_results_from_csv.py`, `scripts/sync_readme_metrics.py`, `README.md` | commits `56b6b9e`, `6ee023d`, `c22a3ba`
- **WHY:** `best_416.onnx` beats `640` on test Mask mAP@50 (`76.8%` / `64.4%`) at 16.3 FPS Colab CPU and auto-downshifts to `best_320.onnx` if phone FPS < 5.
- **VERIFIED BY:** `pytest -v` (20/20 passed, incl. `best_416.onnx` `/health` sha256 & `/predict`) + `node --test` (5/5 passed); `uvicorn` restarted with `best_416.onnx` live on `http://127.0.0.1:8000`.
- **NEXT:** **P7** (`docs/DATASETS.md`, `docs/EXPLAIN.md`, `docs/DEMO_SCRIPT.md`, `scripts/check_submission.py`) locally -> push at ~15:45 IST (or sooner on your say-so for Render pre-sunset walk).
- **NEED FROM ME:** Check `Google Drive -> MyDrive/beram_pothole/runs/road_damage_yolov8n_seg/` (or `test_eval_640/`) for `confusion_matrix.png` (it was skipped when Cell 9 errored) and share it, plus report your **Render URL & phone FPS (`H2`/`H3`)**.
- **RISKS:** `confusion_matrix.png` is required by the submission checklist—must be added before final tag.

## STATUS 7 (P7 Docs + Submission Audit)
- **STATUS 7** | 2026-12-18 16:09 IST | 17.85h left
- **DONE:** Pushed P4 (`84dc52f`) to `origin/main`; wrote `docs/DATASETS.md`, `docs/EXPLAIN.md` (Mermaid architecture + 12 interview Q&As), `docs/DEMO_SCRIPT.md`, and `scripts/check_submission.py` + tests. Holding P7 commits locally for ~17:10 IST 1h push cadence.
- **HOW:** `docs/DATASETS.md`, `docs/EXPLAIN.md`, `docs/DEMO_SCRIPT.md`, `scripts/check_submission.py`, `tests/test_check_submission.py` | commits `1f988df`, `641e5a0`
- **WHY:** Automating rubric & auto-reject checks catches missing artifacts (`training/confusion_matrix.png`) early; `EXPLAIN.md` prepares clear answers for round-2 interview questions.
- **VERIFIED BY:** `node --test` (5/5), `pytest -v` (21/21 in 7.54s), `check_submission.py --live-url http://127.0.0.1:8000` (18/19 files present; `/health`, `/`, `/scanner`, `/tally`, `/predict` all 200 OK).
- **NEXT:** **P8 (Bonus)** — IndexedDB offline queue, 50m area-health grid overlay, OpenCV face/plate privacy blur, mobile dashboard polish -> push at ~17:10 IST.
- **NEED FROM ME:** 1) Grab **`confusion_matrix.png`** from Google Drive (`MyDrive/beram_pothole/runs/road_damage_yolov8n_seg/` or `test_eval_640/`). 2) Share your **Render URL & phone FPS (`H2`/`H3`)** once Render finishes building `84dc52f`.
- **RISKS:** `training/confusion_matrix.png` flagged FAIL in `check_submission.py` until added; `Real road test` & `README` Pending markers clear after `H4`/`H5`.

## STATUS 4b + STATUS 8 (Local RTX 3050 Weight Improvement + P8 Bonus)
- **STATUS 4b + 8** | 2026-12-18 20:00 IST | 14.0h left
- **DONE:** Implemented P8 Bonus (`app/privacy.py` OpenCV Haar blur, IndexedDB offline `ReportQueue`, 50m Area Health grid on `/dashboard`), GeoJSON/CSV exports, and GitHub Actions CI. Built clean 5,119-image `road_damage_v2` dataset (after fixing Roboflow class `'0'` mapping + adding 46 pure clean-road negatives). Trained `YOLOv8n-seg v2` on local RTX 3050 (55 epochs), generated `training/confusion_matrix.png` and `training/results.png`, and promoted weights.
- **HOW:** `weights/best.pt`, `weights/best_{320,416,640}.onnx`, `app/static/models/best_{320,416}.onnx`, `training/confusion_matrix.png`, `training/results.png`, `training/test_metrics.json`, `training/training_report.md`, `app/privacy.py`, `app/static/js/report_queue.js`, `app/static/dashboard.html`, `.github/workflows/ci.yml`
- **WHY:** Multi-dataset training + clean road negatives lifted 416px test Mask mAP@50 from `43.3% / 52.2%` (`baseline_n` evaluated on the 495-image `v2` test set) to **`59.5%` pothole / `59.7%` crack** (`70.7%` Mask Precision).
- **VERIFIED BY:** `pytest` (27/27 passed), `node --test` (6/6 passed), `check_submission.py --live-url http://127.0.0.1:8000` (`19/19` files present, `0` secrets, all endpoints 200 OK).
- **NEXT:** Train `YOLOv8s-seg v2` (50 epochs) on RTX 3050 for `n-vs-s` comparison (`mAP vs FPS` + INT8 quantization check), push hourly batch at ~20:09 IST.
- **NEED FROM ME:** Dry-run/final walk test on mobile after `v2` push completes; >=500m daylight walk at 07:20 IST tomorrow.
- **RISKS:** Only `Real road test` / `H4-H6` remain pending for tomorrow morning's walk.

## STATUS 4c (`YOLOv8n-seg` vs `YOLOv8s-seg` Comparison, INT8 Benchmark & Calibration)
- **STATUS 4c** | 2026-12-18 22:08 IST | 11.8h left
- **DONE:** Completed 50-epoch `YOLOv8s-seg v2` run on RTX 3050, ran INT8 dynamic quantization benchmark (`13.06 MB` FP32 `86.99ms` vs `3.55 MB` INT8 `110.57ms`), ran `1,017`-image validation F1/F0.5 confidence calibration (`weights/confidence_thresholds.json`), and archived `training/yolov8s_v2_experiment/` + `n-vs-s` comparison in `README.md` & `training/training_report.md`.
- **HOW:** `weights/confidence_thresholds.json`, `training/calibration_and_int8.json`, `training/yolov8s_v2_experiment/`, `training/training_report.md`, `scripts/sync_readme_metrics.py`, `README.md`
- **WHY:** Verified empirically that `YOLOv8n-seg v2` outperforms `YOLOv8s-seg v2` at `416px` overall Mask mAP@50 (`59.6%` vs `59.4%`) while running `3.2x` faster (`28.8` vs `8.9` CPU FPS) and staying `13.06 MB` for mobile browser inference.
- **VERIFIED BY:** `pytest` (28/28 passed), `node --test` (6/6 passed), `check_submission.py --live-url http://127.0.0.1:8000` (`19/19` files, `0` secrets, live endpoints 200 OK).
- **NEXT:** Push hourly batch (`~22:10 IST`), finalize pre-sleep verification so tomorrow morning starts smoothly at `07:20 IST` for the `>= 500 m` daylight road walk (`H4`/`H5`).
- **NEED FROM ME:** Keep laptop/phone charged for `07:20 IST` daylight walk; open `/scanner` on phone + `/tally` on helper phone (or review recorded video afterwards).
- **RISKS:** Only `Real road test` (`H4`), demo video (`H5`), and Google Form (`H6`) remain for tomorrow morning.

## Ideas (Parked)
- Live FPS counter + auto-lower inference size when FPS < 5
- Temporal smoothing of masks
- Per-class confidence thresholds chosen on VALIDATION set
- Replay-video test harness + hard-negative frames from dry-run walk
- GitHub Actions running `pytest`
