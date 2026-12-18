# Architecture & Technical Walkthrough (`EXPLAIN.md`)

## 1. End-to-End System Architecture

```mermaid
flowchart LR
    Cam["Phone Rear Camera + GPS"] --> Worker["ORT Web Worker (COOP/COEP WASM/WebGPU)"]
    Worker -->|"Live Masks >= 5 FPS"| Overlay["Canvas Overlay + Audio/Haptic Cue"]
    Worker -->|"Detections"| Tracker["Client Tracker (N=3/M=6 hits, K=8 miss)"]
    Tracker -->|"1 Best Frame + UUID"| Queue["Cold-Start Retry Queue"]
    Queue -->|"POST /reports (Multipart JPEG + GPS)"| API["FastAPI Backend"]
    API -->|"1) UUID Check 2) Haversine 8m / 10s"| Dedupe["2-Layer Server Dedupe + Severity"]
    Dedupe --> DB["Postgres BYTEA / SQLite (+ Field-Test Seed)"]
    DB -->|"WebSocket Push + 6s Polling Fallback"| Dash["Leaflet Live Map Dashboard (/)"]
    Upload["Static Photo Upload UI"] -->|"POST /predict (onnxruntime CPU)"| API
```

## 2. Design Rationale (What & Why)
1. **Why `YOLOv8n-seg` (COCO-pretrained) at `416x416` (with `320x320` auto-downshift)?**
   - Assignment requires **instance segmentation masks** (not bounding boxes), trained from pretrained weights (never from scratch).
   - `YOLOv8n-seg` (3.4M params, ~13.7 MB ONNX) runs in-browser via ONNX Runtime Web at real-time speed while exceeding the 50% target on both classes (**76.8%** `pothole`, **64.4%** `crack` Mask mAP@50 at `416x416` on the 77-image held-out test set).
   - `416x416` actually outperformed `640x640` slightly on test Mask mAP@50 (`70.6%` vs `69.5%` all) while running ~2.5x faster on CPU (`16.3 FPS` vs `6.6 FPS` in Colab). If live phone FPS drops `< 5`, the scanner auto-switches to `best_320.onnx`.
2. **Why On-Phone Browser Inference + Lightweight Server (`onnxruntime` only)?**
   - Eliminates continuous video frame round-trips over cellular data (`>= 5 FPS` locally even on shaky mobile networks) and keeps the Docker image free of PyTorch/Ultralytics so it fits comfortably within Render free-tier 512 MB RAM.
   - Multi-threaded WASM requires `crossOriginIsolated === true`, so `/scanner` and `/static/vendor/*` send `COOP: same-origin` + `COEP: require-corp`, while `/` (Leaflet map) omits COEP so OpenStreetMap tiles load normally.
3. **Why These Augmentations?**
   - **MotionBlur (`kernel 3–11, p=0.35`)** + **RandomBrightnessContrast (`p=0.5`)**: simulates handheld phone shake and auto-exposure shifts while walking outdoors.
   - **Mosaic (`1.0`, closed last 10 epochs)** + **Scale (`0.5`)**: exposes thin cracks and varied pothole distances per batch.
   - **Horizontal flip (`0.5`)** on; **vertical flip (`0.0`)** off because street-level camera perspective is never upside down.
4. **How Two-Layer Deduplication Works ("One Pothole = One Pin")**
   - **Layer 1 (Client Visual Tracker — `client_tracker.js`):** Matches detections across frames by class using `IoU >= 0.20` OR normalized centroid distance `<= 0.18` (crucial for thin cracks where handheld jitter drops IoU). Confirms a defect only after `N=3` hits in the last `M=6` frames (suppressing single-frame flicker), captures the highest-confidence frame, generates one UUID `idempotency_key`, emits **1 report**, and holds the track open across up to `K=8` occluded frames.
   - **Layer 2 (Server Guards — `storage.py` & `dedupe.py`):** First enforces a `UNIQUE` DB constraint on `idempotency_key` so cold-start/offline retries never create duplicates. Second checks recent reports from the same `device_id` and `damage_type`: any report within `R = 8 m` (Haversine) and `T = 10 s` is flagged `duplicate_spatial_temporal`. *Trade-off:* two separate potholes `< 8 m` apart passed within `10 s` by the same device could merge if GPS drifts, which is why the visual tracker is primary.
5. **How Severity Works (`severity.py` & `weights/severity_thresholds.json`)**
   - Computed deterministically from `mask_area_ratio = mask_pixels / frame_pixels` using 33rd and 66th percentiles measured on `train + valid` labels (`724` potholes, `947` cracks — never touching `test`):
     - `pothole`: `< 0.00957` -> `minor`, `> 0.05042` -> `severe`, else `moderate`
     - `crack`: `< 0.00652` -> `minor`, `> 0.03589` -> `severe`, else `moderate`
6. **What the Metrics Mean Per Class**
   - **Mask mAP@50 (`76.8%` pothole, `64.4%` crack at 416):** Both classes clear the `>= 50%` requirement (`pothole` exceeds the `65%` strong mark).
   - **Mask mAP@50-95 (`38.6%` pothole, `25.3%` crack):** Averaged across IoU thresholds `0.50..0.95`. Thin 1–15 px cracks lose IoU rapidly for even a 1–2 px shift on YOLOv8's 1/4-resolution mask prototype grid (`104x104` at `416`), explaining why crack `mAP@50-95` is naturally lower than pothole.
7. **Privacy Blur, Offline IndexedDB Queue & Area Health Grid (P8)**
   - **Server-side privacy blur (`app/privacy.py`):** Applies OpenCV Haar cascades (`frontalface_default`, `profileface`, `russian_plate_number`) with strong Gaussian blur to detected ROIs before saving JPEG bytes in `POST /reports`.
   - **IndexedDB persistence (`report_queue.js`):** Stores pending `{idempotencyKey, imageBlob, GPS}` records in browser IndexedDB across page reloads/dead zones and drains automatically on `online` events.
   - **50 m Area Health grid (`dashboard.html`):** Aggregates non-wrong detections into ~50 m × 50 m weighted-severity cells (`minor=1`, `moderate=3`, `severe=6`) rather than claiming exact road-centerline geometry.

## 3. Honest Limitations
- Single-class dataset labels (pothole images have unlabeled cracks; crack tiles lack potholes).
- Close-up crack tile domain differs from forward-angled walking camera footage.
- Classical OpenCV Haar cascades for face/plate blur are fast on CPU (<30 ms) and zero-dependency, but have lower recall on extreme angles, oblique/Indian plates, or heavy motion blur.
- Mobile GPS accuracy is typically `5–15 m`; pins are labeled with GPS accuracy warnings when `> 50 m`.
- Free Render disk is ephemeral: Postgres `BYTEA` persists across restarts (30-day free expiry); SQLite mode seeds committed field-test reports from `data/field_test/` on empty startup.

## 4. 12 Likely Interview Questions & Short Answers
1. **Why segmentation masks instead of bounding boxes?** Masks measure exact defect pixel area (`mask_area_ratio`) for `minor`/`moderate`/`severe` grading; a diagonal crack's bounding box covers mostly empty asphalt.
2. **Why `YOLOv8n-seg` instead of `U-Net` or `DeepLabV3`?** `YOLOv8n-seg` gives instance-level separation (counting multiple distinct potholes for tracking/dedupe) and exports cleanly to a 13.7 MB static ONNX graph capable of `>= 5 FPS` in browser WASM.
3. **Why split 70/20/10 *before* augmentation and *by group*?** DeepCrack has 537 tiles from 159 photos and Roboflow exports include `.rf.` augmented duplicates; group-splitting first guarantees zero near-duplicate leakage into the test set.
4. **Why is `crack` Mask mAP@50 lower than `pothole`?** Thin elongated cracks have high perimeter-to-area ratio and sit near the `104x104` / `160x160` prototype resolution limit, making IoU highly sensitive to small boundary offsets.
5. **How did you pick `416` vs `320` vs `640`?** Evaluated test mAP at `640` and `416` (`416` achieved higher Mask mAP@50: `70.6%` vs `69.5%`) and benchmarked phone FPS, using `416` with automatic `320` fallback if FPS dips `< 5`.
6. **How do you prevent 1 pothole from creating 20 map pins?** Two layers: client IoU+centroid tracker (`N=3/M=6`, `K=8`, 1 UUID per track) + server `idempotency_key` uniqueness and `(8m, 10s)` Haversine filter.
7. **Why use centroid distance alongside IoU in the tracker?** Walking shake shifts thin crack boxes enough that IoU drops below `0.20`; normalized centroid distance keeps the track locked.
8. **How do you decode YOLOv8-seg ONNX in JS without Ultralytics?** Letterbox to `imgsz`, run ORT Web Worker, transpose `[1, 4+C+32, N]`, class-aware NMS (`IoU=0.45`), then `sigmoid(coef @ protos)` inside the box.
9. **Why apply COOP/COEP only to `/scanner` and not `/`?** SharedArrayBuffer for multi-threaded WASM requires `crossOriginIsolated === true`, which would block third-party OpenStreetMap tiles on `/` without CORS/CORP headers.
10. **How does the app handle a 60-second Render cold start?** `ReportQueue` retries failed/503 uploads with exponential backoff while reusing the exact same `idempotency_key`, and WebSockets send 25s heartbeats.
11. **How did you validate your custom ONNX decoder?** Automated `pytest` + `node` parity tests compare both Python (`app/inference.py`) and JS (`yolo_seg_decoder.js`) outputs directly against Ultralytics on 3 reference images (`IoU >= 0.85`, confidence `< 0.03` diff).
12. **How do you compute severity without magic constants?** From the 33rd and 66th percentiles of `train + valid` normalized polygon areas (`weights/severity_thresholds.json`), separately for `pothole` and `crack`.
