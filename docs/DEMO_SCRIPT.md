# Demo Video Shot List (3–5 Minutes)

**Goal:** Show the live phone scanner and live web map dashboard **side by side** during a real daylight road walk (`>= 500 m`), proving real-time masks (`>= 5 FPS`), `< 3 s` pin arrival without refresh, one-pothole-one-pin deduplication, and `/predict` image upload.

## Recording Setup (Zero-Hassle Side-by-Side)
1. **Option A (Simplest):** Record your phone screen (`Screen Recorder`) while walking (`07:20 IST` daylight on the footpath) AND record a laptop/second screen showing the live Render dashboard (`/`). Place them side-by-side in CapCut / Clipchamp / OBS (`Left: Phone /scanner`, `Right: Live Map /`).
2. **Option B (Single-device split or Picture-in-Picture):** Open `/` in one browser window and join a live screen-share/OBS layout while walking safely with a helper holding the dashboard/tally phone (`/tally`).
3. **Safety Check:** Stay on the footpath, watch traffic, use audio/haptic cues so you don't stare at the screen.

## Shot List
- **0:00 – 0:30 | Intro & Safety:** Show `README.md` / `/health` (`model_file: best_416.onnx`, `mock: false`) and the safety banner on `/scanner`. State datasets (`Roboflow` + `DeepCrack` + `CRACK500`) and test Mask mAP@50 (`76.8%` pothole, `64.4%` crack).
- **0:30 – 2:00 | Live Real-Road Walk (Side-by-Side):**
  - Walk along the road with `/scanner` running. Point out live `FPS (>= 5)`, `COI ON`, and colored segmentation **masks** over a real pothole and crack.
  - Show the new pin pop up on the right-hand **Live Map Dashboard** within ~3 seconds **without refreshing the page**.
- **2:00 – 2:45 | One Pothole = One Pin Proof + Pin Popup:**
  - Hold/walk slowly over a pothole for several frames (5+ seconds), showing the tracker keeps it as **1 report** (`Sent/Q` increments once, no duplicate pins on the map).
  - Click the pin on the dashboard to show: mask-overlaid photo, type, severity (`minor`/`moderate`/`severe`), timestamp, latitude, longitude.
- **2:45 – 3:30 | Static Upload & `/predict` API:**
  - Switch to the **Upload Image (/predict)** tab on `/`, upload a road image, and show predicted masks, confidence, and severity. Briefly show `/docs` or `curl /predict` JSON.
- **3:30 – 4:15 | Field-Test Summary & Wrap-Up:**
  - Show `/tally` and `docs/FIELD_TEST.md` (`>= 500 m` walked, Found / Missed / Wrong Alerts per class) and `training/results.png` + `val_predictions.jpg`.
- **Save Video:** Export as MP4 (`< 90 MB` to commit directly to GitHub, or upload to unlisted YouTube / Google Drive and link in `README.md`).
