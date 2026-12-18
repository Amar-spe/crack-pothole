#!/usr/bin/env python3
"""Offline video or image-folder replay benchmark for OnnxSegPredictor + dedupe verification."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from app.config import get_settings  # noqa: E402
from app.dedupe import find_spatial_temporal_duplicate  # noqa: E402
from app.inference import OnnxSegPredictor  # noqa: E402
from app.severity import classify_severity, load_thresholds  # noqa: E402


def replay_frames(
    source: Path,
    model_path: Path,
    thresholds_path: Path,
    conf: float = 0.35,
    max_frames: int = 300,
    radius_m: float = 8.0,
    window_s: float = 10.0,
) -> dict[str, object]:
    """Run ONNX inference across a video file or folder of frames and simulate server dedupe."""
    predictor = OnnxSegPredictor(model_path, class_names=("pothole", "crack"))
    thresholds = load_thresholds(thresholds_path)

    frames: list[tuple[str, object]] = []
    if source.is_dir():
        for p in sorted(source.iterdir()):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                img = cv2.imread(str(p))
                if img is not None:
                    frames.append((p.name, img))
                    if len(frames) >= max_frames:
                        break
    elif source.is_file():
        if source.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            img = cv2.imread(str(source))
            if img is not None:
                frames.append((source.name, img))
        else:
            cap = cv2.VideoCapture(str(source))
            idx = 0
            while cap.isOpened() and len(frames) < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append((f"frame_{idx:05d}", frame))
                idx += 1
            cap.release()
    else:
        raise FileNotFoundError(f"Replay source not found: {source}")

    total_ms = 0.0
    raw_detections = 0
    per_class = {"pothole": 0, "crack": 0}
    emitted: list[dict[str, object]] = []
    deduped = 0

    for i, (_label, bgr) in enumerate(frames):
        dets, inf_ms = predictor.predict_bgr(
            bgr,
            conf_thresh=conf,
            include_masks=False,
            min_mask_area_ratio=0.0005,
            max_mask_area_ratio=0.60,
            per_class_conf={"pothole": conf, "crack": min(0.95, conf + 0.05)},
        )
        total_ms += inf_ms
        raw_detections += len(dets)
        det_iso = f"2026-12-18T08:00:{i // 2:02d}Z" if i < 120 else f"2026-12-18T08:{1 + (i - 120) // 120:02d}:{(i % 120) // 2:02d}Z"
        lat = 18.520400 + i * 0.00001
        lon = 73.856700

        for d in dets:
            cls_name = d["class"]
            per_class[cls_name] = per_class.get(cls_name, 0) + 1
            dup = find_spatial_temporal_duplicate(
                recent_reports=emitted[-25:],
                damage_type=cls_name,
                latitude=lat,
                longitude=lon,
                detected_at=det_iso,
                radius_m=radius_m,
                window_s=window_s,
            )
            if dup is not None:
                deduped += 1
                continue
            emitted.append(
                {
                    "id": len(emitted) + 1,
                    "damage_type": cls_name,
                    "severity": classify_severity(cls_name, d["mask_area_ratio"], thresholds),
                    "confidence": d["confidence"],
                    "latitude": lat,
                    "longitude": lon,
                    "detected_at": det_iso,
                }
            )

    n = len(frames)
    avg_ms = round(total_ms / max(1, n), 2)
    return {
        "source": str(source),
        "frames_processed": n,
        "avg_inference_ms": avg_ms,
        "estimated_fps": round(1000.0 / avg_ms, 1) if avg_ms > 0 else 0.0,
        "raw_detections": raw_detections,
        "per_class_raw": per_class,
        "deduped_suppressed": deduped,
        "unique_reports_emitted": len(emitted),
    }


def main() -> None:
    cfg = get_settings()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path, help="Video file (.mp4), image, or folder of images")
    ap.add_argument("--model", type=Path, default=cfg.model_path)
    ap.add_argument("--thresholds", type=Path, default=cfg.thresholds_path)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--max-frames", type=int, default=300)
    args = ap.parse_args()
    summary = replay_frames(
        source=args.source,
        model_path=args.model,
        thresholds_path=args.thresholds,
        conf=args.conf,
        max_frames=args.max_frames,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
