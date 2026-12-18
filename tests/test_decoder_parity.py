"""Validate Python and JS YOLOv8-seg ONNX decoders against Ultralytics reference outputs."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.inference import OnnxSegPredictor, preprocess_bgr

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
BENCH_DIR = REPO_ROOT / "app" / "static" / "models" / "bench"

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
]


def _box_iou(a: list[float], b: list[float]) -> float:
    xx1 = max(a[0], b[0])
    yy1 = max(a[1], b[1])
    xx2 = min(a[2], b[2])
    yy2 = min(a[3], b[3])
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-6)


@pytest.mark.parametrize("imgsz", [320, 416])
def test_python_decoder_matches_ultralytics_on_3_images(imgsz: int) -> None:
    model_path = BENCH_DIR / f"coco_yolov8n_seg_{imgsz}.onnx"
    expected = json.loads((FIXTURES_DIR / "coco_expected.json").read_text(encoding="utf-8"))
    predictor = OnnxSegPredictor(model_path, COCO_CLASSES)

    for fname, ref_dets in expected["by_imgsz"][str(imgsz)].items():
        bgr = cv2.imread(str(FIXTURES_DIR / fname))
        assert bgr is not None
        got_dets, elapsed_ms = predictor.predict_bgr(bgr, conf_thresh=0.25, iou_thresh=0.45)
        assert elapsed_ms > 0
        assert len(ref_dets) > 0, f"Expected reference detections for {fname}"
        assert len(got_dets) >= max(1, len(ref_dets) - 1)

        # Verify every high-confidence reference detection (>=0.45) matches cleanly
        for ref in [d for d in ref_dets if d["confidence"] >= 0.45]:
            matches = [
                g for g in got_dets
                if g["class_id"] == ref["class_id"] and _box_iou(g["bbox"], ref["bbox"]) >= 0.85
            ]
            assert matches, f"No matching box for {fname} sz={imgsz} ref={ref}"
            best = max(matches, key=lambda g: _box_iou(g["bbox"], ref["bbox"]))
            assert abs(best["confidence"] - ref["confidence"]) < 0.03
            assert abs(best["mask_area_ratio"] - ref["mask_area_ratio"]) < 0.04


def test_js_decoder_matches_python_and_ultralytics_at_416(tmp_path: Path) -> None:
    model_path = BENCH_DIR / "coco_yolov8n_seg_416.onnx"
    expected = json.loads((FIXTURES_DIR / "coco_expected.json").read_text(encoding="utf-8"))
    predictor = OnnxSegPredictor(model_path, COCO_CLASSES)

    for fname, ref_dets in expected["by_imgsz"]["416"].items():
        bgr = cv2.imread(str(FIXTURES_DIR / fname))
        tensor, info = preprocess_bgr(bgr, 416)
        out0, out1 = predictor.session.run(None, {predictor.input_name: tensor})
        payload_path = tmp_path / f"{fname}.json"
        payload_path.write_text(
            json.dumps(
                {
                    "origW": info.orig_w,
                    "origH": info.orig_h,
                    "imgsz": 416,
                    "out0Dims": list(out0.shape),
                    "out0": out0.ravel().tolist(),
                    "out1Dims": list(out1.shape),
                    "out1": out1.ravel().tolist(),
                    "classes": COCO_CLASSES,
                }
            ),
            encoding="utf-8",
        )
        proc = subprocess.run(
            ["node", str(REPO_ROOT / "tests" / "js_decoder_cli.mjs"), str(payload_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        js_dets = json.loads(proc.stdout)
        for ref in [d for d in ref_dets if d["confidence"] >= 0.45]:
            matches = [
                g for g in js_dets
                if g["classId"] == ref["class_id"] and _box_iou(g["bbox"], ref["bbox"]) >= 0.85
            ]
            assert matches, f"JS decoder missed {fname} ref={ref}"
            best = max(matches, key=lambda g: _box_iou(g["bbox"], ref["bbox"]))
            assert abs(best["confidence"] - ref["confidence"]) < 0.03
            assert abs(best["maskAreaRatio"] - ref["mask_area_ratio"]) < 0.04
