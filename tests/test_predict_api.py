"""Tests for POST /predict endpoint contract, guards, and missing-model safety."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.main import create_app
from tests.test_decoder_parity import COCO_CLASSES

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_MODEL = REPO_ROOT / "app" / "static" / "models" / "bench" / "coco_yolov8n_seg_320.onnx"
TEST_IMG = REPO_ROOT / "tests" / "fixtures" / "img1_bus.jpg"


def test_predict_returns_503_when_trained_model_missing(tmp_path: Path) -> None:
    cfg = Settings(
        app_env="production",
        model_path=tmp_path / "best_416.onnx",
        enable_mock_model=True,  # must never mock in prod
        sqlite_path=tmp_path / "reports.db",
    )
    client = TestClient(create_app(cfg))
    buf = io.BytesIO()
    Image.new("RGB", (100, 100), color=(20, 20, 20)).save(buf, format="JPEG")

    resp = client.post(
        "/predict",
        files={"image": ("road.jpg", buf.getvalue(), "image/jpeg")},
    )
    assert resp.status_code == 503


def test_predict_returns_required_json_schema_and_echoes_gps(tmp_path: Path) -> None:
    # Isolated test exercising full ONNX inference pipeline with bench model + COCO classes
    cfg = Settings(
        app_env="development",
        model_path=BENCH_MODEL,
        classes=tuple(COCO_CLASSES),
        sqlite_path=tmp_path / "reports.db",
    )
    client = TestClient(create_app(cfg))
    resp = client.post(
        "/predict",
        files={"image": ("bus.jpg", TEST_IMG.read_bytes(), "image/jpeg")},
        data={"latitude": "18.5204", "longitude": "73.8567", "conf": "0.25"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["model"] == BENCH_MODEL.name
    assert body["inference_ms"] > 0
    assert body["image"]["width"] > 0 and body["image"]["height"] > 0
    assert body["latitude"] == 18.5204
    assert body["longitude"] == 73.8567
    assert len(body["detections"]) >= 1

    det = body["detections"][0]
    assert set(det.keys()) == {
        "class",
        "confidence",
        "severity",
        "mask_area_ratio",
        "bbox",
        "polygon",
    }
    assert det["severity"] in {"minor", "moderate", "severe"}
    assert len(det["polygon"]) >= 3


def test_predict_rejects_oversized_and_non_image_uploads(tmp_path: Path) -> None:
    cfg = Settings(
        app_env="development",
        model_path=BENCH_MODEL,
        classes=tuple(COCO_CLASSES),
        max_upload_bytes=1024,
        sqlite_path=tmp_path / "reports.db",
    )
    client = TestClient(create_app(cfg))

    too_big = client.post(
        "/predict",
        files={"image": ("big.jpg", b"\xff\xd8\xff" + b"0" * 2048, "image/jpeg")},
    )
    assert too_big.status_code == 413

    bad_mime = client.post(
        "/predict",
        files={"image": ("bad.txt", b"hello world", "text/plain")},
    )
    assert bad_mime.status_code == 415


def test_default_trained_model_loads_in_prod_and_runs_predict(tmp_path: Path) -> None:
    trained_model = REPO_ROOT / "weights" / "best_416.onnx"
    thresholds_file = REPO_ROOT / "weights" / "severity_thresholds.json"
    cfg = Settings(
        app_env="production",
        model_path=trained_model,
        thresholds_path=thresholds_file,
        sqlite_path=tmp_path / "reports.db",
    )
    client = TestClient(create_app(cfg))
    h = client.get("/health").json()
    assert h["model_file"] == "best_416.onnx"
    assert h["model_loaded"] is True
    assert h["mock"] is False
    assert h["classes"] == ["pothole", "crack"]
    assert isinstance(h["sha256"], str) and len(h["sha256"]) == 64

    resp = client.post(
        "/predict",
        files={"image": ("road.jpg", TEST_IMG.read_bytes(), "image/jpeg")},
        data={"latitude": "18.52", "longitude": "73.85"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["model"] == "best_416.onnx"
    assert body["latitude"] == 18.52
    for det in body["detections"]:
        assert det["class"] in {"pothole", "crack"}
        assert det["severity"] in {"minor", "moderate", "severe"}


def test_precision_area_and_per_class_conf_filters() -> None:
    import cv2

    from app.inference import OnnxSegPredictor

    pred = OnnxSegPredictor(REPO_ROOT / "weights" / "best_416.onnx", ["pothole", "crack"])
    img = cv2.imread(str(REPO_ROOT / "training" / "label_check.jpg"))
    # Strict per-class conf should return <= detections than loose conf
    loose, _ = pred.predict_bgr(img, conf_thresh=0.15)
    strict, _ = pred.predict_bgr(
        img,
        conf_thresh=0.15,
        min_mask_area_ratio=0.0015,
        max_mask_area_ratio=0.60,
        per_class_conf={"pothole": 0.40, "crack": 0.45},
    )
    assert len(strict) <= len(loose)
    for d in strict:
        assert 0.0015 <= d["mask_area_ratio"] <= 0.60
        assert d["confidence"] >= (0.40 if d["class"] == "pothole" else 0.45)

