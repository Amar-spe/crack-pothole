"""Additional P3 correctness tests for dedupe, validation, and latency instrumentation."""

from __future__ import annotations

import io
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.dedupe import parse_iso_utc
from app.main import create_app


def _jpeg_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (320, 240), color=(90, 90, 90)).save(buf, format="JPEG")
    return buf.getvalue()


def test_report_timestamps_and_validation_guards(tmp_path: Path) -> None:
    cfg = Settings(
        app_env="production",
        model_path=tmp_path / "missing.onnx",
        sqlite_path=tmp_path / "reports.db",
    )
    client = TestClient(create_app(cfg))
    jpg = _jpeg_bytes()

    # Invalid damage_type rejected
    bad_type = client.post(
        "/reports",
        files={"image": ("f.jpg", jpg, "image/jpeg")},
        data={
            "idempotency_key": "bad-1",
            "damage_type": "car",
            "confidence": "0.9",
            "mask_area_ratio": "0.02",
            "latitude": "18.52",
            "longitude": "73.85",
        },
    )
    assert bad_type.status_code == 422

    # Valid report records detected_at and received_at UTC timestamps
    det_time = (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat()
    ok = client.post(
        "/reports",
        files={"image": ("f.jpg", jpg, "image/jpeg")},
        data={
            "idempotency_key": "lat-1",
            "device_id": "phone-a",
            "damage_type": "crack",
            "confidence": "0.78",
            "mask_area_ratio": "0.02",
            "latitude": "18.5204",
            "longitude": "73.8567",
            "detected_at": det_time,
        },
    )
    assert ok.status_code == 201
    body = ok.json()
    rep = body["report"]
    assert rep["severity"] == "moderate"
    assert body["ingest_latency_ms"] >= 0.0
    assert parse_iso_utc(rep["received_at"]) >= parse_iso_utc(rep["detected_at"])

    # Another device at same location/time is NOT treated as duplicate of phone-a
    other_dev = client.post(
        "/reports",
        files={"image": ("f.jpg", jpg, "image/jpeg")},
        data={
            "idempotency_key": "lat-2",
            "device_id": "phone-b",
            "damage_type": "crack",
            "confidence": "0.80",
            "mask_area_ratio": "0.02",
            "latitude": "18.5204",
            "longitude": "73.8567",
            "detected_at": det_time,
        },
    )
    assert other_dev.status_code == 201
    assert other_dev.json()["created"] is True
