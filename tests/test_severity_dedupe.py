"""Unit tests for severity thresholds, Haversine/temporal dedupe, and image security."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from fastapi import HTTPException
from PIL import Image

from app.dedupe import find_spatial_temporal_duplicate, haversine_m
from app.security import validate_and_decode_image
from app.severity import classify_severity, load_thresholds


def test_severity_classification_and_json_override(tmp_path: Path) -> None:
    assert classify_severity("pothole", 0.005) == "minor"
    assert classify_severity("pothole", 0.03) == "moderate"
    assert classify_severity("pothole", 0.09) == "severe"

    custom_path = tmp_path / "severity_thresholds.json"
    custom_path.write_text(
        json.dumps({"pothole": {"minor_if_area_below": 0.02, "severe_if_area_above": 0.10}}),
        encoding="utf-8",
    )
    loaded = load_thresholds(custom_path)
    assert classify_severity("pothole", 0.015, loaded) == "minor"
    assert classify_severity("pothole", 0.08, loaded) == "moderate"
    assert classify_severity("pothole", 0.12, loaded) == "severe"


def test_haversine_and_duplicate_window() -> None:
    # ~4.5m north vs ~25m north
    base_lat, base_lon = 18.520400, 73.856700
    near_lat = 18.520440  # ~4.4m
    far_lat = 18.520650   # ~27.8m
    assert haversine_m(base_lat, base_lon, near_lat, base_lon) < 8.0
    assert haversine_m(base_lat, base_lon, far_lat, base_lon) > 20.0

    recent = [
        {
            "id": 1,
            "damage_type": "pothole",
            "latitude": base_lat,
            "longitude": base_lon,
            "detected_at": "2026-12-18T08:00:00Z",
        }
    ]
    # Same class, < 8m, < 10s -> duplicate
    dup = find_spatial_temporal_duplicate(
        recent_reports=recent,
        damage_type="pothole",
        latitude=near_lat,
        longitude=base_lon,
        detected_at="2026-12-18T08:00:06Z",
    )
    assert dup is not None

    # Different class -> not duplicate
    diff_cls = find_spatial_temporal_duplicate(
        recent_reports=recent,
        damage_type="crack",
        latitude=near_lat,
        longitude=base_lon,
        detected_at="2026-12-18T08:00:06Z",
    )
    assert diff_cls is None

    # Outside time window (>10s) -> not duplicate
    outside_time = find_spatial_temporal_duplicate(
        recent_reports=recent,
        damage_type="pothole",
        latitude=near_lat,
        longitude=base_lon,
        detected_at="2026-12-18T08:00:15Z",
    )
    assert outside_time is None

    # Outside radius (>8m) -> not duplicate
    outside_dist = find_spatial_temporal_duplicate(
        recent_reports=recent,
        damage_type="pothole",
        latitude=far_lat,
        longitude=base_lon,
        detected_at="2026-12-18T08:00:04Z",
    )
    assert outside_dist is None


def test_validate_and_decode_image_caps_size_and_rejects_bad_bytes() -> None:
    buf = io.BytesIO()
    Image.new("RGB", (1200, 800), color=(40, 40, 40)).save(buf, format="JPEG")
    bgr, clean_jpeg, w, h = validate_and_decode_image(buf.getvalue(), "image/jpeg", 5_000_000, 640)
    assert max(w, h) == 640
    assert bgr.shape[:2] == (h, w)
    assert clean_jpeg.startswith(b"\xff\xd8\xff")

    with pytest.raises(HTTPException) as exc:
        validate_and_decode_image(b"not-an-image", "image/jpeg", 5_000_000, 640)
    assert exc.value.status_code == 415
