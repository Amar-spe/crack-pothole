"""Tests for SQLite report persistence, idempotency, image retrieval, and seeding."""

from __future__ import annotations

import json
from pathlib import Path

from app.storage import ReportStore


def test_insert_idempotent_and_fetch_image(tmp_path: Path) -> None:
    store = ReportStore(database_url=None, sqlite_path=tmp_path / "test.db")
    img = b"\xff\xd8\xff\xe0dummy-jpeg"

    r1, created1 = store.insert_report(
        idempotency_key="uuid-1234",
        device_id="phone-a",
        damage_type="pothole",
        severity="moderate",
        confidence=0.88,
        mask_area_ratio=0.045,
        latitude=18.5204,
        longitude=73.8567,
        gps_accuracy_m=8.0,
        detected_at="2026-12-18T08:00:00Z",
        image_bytes=img,
    )
    r2, created2 = store.insert_report(
        idempotency_key="uuid-1234",
        device_id="phone-a",
        damage_type="pothole",
        severity="moderate",
        confidence=0.88,
        mask_area_ratio=0.045,
        latitude=18.5204,
        longitude=73.8567,
        gps_accuracy_m=8.0,
        detected_at="2026-12-18T08:00:00Z",
        image_bytes=img,
    )

    assert created1 is True
    assert created2 is False
    assert r1["id"] == r2["id"]
    assert store.count_reports() == 1

    fetched_img = store.get_report_image(r1["id"])
    assert fetched_img == (img, "image/jpeg")

    updated = store.update_review_status(r1["id"], "correct")
    assert updated is not None
    assert updated["review_status"] == "correct"


def test_seed_field_test_when_empty(tmp_path: Path) -> None:
    ft_dir = tmp_path / "field_test"
    ft_dir.mkdir()
    (ft_dir / "pin1.jpg").write_bytes(b"\xff\xd8\xff\xe0seeded")
    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [73.8567, 18.5204]},
                "properties": {
                    "idempotency_key": "seed-1",
                    "damage_type": "crack",
                    "severity": "minor",
                    "confidence": 0.72,
                    "mask_area_ratio": 0.012,
                    "gps_accuracy_m": 6.5,
                    "detected_at": "2026-12-18T07:30:00Z",
                    "image_file": "pin1.jpg",
                },
            }
        ],
    }
    (ft_dir / "reports.geojson").write_text(json.dumps(geojson), encoding="utf-8")

    store = ReportStore(database_url=None, sqlite_path=tmp_path / "test.db")
    assert store.seed_field_test_if_empty(ft_dir) == 1
    assert store.seed_field_test_if_empty(ft_dir) == 0  # idempotent when non-empty
    items = store.list_reports()
    assert len(items) == 1
    assert items[0]["is_field_test"] is True
