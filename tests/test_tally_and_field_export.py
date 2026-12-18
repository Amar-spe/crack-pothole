"""Tests for /tally route, tally persistence, field-test export, and report generator."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.storage import ReportStore
from scripts.export_field_test import export_from_store
from scripts.generate_field_test_report import compute_field_metrics, render_field_test_md


def test_tally_page_and_persistence(tmp_path: Path) -> None:
    cfg = Settings(model_path=tmp_path / "missing.onnx", sqlite_path=tmp_path / "reports.db")
    client = TestClient(create_app(cfg))

    page = client.get("/tally")
    assert page.status_code == 200
    assert "Never tap while walking near traffic" in page.text

    saved = client.post(
        "/api/tally",
        json={
            "session_name": "default",
            "potholes_passed": 7,
            "cracks_passed": 12,
            "distance_m": 550,
            "notes": "Morning dry walk",
        },
    )
    assert saved.status_code == 200
    assert saved.json()["tally"]["potholes_passed"] == 7

    fetched = client.get("/api/tally")
    assert fetched.status_code == 200
    assert fetched.json()["tally"]["cracks_passed"] == 12
    assert fetched.json()["tally"]["distance_m"] == 550.0


def test_export_and_field_test_report_math(tmp_path: Path) -> None:
    store = ReportStore(None, tmp_path / "reports.db")
    jpg = b"\xff\xd8\xff\xe0dummy"

    r1, _ = store.insert_report(
        idempotency_key="ft-1",
        device_id="phone",
        damage_type="pothole",
        severity="severe",
        confidence=0.9,
        mask_area_ratio=0.08,
        latitude=18.52,
        longitude=73.85,
        gps_accuracy_m=5.0,
        detected_at="2026-12-18T08:00:00Z",
        image_bytes=jpg,
    )
    r2, _ = store.insert_report(
        idempotency_key="ft-2",
        device_id="phone",
        damage_type="crack",
        severity="minor",
        confidence=0.65,
        mask_area_ratio=0.01,
        latitude=18.521,
        longitude=73.851,
        gps_accuracy_m=7.0,
        detected_at="2026-12-18T08:01:00Z",
        image_bytes=jpg,
    )
    store.update_review_status(r1["id"], "correct")
    store.update_review_status(r2["id"], "wrong")
    store.upsert_tally(potholes_passed=3, cracks_passed=2, distance_m=520)

    out_dir = tmp_path / "field_test"
    geojson_path = export_from_store(store, out_dir)
    assert geojson_path.is_file()
    assert (out_dir / f"pin_{r1['id']:04d}.jpg").is_file()

    features = json.loads(geojson_path.read_text(encoding="utf-8"))["features"]
    tally = json.loads((out_dir / "tally.json").read_text(encoding="utf-8"))
    metrics = compute_field_metrics(features, tally)

    assert metrics["classes"]["pothole"]["passed"] == 3
    assert metrics["classes"]["pothole"]["found"] == 1
    assert metrics["classes"]["pothole"]["missed"] == 2
    assert metrics["classes"]["pothole"]["wrong_alerts"] == 0

    assert metrics["classes"]["crack"]["passed"] == 2
    assert metrics["classes"]["crack"]["found"] == 0
    assert metrics["classes"]["crack"]["wrong_alerts"] == 1

    md = render_field_test_md(metrics)
    assert "520 m" in md
    assert "`pothole`" in md
