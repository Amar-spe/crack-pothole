"""Integration tests for /reports, dedupe, image fetch, WebSocket push, and admin auth."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.main import create_app
from app.severity import classify_severity, load_thresholds


def _make_jpeg_bytes(color=(120, 40, 40)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (320, 240), color=color).save(buf, format="JPEG")
    return buf.getvalue()


def test_reports_create_dedupe_ws_and_review(tmp_path: Path) -> None:
    cfg = Settings(
        app_env="production",
        model_path=tmp_path / "missing.onnx",
        sqlite_path=tmp_path / "reports.db",
        admin_token="top-secret-token",
    )
    client = TestClient(create_app(cfg))
    jpg = _make_jpeg_bytes()

    with client.websocket_connect("/ws/reports") as ws:
        hello = ws.receive_json()
        assert hello["type"] == "hello"

        ws.send_json({"type": "ping"})
        pong = ws.receive_json()
        assert pong["type"] == "pong"

        # 1. Create initial report
        r1 = client.post(
            "/reports",
            files={"image": ("frame.jpg", jpg, "image/jpeg")},
            data={
                "idempotency_key": "k-1",
                "device_id": "pixel-7",
                "damage_type": "pothole",
                "confidence": "0.91",
                "mask_area_ratio": "0.04",
                "latitude": "18.520400",
                "longitude": "73.856700",
                "gps_accuracy_m": "6.0",
                "detected_at": "2026-12-18T08:00:00Z",
            },
        )
        assert r1.status_code == 201
        body1 = r1.json()
        assert body1["created"] is True
        expected_sev = classify_severity("pothole", 0.04, load_thresholds(cfg.thresholds_path))
        assert body1["report"]["severity"] == expected_sev
        rid = body1["report"]["id"]

        # Dashboard receives WebSocket push immediately
        ws_msg = ws.receive_json()
        assert ws_msg["type"] == "new_report"
        assert ws_msg["report"]["id"] == rid

        # 2. Retry with same idempotency_key -> duplicate_idempotent
        r2 = client.post(
            "/reports",
            files={"image": ("frame.jpg", jpg, "image/jpeg")},
            data={
                "idempotency_key": "k-1",
                "device_id": "pixel-7",
                "damage_type": "pothole",
                "confidence": "0.91",
                "mask_area_ratio": "0.04",
                "latitude": "18.520400",
                "longitude": "73.856700",
                "detected_at": "2026-12-18T08:00:00Z",
            },
        )
        assert r2.status_code == 200
        assert r2.json()["status"] == "duplicate_idempotent"

        # 3. Different UUID but < 8m and < 10s -> duplicate_spatial_temporal
        r3 = client.post(
            "/reports",
            files={"image": ("frame.jpg", jpg, "image/jpeg")},
            data={
                "idempotency_key": "k-2",
                "device_id": "pixel-7",
                "damage_type": "pothole",
                "confidence": "0.89",
                "mask_area_ratio": "0.04",
                "latitude": "18.520420",
                "longitude": "73.856700",
                "detected_at": "2026-12-18T08:00:05Z",
            },
        )
        assert r3.status_code == 200
        assert r3.json()["status"] == "duplicate_spatial_temporal"

        # 4. Image endpoint returns JPEG bytes
        img_resp = client.get(f"/reports/{rid}/image")
        assert img_resp.status_code == 200
        assert img_resp.content.startswith(b"\xff\xd8\xff")

        # 5. Review update pushes via WS
        rev = client.post(f"/reports/{rid}/review", json={"status": "correct"})
        assert rev.status_code == 200
        assert rev.json()["report"]["review_status"] == "correct"
        ws_upd = ws.receive_json()
        assert ws_upd["type"] == "report_updated"

    # 5b. GeoJSON and CSV exports contain the stored report
    gj = client.get("/reports/export.geojson")
    assert gj.status_code == 200
    gj_data = gj.json()
    assert gj_data["type"] == "FeatureCollection"
    assert len(gj_data["features"]) == 1
    assert gj_data["features"][0]["properties"]["damage_type"] == "pothole"

    csv_resp = client.get("/reports/export.csv")
    assert csv_resp.status_code == 200
    lines = csv_resp.text.strip().splitlines()
    assert len(lines) == 2
    assert f"pothole,{expected_sev}" in lines[1]

    # 6. Admin delete requires valid token
    assert client.delete("/admin/reports").status_code == 401
    assert client.delete("/admin/reports", headers={"X-Admin-Token": "wrong"}).status_code == 401
    ok_del = client.delete("/admin/reports", headers={"X-Admin-Token": "top-secret-token"})
    assert ok_del.status_code == 200
    assert ok_del.json()["deleted"] == 1
