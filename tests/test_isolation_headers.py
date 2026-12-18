"""Tests for COOP/COEP isolation headers on scanner vs dashboard routes."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def test_scanner_has_coop_coep_and_root_does_not(tmp_path: Path) -> None:
    cfg = Settings(model_path=tmp_path / "missing.onnx", sqlite_path=tmp_path / "reports.db")
    client = TestClient(create_app(cfg))

    r_scanner = client.get("/scanner")
    assert r_scanner.status_code == 200
    assert r_scanner.headers.get("cross-origin-opener-policy") == "same-origin"
    assert r_scanner.headers.get("cross-origin-embedder-policy") == "require-corp"

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "cross-origin-embedder-policy" not in r_root.headers
    assert "cross-origin-opener-policy" not in r_root.headers

    r_js = client.get("/static/js/yolo_seg_decoder.js")
    assert r_js.status_code == 200
    assert r_js.headers.get("cross-origin-resource-policy") == "same-origin"
