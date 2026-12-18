"""Tests for /health endpoint, model metadata, and production safety defaults."""

from __future__ import annotations

import hashlib
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def test_health_defaults_without_model_file(tmp_path: Path) -> None:
    cfg = Settings(
        app_env="production",
        model_path=tmp_path / "missing.onnx",
        enable_mock_model=True,  # must still report mock=False in production
        sqlite_path=tmp_path / "reports.db",
    )
    client = TestClient(create_app(cfg))
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["model_file"] is None
    assert data["model_loaded"] is False
    assert data["sha256"] is None
    assert data["classes"] == ["pothole", "crack"]
    assert data["mock"] is False
    assert data["db_backend"] == "sqlite"


def test_health_reports_sha256_when_model_exists(tmp_path: Path) -> None:
    model_file = tmp_path / "best_416.onnx"
    payload = b"dummy-onnx-bytes"
    model_file.write_bytes(payload)

    cfg = Settings(
        app_env="development",
        model_path=model_file,
        sqlite_path=tmp_path / "reports.db",
    )
    client = TestClient(create_app(cfg))
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["model_file"] == "best_416.onnx"
    assert data["model_loaded"] is True
    assert data["sha256"] == hashlib.sha256(payload).hexdigest()
    assert data["mock"] is False


def test_root_returns_html(tmp_path: Path) -> None:
    cfg = Settings(model_path=tmp_path / "missing.onnx", sqlite_path=tmp_path / "reports.db")
    client = TestClient(create_app(cfg))
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Beram" in resp.text
