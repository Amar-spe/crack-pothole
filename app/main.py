"""FastAPI application entry point and health checks."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from app.config import Settings, get_settings


def configure_logging(level: str) -> None:
    """Configure application-wide structured logging."""
    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


def compute_sha256(path: Path) -> str | None:
    """Return lowercase SHA-256 hex digest for a file, or None if absent."""
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)
    logger = logging.getLogger("app.main")

    application = FastAPI(
        title="Beram Road Damage Detection API",
        version="0.1.0",
        description="Real-time pothole and crack segmentation API and dashboard.",
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.allowed_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    application.state.settings = cfg

    @application.get("/health")
    def health() -> dict[str, object]:
        """Return service health, active model metadata, and environment mode."""
        model_exists = cfg.model_path.is_file()
        mock_active = False if cfg.is_prod else cfg.enable_mock_model
        return {
            "status": "ok",
            "app_env": cfg.app_env,
            "model_file": cfg.model_path.name if model_exists else None,
            "model_loaded": model_exists,
            "sha256": compute_sha256(cfg.model_path),
            "classes": list(cfg.classes),
            "mock": mock_active,
            "db_backend": cfg.db_backend,
        }

    @application.get("/", response_class=HTMLResponse)
    def root() -> str:
        """Minimal landing page for early deploy smoke verification."""
        return (
            "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'>"
            "<title>Beram Road Damage API</title></head>"
            "<body style='font-family:system-ui,sans-serif;max-width:640px;margin:2rem auto;padding:0 1rem'>"
            "<h1>Beram Real-Time Pothole &amp; Crack Detection</h1>"
            "<p>Service is running. Check <a href='/health'>/health</a> or <a href='/docs'>/docs</a>.</p>"
            "</body></html>"
        )

    logger.info(
        "Initialized app env=%s db=%s model_loaded=%s",
        cfg.app_env,
        cfg.db_backend,
        cfg.model_path.is_file(),
    )
    return application


app = create_app()
