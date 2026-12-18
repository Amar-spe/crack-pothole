"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CLASSES = ("pothole", "crack")


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw)


def _parse_origins() -> tuple[str, ...]:
    raw = os.getenv("ALLOWED_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000")
    origins = [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]
    render_url = os.getenv("RENDER_EXTERNAL_URL", "").strip().rstrip("/")
    if render_url and render_url not in origins:
        origins.append(render_url)
    return tuple(dict.fromkeys(origins))


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the FastAPI service."""

    app_env: str = field(default_factory=lambda: os.getenv("APP_ENV", "development"))
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").upper())
    database_url: str | None = field(
        default_factory=lambda: os.getenv("DATABASE_URL", "").strip() or None
    )
    sqlite_path: Path = field(
        default_factory=lambda: Path(os.getenv("SQLITE_PATH", str(BASE_DIR / "local_data" / "reports.db")))
    )
    model_path: Path = field(
        default_factory=lambda: Path(os.getenv("MODEL_PATH", str(BASE_DIR / "weights" / "best_416.onnx")))
    )
    thresholds_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("THRESHOLDS_PATH", str(BASE_DIR / "weights" / "severity_thresholds.json"))
        )
    )
    field_test_dir: Path = field(
        default_factory=lambda: Path(os.getenv("FIELD_TEST_DIR", str(BASE_DIR / "data" / "field_test")))
    )
    enable_mock_model: bool = field(default_factory=lambda: _env_bool("ENABLE_MOCK_MODEL", False))
    max_upload_bytes: int = field(default_factory=lambda: _env_int("MAX_UPLOAD_BYTES", 5 * 1024 * 1024))
    max_image_dim: int = field(default_factory=lambda: _env_int("MAX_IMAGE_DIM", 2048))
    rate_limit_per_min: int = field(default_factory=lambda: _env_int("RATE_LIMIT_PER_MIN", 60))
    dedupe_radius_m: float = field(default_factory=lambda: _env_float("DEDUPE_RADIUS_M", 8.0))
    dedupe_window_s: float = field(default_factory=lambda: _env_float("DEDUPE_WINDOW_S", 10.0))
    admin_token: str | None = field(
        default_factory=lambda: os.getenv("ADMIN_TOKEN", "").strip() or None
    )
    privacy_blur_enabled: bool = field(default_factory=lambda: _env_bool("PRIVACY_BLUR_ENABLED", True))
    allowed_origins: tuple[str, ...] = field(default_factory=_parse_origins)
    classes: tuple[str, ...] = DEFAULT_CLASSES

    @property
    def db_backend(self) -> str:
        return "postgres" if self.database_url else "sqlite"

    @property
    def is_prod(self) -> bool:
        return self.app_env.lower() == "production"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings."""
    return Settings()
