"""Tests for the offline replay_benchmark harness."""

from __future__ import annotations

from pathlib import Path

from app.config import get_settings
from scripts.replay_benchmark import replay_frames


def test_replay_frames_on_fixtures() -> None:
    cfg = get_settings()
    fixtures = Path(__file__).resolve().parent / "fixtures"
    summary = replay_frames(
        source=fixtures,
        model_path=cfg.model_path,
        thresholds_path=cfg.thresholds_path,
        conf=0.40,
        max_frames=5,
    )
    assert summary["frames_processed"] == 3
    assert summary["avg_inference_ms"] > 0.0
    assert summary["estimated_fps"] > 0.0
    assert summary["unique_reports_emitted"] == 0
