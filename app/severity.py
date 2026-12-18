"""Severity classification based on segmentation mask-area ratio."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger("app.severity")

# Fallback per-class defaults used only until weights/severity_thresholds.json is loaded in P4.
DEFAULT_THRESHOLDS: dict[str, dict[str, float]] = {
    "pothole": {"minor_if_area_below": 0.015, "severe_if_area_above": 0.055},
    "crack": {"minor_if_area_below": 0.008, "severe_if_area_above": 0.030},
}


def load_thresholds(path: Path) -> dict[str, dict[str, float]]:
    """Load per-class severity thresholds from JSON, falling back safely to defaults."""
    thresholds = {k: dict(v) for k, v in DEFAULT_THRESHOLDS.items()}
    if not path.is_file():
        return thresholds
    try:
        raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        for cls_name, vals in raw.items():
            if isinstance(vals, dict) and "minor_if_area_below" in vals and "severe_if_area_above" in vals:
                thresholds[cls_name] = {
                    "minor_if_area_below": float(vals["minor_if_area_below"]),
                    "severe_if_area_above": float(vals["severe_if_area_above"]),
                }
        logger.info("Loaded severity thresholds from %s", path.name)
    except Exception as exc:
        logger.warning("Failed to load %s (%s); using defaults", path, exc)
    return thresholds


def classify_severity(
    damage_type: str,
    mask_area_ratio: float,
    thresholds: dict[str, dict[str, float]] | None = None,
) -> str:
    """Classify defect as minor, moderate, or severe from mask_pixels / frame_pixels."""
    table = thresholds or DEFAULT_THRESHOLDS
    cfg = table.get(damage_type) or table.get("pothole") or DEFAULT_THRESHOLDS["pothole"]
    ratio = max(0.0, float(mask_area_ratio))
    if ratio < cfg["minor_if_area_below"]:
        return "minor"
    if ratio > cfg["severe_if_area_above"]:
        return "severe"
    return "moderate"
