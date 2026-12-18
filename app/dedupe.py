"""Spatial-temporal deduplication helpers for road damage reports."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

EARTH_RADIUS_M = 6_371_000.0


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in meters between two WGS84 coordinates."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_M * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def parse_iso_utc(value: str) -> datetime:
    """Parse an ISO-8601 timestamp string into a UTC-aware datetime."""
    cleaned = value.strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def find_spatial_temporal_duplicate(
    *,
    recent_reports: list[dict[str, Any]],
    damage_type: str,
    latitude: float,
    longitude: float,
    detected_at: str,
    radius_m: float = 8.0,
    window_s: float = 10.0,
) -> dict[str, Any] | None:
    """Return matching recent report if same class is within R meters and T seconds."""
    target_dt = parse_iso_utc(detected_at)
    for rep in recent_reports:
        if rep.get("damage_type") != damage_type:
            continue
        rep_dt = parse_iso_utc(str(rep["detected_at"]))
        dt_seconds = abs((target_dt - rep_dt).total_seconds())
        if dt_seconds > window_s:
            continue
        dist_m = haversine_m(latitude, longitude, float(rep["latitude"]), float(rep["longitude"]))
        if dist_m <= radius_m:
            return rep
    return None
