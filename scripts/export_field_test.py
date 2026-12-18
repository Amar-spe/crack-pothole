#!/usr/bin/env python3
"""Export field-test reports from SQLite/Postgres or a live URL into data/field_test/."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import get_settings  # noqa: E402
from app.storage import ReportStore  # noqa: E402


def export_from_store(store: ReportStore, out_dir: Path, include_field_test: bool = False) -> Path:
    """Export reports and JPEG photos from ReportStore into data/field_test/."""
    out_dir.mkdir(parents=True, exist_ok=True)
    reports = [
        r
        for r in store.list_reports(limit=1000)
        if include_field_test or not r.get("is_field_test", False)
    ]
    features: list[dict[str, Any]] = []
    for rep in sorted(reports, key=lambda x: x["id"]):
        img_data = store.get_report_image(rep["id"])
        if img_data is None:
            continue
        raw_bytes, _ = img_data
        img_name = f"pin_{rep['id']:04d}.jpg"
        (out_dir / img_name).write_bytes(raw_bytes)
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [rep["longitude"], rep["latitude"]],
                },
                "properties": {
                    "idempotency_key": rep["idempotency_key"],
                    "device_id": rep["device_id"],
                    "damage_type": rep["damage_type"],
                    "severity": rep["severity"],
                    "confidence": rep["confidence"],
                    "mask_area_ratio": rep["mask_area_ratio"],
                    "gps_accuracy_m": rep["gps_accuracy_m"],
                    "detected_at": rep["detected_at"],
                    "received_at": rep["received_at"],
                    "review_status": rep["review_status"],
                    "image_file": img_name,
                },
            }
        )

    tally = store.get_tally("default")
    (out_dir / "tally.json").write_text(json.dumps(tally, indent=2), encoding="utf-8")
    geojson = {"type": "FeatureCollection", "features": features}
    geojson_path = out_dir / "reports.geojson"
    geojson_path.write_text(json.dumps(geojson, indent=2), encoding="utf-8")
    return geojson_path


def export_from_url(base_url: str, out_dir: Path) -> Path:
    """Export live reports, photos, and tally from a deployed FastAPI URL."""
    out_dir.mkdir(parents=True, exist_ok=True)
    base = base_url.rstrip("/")
    with httpx.Client(timeout=30.0) as client:
        reports = client.get(f"{base}/reports").json().get("reports", [])
        tally = client.get(f"{base}/api/tally").json().get("tally", {})
        features: list[dict[str, Any]] = []
        for rep in sorted(reports, key=lambda x: x["id"]):
            img_resp = client.get(f"{base}{rep['image_url']}")
            if img_resp.status_code != 200:
                continue
            img_name = f"pin_{rep['id']:04d}.jpg"
            (out_dir / img_name).write_bytes(img_resp.content)
            features.append(
                {
                    "type": "Feature",
                    "geometry": {
                        "type": "Point",
                        "coordinates": [rep["longitude"], rep["latitude"]],
                    },
                    "properties": {
                        "idempotency_key": rep["idempotency_key"],
                        "device_id": rep["device_id"],
                        "damage_type": rep["damage_type"],
                        "severity": rep["severity"],
                        "confidence": rep["confidence"],
                        "mask_area_ratio": rep["mask_area_ratio"],
                        "gps_accuracy_m": rep["gps_accuracy_m"],
                        "detected_at": rep["detected_at"],
                        "received_at": rep["received_at"],
                        "review_status": rep["review_status"],
                        "image_file": img_name,
                    },
                }
            )
    (out_dir / "tally.json").write_text(json.dumps(tally, indent=2), encoding="utf-8")
    geojson_path = out_dir / "reports.geojson"
    geojson_path.write_text(
        json.dumps({"type": "FeatureCollection", "features": features}, indent=2),
        encoding="utf-8",
    )
    return geojson_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", help="Live server base URL (e.g. https://...onrender.com)")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "field_test")
    parser.add_argument("--include-seeded", action="store_true")
    args = parser.parse_args()

    if args.url:
        out = export_from_url(args.url, args.out_dir)
    else:
        cfg = get_settings()
        store = ReportStore(cfg.database_url, cfg.sqlite_path)
        out = export_from_store(store, args.out_dir, include_field_test=args.include_seeded)
    print(f"Exported field-test bundle to {out}")


if __name__ == "__main__":
    main()
