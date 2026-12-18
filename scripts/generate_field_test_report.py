#!/usr/bin/env python3
"""Generate docs/FIELD_TEST.md from real exported field-test GeoJSON and tally data."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def compute_field_metrics(features: list[dict[str, Any]], tally: dict[str, Any]) -> dict[str, Any]:
    """Compute passed / found / missed / wrong_alerts per class from real data."""
    passed = {
        "pothole": int(tally.get("potholes_passed", 0)),
        "crack": int(tally.get("cracks_passed", 0)),
    }
    stats: dict[str, dict[str, Any]] = {}
    for cls in ("pothole", "crack"):
        cls_feats = [f for f in features if f.get("properties", {}).get("damage_type") == cls]
        wrong = sum(1 for f in cls_feats if f["properties"].get("review_status") == "wrong")
        correct_or_unreviewed = len(cls_feats) - wrong
        # If walk passed count is recorded, found = min(passed, valid_detections) or valid_detections
        found = correct_or_unreviewed
        missed = max(0, passed[cls] - found)
        sev_counts = Counter(f["properties"].get("severity", "unknown") for f in cls_feats)
        stats[cls] = {
            "passed": passed[cls],
            "found": found,
            "missed": missed,
            "wrong_alerts": wrong,
            "total_pins": len(cls_feats),
            "severity": dict(sev_counts),
        }
    return {
        "distance_m": float(tally.get("distance_m", 0.0)),
        "notes": str(tally.get("notes", "")),
        "classes": stats,
    }


def render_field_test_md(metrics: dict[str, Any]) -> str:
    """Render docs/FIELD_TEST.md Markdown report."""
    dist = metrics["distance_m"]
    lines = [
        "# Real Road Field Test Report",
        "",
        f"- **Distance Walked:** {dist:.0f} m (Requirement: >= 500 m)",
        f"- **Notes:** {metrics['notes'] or 'N/A'}",
        "",
        "| Class | Passed (Ground Truth) | Found (TP) | Missed (FN) | Wrong Alerts (FP) | Severity Breakdown |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for cls in ("pothole", "crack"):
        s = metrics["classes"][cls]
        sev = ", ".join(f"{k}:{v}" for k, v in sorted(s["severity"].items())) or "none"
        lines.append(
            f"| `{cls}` | {s['passed']} | {s['found']} | {s['missed']} | {s['wrong_alerts']} | {sev} |"
        )
    tot_passed = sum(metrics["classes"][c]["passed"] for c in ("pothole", "crack"))
    tot_found = sum(metrics["classes"][c]["found"] for c in ("pothole", "crack"))
    tot_missed = sum(metrics["classes"][c]["missed"] for c in ("pothole", "crack"))
    tot_wrong = sum(metrics["classes"][c]["wrong_alerts"] for c in ("pothole", "crack"))
    lines.append(
        f"| **Total** | **{tot_passed}** | **{tot_found}** | **{tot_missed}** | **{tot_wrong}** | |"
    )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--field-dir", type=Path, default=repo_root / "data" / "field_test")
    parser.add_argument("--out", type=Path, default=repo_root / "docs" / "FIELD_TEST.md")
    args = parser.parse_args()

    geojson_path = args.field_dir / "reports.geojson"
    tally_path = args.field_dir / "tally.json"
    if not geojson_path.is_file():
        raise SystemExit(f"No {geojson_path} found yet. Run the road walk and export first.")

    features = json.loads(geojson_path.read_text(encoding="utf-8")).get("features", [])
    tally = json.loads(tally_path.read_text(encoding="utf-8")) if tally_path.is_file() else {}
    metrics = compute_field_metrics(features, tally)
    md = render_field_test_md(metrics)
    args.out.write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
