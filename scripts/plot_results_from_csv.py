#!/usr/bin/env python3
"""Render training/results.png directly from Ultralytics results.csv using OpenCV."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

PANELS = [
    ("train/box_loss", "Train Box Loss"),
    ("train/seg_loss", "Train Seg Loss"),
    ("train/cls_loss", "Train Cls Loss"),
    ("metrics/precision(M)", "Mask Precision"),
    ("metrics/recall(M)", "Mask Recall"),
    ("val/box_loss", "Val Box Loss"),
    ("val/seg_loss", "Val Seg Loss"),
    ("val/cls_loss", "Val Cls Loss"),
    ("metrics/mAP50(M)", "Mask mAP@50"),
    ("metrics/mAP50-95(M)", "Mask mAP@50-95"),
]


def draw_panel(epochs: list[float], values: list[float], title: str, w: int = 440, h: int = 280) -> np.ndarray:
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    pad_l, pad_r, pad_t, pad_b = 52, 18, 36, 36
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    cv2.putText(img, title, (pad_l, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 30, 48), 2, cv2.LINE_AA)
    cv2.rectangle(img, (pad_l, pad_t), (pad_l + pw, pad_t + ph), (210, 216, 224), 1)

    if not values:
        return img
    vmin, vmax = min(values), max(values)
    if abs(vmax - vmin) < 1e-6:
        vmax = vmin + 1.0
    emin, emax = min(epochs), max(epochs)
    if emax == emin:
        emax = emin + 1.0

    # Grid lines and y labels
    for frac in (0.0, 0.5, 1.0):
        y = int(pad_t + ph - frac * ph)
        cv2.line(img, (pad_l, y), (pad_l + pw, y), (235, 238, 242), 1)
        val_lbl = f"{vmin + frac * (vmax - vmin):.2f}"
        cv2.putText(img, val_lbl, (6, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (90, 100, 115), 1, cv2.LINE_AA)

    pts = []
    for e, v in zip(epochs, values):
        x = int(pad_l + ((e - emin) / (emax - emin)) * pw)
        y = int(pad_t + ph - ((v - vmin) / (vmax - vmin)) * ph)
        pts.append([x, y])
    arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
    cv2.polylines(img, [arr], False, (2, 132, 199), 2, cv2.LINE_AA)
    cv2.putText(
        img,
        f"ep 1..{int(emax)} | last={values[-1]:.3f}",
        (pad_l, h - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (70, 80, 95),
        1,
        cv2.LINE_AA,
    )
    return img


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    csv_path = repo / "training" / "results.csv"
    out_path = repo / "training" / "results.png"

    with csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = [{k.strip(): v.strip() for k, v in r.items()} for r in reader]

    epochs = [float(r["epoch"]) for r in rows]
    tiles = []
    for col, title in PANELS:
        vals = [float(r[col]) for r in rows if col in r]
        tiles.append(draw_panel(epochs, vals, title))

    row1 = np.hstack(tiles[:5])
    row2 = np.hstack(tiles[5:10])
    grid = np.vstack([row1, row2])
    cv2.imwrite(str(out_path), grid)
    print(f"Generated {out_path} ({grid.shape[1]}x{grid.shape[0]}) from {len(rows)} epochs")


if __name__ == "__main__":
    main()
