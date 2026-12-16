"""Prepare unified 2-class YOLOv8-seg dataset (0: pothole, 1: crack).

Combines:
  - Roboflow Potholes Detection Segmentation (YOLOv8 polygon labels, class 0)
  - DeepCrack (binary PNG masks -> YOLOv8 polygon labels, class 1)
  - CRACK500 (binary PNG masks -> YOLOv8 polygon labels, class 1)

Splits the combined dataset 70% train / 20% val / 10% test BEFORE augmentation.
"""

import argparse
import os
import random
import shutil
from pathlib import Path

import cv2
import numpy as np


def mask_to_yolo_polygons(mask_path: Path, class_id: int, min_area: float = 20.0) -> list[str]:
    """Convert a binary mask image into normalized YOLOv8-seg polygon lines."""
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return []

    h, w = mask.shape
    _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    lines = []
    for cnt in contours:
        if cv2.contourArea(cnt) < min_area or len(cnt) < 3:
            continue
        # Simplify contour slightly to keep label files compact
        epsilon = 0.002 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, epsilon, True)
        if len(approx) < 3:
            continue

        coords = []
        for pt in approx.reshape(-1, 2):
            x = np.clip(pt[0] / w, 0.0, 1.0)
            y = np.clip(pt[1] / h, 0.0, 1.0)
            coords.append(f"{x:.6f} {y:.6f}")
        lines.append(f"{class_id} " + " ".join(coords))
    return lines


def collect_roboflow_potholes(roboflow_dir: Path) -> list[tuple[Path, list[str]]]:
    """Collect images and class-0 polygon labels from an exported Roboflow YOLOv8 dir."""
    items = []
    for split in ("train", "valid", "test"):
        img_dir = roboflow_dir / split / "images"
        lbl_dir = roboflow_dir / split / "labels"
        if not img_dir.exists():
            continue
        for img_path in img_dir.glob("*.*"):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                continue
            lines = [
                f"0 {' '.join(line.strip().split()[1:])}"
                for line in lbl_path.read_text().splitlines()
                if len(line.strip().split()) >= 7
            ]
            if lines:
                items.append((img_path, lines))
    return items


def collect_crack_masks(img_dirs: list[Path], mask_dirs: list[Path]) -> list[tuple[Path, list[str]]]:
    """Collect crack images and convert their binary masks to class-1 polygon labels."""
    items = []
    for img_dir, mask_dir in zip(img_dirs, mask_dirs):
        if not img_dir.exists() or not mask_dir.exists():
            continue
        for img_path in img_dir.glob("*.*"):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            mask_path = mask_dir / f"{img_path.stem}.png"
            if not mask_path.exists():
                mask_path = mask_dir / f"{img_path.stem}.jpg"
            if not mask_path.exists():
                continue
            lines = mask_to_yolo_polygons(mask_path, class_id=1)
            if lines:
                items.append((img_path, lines))
    return items


def write_split(items: list[tuple[Path, list[str]]], out_dir: Path, split_name: str, prefix: str) -> int:
    img_out = out_dir / split_name / "images"
    lbl_out = out_dir / split_name / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    for idx, (img_path, lines) in enumerate(items):
        new_stem = f"{prefix}_{idx:05d}"
        shutil.copy2(img_path, img_out / f"{new_stem}{img_path.suffix.lower()}")
        (lbl_out / f"{new_stem}.txt").write_text("\n".join(lines))
    return len(items)


def main():
    parser = argparse.ArgumentParser(description="Prepare unified 70/20/10 YOLOv8-seg dataset.")
    parser.add_argument("--roboflow-dir", type=Path, required=True, help="Path to extracted Roboflow YOLOv8 folder")
    parser.add_argument("--deepcrack-dir", type=Path, default=None, help="Path to cloned DeepCrack repo")
    parser.add_argument("--crack500-dir", type=Path, default=None, help="Path to cloned CRACK500 repo")
    parser.add_argument("--out-dir", type=Path, default=Path("datasets/road_damage_seg"), help="Output dataset dir")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    all_items: list[tuple[Path, list[str]]] = []

    potholes = collect_roboflow_potholes(args.roboflow_dir)
    print(f"Collected {len(potholes)} pothole images from Roboflow.")
    all_items.extend(potholes)

    if args.deepcrack_dir:
        dc = collect_crack_masks(
            [args.deepcrack_dir / "train_img", args.deepcrack_dir / "test_img"],
            [args.deepcrack_dir / "train_lab", args.deepcrack_dir / "test_lab"],
        )
        print(f"Collected {len(dc)} crack images from DeepCrack.")
        all_items.extend(dc)

    if args.crack500_dir:
        c500 = collect_crack_masks(
            [args.crack500_dir / "traindata", args.crack500_dir / "valdata", args.crack500_dir / "testdata"],
            [args.crack500_dir / "traindata", args.crack500_dir / "valdata", args.crack500_dir / "testdata"],
        )
        print(f"Collected {len(c500)} crack images from CRACK500.")
        all_items.extend(c500)

    random.shuffle(all_items)
    n = len(all_items)
    n_train = int(0.70 * n)
    n_val = int(0.20 * n)

    train_items = all_items[:n_train]
    val_items = all_items[n_train : n_train + n_val]
    test_items = all_items[n_train + n_val :]

    if args.out_dir.exists():
        shutil.rmtree(args.out_dir)

    c_tr = write_split(train_items, args.out_dir, "train", "road")
    c_va = write_split(val_items, args.out_dir, "valid", "road")
    c_te = write_split(test_items, args.out_dir, "test", "road")

    yaml_content = (
        f"path: {args.out_dir.resolve().as_posix()}\n"
        "train: train/images\n"
        "val: valid/images\n"
        "test: test/images\n\n"
        "nc: 2\n"
        "names: ['pothole', 'crack']\n"
    )
    (args.out_dir / "data.yaml").write_text(yaml_content)
    print(f"Done! Split: train={c_tr}, valid={c_va}, test={c_te} (total={n})")
    print(f"Saved data.yaml to {args.out_dir / 'data.yaml'}")


if __name__ == "__main__":
    main()
