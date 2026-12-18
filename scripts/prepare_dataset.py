#!/usr/bin/env python3
"""Build the unified 2-class YOLOv8-seg dataset  (0 = pothole, 1 = crack).

Sources
  * Roboflow  "Potholes Detection Segmentation"  (YOLOv8 polygon export, CC BY 4.0)
  * Roboflow  "Potholes and Roads Instance Segmentation" (pothole=0, road=clean negative)
  * Hugging Face "keremberke/pothole-segmentation" (COCO polygons -> class 0, CC BY 4.0)
  * DeepCrack (binary PNG masks -> polygons)
  * CRACK500  (binary PNG masks -> polygons)

What this script does, in order
  1. Unzips archives it finds (DeepCrack ships as dataset/DeepCrack.zip; CRACK500 is a Drive zip).
  2. Reads every source and converts everything to YOLOv8-seg polygon labels with the 2 classes.
  3. SPLITS FIRST (70/20/10), before training / augmentation, with a *group-aware* split:
       - all tiles cut from the same photo stay in the SAME split  (DeepCrack: 537 tiles = only 159 photos),
       - Roboflow augmented copies of one photo ("img_jpg.rf.<hash>.jpg") are collapsed to one image,
     so no near-duplicate of a test image can ever be seen in training.
     The split is done separately for every source, so train/valid/test each contain every dataset.
  4. Writes data.yaml, split_manifest.csv and dataset_stats.json (evidence for the report).

It fails loudly (instead of silently producing an empty class) if a class has zero images.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

CLASS_NAMES = ["pothole", "crack"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MASK_DIR_TOKENS = {"lab", "labs", "label", "labels", "mask", "masks", "gt", "gts", "groundtruth",
                   "annot", "annotation", "annotations", "seg", "segmentation"}
SPLIT_PREFIXES = (("train", "train"), ("val", "valid"), ("test", "test"))


@dataclass
class Sample:
    image: Path
    lines: list          # YOLO-seg label lines ("cls x1 y1 x2 y2 ...")
    source: str          # roboflow / deepcrack / crack500
    group: str           # leakage group: members must never be split apart


# --------------------------------------------------------------------------------------------
# zip handling
# --------------------------------------------------------------------------------------------
def prepare_root(path: Path, only: str | None = None) -> Path:
    """Return a directory to search. Extracts .zip files (also nested ones) next to themselves.

    `only`: for big bundles (the CRACK500 Drive zip holds several datasets) extract just the
    members whose path contains this word, if there are any.
    """
    path = Path(path)
    if path.is_file() and path.suffix.lower() == ".zip":
        dest = path.parent / f"{path.stem}_extracted"
        _extract(path, dest, only)
        path = dest
    if not path.exists():
        print(f"  [warn] {path} does not exist")
        return path
    for _ in range(3):                                   # handle zip-inside-zip
        todo = [z for z in path.rglob("*.zip") if not (z.parent / f"{z.stem}_extracted").exists()]
        if not todo:
            break
        for z in todo:
            _extract(z, z.parent / f"{z.stem}_extracted", only)
    return path


def _extract(zip_path: Path, dest: Path, only: str | None) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(zip_path) as zf:
            names = zf.namelist()
            members = names
            if only and only.lower() not in zip_path.stem.lower():
                members = [n for n in names if only.lower() in n.lower()] or names
            print(f"  unzip {zip_path.name}: {len(members)}/{len(names)} files -> {dest}")
            zf.extractall(dest, members)
    except zipfile.BadZipFile:
        print(f"  [warn] {zip_path} is not a valid zip (interrupted download?)")


# --------------------------------------------------------------------------------------------
# Roboflow (already polygons)
# --------------------------------------------------------------------------------------------
def _map_class(name: str, all_names: list | None = None):
    n = name.lower().strip()
    if "pothole" in n:
        return 0
    if "crack" in n:
        return 1
    # Some Roboflow pothole+road exports label pothole class literally as "0"
    if n == "0" and all_names and any("road" in str(x).lower() for x in all_names):
        return 0
    return None          # e.g. "road" from the pothole+road dataset is dropped


def _parse_yolo_seg(text: str, cmap: dict, stats: Counter) -> tuple[list, bool]:
    """Parse polygon lines. Returns (valid_lines, had_dropped_other_class_only)."""
    out = []
    saw_box_only = False
    saw_dropped_class = False
    for ln in text.splitlines():
        t = ln.split()
        if not t:
            continue
        if len(t) < 7 or len(t) % 2 == 0:               # 5 numbers = box only, or malformed
            stats["roboflow_box_only_or_bad_lines"] += 1
            saw_box_only = True
            continue
        tgt = cmap.get(int(float(t[0])))
        if tgt is None:
            stats["roboflow_dropped_other_class_lines"] += 1
            saw_dropped_class = True
            continue
        coords = np.clip(np.array(t[1:], dtype=float), 0.0, 1.0)
        out.append(f"{tgt} " + " ".join(f"{v:.6f}" for v in coords))
    return out, (not out and saw_dropped_class and not saw_box_only)


def _roboflow_group(stem: str) -> str:
    base = stem.split(".rf.")[0]                          # img_jpg.rf.<hash>  ->  img_jpg
    return re.sub(r"_(jpg|jpeg|png)$", "", base, flags=re.I)


def load_roboflow(
    root: Path, rng: random.Random, stats: Counter, keep_dupes: bool, max_negatives: int = 150
) -> list:
    bases = sorted({p.parent for p in root.rglob("data.yaml")}) or [root]
    samples = []
    negatives = []
    for base in bases:
        names = []
        if (base / "data.yaml").exists():
            n = yaml.safe_load((base / "data.yaml").read_text()).get("names", [])
            names = [n[k] for k in sorted(n)] if isinstance(n, dict) else list(n)
        cmap = {i: _map_class(str(n), names) for i, n in enumerate(names)} if names else {0: 0}
        print(f"  Roboflow classes in {base.name}: " +
              ", ".join(f"{n!r}->{CLASS_NAMES[cmap[i]] if cmap[i] is not None else 'DROP'}" for i, n in enumerate(names)))
        for split in ("train", "valid", "val", "test"):
            img_dir, lbl_dir = base / split / "images", base / split / "labels"
            if not img_dir.exists():
                continue
            for img in sorted(img_dir.iterdir()):
                if img.suffix.lower() not in IMG_EXT:
                    continue
                lbl = lbl_dir / f"{img.stem}.txt"
                if not lbl.exists():
                    stats["roboflow_no_label_file"] += 1
                    continue
                raw = lbl.read_text()
                lines, is_clean_other_class = _parse_yolo_seg(raw, cmap, stats)
                if not lines:
                    if is_clean_other_class and max_negatives > 0:
                        # Clean road-only image (e.g. 'road' dropped, no box-only potholes) -> background negative
                        negatives.append(Sample(img, [], "roboflow_neg", f"roboflow_neg:{_roboflow_group(img.stem)}"))
                    continue
                samples.append(Sample(img, lines, "roboflow", f"roboflow:{_roboflow_group(img.stem)}"))

    if not keep_dupes:                                    # collapse Roboflow augmentation copies
        by_group = defaultdict(list)
        for s in samples:
            by_group[s.group].append(s)
        kept = [rng.choice(sorted(g, key=lambda s: s.image.name)) for _, g in sorted(by_group.items())]
        stats["roboflow_augmented_duplicates_removed"] = len(samples) - len(kept)
        samples = kept
    if negatives and max_negatives > 0:
        by_neg = defaultdict(list)
        for s in negatives:
            by_neg[s.group].append(s)
        neg_kept = [rng.choice(sorted(g, key=lambda s: s.image.name)) for _, g in sorted(by_neg.items())]
        rng.shuffle(neg_kept)
        neg_kept = neg_kept[:max_negatives]
        stats["clean_road_negatives_kept"] = len(neg_kept)
        samples.extend(neg_kept)
    return samples


def load_coco_potholes(root: Path, stats: Counter) -> list:
    """Load COCO-format pothole segmentation JSON(s) (e.g. HF keremberke/pothole-segmentation)."""
    if not root or not root.exists():
        return []
    samples = []
    for json_path in sorted(root.rglob("*.json")):
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "images" not in data or "annotations" not in data:
            continue
        id_to_img = {im["id"]: im for im in data["images"]}
        cat_map = {c["id"]: _map_class(c.get("name", "pothole")) for c in data.get("categories", [])}
        anns_by_img = defaultdict(list)
        for ann in data["annotations"]:
            cls_id = cat_map.get(ann.get("category_id"), 0)
            if cls_id is None:
                continue
            segs = ann.get("segmentation")
            if not isinstance(segs, list):
                continue
            im = id_to_img.get(ann["image_id"])
            if not im:
                continue
            w, h = float(im["width"]), float(im["height"])
            for poly in segs:
                if not isinstance(poly, list) or len(poly) < 6:
                    continue
                pts = np.array(poly, dtype=float).reshape(-1, 2)
                pts[:, 0] = np.clip(pts[:, 0] / w, 0.0, 1.0)
                pts[:, 1] = np.clip(pts[:, 1] / h, 0.0, 1.0)
                anns_by_img[ann["image_id"]].append(
                    f"{cls_id} " + " ".join(f"{v:.6f}" for v in pts.ravel())
                )
        for img_id, im in sorted(id_to_img.items()):
            lines = anns_by_img.get(img_id, [])
            if not lines:
                continue
            img_path = json_path.parent / im["file_name"]
            if not img_path.is_file():
                matches = list(root.rglob(Path(im["file_name"]).name))
                if not matches:
                    continue
                img_path = matches[0]
            samples.append(Sample(img_path, lines, "hf_pothole", f"hf_pothole:{img_path.stem}"))
    stats["hf_pothole_images"] = len(samples)
    return samples


# --------------------------------------------------------------------------------------------
# crack datasets: image + binary mask  ->  polygons
# --------------------------------------------------------------------------------------------
def _tokens(part: str) -> list:
    return [t for t in re.split(r"[^a-z0-9]+", part.lower()) if t]


def _is_mask_dir(rel_parts) -> bool:
    for part in rel_parts:
        for t in _tokens(part):
            if t in MASK_DIR_TOKENS or t.endswith(("lab", "mask", "masks")):
                return True
    return False


def _split_token(rel_parts) -> str:
    for part in rel_parts:
        for t in _tokens(part):
            for prefix, name in SPLIT_PREFIXES:
                if t.startswith(prefix):
                    return name
    return ""


def find_pairs(root: Path) -> list:
    """Find (image, mask) pairs. Handles
         DeepCrack : train_img/x.jpg + train_lab/x.png
         CRACK500  : traindata/x.jpg + traindata/x.png   (mask next to image)
         generic   : images/ + masks/ (or gt/, labels/ ...)
    """
    files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT]
    masks, images = {}, []
    for p in files:
        rel = p.relative_to(root).parts[:-1]
        if _is_mask_dir(rel):
            masks[(_split_token(rel), p.stem)] = p
        else:
            images.append(p)
    pairs = []
    for p in images:
        rel = p.relative_to(root).parts[:-1]
        m = masks.get((_split_token(rel), p.stem))
        if m is None and p.suffix.lower() in {".jpg", ".jpeg"}:
            for ext in (".png", ".PNG"):
                if p.with_suffix(ext).exists():
                    m = p.with_suffix(ext)
                    break
        if m is not None:
            pairs.append((p, m))
    mask_files = {m for _, m in pairs}
    return [(i, m) for i, m in pairs if i not in mask_files]   # a .png that is a mask is not an image


def mask_to_polygons(mask: np.ndarray, class_id: int, dilate_px: int, min_len_frac: float,
                     merge_frac: float) -> list:
    """Binary mask -> list of normalised YOLO polygon lines.

    Cracks are 1-5 px wide, so a raw contour has ~zero area. We (a) close tiny gaps so one crack is one
    instance, (b) dilate a little so the polygon has real area, (c) drop specks shorter than min_len.
    """
    h, w = mask.shape
    binary = (mask > (127 if mask.max() > 1 else 0)).astype(np.uint8)
    if not binary.any() or binary.mean() > 0.4:           # empty or inverted / garbage mask
        return []
    s = max(h, w)
    gap = max(3, int(round(merge_frac * s)) | 1)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap, gap)))
    if dilate_px > 1:
        binary = cv2.dilate(binary, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px)))
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_len = max(12.0, min_len_frac * s)
    lines = []
    for c in contours:
        _, _, bw, bh = cv2.boundingRect(c)
        if max(bw, bh) < min_len:
            continue
        poly = cv2.approxPolyDP(c, max(0.5, 0.001 * cv2.arcLength(c, True)), True).reshape(-1, 2)
        if len(poly) < 3:
            continue
        xy = np.clip(poly / np.array([w, h], dtype=float), 0.0, 1.0)
        lines.append(f"{class_id} " + " ".join(f"{v:.6f}" for v in xy.ravel()))
    return lines


def crack_group(stem: str) -> str:
    m = re.match(r"^(\d{8}_\d{6})", stem)                 # CRACK500: yyyymmdd_hhmmss_<tile>
    if m:
        return m.group(1)
    return re.sub(r"-\d+$", "", stem)                     # DeepCrack: <photo>-<tile>


def load_cracks(root: Path, source: str, args, stats: Counter) -> list:
    pairs = find_pairs(root)
    print(f"  {source}: found {len(pairs)} image/mask pairs under {root}")
    samples = []
    for img, msk in pairs:
        m = cv2.imread(str(msk), cv2.IMREAD_GRAYSCALE)
        if m is None:
            stats[f"{source}_unreadable_mask"] += 1
            continue
        with Image.open(img) as im:
            iw, ih = im.size
        if abs(iw / ih - m.shape[1] / m.shape[0]) > 0.02:
            stats[f"{source}_image_mask_shape_mismatch"] += 1
            continue
        lines = mask_to_polygons(m, 1, args.crack_dilate, args.crack_min_len, args.crack_merge_gap)
        if not lines:
            stats[f"{source}_no_valid_polygon"] += 1
            continue
        samples.append(Sample(img, lines, source, f"{source}:{crack_group(img.stem)}"))
    return samples


# --------------------------------------------------------------------------------------------
# balancing + split
# --------------------------------------------------------------------------------------------
def cap_by_group(samples: list, cap: int, rng: random.Random) -> list:
    if len(samples) <= cap:
        return samples
    groups = defaultdict(list)
    for s in samples:
        groups[s.group].append(s)
    keys = sorted(groups)
    rng.shuffle(keys)
    kept = []
    for k in keys:
        if len(kept) + len(groups[k]) <= cap:
            kept += groups[k]
    return kept


def group_split(samples: list, ratios, rng: random.Random) -> dict:
    groups = defaultdict(list)
    for s in samples:
        groups[s.group].append(s)
    keys = sorted(groups)
    rng.shuffle(keys)
    n = len(samples)
    t_train, t_val = ratios[0] * n, (ratios[0] + ratios[1]) * n
    out = {"train": [], "valid": [], "test": []}
    seen = 0
    for k in keys:
        name = "train" if seen < t_train else "valid" if seen < t_val else "test"
        out[name] += groups[k]
        seen += len(groups[k])
    if n >= 3 and not out["test"] and len(keys) >= 3:     # never leave test empty
        out["test"] += groups[keys[-1]]
        out["train"] = [s for s in out["train"] if s.group != keys[-1]]
        out["valid"] = [s for s in out["valid"] if s.group != keys[-1]]
    return out


# --------------------------------------------------------------------------------------------
# output
# --------------------------------------------------------------------------------------------
def write_dataset(splits: dict, out_dir: Path) -> list:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    manifest = []
    for split, items in splits.items():
        (out_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (out_dir / split / "labels").mkdir(parents=True, exist_ok=True)
        for i, s in enumerate(sorted(items, key=lambda s: (s.source, s.image.name))):
            stem = f"{s.source}_{i:05d}"
            dst = out_dir / split / "images" / f"{stem}{s.image.suffix.lower()}"
            shutil.copy2(s.image, dst)
            (out_dir / split / "labels" / f"{stem}.txt").write_text("".join(l + "\n" for l in s.lines))
            manifest.append({"split": split, "file": dst.name, "source": s.source, "group": s.group,
                             "original": s.image.name, "pothole_inst": sum(l.startswith("0 ") for l in s.lines),
                             "crack_inst": sum(l.startswith("1 ") for l in s.lines)})
    (out_dir / "data.yaml").write_text(yaml.safe_dump({
        "path": out_dir.resolve().as_posix(), "train": "train/images", "val": "valid/images",
        "test": "test/images", "nc": 2, "names": {0: "pothole", 1: "crack"}}, sort_keys=False))
    with open(out_dir / "split_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
        w.writeheader()
        w.writerows(manifest)
    return manifest


def summarise(manifest: list, stats: Counter, out_dir: Path) -> dict:
    summary = {"images": {}, "instances": {}, "images_with_class": {}, "by_source": {}, "notes": dict(stats)}
    for split in ("train", "valid", "test"):
        rows = [r for r in manifest if r["split"] == split]
        summary["images"][split] = len(rows)
        summary["instances"][split] = {"pothole": sum(r["pothole_inst"] for r in rows),
                                       "crack": sum(r["crack_inst"] for r in rows)}
        summary["images_with_class"][split] = {"pothole": sum(r["pothole_inst"] > 0 for r in rows),
                                               "crack": sum(r["crack_inst"] > 0 for r in rows),
                                               "background": sum(r["pothole_inst"] + r["crack_inst"] == 0 for r in rows)}
        summary["by_source"][split] = dict(Counter(r["source"] for r in rows))
    (out_dir / "dataset_stats.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roboflow-dir", type=Path, nargs="+", required=True, help="extracted Roboflow YOLOv8 export(s)")
    ap.add_argument("--hf-potholes-dir", type=Path, default=None, help="optional COCO-format pothole folder (HF)")
    ap.add_argument("--deepcrack-dir", type=Path, help="DeepCrack folder (or DeepCrack.zip)")
    ap.add_argument("--crack500-dir", type=Path, help="folder (or zip) containing CRACK500")
    ap.add_argument("--out-dir", type=Path, default=Path("datasets/road_damage_seg"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratios", type=float, nargs=3, default=(0.7, 0.2, 0.1), metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--crack-ratio", type=float, default=2.0,
                    help="max crack images = ratio x pothole images (0 = no cap). Stops cracks dominating.")
    ap.add_argument("--max-road-negatives", type=int, default=150,
                    help="max clean road-only background images from Roboflow to curb false positives")
    ap.add_argument("--keep-roboflow-dupes", action="store_true", help="keep Roboflow augmented copies (leaks!)")
    ap.add_argument("--crack-dilate", type=int, default=3, help="px to thicken thin crack masks")
    ap.add_argument("--crack-min-len", type=float, default=0.03, help="drop crack specks shorter than this x image size")
    ap.add_argument("--crack-merge-gap", type=float, default=0.01, help="close gaps up to this x image size")
    args = ap.parse_args()
    assert abs(sum(args.ratios) - 1) < 1e-6, "ratios must sum to 1"

    rng, stats = random.Random(args.seed), Counter()
    by_source = {}

    print("== Roboflow potholes ==")
    rf_roots = [prepare_root(d) for d in args.roboflow_dir]
    rf_all = [s for r in rf_roots for s in load_roboflow(r, rng, stats, args.keep_roboflow_dupes, args.max_road_negatives)]
    by_source["roboflow"] = [s for s in rf_all if s.source == "roboflow"]
    road_negatives = [s for s in rf_all if s.source == "roboflow_neg"]
    if args.hf_potholes_dir:
        print("== Hugging Face pothole-segmentation ==")
        hf_samples = load_coco_potholes(prepare_root(args.hf_potholes_dir), stats)
        if hf_samples:
            by_source["hf_pothole"] = hf_samples
    n_pothole_imgs = sum(
        any(l.startswith("0 ") for l in s.lines)
        for k in ("roboflow", "hf_pothole")
        for s in by_source.get(k, [])
    )

    print("== DeepCrack ==")
    if args.deepcrack_dir:
        by_source["deepcrack"] = load_cracks(prepare_root(args.deepcrack_dir), "deepcrack", args, stats)
    print("== CRACK500 ==")
    if args.crack500_dir:
        root = prepare_root(args.crack500_dir, only="crack500")
        sub = [d for d in root.rglob("*") if d.is_dir() and "crack500" in d.name.lower()]
        if sub:
            root = min(sub, key=lambda d: len(d.parts))      # shallowest folder named *crack500*
        else:
            print("  [warn] no folder named *crack500* found - using EVERY image/mask pair under "
                  f"{root}. Check the count below (CRACK500 has ~3,368 patches).")
        by_source["crack500"] = load_cracks(root, "crack500", args, stats)

    # balance cracks vs potholes (sampling whole photo-groups, so groups are never broken up)
    crack_sources = [k for k in by_source if k not in {"roboflow", "hf_pothole"}]
    n_crack = sum(len(by_source[k]) for k in crack_sources)
    if args.crack_ratio > 0 and n_pothole_imgs and n_crack > args.crack_ratio * n_pothole_imgs:
        cap = int(args.crack_ratio * n_pothole_imgs)
        pooled = [s for k in crack_sources for s in by_source[k]]
        kept = cap_by_group(pooled, cap, rng)
        print(f"  balancing: {n_crack} crack images -> {len(kept)} (cap {args.crack_ratio} x {n_pothole_imgs} pothole images)")
        for k in crack_sources:
            by_source[k] = [s for s in kept if s.source == k]

    print("\n== Images per source (after cleaning) ==")
    for k, v in by_source.items():
        print(f"  {k:10s} images={len(v):5d}  photo-groups={len({s.group for s in v})}")
    n_pothole = sum(any(l.startswith('0 ') for l in s.lines) for v in by_source.values() for s in v)
    n_crack = sum(any(l.startswith('1 ') for l in s.lines) for v in by_source.values() for s in v)
    if n_pothole == 0 or n_crack == 0:
        print(f"\n[ERROR] pothole images={n_pothole}, crack images={n_crack}. Both classes are required.\n"
              "  - crack = 0 usually means DeepCrack/CRACK500 were not downloaded/extracted (the CRACK500 GitHub\n"
              "    repo contains NO images - get the data from the Google Drive link in its README).\n"
              "  - pothole = 0 means the Roboflow export has no polygon labels (export the *segmentation* YOLOv8 format).")
        sys.exit(2)

    # SPLIT FIRST, per source, group-aware
    splits = {"train": [], "valid": [], "test": []}
    for k, v in by_source.items():
        part = group_split(v, args.ratios, rng)
        for name in splits:
            splits[name] += part[name]
    if road_negatives:
        # Keep clean road-only negatives in train split only to teach background rejection without skewing val/test
        splits["train"].extend(road_negatives)
    for a in splits:                                      # leakage guard
        for b in splits:
            if a < b:
                shared = {s.group for s in splits[a]} & {s.group for s in splits[b]}
                assert not shared, f"LEAK: groups in both {a} and {b}: {sorted(shared)[:5]}"

    manifest = write_dataset(splits, args.out_dir)
    summary = summarise(manifest, stats, args.out_dir)

    print("\n== Final split (no photo-group appears in two splits) ==")
    print(f"{'split':6s} {'images':>7s} {'pothole img':>12s} {'crack img':>10s} {'bg':>4s} {'pothole inst':>13s} {'crack inst':>11s}")
    for sp in ("train", "valid", "test"):
        c, i = summary["images_with_class"][sp], summary["instances"][sp]
        print(f"{sp:6s} {summary['images'][sp]:7d} {c['pothole']:12d} {c['crack']:10d} {c['background']:4d} {i['pothole']:13d} {i['crack']:11d}")
        if c["pothole"] == 0 or c["crack"] == 0:
            print(f"  [WARN] '{sp}' split is missing a class - per-class metrics will be undefined for it.")
    if stats:
        print("\nNotes:", dict(stats))
    print(f"\nSaved {args.out_dir / 'data.yaml'}")


if __name__ == "__main__":
    main()
