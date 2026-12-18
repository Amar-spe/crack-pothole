"""Tests for Roboflow road-negative retention and COCO pothole loading in prepare_dataset."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

from scripts.prepare_dataset import load_coco_potholes, load_roboflow


def test_load_roboflow_keeps_clean_road_negatives(tmp_path: Path) -> None:
    rf = tmp_path / "rf_pothole_road"
    (rf / "train" / "images").mkdir(parents=True)
    (rf / "train" / "labels").mkdir(parents=True)
    (rf / "data.yaml").write_text("names: ['pothole', 'road']\n", encoding="utf-8")

    # One pothole+road image, one clean road-only image
    (rf / "train" / "images" / "a_jpg.rf.111.jpg").write_bytes(b"img")
    (rf / "train" / "labels" / "a_jpg.rf.111.txt").write_text(
        "0 0.1 0.1 0.2 0.1 0.2 0.2\n1 0.0 0.5 1.0 0.5 1.0 1.0\n",
        encoding="utf-8",
    )
    (rf / "train" / "images" / "clean_jpg.rf.222.jpg").write_bytes(b"img")
    (rf / "train" / "labels" / "clean_jpg.rf.222.txt").write_text(
        "1 0.0 0.5 1.0 0.5 1.0 1.0\n",
        encoding="utf-8",
    )
    # Box-only pothole image must NOT be treated as a negative background
    (rf / "train" / "images" / "boxonly_jpg.rf.333.jpg").write_bytes(b"img")
    (rf / "train" / "labels" / "boxonly_jpg.rf.333.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n",
        encoding="utf-8",
    )

    stats = Counter()
    samples = load_roboflow(rf, random.Random(42), stats, keep_dupes=False, max_negatives=10)
    pos = [s for s in samples if s.source == "roboflow"]
    neg = [s for s in samples if s.source == "roboflow_neg"]
    assert len(pos) == 1
    assert len(pos[0].lines) == 1 and pos[0].lines[0].startswith("0 ")
    assert len(neg) == 1
    assert neg[0].image.name == "clean_jpg.rf.222.jpg"
    assert neg[0].lines == []


def test_load_coco_potholes_converts_polygons(tmp_path: Path) -> None:
    hf = tmp_path / "hf_potholes"
    hf.mkdir()
    (hf / "p1.jpg").write_bytes(b"img")
    coco = {
        "images": [{"id": 1, "file_name": "p1.jpg", "width": 100, "height": 200}],
        "categories": [{"id": 1, "name": "pothole"}],
        "annotations": [
            {"id": 10, "image_id": 1, "category_id": 1, "segmentation": [[10, 20, 50, 20, 50, 100]]}
        ],
    }
    (hf / "annotations.json").write_text(json.dumps(coco), encoding="utf-8")
    stats = Counter()
    samples = load_coco_potholes(hf, stats)
    assert len(samples) == 1
    assert samples[0].source == "hf_pothole"
    assert samples[0].lines[0].startswith("0 0.100000 0.100000")


def test_load_roboflow_maps_numeric_zero_when_road_present(tmp_path: Path) -> None:
    rf = tmp_path / "rf_zero_road"
    (rf / "train" / "images").mkdir(parents=True)
    (rf / "train" / "labels").mkdir(parents=True)
    (rf / "data.yaml").write_text("names: ['0', 'road']\n", encoding="utf-8")

    (rf / "train" / "images" / "pothole_img.jpg").write_bytes(b"img")
    (rf / "train" / "labels" / "pothole_img.txt").write_text(
        "0 0.1 0.1 0.2 0.1 0.2 0.2\n1 0.0 0.5 1.0 0.5 1.0 1.0\n",
        encoding="utf-8",
    )
    (rf / "train" / "images" / "clean_img.jpg").write_bytes(b"img")
    (rf / "train" / "labels" / "clean_img.txt").write_text(
        "1 0.0 0.5 1.0 0.5 1.0 1.0\n",
        encoding="utf-8",
    )

    stats = Counter()
    samples = load_roboflow(rf, random.Random(42), stats, keep_dupes=False, max_negatives=10)
    pos = [s for s in samples if s.source == "roboflow"]
    neg = [s for s in samples if s.source == "roboflow_neg"]
    assert len(pos) == 1
    assert len(neg) == 1
    assert neg[0].image.name == "clean_img.jpg"
