# Datasets & Split Strategy

## 1. Selected Datasets & Licences
| Dataset | Source | Class Mapped | Licence | Notes |
|---|---|---|---|---|
| **Potholes Detection Segmentation** (`project-uyrxf`) | Roboflow Universe | `0: pothole` | **CC BY 4.0** | YOLOv8 polygon masks; augmented copies collapsed per base image group before splitting. |
| **Potholes & Roads Instance Segmentation** | Roboflow Universe | `0: pothole`, `road` -> clean bg | **CC BY 4.0** | Diverse pothole polygons (mapping `'0' -> pothole`) plus `46` clean-road negatives (`train` only). |
| **pothole-segmentation** (`keremberke`) | Hugging Face Hub | `0: pothole` | **MIT / CC BY 4.0** | COCO-format pothole segmentation polygons (`89` images). |
| **DeepCrack** (Liu et al., *Neurocomputing* 2019) | `github.com/yhlleo/DeepCrack` | `1: crack` | **Non-commercial research & educational use only** | 537 pavement crack tiles originating from 159 base photos (`dataset/DeepCrack.zip`). |
| **CRACK500** (Yang et al., *IEEE T-ITS* 2019) | `github.com/fyangneil/pavement-crack-detection` (Google Drive bundle) | `1: crack` | **No licence stated by authors** (academic citation required) | Real asphalt road crack patches; GitHub repo holds code only, images fetched from authors' Drive link. |

## 2. Why These Datasets & How They Were Combined
- **Why mix Roboflow + DeepCrack + CRACK500:** No single assignment dataset contains well-annotated segmentation masks for both `pothole` and `crack`. Roboflow *Potholes Detection Segmentation* provides polygon-ready street-level potholes, while *DeepCrack* and *CRACK500* provide pixel-accurate asphalt crack masks.
- **Class Mapping:** All Roboflow `pothole` polygons map to `0`; any bounding-box-only or non-target labels are dropped. All DeepCrack and CRACK500 binary PNG masks are converted to YOLO polygon lines (`1: crack`) via `scripts/prepare_dataset.py`.
- **Thin Crack Mask-to-Polygon Conversion:** Raw cracks are 1–5 px wide. `mask_to_polygons()` closes tiny gaps (`--crack-merge-gap 0.01`), dilates by `3 px` (`--crack-dilate 3`) so polygons have non-zero area, and drops specks shorter than `3%` of image size (`--crack-min-len 0.03`). Visually verified on 8 random training images (`training/label_check.jpg`).
- **Class Balancing (`--crack-ratio 2.0`):** Capped total crack images at `2x` the unique pothole image count (sampling whole photo groups) so cracks do not overwhelm pothole gradients.

## 3. Group-Aware 70 / 20 / 10 Split (Preventing Data Leakage)
Splitting happens **first** in `scripts/prepare_dataset.py`, per source, *before* any augmentation:
- **Roboflow:** Collapsed `480` Roboflow pre-augmented copies (`.rf.<hash>`) down to 1 image per base photo (`roboflow:<stem>`), preventing train/test leakage.
- **DeepCrack & CRACK500:** Grouped tiles cut from the same source photo (`DeepCrack: <photo>-<tile>`, `CRACK500: yyyymmdd_hhmmss_<tile>`) so tiles from one road photo never appear in both train and test.

### Observed Split Counts (`training/dataset_stats.json`)
| Split | Total Images | Pothole Img | Crack Img | Clean Road BG | Pothole Inst. | Crack Inst. | RF / HF / DeepCrack / CRACK500 |
|---|---:|---:|---:|---:|---:|---:|---|
| **Train (70%)** | 3607 | 1185 | 2376 | 46 | 2572 | 4185 | 1122 / 63 / 319 / 2057 (+46 bg) |
| **Valid (20%)** | 1017 | 338 | 679 | 0 | 838 | 1275 | 320 / 18 / 96 / 583 |
| **Test (10%)** | 495 | 168 | 327 | 0 | 364 | 535 | 160 / 8 / 36 / 291 |

## 4. Known Dataset Limitations
1. **Single-class annotation per image:** Pothole photos may contain unlabeled hairline cracks, and crack tiles contain no potholes.
2. **Domain gap:** DeepCrack/CRACK500 contain close-up top-down pavement crops, whereas phone walking footage is angled forward/downward. Real-road walk recall/precision will be lower than test-set mAP—documented honestly in `docs/FIELD_TEST.md`.
