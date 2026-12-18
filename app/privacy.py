"""Privacy protection: blur faces and license plates on stored report photos."""

from __future__ import annotations

import functools
import io
import logging
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger("beram.privacy")

CASCADE_FILES = (
    ("face_frontal", "haarcascade_frontalface_default.xml", 1.1, 4, (24, 24)),
    ("face_profile", "haarcascade_profileface.xml", 1.1, 4, (24, 24)),
    ("license_plate", "haarcascade_russian_plate_number.xml", 1.1, 4, (40, 14)),
)


@functools.lru_cache(maxsize=8)
def _load_cascade(filename: str) -> cv2.CascadeClassifier | None:
    """Load an OpenCV Haar cascade XML once, returning None if unavailable."""
    base = Path(getattr(cv2.data, "haarcascades", ""))
    path = base / filename
    if not path.is_file():
        logger.warning("Haar cascade missing: %s", path)
        return None
    clf = cv2.CascadeClassifier(str(path))
    if clf.empty():
        logger.warning("Failed to load Haar cascade: %s", path)
        return None
    return clf


def detect_sensitive_boxes(bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Detect candidate face and license-plate bounding boxes (x, y, w, h)."""
    if bgr is None or bgr.size == 0:
        return []
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    boxes: list[tuple[int, int, int, int]] = []
    for _label, xml_name, scale_factor, min_neighbors, min_size in CASCADE_FILES:
        clf = _load_cascade(xml_name)
        if clf is None:
            continue
        found = clf.detectMultiScale(
            gray,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=min_size,
        )
        if len(found) > 0:
            for x, y, w, h in found:
                boxes.append((int(x), int(y), int(w), int(h)))
    return boxes


def blur_sensitive_regions_bgr(bgr: np.ndarray, enabled: bool = True) -> tuple[np.ndarray, int]:
    """Apply strong Gaussian blur to detected face/plate ROIs on a BGR image."""
    if not enabled or bgr is None or bgr.size == 0:
        return bgr, 0
    boxes = detect_sensitive_boxes(bgr)
    if not boxes:
        return bgr, 0

    out = bgr.copy()
    ih, iw = out.shape[:2]
    blurred = 0
    for x, y, w, h in boxes:
        pad_x = max(4, int(w * 0.1))
        pad_y = max(4, int(h * 0.1))
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(iw, x + w + pad_x)
        y2 = min(ih, y + h + pad_y)
        if x2 <= x1 or y2 <= y1:
            continue
        roi = out[y1:y2, x1:x2]
        k = max(23, (min(x2 - x1, y2 - y1) // 2) | 1)
        out[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
        blurred += 1
    return out, blurred


def privacy_blur_jpeg(
    bgr: np.ndarray,
    fallback_jpeg: bytes,
    enabled: bool = True,
    quality: int = 85,
) -> tuple[bytes, int]:
    """Blur sensitive regions and re-encode JPEG only when at least one region matched."""
    if not enabled:
        return fallback_jpeg, 0
    try:
        out_bgr, count = blur_sensitive_regions_bgr(bgr, enabled=True)
    except Exception as exc:  # pragma: no cover - defensive guard for runtime resilience
        logger.warning("Privacy blur skipped due to error: %s", exc)
        return fallback_jpeg, 0
    if count == 0:
        return fallback_jpeg, 0
    rgb = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue(), count
