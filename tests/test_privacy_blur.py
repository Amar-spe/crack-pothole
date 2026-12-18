"""Unit tests for OpenCV Haar face/plate privacy blur on stored photos."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from app.privacy import blur_sensitive_regions_bgr, detect_sensitive_boxes, privacy_blur_jpeg


FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def test_privacy_blur_modifies_faces_and_preserves_jpeg() -> None:
    img_path = FIXTURES_DIR / "img2_zidane.jpg"
    raw = img_path.read_bytes()
    bgr = cv2.imread(str(img_path))
    assert bgr is not None

    boxes = detect_sensitive_boxes(bgr)
    assert len(boxes) >= 1

    out_bgr, count = blur_sensitive_regions_bgr(bgr, enabled=True)
    assert count == len(boxes)
    x, y, w, h = boxes[0]
    assert not np.array_equal(out_bgr[y : y + h, x : x + w], bgr[y : y + h, x : x + w])

    blurred_jpeg, jcount = privacy_blur_jpeg(bgr, raw, enabled=True)
    assert jcount == len(boxes)
    assert blurred_jpeg.startswith(b"\xff\xd8\xff")
    assert blurred_jpeg != raw


def test_privacy_blur_noop_on_blank_asphalt_and_when_disabled() -> None:
    asphalt = np.full((320, 320, 3), 75, dtype=np.uint8)
    _, raw_bytes = cv2.imencode(".jpg", asphalt)
    fallback = raw_bytes.tobytes()

    res_bytes, count = privacy_blur_jpeg(asphalt, fallback, enabled=True)
    assert count == 0
    assert res_bytes == fallback

    img_path = FIXTURES_DIR / "img2_zidane.jpg"
    raw = img_path.read_bytes()
    bgr = cv2.imread(str(img_path))
    assert bgr is not None
    disabled_bytes, disabled_count = privacy_blur_jpeg(bgr, raw, enabled=False)
    assert disabled_count == 0
    assert disabled_bytes == raw
