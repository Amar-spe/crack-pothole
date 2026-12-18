"""Input validation, image decoding guards, rate limiting, and admin auth."""

from __future__ import annotations

import hmac
import io
import time
from collections import defaultdict, deque

import cv2
import numpy as np
from fastapi import HTTPException, Request
from PIL import Image, ImageOps

ALLOWED_MIME_TYPES = {"image/jpeg", "image/jpg", "image/png"}


def validate_and_decode_image(
    raw_bytes: bytes,
    content_type: str | None,
    max_bytes: int,
    max_dim: int,
) -> tuple[np.ndarray, bytes, int, int]:
    """Validate upload size, MIME/magic bytes, decode safely, and cap max dimension."""
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty image upload")
    if len(raw_bytes) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds max upload size ({max_bytes // (1024 * 1024)} MB)",
        )
    if content_type and content_type.lower().split(";")[0].strip() not in ALLOWED_MIME_TYPES:
        raise HTTPException(status_code=415, detail="Only JPEG and PNG images are supported")

    is_jpeg = raw_bytes.startswith(b"\xff\xd8\xff")
    is_png = raw_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    if not (is_jpeg or is_png):
        raise HTTPException(status_code=415, detail="Invalid image header; expected JPEG or PNG")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im.verify()
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            if max(im.size) > max_dim:
                im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            rgb = np.array(im)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=85, optimize=True)
            normalized_jpeg = buf.getvalue()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Corrupted or unreadable image file") from exc

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    return bgr, normalized_jpeg, w, h


class SlidingWindowRateLimiter:
    """In-memory sliding-window rate limiter keyed by client IP."""

    def __init__(self, max_per_minute: int) -> None:
        self.max_per_minute = max_per_minute
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, request: Request) -> None:
        if self.max_per_minute <= 0:
            return
        client_ip = request.client.host if request.client else "unknown"
        now = time.monotonic()
        bucket = self._hits[client_ip]
        while bucket and now - bucket[0] > 60.0:
            bucket.popleft()
        if len(bucket) >= self.max_per_minute:
            raise HTTPException(status_code=429, detail="Rate limit exceeded; retry shortly")
        bucket.append(now)


def require_admin_token(provided: str | None, expected: str | None) -> None:
    """Verify admin bearer/header token for destructive endpoints."""
    if not expected:
        raise HTTPException(status_code=403, detail="Admin endpoints disabled (ADMIN_TOKEN unset)")
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Invalid admin token")
