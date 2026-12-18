"""Lightweight YOLOv8-seg ONNX Runtime inference and mask post-processing (no torch)."""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

logger = logging.getLogger("app.inference")


@dataclass(frozen=True)
class LetterboxInfo:
    """Parameters describing how an input image was letterboxed to square imgsz."""

    imgsz: int
    orig_w: int
    orig_h: int
    new_w: int
    new_h: int
    scale: float
    pad_left: int
    pad_top: int


def letterbox(bgr: np.ndarray, imgsz: int) -> tuple[np.ndarray, LetterboxInfo]:
    """Resize and pad an image to (imgsz, imgsz) matching Ultralytics letterbox."""
    orig_h, orig_w = bgr.shape[:2]
    scale = min(imgsz / orig_w, imgsz / orig_h)
    new_w = int(round(orig_w * scale))
    new_h = int(round(orig_h * scale))

    dw = (imgsz - new_w) / 2.0
    dh = (imgsz - new_h) / 2.0
    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))

    if (orig_w, orig_h) != (new_w, new_h):
        resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = bgr

    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    if padded.shape[:2] != (imgsz, imgsz):
        padded = cv2.resize(padded, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)

    info = LetterboxInfo(
        imgsz=imgsz,
        orig_w=orig_w,
        orig_h=orig_h,
        new_w=new_w,
        new_h=new_h,
        scale=scale,
        pad_left=left,
        pad_top=top,
    )
    return padded, info


def preprocess_bgr(bgr: np.ndarray, imgsz: int) -> tuple[np.ndarray, LetterboxInfo]:
    """Convert BGR image to float32 NCHW RGB tensor in [0, 1]."""
    padded, info = letterbox(bgr, imgsz)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
    return np.ascontiguousarray(chw[None, ...]), info


def _nms_class_aware(
    boxes_xyxy: np.ndarray, scores: np.ndarray, class_ids: np.ndarray, iou_thresh: float
) -> list[int]:
    """Greedy class-aware NMS using OpenCV or pure NumPy."""
    if len(boxes_xyxy) == 0:
        return []
    order = np.argsort(-scores)
    keep: list[int] = []
    areas = np.maximum(0.0, boxes_xyxy[:, 2] - boxes_xyxy[:, 0]) * np.maximum(
        0.0, boxes_xyxy[:, 3] - boxes_xyxy[:, 1]
    )

    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        same_cls = class_ids[rest] == class_ids[i]
        xx1 = np.maximum(boxes_xyxy[i, 0], boxes_xyxy[rest, 0])
        yy1 = np.maximum(boxes_xyxy[i, 1], boxes_xyxy[rest, 1])
        xx2 = np.minimum(boxes_xyxy[i, 2], boxes_xyxy[rest, 2])
        yy2 = np.minimum(boxes_xyxy[i, 3], boxes_xyxy[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter + 1e-6
        iou = inter / union
        suppressed = same_cls & (iou > iou_thresh)
        order = rest[~suppressed]
    return keep


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clipped = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x_clipped))


def _mask_to_polygon(mask_u8: np.ndarray, max_points: int = 40) -> list[list[float]]:
    """Extract largest exterior polygon contour in pixel coordinates."""
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    largest = max(contours, key=cv2.contourArea)
    if len(largest) < 3:
        return []
    eps = max(1.0, 0.005 * cv2.arcLength(largest, True))
    approx = cv2.approxPolyDP(largest, eps, True).reshape(-1, 2)
    if len(approx) > max_points:
        step = max(1, len(approx) // max_points)
        approx = approx[::step]
    return [[round(float(x), 1), round(float(y), 1)] for x, y in approx]


def decode_yolov8_seg(
    output0: np.ndarray,
    output1: np.ndarray,
    info: LetterboxInfo,
    class_names: tuple[str, ...] | list[str],
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.45,
    max_det: int = 50,
    include_masks: bool = True,
    min_mask_area_ratio: float = 0.0,
    max_mask_area_ratio: float = 1.0,
    per_class_conf: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Decode YOLOv8-seg ONNX outputs into detections with boxes, ratios, and polygons."""
    preds = output0[0] if output0.ndim == 3 else output0
    protos = output1[0] if output1.ndim == 4 else output1

    num_proto, proto_h, proto_w = protos.shape
    num_channels = preds.shape[0]
    num_classes = num_channels - 4 - num_proto
    if num_classes <= 0:
        raise ValueError(f"Invalid YOLOv8-seg output0 channel count: {num_channels}")

    boxes_cxcywh = preds[:4, :].T
    cls_scores = preds[4 : 4 + num_classes, :].T
    mask_coefs = preds[4 + num_classes :, :].T

    class_ids = np.argmax(cls_scores, axis=1)
    scores = cls_scores[np.arange(len(cls_scores)), class_ids]
    keep_mask = scores >= conf_thresh
    if not np.any(keep_mask):
        return []

    boxes_cxcywh = boxes_cxcywh[keep_mask]
    scores = scores[keep_mask]
    class_ids = class_ids[keep_mask]
    mask_coefs = mask_coefs[keep_mask]

    cx, cy, bw, bh = (
        boxes_cxcywh[:, 0],
        boxes_cxcywh[:, 1],
        boxes_cxcywh[:, 2],
        boxes_cxcywh[:, 3],
    )
    boxes_xyxy = np.stack([cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0], axis=1)

    keep_idx = _nms_class_aware(boxes_xyxy, scores, class_ids, iou_thresh)[:max_det]
    if not keep_idx:
        return []

    protos_flat = protos.reshape(num_proto, proto_h * proto_w)
    frame_area = float(info.orig_w * info.orig_h)
    detections: list[dict[str, Any]] = []

    for idx in keep_idx:
        bx1, by1, bx2, by2 = boxes_xyxy[idx]
        cls_id = int(class_ids[idx])
        cls_name = class_names[cls_id] if cls_id < len(class_names) else f"class_{cls_id}"
        conf = float(scores[idx])
        if per_class_conf and cls_name in per_class_conf and conf < per_class_conf[cls_name]:
            continue

        # Map box from letterboxed imgsz space back to original image pixels
        ox1 = float(np.clip((bx1 - info.pad_left) / info.scale, 0.0, info.orig_w))
        oy1 = float(np.clip((by1 - info.pad_top) / info.scale, 0.0, info.orig_h))
        ox2 = float(np.clip((bx2 - info.pad_left) / info.scale, 0.0, info.orig_w))
        oy2 = float(np.clip((by2 - info.pad_top) / info.scale, 0.0, info.orig_h))

        # Mask reconstruction: sigmoid(coef @ protos) -> upsample -> unpad -> crop to box
        raw_logits = (mask_coefs[idx] @ protos_flat).reshape(proto_h, proto_w)
        mask_proto = _sigmoid(raw_logits).astype(np.float32)
        mask_imgsz = cv2.resize(mask_proto, (info.imgsz, info.imgsz), interpolation=cv2.INTER_LINEAR)

        # Crop to the unpadded region and resize to original dimensions
        y_end = min(info.imgsz, info.pad_top + info.new_h)
        x_end = min(info.imgsz, info.pad_left + info.new_w)
        unpadded = mask_imgsz[info.pad_top : y_end, info.pad_left : x_end]
        if unpadded.size == 0:
            continue
        mask_orig = cv2.resize(unpadded, (info.orig_w, info.orig_h), interpolation=cv2.INTER_LINEAR)

        # Crop strictly inside the predicted bounding box (matching Ultralytics process_mask)
        ix1, iy1 = max(0, int(math.floor(ox1))), max(0, int(math.floor(oy1)))
        ix2, iy2 = min(info.orig_w, int(math.ceil(ox2))), min(info.orig_h, int(math.ceil(oy2)))
        binary = np.zeros((info.orig_h, info.orig_w), dtype=np.uint8)
        if ix2 > ix1 and iy2 > iy1:
            binary[iy1:iy2, ix1:ix2] = (mask_orig[iy1:iy2, ix1:ix2] > 0.5).astype(np.uint8)

        mask_pixels = int(binary.sum())
        area_ratio = mask_pixels / frame_area if frame_area > 0 else 0.0
        if area_ratio < min_mask_area_ratio or area_ratio > max_mask_area_ratio:
            continue
        polygon = _mask_to_polygon(binary) if include_masks and mask_pixels > 0 else []

        item: dict[str, Any] = {
            "class_id": cls_id,
            "class": cls_name,
            "confidence": round(conf, 4),
            "mask_area_ratio": round(area_ratio, 6),
            "bbox": [round(ox1, 1), round(oy1, 1), round(ox2, 1), round(oy2, 1)],
            "polygon": polygon,
        }
        detections.append(item)

    return detections


class OnnxSegPredictor:
    """Thread-safe wrapper around an ONNX Runtime YOLOv8-seg session."""

    def __init__(self, model_path: Path, class_names: tuple[str, ...] | list[str]) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {model_path}")
        self.model_path = model_path
        self.class_names = list(class_names)
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape
        self.imgsz = int(shape[2]) if isinstance(shape[2], int) else 416
        logger.info("Loaded ONNX model %s (imgsz=%d)", model_path.name, self.imgsz)

    def predict_bgr(
        self,
        bgr: np.ndarray,
        conf_thresh: float = 0.25,
        iou_thresh: float = 0.45,
        include_masks: bool = True,
        min_mask_area_ratio: float = 0.0,
        max_mask_area_ratio: float = 1.0,
        per_class_conf: dict[str, float] | None = None,
    ) -> tuple[list[dict[str, Any]], float]:
        """Run inference on a BGR image and return (detections, inference_ms)."""
        t0 = time.perf_counter()
        tensor, info = preprocess_bgr(bgr, self.imgsz)
        outputs = self.session.run(None, {self.input_name: tensor})
        dets = decode_yolov8_seg(
            outputs[0],
            outputs[1],
            info,
            class_names=self.class_names,
            conf_thresh=conf_thresh,
            iou_thresh=iou_thresh,
            include_masks=include_masks,
            min_mask_area_ratio=min_mask_area_ratio,
            max_mask_area_ratio=max_mask_area_ratio,
            per_class_conf=per_class_conf,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return dets, round(elapsed_ms, 2)
