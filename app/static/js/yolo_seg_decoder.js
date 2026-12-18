/**
 * Pure-JS YOLOv8-seg decoder (UMD: works in Browser Web Workers & Node.js tests).
 * Implements Ultralytics letterbox math, class-aware NMS, and
 * mask = sigmoid(coef @ protos) cropped to bounding box.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.YoloSegDecoder = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  function computeLetterbox(origW, origH, imgsz) {
    const scale = Math.min(imgsz / origW, imgsz / origH);
    const newW = Math.round(origW * scale);
    const newH = Math.round(origH * scale);
    const dw = (imgsz - newW) / 2.0;
    const dh = (imgsz - newH) / 2.0;
    const padLeft = Math.round(dw - 0.1);
    const padTop = Math.round(dh - 0.1);
    return { imgsz, origW, origH, newW, newH, scale, padLeft, padTop };
  }

  function sigmoid(x) {
    if (x < -60) return 0;
    if (x > 60) return 1;
    return 1.0 / (1.0 + Math.exp(-x));
  }

  function iou(a, b) {
    const xx1 = Math.max(a[0], b[0]);
    const yy1 = Math.max(a[1], b[1]);
    const xx2 = Math.min(a[2], b[2]);
    const yy2 = Math.min(a[3], b[3]);
    const w = Math.max(0, xx2 - xx1);
    const h = Math.max(0, yy2 - yy1);
    const inter = w * h;
    const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
    const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
    return inter / (areaA + areaB - inter + 1e-6);
  }

  function nmsClassAware(candidates, iouThresh, maxDet) {
    candidates.sort((a, b) => b.confidence - a.confidence);
    const kept = [];
    const suppressed = new Uint8Array(candidates.length);
    for (let i = 0; i < candidates.length; i++) {
      if (suppressed[i]) continue;
      kept.push(candidates[i]);
      if (kept.length >= maxDet) break;
      for (let j = i + 1; j < candidates.length; j++) {
        if (suppressed[j]) continue;
        if (candidates[i].classId !== candidates[j].classId) continue;
        if (iou(candidates[i].boxImgsz, candidates[j].boxImgsz) > iouThresh) {
          suppressed[j] = 1;
        }
      }
    }
    return kept;
  }

  /**
   * Reconstruct binary mask in original frame coordinates (cropped to bbox)
   * and also downsampled/aligned mask grid in letterboxed imgsz space.
   */
  function decodeYoloSeg(
    output0Data,
    output0Dims,
    output1Data,
    output1Dims,
    info,
    classNames,
    options = {}
  ) {
    const confThresh = options.confThresh ?? 0.25;
    const iouThresh = options.iouThresh ?? 0.45;
    const maxDet = options.maxDet ?? 30;
    const computeFrameMask = options.computeFrameMask ?? true;
    const minMaskAreaRatio = options.minMaskAreaRatio ?? 0.0;
    const maxMaskAreaRatio = options.maxMaskAreaRatio ?? 1.0;
    const perClassConf = options.perClassConf || null;

    const numChannels = output0Dims[1];
    const numAnchors = output0Dims[2];
    const numProto = output1Dims[1];
    const protoH = output1Dims[2];
    const protoW = output1Dims[3];
    const numClasses = numChannels - 4 - numProto;
    if (numClasses <= 0) {
      throw new Error(`Invalid output0 channels=${numChannels} numProto=${numProto}`);
    }

    const candidates = [];
    let peakScore = 0;
    let peakCls = 0;
    for (let j = 0; j < numAnchors; j++) {
      let bestCls = 0;
      let bestScore = -1;
      for (let c = 0; c < numClasses; c++) {
        const s = output0Data[(4 + c) * numAnchors + j];
        if (s > bestScore) {
          bestScore = s;
          bestCls = c;
        }
      }
      if (bestScore > peakScore) {
        peakScore = bestScore;
        peakCls = bestCls;
      }
      if (bestScore < confThresh) continue;
      const clsName = (classNames && classNames[bestCls]) || `class_${bestCls}`;
      if (perClassConf && perClassConf[clsName] != null && bestScore < perClassConf[clsName]) {
        continue;
      }

      const cx = output0Data[0 * numAnchors + j];
      const cy = output0Data[1 * numAnchors + j];
      const bw = output0Data[2 * numAnchors + j];
      const bh = output0Data[3 * numAnchors + j];

      const coef = new Float32Array(numProto);
      for (let m = 0; m < numProto; m++) {
        coef[m] = output0Data[(4 + numClasses + m) * numAnchors + j];
      }

      candidates.push({
        classId: bestCls,
        className: (classNames && classNames[bestCls]) || `class_${bestCls}`,
        confidence: bestScore,
        boxImgsz: [cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5],
        coef,
      });
    }

    if (candidates.length === 0) {
      const dets = [];
      dets.peak = {
        class: (classNames && classNames[peakCls]) || `class_${peakCls}`,
        confidence: Math.round(peakScore * 1000) / 1000,
      };
      return dets;
    }
    const kept = nmsClassAware(candidates, iouThresh, maxDet);
    const protoPlane = protoH * protoW;
    const protoScaleX = protoW / info.imgsz;
    const protoScaleY = protoH / info.imgsz;
    const frameArea = info.origW * info.origH;

    return kept.map((cand) => {
      const [bx1, by1, bx2, by2] = cand.boxImgsz;
      const ox1 = Math.max(0, Math.min(info.origW, (bx1 - info.padLeft) / info.scale));
      const oy1 = Math.max(0, Math.min(info.origH, (by1 - info.padTop) / info.scale));
      const ox2 = Math.max(0, Math.min(info.origW, (bx2 - info.padLeft) / info.scale));
      const oy2 = Math.max(0, Math.min(info.origH, (by2 - info.padTop) / info.scale));

      // Evaluate sigmoid(coef @ protos) only inside the proto bounding box for speed
      const px1 = Math.max(0, Math.floor(bx1 * protoScaleX));
      const py1 = Math.max(0, Math.floor(by1 * protoScaleY));
      const px2 = Math.min(protoW, Math.ceil(bx2 * protoScaleX));
      const py2 = Math.min(protoH, Math.ceil(by2 * protoScaleY));

      // Store cropped proto probability grid (fast to send back to main thread or compute ratio)
      const protoCropW = Math.max(0, px2 - px1);
      const protoCropH = Math.max(0, py2 - py1);
      const protoProb = new Float32Array(protoH * protoW);

      for (let py = py1; py < py2; py++) {
        for (let px = px1; px < px2; px++) {
          let sum = 0;
          const offset = py * protoW + px;
          for (let m = 0; m < numProto; m++) {
            sum += cand.coef[m] * output1Data[m * protoPlane + offset];
          }
          protoProb[offset] = sigmoid(sum);
        }
      }

      let maskPixels = 0;
      let frameMask = null;
      if (computeFrameMask) {
        frameMask = new Uint8Array(frameArea);
        const ix1 = Math.max(0, Math.floor(ox1));
        const iy1 = Math.max(0, Math.floor(oy1));
        const ix2 = Math.min(info.origW, Math.ceil(ox2));
        const iy2 = Math.min(info.origH, Math.ceil(oy2));
        for (let y = iy1; y < iy2; y++) {
          const fy = (y * info.scale + info.padTop) * protoScaleY - 0.5;
          const y0 = Math.max(0, Math.min(protoH - 1, Math.floor(fy)));
          const y1 = Math.min(protoH - 1, y0 + 1);
          const wy = Math.max(0, Math.min(1, fy - y0));
          for (let x = ix1; x < ix2; x++) {
            const fx = (x * info.scale + info.padLeft) * protoScaleX - 0.5;
            const x0 = Math.max(0, Math.min(protoW - 1, Math.floor(fx)));
            const x1 = Math.min(protoW - 1, x0 + 1);
            const wx = Math.max(0, Math.min(1, fx - x0));
            const v00 = protoProb[y0 * protoW + x0];
            const v01 = protoProb[y0 * protoW + x1];
            const v10 = protoProb[y1 * protoW + x0];
            const v11 = protoProb[y1 * protoW + x1];
            const prob =
              v00 * (1 - wx) * (1 - wy) +
              v01 * wx * (1 - wy) +
              v10 * (1 - wx) * wy +
              v11 * wx * wy;
            if (prob > 0.5) {
              frameMask[y * info.origW + x] = 1;
              maskPixels++;
            }
          }
        }
      } else {
        // Fast approximate mask area in proto pixels scaled to frame area
        let protoHits = 0;
        for (let py = py1; py < py2; py++) {
          for (let px = px1; px < px2; px++) {
            if (protoProb[py * protoW + px] > 0.5) protoHits++;
          }
        }
        const approxFramePx = protoHits / (protoScaleX * info.scale * protoScaleY * info.scale);
        maskPixels = Math.round(approxFramePx);
      }

      return {
        classId: cand.classId,
        class: cand.className,
        confidence: Math.round(cand.confidence * 10000) / 10000,
        bbox: [
          Math.round(ox1 * 10) / 10,
          Math.round(oy1 * 10) / 10,
          Math.round(ox2 * 10) / 10,
          Math.round(oy2 * 10) / 10,
        ],
        boxImgsz: cand.boxImgsz,
        maskAreaRatio: frameArea > 0 ? maskPixels / frameArea : 0,
        protoCrop: { px1, py1, px2, py2, protoCropW, protoCropH, protoW, protoH },
        protoProb,
        frameMask,
      };
    }).filter((item) => item.maskAreaRatio >= minMaskAreaRatio && item.maskAreaRatio <= maxMaskAreaRatio);
  }

  return { computeLetterbox, decodeYoloSeg };
});
