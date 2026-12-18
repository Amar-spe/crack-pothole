/**
 * Multi-frame IoU + centroid object tracker for client-side deduplication (UMD).
 * Confirms a track after N hits in the last M frames, emits ONE report per track
 * using its highest-confidence frame, and closes the track after K missed frames.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.ClientDefectTracker = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  function makeUuid() {
    if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
      return crypto.randomUUID();
    }
    return "xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx".replace(/[xy]/g, (ch) => {
      const r = (Math.random() * 16) | 0;
      const v = ch === "x" ? r : (r & 0x3) | 0x8;
      return v.toString(16);
    });
  }

  function boxIou(a, b) {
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

  function normCentroidDist(a, b, frameW, frameH) {
    const ax = (a[0] + a[2]) * 0.5;
    const ay = (a[1] + a[3]) * 0.5;
    const bx = (b[0] + b[2]) * 0.5;
    const by = (b[1] + b[3]) * 0.5;
    const diag = Math.hypot(frameW || 1, frameH || 1);
    return Math.hypot(ax - bx, ay - by) / diag;
  }

  class DefectTracker {
    constructor(options = {}) {
      this.confirmHits = options.confirmHits ?? 3; // N hits
      this.windowFrames = options.windowFrames ?? 6; // in last M frames
      this.maxMissed = options.maxMissed ?? 8; // close after K missed frames
      this.minIou = options.minIou ?? 0.2;
      this.maxCentroidDist = options.maxCentroidDist ?? 0.18;
      this.nextTrackId = 1;
      this.tracks = [];
      this.frameIndex = 0;
    }

    reset() {
      this.tracks = [];
      this.frameIndex = 0;
    }

    /**
     * Update tracker with detections from one frame.
     * @param {Array} detections - [{ class, confidence, bbox: [x1,y1,x2,y2], maskAreaRatio }]
     * @param {number} frameW
     * @param {number} frameH
     * @param {any} frameArtifact - optional opaque frame payload (e.g. JPEG blob / canvas snapshot)
     * @param {string} [timestampIso]
     * @returns {Array} newly confirmed reports (at most 1 per track across its lifetime)
     */
    update(detections, frameW, frameH, frameArtifact = null, timestampIso = null, options = {}) {
      const canEmit = options.canEmit !== undefined ? options.canEmit : true;
      this.frameIndex += 1;
      const nowIso = timestampIso || new Date().toISOString();
      const matchedTrackIds = new Set();
      const detList = Array.isArray(detections) ? detections : [];

      for (const det of detList) {
        let bestTrack = null;
        let bestScore = -1;

        for (const tr of this.tracks) {
          if (matchedTrackIds.has(tr.id)) continue;
          if (tr.damageType !== det.class) continue;

          const iou = boxIou(tr.lastBbox, det.bbox);
          const dist = normCentroidDist(tr.lastBbox, det.bbox, frameW, frameH);
          if (iou < this.minIou && dist > this.maxCentroidDist) continue;

          const matchScore = iou + (1.0 - Math.min(1.0, dist));
          if (matchScore > bestScore) {
            bestScore = matchScore;
            bestTrack = tr;
          }
        }

        if (bestTrack) {
          matchedTrackIds.add(bestTrack.id);
          bestTrack.lastBbox = det.bbox.slice();
          bestTrack.missedFrames = 0;
          bestTrack.hitHistory.push(1);
          if (bestTrack.hitHistory.length > this.windowFrames) {
            bestTrack.hitHistory.shift();
          }
          if (det.confidence >= bestTrack.bestConfidence) {
            bestTrack.bestConfidence = det.confidence;
            bestTrack.bestDet = det;
            bestTrack.bestArtifact = frameArtifact;
            bestTrack.bestDetectedAt = nowIso;
          }
        } else {
          const newTrack = {
            id: this.nextTrackId++,
            idempotencyKey: makeUuid(),
            damageType: det.class,
            lastBbox: det.bbox.slice(),
            missedFrames: 0,
            hitHistory: [1],
            bestConfidence: det.confidence,
            bestDet: det,
            bestArtifact: frameArtifact,
            bestDetectedAt: nowIso,
            reported: false,
          };
          this.tracks.push(newTrack);
          matchedTrackIds.add(newTrack.id);
        }
      }

      const emitted = [];
      const surviving = [];

      for (const tr of this.tracks) {
        if (!matchedTrackIds.has(tr.id)) {
          tr.missedFrames += 1;
          tr.hitHistory.push(0);
          if (tr.hitHistory.length > this.windowFrames) {
            tr.hitHistory.shift();
          }
        }

        const hitsInWindow = tr.hitHistory.reduce((acc, v) => acc + v, 0);
        if (canEmit && !tr.reported && hitsInWindow >= this.confirmHits) {
          tr.reported = true;
          emitted.push({
            trackId: tr.id,
            idempotencyKey: tr.idempotencyKey,
            damageType: tr.damageType,
            confidence: tr.bestConfidence,
            maskAreaRatio: tr.bestDet.maskAreaRatio ?? 0,
            bbox: tr.bestDet.bbox,
            detectedAt: tr.bestDetectedAt,
            artifact: tr.bestArtifact,
          });
        }

        if (tr.missedFrames <= this.maxMissed) {
          surviving.push(tr);
        }
      }

      this.tracks = surviving;
      return emitted;
    }

    getStats() {
      return {
        activeTracks: this.tracks.length,
        reportedTracks: this.tracks.filter((t) => t.reported).length,
        frameIndex: this.frameIndex,
      };
    }
  }

  return { DefectTracker, boxIou, normCentroidDist };
});
