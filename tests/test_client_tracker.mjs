import test from "node:test";
import assert from "node:assert/strict";
import path from "node:path";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { DefectTracker } = require(path.resolve("app/static/js/client_tracker.js"));

test("one pothole tracked across 20 frames emits exactly 1 report", () => {
  const tracker = new DefectTracker({ confirmHits: 3, windowFrames: 6, maxMissed: 8 });
  const emitted = [];

  for (let f = 0; f < 20; f++) {
    // Brief 1-frame occlusion at frame 7 should not break the track
    const dets =
      f === 7
        ? []
        : [
            {
              class: "pothole",
              confidence: f === 2 ? 0.94 : 0.78 + (f % 3) * 0.02,
              bbox: [100 + f * 3, 200 + f * 2, 220 + f * 3, 300 + f * 2],
              maskAreaRatio: 0.042,
            },
          ];
    emitted.push(...tracker.update(dets, 640, 480, `frame_${f}`));
  }

  assert.equal(emitted.length, 1);
  assert.equal(emitted[0].damageType, "pothole");
  assert.equal(emitted[0].confidence, 0.94);
  assert.equal(emitted[0].artifact, "frame_2");
});

test("two distinct potholes emit exactly 2 reports with unique idempotency keys", () => {
  const tracker = new DefectTracker({ confirmHits: 3, windowFrames: 6, maxMissed: 8 });
  const emitted = [];

  for (let f = 0; f < 10; f++) {
    const dets = [
      {
        class: "pothole",
        confidence: 0.85,
        bbox: [40, 60, 140, 160],
        maskAreaRatio: 0.03,
      },
      {
        class: "pothole",
        confidence: 0.88,
        bbox: [420, 260, 540, 380],
        maskAreaRatio: 0.05,
      },
    ];
    emitted.push(...tracker.update(dets, 640, 480, `frame_${f}`));
  }

  assert.equal(emitted.length, 2);
  assert.notEqual(emitted[0].idempotencyKey, emitted[1].idempotencyKey);
});

test("short 2-frame flicker noise emits 0 reports", () => {
  const tracker = new DefectTracker({ confirmHits: 3, windowFrames: 6, maxMissed: 8 });
  const emitted = [];
  for (let f = 0; f < 10; f++) {
    const dets =
      f < 2
        ? [{ class: "crack", confidence: 0.65, bbox: [100, 100, 200, 120], maskAreaRatio: 0.01 }]
        : [];
    emitted.push(...tracker.update(dets, 640, 480, `frame_${f}`));
  }
  assert.equal(emitted.length, 0);
});

test("overlapping pothole and crack are tracked independently (2 reports)", () => {
  const tracker = new DefectTracker({ confirmHits: 3, windowFrames: 6, maxMissed: 8 });
  const emitted = [];
  for (let f = 0; f < 6; f++) {
    emitted.push(
      ...tracker.update(
        [
          { class: "pothole", confidence: 0.82, bbox: [150, 150, 260, 240], maskAreaRatio: 0.04 },
          { class: "crack", confidence: 0.77, bbox: [140, 140, 280, 250], maskAreaRatio: 0.015 },
        ],
        640,
        480,
        `frame_${f}`
      )
    );
  }
  assert.equal(emitted.length, 2);
  const types = new Set(emitted.map((e) => e.damageType));
  assert.deepEqual(types, new Set(["pothole", "crack"]));
});

test("defers emission while canEmit=false (waiting for GPS) and emits once GPS locks", () => {
  const tracker = new DefectTracker({ confirmHits: 3, windowFrames: 6, maxMissed: 8 });
  const det = [{ class: "pothole", confidence: 0.88, bbox: [100, 100, 220, 200], maskAreaRatio: 0.03 }];

  // Frames 0..3: GPS not ready yet -> 0 emitted, but track kept
  for (let f = 0; f < 4; f++) {
    const out = tracker.update(det, 640, 480, `no_gps_${f}`, null, { canEmit: false });
    assert.equal(out.length, 0);
  }
  // Frame 4: GPS locks -> emits immediately using best frame
  const readyOut = tracker.update(det, 640, 480, "gps_locked_4", null, { canEmit: true });
  assert.equal(readyOut.length, 1);
  assert.equal(readyOut[0].confidence, 0.88);
});
