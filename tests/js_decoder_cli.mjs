import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const decoder = require(path.resolve("app/static/js/yolo_seg_decoder.js"));

const inputPath = process.argv[2];
const payload = JSON.parse(fs.readFileSync(inputPath, "utf8"));
const info = decoder.computeLetterbox(payload.origW, payload.origH, payload.imgsz);

const dets = decoder.decodeYoloSeg(
  Float32Array.from(payload.out0),
  payload.out0Dims,
  Float32Array.from(payload.out1),
  payload.out1Dims,
  info,
  payload.classes,
  { confThresh: 0.25, iouThresh: 0.45, maxDet: 50, computeFrameMask: true }
);

const compact = dets.map((d) => ({
  classId: d.classId,
  class: d.class,
  confidence: d.confidence,
  bbox: d.bbox,
  maskAreaRatio: d.maskAreaRatio,
}));
process.stdout.write(JSON.stringify(compact));
