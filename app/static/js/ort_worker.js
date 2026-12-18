/**
 * Web Worker running ONNX Runtime Web inference off the main UI thread.
 */
/* global importScripts, ort, YoloSegDecoder */

importScripts("/static/vendor/ort/ort.all.min.js");
importScripts("/static/js/yolo_seg_decoder.js");

let session = null;
let inputName = "images";
let activeModelUrl = null;
let activeBackend = "wasm";
let activeImgsz = 320;
let classNames = [];

function letterboxRgbaToNchw(rgbaBytes, origW, origH, info) {
  const imgsz = info.imgsz;
  const total = imgsz * imgsz;
  const out = new Float32Array(3 * total);
  const fillNorm = 114.0 / 255.0;
  out.fill(fillNorm);

  const src = new Uint8ClampedArray(rgbaBytes);
  const scaleX = origW / info.newW;
  const scaleY = origH / info.newH;

  for (let dy = 0; dy < info.newH; dy++) {
    const sy = Math.min(origH - 1, Math.floor(dy * scaleY));
    const outY = dy + info.padTop;
    const rowOut = outY * imgsz + info.padLeft;
    const rowSrc = sy * origW;
    for (let dx = 0; dx < info.newW; dx++) {
      const sx = Math.min(origW - 1, Math.floor(dx * scaleX));
      const si = (rowSrc + sx) * 4;
      const oi = rowOut + dx;
      out[oi] = src[si] / 255.0;
      out[total + oi] = src[si + 1] / 255.0;
      out[2 * total + oi] = src[si + 2] / 255.0;
    }
  }
  return out;
}

async function initSession(modelUrl, imgsz, preferredBackend, labels) {
  if (
    session &&
    activeModelUrl === modelUrl &&
    activeBackend === preferredBackend &&
    activeImgsz === imgsz
  ) {
    return { modelUrl, imgsz, backend: activeBackend };
  }

  ort.env.wasm.wasmPaths = "/static/vendor/ort/";
  ort.env.wasm.simd = true;
  ort.env.wasm.numThreads = self.crossOriginIsolated
    ? Math.min(4, Math.max(1, (self.navigator && self.navigator.hardwareConcurrency) || 2))
    : 1;

  const providers =
    preferredBackend === "webgpu" ? ["webgpu", "wasm"] : ["wasm"];

  let usedBackend = preferredBackend;
  try {
    session = await ort.InferenceSession.create(modelUrl, {
      executionProviders: providers,
      graphOptimizationLevel: "all",
    });
  } catch (err) {
    if (preferredBackend === "webgpu") {
      usedBackend = "wasm";
      session = await ort.InferenceSession.create(modelUrl, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
    } else {
      throw err;
    }
  }

  inputName = session.inputNames[0];
  activeModelUrl = modelUrl;
  activeBackend = usedBackend;
  activeImgsz = imgsz;
  classNames = Array.isArray(labels) ? labels : [];

  return {
    modelUrl,
    imgsz,
    backend: usedBackend,
    numThreads: ort.env.wasm.numThreads,
    crossOriginIsolated: Boolean(self.crossOriginIsolated),
  };
}

self.onmessage = async (event) => {
  const msg = event.data;
  if (!msg || !msg.type) return;

  if (msg.type === "init") {
    try {
      const info = await initSession(
        msg.modelUrl,
        msg.imgsz,
        msg.backend || "wasm",
        msg.classNames || []
      );
      self.postMessage({ type: "ready", ...info });
    } catch (err) {
      self.postMessage({ type: "error", message: String(err && err.message ? err.message : err) });
    }
    return;
  }

  if (msg.type === "infer") {
    if (!session) {
      self.postMessage({ type: "error", message: "Worker session not initialized" });
      return;
    }
    try {
      const t0 = performance.now();
      const info = YoloSegDecoder.computeLetterbox(msg.width, msg.height, activeImgsz);
      const tensorData = letterboxRgbaToNchw(msg.rgbaBuffer, msg.width, msg.height, info);
      const inputTensor = new ort.Tensor("float32", tensorData, [1, 3, activeImgsz, activeImgsz]);

      const outputs = await session.run({ [inputName]: inputTensor });
      const outNames = session.outputNames;
      const out0 = outputs[outNames[0]];
      const out1 = outputs[outNames[1]];

      const detections = YoloSegDecoder.decodeYoloSeg(
        out0.data,
        out0.dims,
        out1.data,
        out1.dims,
        info,
        classNames,
        {
          confThresh: msg.confThresh ?? 0.3,
          iouThresh: msg.iouThresh ?? 0.45,
          maxDet: 25,
          computeFrameMask: false,
        }
      );

      const inferenceMs = performance.now() - t0;
      const serialized = detections.map((d) => ({
        classId: d.classId,
        class: d.class,
        confidence: d.confidence,
        bbox: d.bbox,
        boxImgsz: d.boxImgsz,
        maskAreaRatio: d.maskAreaRatio,
        protoCrop: d.protoCrop,
        protoProb: d.protoProb,
      }));

      self.postMessage({
        type: "result",
        frameId: msg.frameId,
        detections: serialized,
        letterbox: info,
        inferenceMs: Math.round(inferenceMs * 10) / 10,
        backend: activeBackend,
        imgsz: activeImgsz,
      });
    } catch (err) {
      self.postMessage({ type: "error", message: String(err && err.message ? err.message : err) });
    }
  }
};
