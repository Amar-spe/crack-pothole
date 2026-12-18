/**
 * Web Worker running ONNX Runtime Web inference off the main UI thread.
 * Uses slim ort.wasm.min.js (11MB wasm vs 22MB jsep) by default with single-thread fallback.
 */
/* global importScripts, ort, YoloSegDecoder */

const useWebGpu = typeof location !== "undefined" && location.search.includes("mode=webgpu");
importScripts(useWebGpu ? "/static/vendor/ort/ort.all.min.js" : "/static/vendor/ort/ort.wasm.min.js");
importScripts("/static/js/yolo_seg_decoder.js");

let session = null;
let inputName = "images";
let activeModelUrl = null;
let activeBackend = "wasm";
let activeImgsz = 416;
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

async function createSessionWithFallback(modelUrl, preferredBackend) {
  ort.env.wasm.wasmPaths = "/static/vendor/ort/";
  ort.env.wasm.simd = true;

  const canThread = Boolean(self.crossOriginIsolated);
  const desiredThreads = canThread
    ? Math.min(4, Math.max(1, (self.navigator && self.navigator.hardwareConcurrency) || 2))
    : 1;

  const attempts = [];
  if (preferredBackend === "webgpu") {
    attempts.push({ ep: ["webgpu"], threads: desiredThreads, label: "webgpu" });
  }
  if (desiredThreads > 1) {
    attempts.push({ ep: ["wasm"], threads: desiredThreads, label: "wasm-mt" });
  }
  attempts.push({ ep: ["wasm"], threads: 1, label: "wasm-1t" });

  let lastErr = null;
  for (const att of attempts) {
    try {
      ort.env.wasm.numThreads = att.threads;
      const sess = await ort.InferenceSession.create(modelUrl, {
        executionProviders: att.ep,
        graphOptimizationLevel: "all",
      });
      return { sess, usedBackend: att.label, numThreads: att.threads };
    } catch (err) {
      lastErr = err;
    }
  }
  throw lastErr || new Error("Failed to initialize ONNX Runtime Web session");
}

async function initSession(modelUrl, imgsz, preferredBackend, labels) {
  if (
    session &&
    activeModelUrl === modelUrl &&
    activeBackend.startsWith(preferredBackend) &&
    activeImgsz === imgsz
  ) {
    return { modelUrl, imgsz, backend: activeBackend, numThreads: ort.env.wasm.numThreads };
  }

  const { sess, usedBackend, numThreads } = await createSessionWithFallback(modelUrl, preferredBackend);
  session = sess;
  inputName = session.inputNames[0];
  activeModelUrl = modelUrl;
  activeBackend = usedBackend;
  activeImgsz = imgsz;
  classNames = Array.isArray(labels) ? labels : [];

  return {
    modelUrl,
    imgsz,
    backend: usedBackend,
    numThreads,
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
          confThresh: msg.confThresh ?? 0.35,
          iouThresh: msg.iouThresh ?? 0.45,
          maxDet: 25,
          computeFrameMask: false,
          minMaskAreaRatio: msg.minMaskAreaRatio ?? 0.0015,
          maxMaskAreaRatio: msg.maxMaskAreaRatio ?? 0.60,
          perClassConf: msg.perClassConf || null,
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
        peak: detections.peak || (serialized[0] ? { class: serialized[0].class, confidence: serialized[0].confidence } : null),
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
