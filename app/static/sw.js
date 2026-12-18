const CACHE_NAME = "beram-ort-v2";
const PRECACHE_ASSETS = [
  "/static/vendor/ort/ort.all.min.js",
  "/static/vendor/ort/ort-wasm-simd-threaded.mjs",
  "/static/vendor/ort/ort-wasm-simd-threaded.wasm",
  "/static/vendor/ort/ort-wasm-simd-threaded.jsep.mjs",
  "/static/vendor/ort/ort-wasm-simd-threaded.jsep.wasm",
  "/static/js/yolo_seg_decoder.js",
  "/static/js/client_tracker.js",
  "/static/js/report_queue.js",
  "/static/js/ort_worker.js",
  "/static/models/best_320.onnx",
  "/static/models/best_416.onnx",
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(PRECACHE_ASSETS).catch(() => {}))
  );
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
    )
  );
  self.clients.claim();
});

self.addEventListener("fetch", (event) => {
  const url = new URL(event.request.url);
  if (event.request.method !== "GET") return;
  if (url.pathname.startsWith("/static/vendor/") || url.pathname.startsWith("/static/models/")) {
    event.respondWith(
      caches.match(event.request).then(
        (cached) =>
          cached ||
          fetch(event.request).then((resp) => {
            if (resp.ok) {
              const copy = resp.clone();
              caches.open(CACHE_NAME).then((c) => c.put(event.request, copy));
            }
            return resp;
          })
      )
    );
  }
});
