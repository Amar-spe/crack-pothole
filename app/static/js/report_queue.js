/**
 * Resilient report submission queue for 60s Render cold starts and offline walks (UMD).
 * Persists pending reports in IndexedDB (when available) and preserves idempotency_key.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.ReportQueue = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const DB_NAME = "beram_offline_queue";
  const STORE_NAME = "pending_reports";

  function createBrowserIdbStore() {
    if (typeof indexedDB === "undefined") return null;
    let dbPromise = null;
    function getDb() {
      if (!dbPromise) {
        dbPromise = new Promise((resolve, reject) => {
          const req = indexedDB.open(DB_NAME, 1);
          req.onupgradeneeded = () => {
            const db = req.result;
            if (!db.objectStoreNames.contains(STORE_NAME)) {
              db.createObjectStore(STORE_NAME, { keyPath: "idempotencyKey" });
            }
          };
          req.onsuccess = () => resolve(req.result);
          req.onerror = () => reject(req.error);
        });
      }
      return dbPromise;
    }
    return {
      async getAll() {
        const db = await getDb();
        return new Promise((resolve, reject) => {
          const tx = db.transaction(STORE_NAME, "readonly");
          const req = tx.objectStore(STORE_NAME).getAll();
          req.onsuccess = () => resolve(req.result || []);
          req.onerror = () => reject(req.error);
        });
      },
      async put(record) {
        const db = await getDb();
        return new Promise((resolve, reject) => {
          const tx = db.transaction(STORE_NAME, "readwrite");
          const req = tx.objectStore(STORE_NAME).put(record);
          req.onsuccess = () => resolve();
          req.onerror = () => reject(req.error);
        });
      },
      async delete(key) {
        const db = await getDb();
        return new Promise((resolve, reject) => {
          const tx = db.transaction(STORE_NAME, "readwrite");
          const req = tx.objectStore(STORE_NAME).delete(key);
          req.onsuccess = () => resolve();
          req.onerror = () => reject(req.error);
        });
      },
    };
  }

  class ReportQueue {
    constructor(options = {}) {
      this.endpoint = options.endpoint || "/reports";
      this.fetchImpl = options.fetchImpl || (typeof fetch !== "undefined" ? fetch.bind(globalThis) : null);
      this.baseDelayMs = options.baseDelayMs ?? 1500;
      this.maxDelayMs = options.maxDelayMs ?? 15000;
      this.maxAttempts = options.maxAttempts ?? 12; // survives >90s Render cold start
      this.onStatus = options.onStatus || (() => {});
      this.idbStore = options.idbStore !== undefined ? options.idbStore : createBrowserIdbStore();
      this.isOnlineFn = options.isOnlineFn || (() => (typeof navigator === "undefined" ? true : navigator.onLine !== false));
      this.queue = [];
      this.draining = false;
      this.sentCount = 0;
      this.dedupedCount = 0;
      this.initialized = false;

      if (typeof window !== "undefined" && window.addEventListener) {
        window.addEventListener("online", () => {
          this._notify("Back online — flushing offline queue");
          this.drain();
        });
      }
    }

    async init() {
      if (this.initialized) return this.queue.length;
      this.initialized = true;
      if (!this.idbStore) return this.queue.length;
      try {
        const saved = await this.idbStore.getAll();
        const seen = new Set(this.queue.map((q) => q.idempotencyKey));
        for (const rec of saved) {
          if (rec && rec.idempotencyKey && !seen.has(rec.idempotencyKey)) {
            this.queue.push({ ...rec, attempts: rec.attempts || 0, nextRetryAt: 0 });
            seen.add(rec.idempotencyKey);
          }
        }
        this.queue.sort((a, b) => String(a.detectedAt || "").localeCompare(String(b.detectedAt || "")));
        if (saved.length > 0) {
          this._notify(`Restored ${saved.length} offline report(s) from IndexedDB`);
          this.drain();
        }
      } catch (_) {
        // Fallback silently to in-memory queue if IndexedDB is blocked
      }
      return this.queue.length;
    }

    _serialize(item) {
      return {
        idempotencyKey: item.idempotencyKey,
        imageBlob: item.imageBlob,
        deviceId: item.deviceId || "phone-web",
        damageType: item.damageType,
        confidence: item.confidence,
        maskAreaRatio: item.maskAreaRatio,
        latitude: item.latitude,
        longitude: item.longitude,
        gpsAccuracyM: item.gpsAccuracyM ?? null,
        detectedAt: item.detectedAt,
        attempts: item.attempts || 0,
      };
    }

    enqueue(item) {
      const entry = {
        ...item,
        attempts: 0,
        nextRetryAt: 0,
      };
      this.queue.push(entry);
      if (this.idbStore) {
        Promise.resolve(this.idbStore.put(this._serialize(entry))).catch(() => {});
      }
      this._notify();
      this.drain();
    }

    _notify(lastMsg = null) {
      this.onStatus({
        pending: this.queue.length,
        sent: this.sentCount,
        deduped: this.dedupedCount,
        storageMode: this.idbStore ? "indexeddb" : "memory",
        lastMsg,
      });
    }

    async _removeHead(key) {
      this.queue.shift();
      if (this.idbStore && key) {
        try {
          await this.idbStore.delete(key);
        } catch (_) {}
      }
    }

    async _postItem(item) {
      const fd = new FormData();
      fd.append("image", item.imageBlob, "detection.jpg");
      fd.append("idempotency_key", item.idempotencyKey);
      fd.append("device_id", item.deviceId || "phone-web");
      fd.append("damage_type", item.damageType);
      fd.append("confidence", String(item.confidence));
      fd.append("mask_area_ratio", String(item.maskAreaRatio));
      fd.append("latitude", String(item.latitude));
      fd.append("longitude", String(item.longitude));
      if (item.gpsAccuracyM != null) {
        fd.append("gps_accuracy_m", String(item.gpsAccuracyM));
      }
      fd.append("detected_at", item.detectedAt);

      const resp = await this.fetchImpl(this.endpoint, {
        method: "POST",
        body: fd,
      });
      if (!resp.ok) {
        const err = new Error(`HTTP ${resp.status}`);
        err.status = resp.status;
        throw err;
      }
      return resp.json();
    }

    async drain() {
      if (this.draining || !this.fetchImpl) return;
      if (!this.isOnlineFn()) {
        if (this.queue.length > 0) {
          this._notify(`Offline — ${this.queue.length} report(s) saved in IndexedDB`);
        }
        return;
      }
      this.draining = true;
      try {
        while (this.queue.length > 0) {
          if (!this.isOnlineFn()) {
            this._notify(`Offline — ${this.queue.length} report(s) saved in IndexedDB`);
            break;
          }
          const head = this.queue[0];
          const now = Date.now();
          if (head.nextRetryAt > now) {
            await new Promise((r) => setTimeout(r, Math.min(head.nextRetryAt - now, 2000)));
            continue;
          }
          head.attempts += 1;
          try {
            const res = await this._postItem(head);
            await this._removeHead(head.idempotencyKey);
            if (res && res.created) {
              this.sentCount += 1;
              this._notify(`Sent #${res.report?.id ?? "?"} (${head.damageType})`);
            } else {
              this.dedupedCount += 1;
              this._notify(`Server deduped (${res?.status || "ok"})`);
            }
          } catch (err) {
            const status = err && err.status;
            // Do not retry permanent 4xx validation errors (except 429 rate limit)
            if (status && status >= 400 && status < 500 && status !== 429) {
              await this._removeHead(head.idempotencyKey);
              this._notify(`Dropped invalid report (${status})`);
              continue;
            }
            if (head.attempts >= this.maxAttempts) {
              await this._removeHead(head.idempotencyKey);
              this._notify(`Failed after ${head.attempts} attempts`);
              continue;
            }
            const delay = Math.min(
              this.maxDelayMs,
              this.baseDelayMs * Math.pow(1.6, head.attempts - 1)
            );
            head.nextRetryAt = Date.now() + delay;
            this._notify(`Cold-start/network retry in ${(delay / 1000).toFixed(1)}s`);
            await new Promise((r) => setTimeout(r, delay));
          }
        }
      } finally {
        this.draining = false;
      }
    }
  }

  return { ReportQueue };
});
