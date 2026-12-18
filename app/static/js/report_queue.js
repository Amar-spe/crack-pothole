/**
 * Resilient report submission queue for 60s Render cold starts and transient drops (UMD).
 * Preserves the exact same idempotency_key across all retries.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.ReportQueue = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  class ReportQueue {
    constructor(options = {}) {
      this.endpoint = options.endpoint || "/reports";
      this.fetchImpl = options.fetchImpl || (typeof fetch !== "undefined" ? fetch.bind(globalThis) : null);
      this.baseDelayMs = options.baseDelayMs ?? 1500;
      this.maxDelayMs = options.maxDelayMs ?? 15000;
      this.maxAttempts = options.maxAttempts ?? 12; // survives >90s Render cold start
      this.onStatus = options.onStatus || (() => {});
      this.queue = [];
      this.draining = false;
      this.sentCount = 0;
      this.dedupedCount = 0;
    }

    enqueue(item) {
      this.queue.push({
        ...item,
        attempts: 0,
        nextRetryAt: 0,
      });
      this._notify();
      this.drain();
    }

    _notify(lastMsg = null) {
      this.onStatus({
        pending: this.queue.length,
        sent: this.sentCount,
        deduped: this.dedupedCount,
        lastMsg,
      });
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
      this.draining = true;
      try {
        while (this.queue.length > 0) {
          const head = this.queue[0];
          const now = Date.now();
          if (head.nextRetryAt > now) {
            await new Promise((r) => setTimeout(r, Math.min(head.nextRetryAt - now, 2000)));
            continue;
          }
          head.attempts += 1;
          try {
            const res = await this._postItem(head);
            this.queue.shift();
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
              this.queue.shift();
              this._notify(`Dropped invalid report (${status})`);
              continue;
            }
            if (head.attempts >= this.maxAttempts) {
              this.queue.shift();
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
