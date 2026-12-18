import test from "node:test";
import assert from "node:assert/strict";
import path from "node:path";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { ReportQueue } = require(path.resolve("app/static/js/report_queue.js"));

test("ReportQueue survives 3 cold-start 503 failures and preserves idempotency_key", async () => {
  const seenKeys = [];
  let calls = 0;

  const mockFetch = async (_url, opts) => {
    calls += 1;
    seenKeys.push(opts.body.get("idempotency_key"));
    if (calls <= 3) {
      return { ok: false, status: 503, json: async () => ({}) };
    }
    return {
      ok: true,
      status: 201,
      json: async () => ({ created: true, status: "created", report: { id: 42 } }),
    };
  };

  const queue = new ReportQueue({
    fetchImpl: mockFetch,
    baseDelayMs: 5,
    maxDelayMs: 15,
    maxAttempts: 6,
  });

  queue.enqueue({
    imageBlob: new Blob(["jpeg"], { type: "image/jpeg" }),
    idempotencyKey: "uuid-coldstart-1",
    deviceId: "phone-1",
    damageType: "pothole",
    confidence: 0.9,
    maskAreaRatio: 0.04,
    latitude: 18.52,
    longitude: 73.85,
    gpsAccuracyM: 5.0,
    detectedAt: "2026-12-18T08:00:00Z",
  });

  await new Promise((r) => setTimeout(r, 120));
  assert.equal(calls, 4);
  assert.deepEqual(seenKeys, [
    "uuid-coldstart-1",
    "uuid-coldstart-1",
    "uuid-coldstart-1",
    "uuid-coldstart-1",
  ]);
  assert.equal(queue.sentCount, 1);
  assert.equal(queue.queue.length, 0);
});
