"""FastAPI application entry point, routes, WebSocket push, and health checks."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import mimetypes
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, Response, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.config import Settings, get_settings
from app.dedupe import find_spatial_temporal_duplicate, parse_iso_utc
from app.inference import OnnxSegPredictor
from app.privacy import privacy_blur_jpeg
from app.realtime import ConnectionManager
from app.security import SlidingWindowRateLimiter, require_admin_token, validate_and_decode_image
from app.severity import classify_severity, load_thresholds
from app.storage import ReportStore, utc_now_iso

STATIC_DIR = Path(__file__).resolve().parent / "static"
mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("application/javascript", ".mjs")

VALID_DAMAGE_TYPES = {"pothole", "crack"}


class ReviewPayload(BaseModel):
    status: Literal["unreviewed", "correct", "wrong"]


class TallyPayload(BaseModel):
    session_name: str = "default"
    potholes_passed: int = 0
    cracks_passed: int = 0
    distance_m: float = 0.0
    notes: str = ""


def configure_logging(level: str) -> None:
    """Configure application-wide structured logging."""
    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


def compute_sha256(path: Path) -> str | None:
    """Return lowercase SHA-256 hex digest for a file, or None if absent."""
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)
    logger = logging.getLogger("app.main")

    store = ReportStore(database_url=cfg.database_url, sqlite_path=cfg.sqlite_path)
    store.seed_field_test_if_empty(cfg.field_test_dir)
    thresholds = load_thresholds(cfg.thresholds_path)
    ws_manager = ConnectionManager()
    rate_limiter = SlidingWindowRateLimiter(cfg.rate_limit_per_min)
    predictor_holder: dict[str, OnnxSegPredictor | None] = {"instance": None}

    def get_predictor() -> OnnxSegPredictor | None:
        if predictor_holder["instance"] is not None:
            return predictor_holder["instance"]
        if cfg.model_path.is_file():
            predictor_holder["instance"] = OnnxSegPredictor(cfg.model_path, cfg.classes)
            return predictor_holder["instance"]
        return None

    application = FastAPI(
        title="Beram Road Damage Detection API",
        version="0.2.0",
        description="Real-time pothole and crack segmentation API and dashboard.",
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.allowed_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    application.state.settings = cfg
    application.state.store = store
    application.state.thresholds = thresholds
    application.state.ws_manager = ws_manager

    @application.middleware("http")
    async def isolation_headers(request: Request, call_next) -> Response:
        """Apply COOP/COEP on scanner & worker assets only; keep dashboard map tile-friendly."""
        response = await call_next(request)
        path = request.url.path
        if path == "/scanner" or path == "/sw.js":
            response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
            response.headers["Cross-Origin-Embedder-Policy"] = "require-corp"
            response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        elif path.startswith("/static/"):
            response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
            if path.startswith("/static/vendor/") or path.startswith("/static/js/"):
                response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
                response.headers["Cross-Origin-Embedder-Policy"] = "require-corp"
        return response

    if STATIC_DIR.is_dir():
        application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @application.get("/health")
    def health() -> dict[str, object]:
        """Return service health, active model metadata, and environment mode."""
        model_exists = cfg.model_path.is_file()
        mock_active = False if cfg.is_prod else cfg.enable_mock_model
        return {
            "status": "ok",
            "app_env": cfg.app_env,
            "model_file": cfg.model_path.name if model_exists else None,
            "model_loaded": model_exists,
            "sha256": compute_sha256(cfg.model_path),
            "classes": list(cfg.classes),
            "mock": mock_active,
            "db_backend": cfg.db_backend,
            "report_count": store.count_reports(),
            "ws_clients": ws_manager.client_count,
        }

    @application.get("/")
    @application.get("/dashboard")
    def dashboard_page() -> FileResponse:
        """Serve the live Leaflet map dashboard (without COOP/COEP so map tiles load)."""
        return FileResponse(STATIC_DIR / "dashboard.html", media_type="text/html")

    @application.get("/scanner")
    def scanner_page() -> FileResponse:
        """Serve the cross-origin-isolated mobile camera & ORT Web scanner."""
        return FileResponse(STATIC_DIR / "scanner.html", media_type="text/html")

    @application.get("/tally")
    def tally_page() -> FileResponse:
        """Serve separate ground-truth walk tally route for helper or post-walk counting."""
        return FileResponse(STATIC_DIR / "tally.html", media_type="text/html")

    @application.get("/api/tally")
    def get_tally(session_name: str = "default") -> dict[str, object]:
        """Return saved ground-truth tally counts."""
        return {"tally": store.get_tally(session_name)}

    @application.post("/api/tally")
    def save_tally(payload: TallyPayload) -> dict[str, object]:
        """Save ground-truth tally counts."""
        saved = store.upsert_tally(
            session_name=payload.session_name,
            potholes_passed=payload.potholes_passed,
            cracks_passed=payload.cracks_passed,
            distance_m=payload.distance_m,
            notes=payload.notes,
        )
        return {"status": "ok", "tally": saved}

    @application.get("/sw.js")
    def service_worker() -> FileResponse:
        """Serve root-scoped service worker for offline asset/model caching."""
        return FileResponse(STATIC_DIR / "sw.js", media_type="application/javascript")

    @application.post("/predict")
    async def predict_image(
        request: Request,
        image: UploadFile = File(...),
        latitude: float | None = Form(None),
        longitude: float | None = Form(None),
        conf: float = Form(0.25),
    ) -> JSONResponse:
        """Run server-side ONNX segmentation and return masks, confidence, and severity."""
        rate_limiter.check(request)
        if latitude is not None and not (-90.0 <= latitude <= 90.0):
            raise HTTPException(status_code=422, detail="Invalid latitude")
        if longitude is not None and not (-180.0 <= longitude <= 180.0):
            raise HTTPException(status_code=422, detail="Invalid longitude")
        if not (0.05 <= conf <= 0.95):
            raise HTTPException(status_code=422, detail="conf must be in [0.05, 0.95]")

        predictor = get_predictor()
        if predictor is None:
            raise HTTPException(
                status_code=503,
                detail=f"Trained model not loaded ({cfg.model_path.name}). Complete training export first.",
            )

        raw_bytes = await image.read()
        bgr, _, img_w, img_h = validate_and_decode_image(
            raw_bytes, image.content_type, cfg.max_upload_bytes, cfg.max_image_dim
        )

        dets, inference_ms = predictor.predict_bgr(
            bgr,
            conf_thresh=conf,
            iou_thresh=0.45,
            include_masks=True,
            min_mask_area_ratio=0.0005,
            max_mask_area_ratio=0.60,
        )
        formatted = [
            {
                "class": d["class"],
                "confidence": d["confidence"],
                "severity": classify_severity(d["class"], d["mask_area_ratio"], thresholds),
                "mask_area_ratio": d["mask_area_ratio"],
                "bbox": d["bbox"],
                "polygon": d["polygon"],
            }
            for d in dets
        ]

        payload: dict[str, object] = {
            "detections": formatted,
            "image": {"width": img_w, "height": img_h},
            "inference_ms": inference_ms,
            "model": cfg.model_path.name,
        }
        if latitude is not None:
            payload["latitude"] = latitude
        if longitude is not None:
            payload["longitude"] = longitude
        return JSONResponse(status_code=200, content=payload)

    @application.get("/reports")
    def list_reports(limit: int = 500, since_id: int = 0) -> dict[str, object]:
        """Return stored reports (used on initial load and polling fallback)."""
        capped = max(1, min(limit, 1000))
        return {"reports": store.list_reports(limit=capped, since_id=max(0, since_id))}

    @application.get("/reports/export.geojson")
    def export_reports_geojson(limit: int = 1000) -> Response:
        """Export stored road damage reports as an RFC 7946 GeoJSON FeatureCollection."""
        rows = store.list_reports(limit=max(1, min(limit, 5000)))
        fc = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "id": r["id"],
                    "geometry": {"type": "Point", "coordinates": [r["longitude"], r["latitude"]]},
                    "properties": {
                        "id": r["id"],
                        "damage_type": r["damage_type"],
                        "severity": r["severity"],
                        "confidence": r["confidence"],
                        "mask_area_ratio": r["mask_area_ratio"],
                        "gps_accuracy_m": r["gps_accuracy_m"],
                        "detected_at": r["detected_at"],
                        "received_at": r["received_at"],
                        "review_status": r["review_status"],
                        "is_field_test": r["is_field_test"],
                        "image_url": r["image_url"],
                    },
                }
                for r in rows
            ],
        }
        return Response(
            content=json.dumps(fc, indent=2),
            media_type="application/geo+json",
            headers={"Content-Disposition": 'attachment; filename="beram_road_damage.geojson"'},
        )

    @application.get("/reports/export.csv")
    def export_reports_csv(limit: int = 1000) -> Response:
        """Export stored road damage reports as UTF-8 CSV."""
        rows = store.list_reports(limit=max(1, min(limit, 5000)))
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "id",
                "damage_type",
                "severity",
                "confidence",
                "mask_area_ratio",
                "latitude",
                "longitude",
                "gps_accuracy_m",
                "detected_at",
                "review_status",
                "is_field_test",
                "image_url",
            ]
        )
        for r in rows:
            writer.writerow(
                [
                    r["id"],
                    r["damage_type"],
                    r["severity"],
                    r["confidence"],
                    r["mask_area_ratio"],
                    r["latitude"],
                    r["longitude"],
                    r["gps_accuracy_m"],
                    r["detected_at"],
                    r["review_status"],
                    r["is_field_test"],
                    r["image_url"],
                ]
            )
        return Response(
            content=buf.getvalue(),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="beram_road_damage.csv"'},
        )

    @application.get("/reports/{report_id}/image")
    def get_report_image(report_id: int) -> Response:
        """Serve annotated JPEG image stored with a report."""
        found = store.get_report_image(report_id)
        if found is None:
            raise HTTPException(status_code=404, detail="Report image not found")
        raw, mime = found
        return Response(
            content=raw,
            media_type=mime,
            headers={"Cache-Control": "public, max-age=3600"},
        )

    @application.post("/reports")
    async def create_report(
        request: Request,
        image: UploadFile = File(...),
        idempotency_key: str = Form(...),
        damage_type: str = Form(...),
        confidence: float = Form(...),
        mask_area_ratio: float = Form(...),
        latitude: float = Form(...),
        longitude: float = Form(...),
        device_id: str = Form("phone-web"),
        gps_accuracy_m: float | None = Form(None),
        detected_at: str | None = Form(None),
    ) -> JSONResponse:
        """Ingest a detected pothole/crack report with 2-layer server dedupe and WS push."""
        rate_limiter.check(request)
        dtype = damage_type.strip().lower()
        if dtype not in VALID_DAMAGE_TYPES:
            raise HTTPException(status_code=422, detail="damage_type must be 'pothole' or 'crack'")
        if not (-90.0 <= latitude <= 90.0 and -180.0 <= longitude <= 180.0):
            raise HTTPException(status_code=422, detail="Invalid latitude/longitude coordinates")
        if not (0.0 <= confidence <= 1.0):
            raise HTTPException(status_code=422, detail="confidence must be in [0, 1]")

        raw_bytes = await image.read()
        bgr_img, clean_jpeg, _, _ = validate_and_decode_image(
            raw_bytes, image.content_type, cfg.max_upload_bytes, cfg.max_image_dim
        )
        stored_jpeg, blurred_regions = privacy_blur_jpeg(
            bgr_img, clean_jpeg, enabled=cfg.privacy_blur_enabled
        )

        # Layer (b.1): exact idempotency UUID check
        existing = store.get_by_idempotency_key(idempotency_key.strip())
        if existing is not None:
            return JSONResponse(
                status_code=200,
                content={"status": "duplicate_idempotent", "created": False, "report": existing},
            )

        det_iso = detected_at.strip() if detected_at and detected_at.strip() else utc_now_iso()
        # Layer (b.2): spatial-temporal check per device + class
        recent = store.get_recent_for_device(device_id.strip(), dtype, limit=25)
        try:
            dup = find_spatial_temporal_duplicate(
                recent_reports=recent,
                damage_type=dtype,
                latitude=latitude,
                longitude=longitude,
                detected_at=det_iso,
                radius_m=cfg.dedupe_radius_m,
                window_s=cfg.dedupe_window_s,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="Invalid detected_at ISO timestamp") from exc

        if dup is not None:
            return JSONResponse(
                status_code=200,
                content={"status": "duplicate_spatial_temporal", "created": False, "report": dup},
            )

        severity = classify_severity(dtype, mask_area_ratio, thresholds)
        report, created = store.insert_report(
            idempotency_key=idempotency_key.strip(),
            device_id=device_id.strip()[:64],
            damage_type=dtype,
            severity=severity,
            confidence=confidence,
            mask_area_ratio=mask_area_ratio,
            latitude=latitude,
            longitude=longitude,
            gps_accuracy_m=gps_accuracy_m,
            detected_at=det_iso,
            image_bytes=stored_jpeg,
        )
        ingest_latency_ms = round(
            max(0.0, (parse_iso_utc(report["received_at"]) - parse_iso_utc(det_iso)).total_seconds() * 1000.0),
            1,
        )
        if created:
            logger.info(
                "Created report id=%s type=%s severity=%s ingest_ms=%.1f blurred=%d",
                report["id"],
                dtype,
                severity,
                ingest_latency_ms,
                blurred_regions,
            )
            await ws_manager.broadcast_json({"type": "new_report", "report": report})
        return JSONResponse(
            status_code=201 if created else 200,
            content={
                "status": "created" if created else "duplicate_idempotent",
                "created": created,
                "ingest_latency_ms": ingest_latency_ms,
                "report": report,
            },
        )

    @application.post("/reports/{report_id}/review")
    async def review_report(report_id: int, payload: ReviewPayload) -> dict[str, object]:
        """Mark a pin as correct, wrong, or unreviewed for field-test accounting."""
        updated = store.update_review_status(report_id, payload.status)
        if updated is None:
            raise HTTPException(status_code=404, detail="Report not found")
        await ws_manager.broadcast_json({"type": "report_updated", "report": updated})
        return {"status": "ok", "report": updated}

    @application.delete("/admin/reports")
    def admin_clear_reports(x_admin_token: str | None = Header(default=None)) -> dict[str, object]:
        """Delete all stored reports (protected by ADMIN_TOKEN)."""
        require_admin_token(x_admin_token, cfg.admin_token)
        deleted = store.clear_reports()
        return {"status": "ok", "deleted": deleted}

    @application.websocket("/ws/reports")
    async def websocket_reports(ws: WebSocket) -> None:
        """Real-time report broadcast socket with ping/pong heartbeat."""
        await ws_manager.connect(ws)
        await ws.send_json({"type": "hello", "server_time": utc_now_iso()})
        try:
            while True:
                msg = await ws.receive_json()
                if isinstance(msg, dict) and msg.get("type") == "ping":
                    await ws.send_json({"type": "pong", "server_time": utc_now_iso()})
        except WebSocketDisconnect:
            ws_manager.disconnect(ws)
        except Exception:
            ws_manager.disconnect(ws)

    logger.info(
        "Initialized app env=%s db=%s model_loaded=%s",
        cfg.app_env,
        cfg.db_backend,
        cfg.model_path.is_file(),
    )
    return application


app = create_app()
