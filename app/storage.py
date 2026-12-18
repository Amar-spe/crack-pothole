"""Persistence layer supporting Postgres (DATABASE_URL) and SQLite fallback."""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger("app.storage")

SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    idempotency_key TEXT NOT NULL UNIQUE,
    device_id TEXT NOT NULL,
    damage_type TEXT NOT NULL,
    severity TEXT NOT NULL,
    confidence REAL NOT NULL,
    mask_area_ratio REAL NOT NULL,
    latitude REAL NOT NULL,
    longitude REAL NOT NULL,
    gps_accuracy_m REAL,
    detected_at TEXT NOT NULL,
    received_at TEXT NOT NULL,
    is_field_test INTEGER NOT NULL DEFAULT 0,
    review_status TEXT NOT NULL DEFAULT 'unreviewed',
    image_bytes BLOB NOT NULL,
    image_mime TEXT NOT NULL DEFAULT 'image/jpeg'
);
CREATE INDEX IF NOT EXISTS idx_reports_received_at ON reports(received_at DESC);
CREATE INDEX IF NOT EXISTS idx_reports_device_type ON reports(device_id, damage_type, received_at DESC);
CREATE TABLE IF NOT EXISTS tallies (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_name TEXT NOT NULL UNIQUE,
    potholes_passed INTEGER NOT NULL DEFAULT 0,
    cracks_passed INTEGER NOT NULL DEFAULT 0,
    distance_m REAL NOT NULL DEFAULT 0.0,
    notes TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
);
"""

POSTGRES_SCHEMA = """
CREATE TABLE IF NOT EXISTS reports (
    id SERIAL PRIMARY KEY,
    idempotency_key TEXT NOT NULL UNIQUE,
    device_id TEXT NOT NULL,
    damage_type TEXT NOT NULL,
    severity TEXT NOT NULL,
    confidence DOUBLE PRECISION NOT NULL,
    mask_area_ratio DOUBLE PRECISION NOT NULL,
    latitude DOUBLE PRECISION NOT NULL,
    longitude DOUBLE PRECISION NOT NULL,
    gps_accuracy_m DOUBLE PRECISION,
    detected_at TEXT NOT NULL,
    received_at TEXT NOT NULL,
    is_field_test BOOLEAN NOT NULL DEFAULT FALSE,
    review_status TEXT NOT NULL DEFAULT 'unreviewed',
    image_bytes BYTEA NOT NULL,
    image_mime TEXT NOT NULL DEFAULT 'image/jpeg'
);
CREATE INDEX IF NOT EXISTS idx_reports_received_at ON reports(received_at DESC);
CREATE INDEX IF NOT EXISTS idx_reports_device_type ON reports(device_id, damage_type, received_at DESC);
CREATE TABLE IF NOT EXISTS tallies (
    id SERIAL PRIMARY KEY,
    session_name TEXT NOT NULL UNIQUE,
    potholes_passed INTEGER NOT NULL DEFAULT 0,
    cracks_passed INTEGER NOT NULL DEFAULT 0,
    distance_m DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    notes TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
);
"""


def utc_now_iso() -> str:
    """Return current UTC ISO-8601 timestamp with millisecond precision."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class ReportStore:
    """Database abstraction for road damage reports and attached JPEG photos."""

    def __init__(self, database_url: str | None, sqlite_path: Path) -> None:
        self.database_url = database_url
        self.sqlite_path = sqlite_path
        self.backend = "postgres" if database_url else "sqlite"
        self._init_schema()

    def _connect_sqlite(self) -> sqlite3.Connection:
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.sqlite_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _connect_postgres(self):
        import psycopg
        from psycopg.rows import dict_row

        return psycopg.connect(self.database_url, row_factory=dict_row)

    def _init_schema(self) -> None:
        if self.backend == "postgres":
            with self._connect_postgres() as conn:
                with conn.cursor() as cur:
                    for stmt in POSTGRES_SCHEMA.strip().split(";"):
                        if stmt.strip():
                            cur.execute(stmt)
                conn.commit()
        else:
            with self._connect_sqlite() as conn:
                conn.executescript(SQLITE_SCHEMA)
                conn.commit()
        logger.info("Initialized report store (%s)", self.backend)

    @staticmethod
    def _row_to_public(row: Any) -> dict[str, Any]:
        rid = int(row["id"])
        return {
            "id": rid,
            "idempotency_key": row["idempotency_key"],
            "device_id": row["device_id"],
            "damage_type": row["damage_type"],
            "severity": row["severity"],
            "confidence": round(float(row["confidence"]), 4),
            "mask_area_ratio": round(float(row["mask_area_ratio"]), 6),
            "latitude": float(row["latitude"]),
            "longitude": float(row["longitude"]),
            "gps_accuracy_m": float(row["gps_accuracy_m"]) if row["gps_accuracy_m"] is not None else None,
            "detected_at": row["detected_at"],
            "received_at": row["received_at"],
            "is_field_test": bool(row["is_field_test"]),
            "review_status": row["review_status"],
            "image_url": f"/reports/{rid}/image",
        }

    def get_by_idempotency_key(self, key: str) -> dict[str, Any] | None:
        """Fetch an existing report matching the given client idempotency UUID."""
        cols = (
            "id, idempotency_key, device_id, damage_type, severity, confidence, "
            "mask_area_ratio, latitude, longitude, gps_accuracy_m, detected_at, "
            "received_at, is_field_test, review_status"
        )
        if self.backend == "postgres":
            with self._connect_postgres() as conn:
                with conn.cursor() as cur:
                    cur.execute(f"SELECT {cols} FROM reports WHERE idempotency_key = %s", (key,))
                    row = cur.fetchone()
                    return self._row_to_public(row) if row else None
        with self._connect_sqlite() as conn:
            row = conn.execute(f"SELECT {cols} FROM reports WHERE idempotency_key = ?", (key,)).fetchone()
            return self._row_to_public(row) if row else None

    def get_recent_for_device(
        self, device_id: str, damage_type: str, limit: int = 20
    ) -> list[dict[str, Any]]:
        """Fetch recent non-field-test reports for server-side spatial/time dedupe."""
        cols = (
            "id, idempotency_key, device_id, damage_type, severity, confidence, "
            "mask_area_ratio, latitude, longitude, gps_accuracy_m, detected_at, "
            "received_at, is_field_test, review_status"
        )
        if self.backend == "postgres":
            with self._connect_postgres() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        f"SELECT {cols} FROM reports WHERE device_id = %s AND damage_type = %s "
                        "AND is_field_test = FALSE ORDER BY id DESC LIMIT %s",
                        (device_id, damage_type, limit),
                    )
                    return [self._row_to_public(r) for r in cur.fetchall()]
        with self._connect_sqlite() as conn:
            rows = conn.execute(
                f"SELECT {cols} FROM reports WHERE device_id = ? AND damage_type = ? "
                "AND is_field_test = 0 ORDER BY id DESC LIMIT ?",
                (device_id, damage_type, limit),
            ).fetchall()
            return [self._row_to_public(r) for r in rows]

    def insert_report(
        self,
        *,
        idempotency_key: str,
        device_id: str,
        damage_type: str,
        severity: str,
        confidence: float,
        mask_area_ratio: float,
        latitude: float,
        longitude: float,
        gps_accuracy_m: float | None,
        detected_at: str,
        image_bytes: bytes,
        image_mime: str = "image/jpeg",
        is_field_test: bool = False,
        received_at: str | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Insert a report idempotently. Returns (report_dict, created_bool)."""
        existing = self.get_by_idempotency_key(idempotency_key)
        if existing is not None:
            return existing, False

        recv_iso = received_at or utc_now_iso()
        if self.backend == "postgres":
            with self._connect_postgres() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO reports (
                            idempotency_key, device_id, damage_type, severity, confidence,
                            mask_area_ratio, latitude, longitude, gps_accuracy_m, detected_at,
                            received_at, is_field_test, review_status, image_bytes, image_mime
                        ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'unreviewed',%s,%s)
                        ON CONFLICT (idempotency_key) DO NOTHING
                        RETURNING id, idempotency_key, device_id, damage_type, severity, confidence,
                                  mask_area_ratio, latitude, longitude, gps_accuracy_m, detected_at,
                                  received_at, is_field_test, review_status
                        """,
                        (
                            idempotency_key,
                            device_id,
                            damage_type,
                            severity,
                            confidence,
                            mask_area_ratio,
                            latitude,
                            longitude,
                            gps_accuracy_m,
                            detected_at,
                            recv_iso,
                            is_field_test,
                            image_bytes,
                            image_mime,
                        ),
                    )
                    row = cur.fetchone()
                conn.commit()
            if row is None:
                found = self.get_by_idempotency_key(idempotency_key)
                assert found is not None
                return found, False
            return self._row_to_public(row), True

        with self._connect_sqlite() as conn:
            try:
                cur = conn.execute(
                    """
                    INSERT INTO reports (
                        idempotency_key, device_id, damage_type, severity, confidence,
                        mask_area_ratio, latitude, longitude, gps_accuracy_m, detected_at,
                        received_at, is_field_test, review_status, image_bytes, image_mime
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,'unreviewed',?,?)
                    """,
                    (
                        idempotency_key,
                        device_id,
                        damage_type,
                        severity,
                        confidence,
                        mask_area_ratio,
                        latitude,
                        longitude,
                        gps_accuracy_m,
                        detected_at,
                        recv_iso,
                        1 if is_field_test else 0,
                        image_bytes,
                        image_mime,
                    ),
                )
                conn.commit()
                new_id = cur.lastrowid
            except sqlite3.IntegrityError:
                found = self.get_by_idempotency_key(idempotency_key)
                assert found is not None
                return found, False

            row = conn.execute(
                """
                SELECT id, idempotency_key, device_id, damage_type, severity, confidence,
                       mask_area_ratio, latitude, longitude, gps_accuracy_m, detected_at,
                       received_at, is_field_test, review_status
                FROM reports WHERE id = ?
                """,
                (new_id,),
            ).fetchone()
            return self._row_to_public(row), True

    def list_reports(self, limit: int = 500, since_id: int = 0) -> list[dict[str, Any]]:
        """Return stored reports ordered oldest-to-newest after since_id or newest first."""
        cols = (
            "id, idempotency_key, device_id, damage_type, severity, confidence, "
            "mask_area_ratio, latitude, longitude, gps_accuracy_m, detected_at, "
            "received_at, is_field_test, review_status"
        )
        if self.backend == "postgres":
            with self._connect_postgres() as conn:
                with conn.cursor() as cur:
                    if since_id > 0:
                        cur.execute(
                            f"SELECT {cols} FROM reports WHERE id > %s ORDER BY id ASC LIMIT %s",
                            (since_id, limit),
                        )
                    else:
                        cur.execute(
                            f"SELECT {cols} FROM reports ORDER BY id DESC LIMIT %s",
                            (limit,),
                        )
                    return [self._row_to_public(r) for r in cur.fetchall()]

        with self._connect_sqlite() as conn:
            if since_id > 0:
                rows = conn.execute(
                    f"SELECT {cols} FROM reports WHERE id > ? ORDER BY id ASC LIMIT ?",
                    (since_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    f"SELECT {cols} FROM reports ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [self._row_to_public(r) for r in rows]

    def get_report_image(self, report_id: int) -> tuple[bytes, str] | None:
        """Return (image_bytes, image_mime) for a report ID."""
        if self.backend == "postgres":
            with self._connect_postgres() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT image_bytes, image_mime FROM reports WHERE id = %s",
                        (report_id,),
                    )
                    row = cur.fetchone()
                    if not row:
                        return None
                    return bytes(row["image_bytes"]), str(row["image_mime"])

        with self._connect_sqlite() as conn:
            row = conn.execute(
                "SELECT image_bytes, image_mime FROM reports WHERE id = ?",
                (report_id,),
            ).fetchone()
            if not row:
                return None
            return bytes(row["image_bytes"]), str(row["image_mime"])

    def update_review_status(self, report_id: int, status: str) -> dict[str, Any] | None:
        """Mark a report as unreviewed, correct, or wrong."""
        if status not in {"unreviewed", "correct", "wrong"}:
            raise ValueError(f"Invalid review status: {status}")
        cols = (
            "id, idempotency_key, device_id, damage_type, severity, confidence, "
            "mask_area_ratio, latitude, longitude, gps_accuracy_m, detected_at, "
            "received_at, is_field_test, review_status"
        )
        if self.backend == "postgres":
            with self._connect_postgres() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        f"UPDATE reports SET review_status = %s WHERE id = %s RETURNING {cols}",
                        (status, report_id),
                    )
                    row = cur.fetchone()
                conn.commit()
                return self._row_to_public(row) if row else None

        with self._connect_sqlite() as conn:
            conn.execute("UPDATE reports SET review_status = ? WHERE id = ?", (status, report_id))
            conn.commit()
            row = conn.execute(f"SELECT {cols} FROM reports WHERE id = ?", (report_id,)).fetchone()
            return self._row_to_public(row) if row else None

    def count_reports(self) -> int:
        if self.backend == "postgres":
            with self._connect_postgres() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT COUNT(*) AS cnt FROM reports")
                    return int(cur.fetchone()["cnt"])
        with self._connect_sqlite() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM reports").fetchone()
            return int(row["cnt"])

    def clear_reports(self) -> int:
        """Delete all reports (for admin reset)."""
        if self.backend == "postgres":
            with self._connect_postgres() as conn:
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM reports")
                    deleted = cur.rowcount
                conn.commit()
                return int(deleted)
        with self._connect_sqlite() as conn:
            cur = conn.execute("DELETE FROM reports")
            conn.commit()
            return int(cur.rowcount)

    def seed_field_test_if_empty(self, field_test_dir: Path) -> int:
        """Seed committed real-road field-test reports when the database is empty."""
        if self.count_reports() > 0:
            return 0
        geojson_path = field_test_dir / "reports.geojson"
        if not geojson_path.is_file():
            return 0
        payload = json.loads(geojson_path.read_text(encoding="utf-8"))
        inserted = 0
        for feat in payload.get("features", []):
            props = feat.get("properties", {})
            coords = feat.get("geometry", {}).get("coordinates", [])
            if len(coords) < 2:
                continue
            img_name = props.get("image_file", "")
            img_path = field_test_dir / img_name
            if not img_path.is_file():
                continue
            _, created = self.insert_report(
                idempotency_key=str(props["idempotency_key"]),
                device_id=str(props.get("device_id", "field-walk")),
                damage_type=str(props["damage_type"]),
                severity=str(props["severity"]),
                confidence=float(props["confidence"]),
                mask_area_ratio=float(props.get("mask_area_ratio", 0.02)),
                latitude=float(coords[1]),
                longitude=float(coords[0]),
                gps_accuracy_m=props.get("gps_accuracy_m"),
                detected_at=str(props["detected_at"]),
                received_at=str(props.get("received_at", props["detected_at"])),
                image_bytes=img_path.read_bytes(),
                image_mime="image/jpeg",
                is_field_test=True,
            )
            if created:
                inserted += 1
        if inserted:
            logger.info("Seeded %d field-test reports from %s", inserted, geojson_path)
        return inserted

    def upsert_tally(
        self,
        *,
        session_name: str = "default",
        potholes_passed: int = 0,
        cracks_passed: int = 0,
        distance_m: float = 0.0,
        notes: str = "",
    ) -> dict[str, Any]:
        """Insert or update ground-truth walk tally counts."""
        now_iso = utc_now_iso()
        pot = max(0, int(potholes_passed))
        crk = max(0, int(cracks_passed))
        dist = max(0.0, float(distance_m))
        clean_notes = notes.strip()[:500]
        clean_session = (session_name.strip() or "default")[:64]

        if self.backend == "postgres":
            with self._connect_postgres() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO tallies (session_name, potholes_passed, cracks_passed, distance_m, notes, updated_at)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        ON CONFLICT (session_name) DO UPDATE SET
                            potholes_passed = EXCLUDED.potholes_passed,
                            cracks_passed = EXCLUDED.cracks_passed,
                            distance_m = EXCLUDED.distance_m,
                            notes = EXCLUDED.notes,
                            updated_at = EXCLUDED.updated_at
                        RETURNING session_name, potholes_passed, cracks_passed, distance_m, notes, updated_at
                        """,
                        (clean_session, pot, crk, dist, clean_notes, now_iso),
                    )
                    row = cur.fetchone()
                conn.commit()
                return dict(row)

        with self._connect_sqlite() as conn:
            conn.execute(
                """
                INSERT INTO tallies (session_name, potholes_passed, cracks_passed, distance_m, notes, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_name) DO UPDATE SET
                    potholes_passed = excluded.potholes_passed,
                    cracks_passed = excluded.cracks_passed,
                    distance_m = excluded.distance_m,
                    notes = excluded.notes,
                    updated_at = excluded.updated_at
                """,
                (clean_session, pot, crk, dist, clean_notes, now_iso),
            )
            conn.commit()
            row = conn.execute(
                "SELECT session_name, potholes_passed, cracks_passed, distance_m, notes, updated_at "
                "FROM tallies WHERE session_name = ?",
                (clean_session,),
            ).fetchone()
            return dict(row)

    def get_tally(self, session_name: str = "default") -> dict[str, Any]:
        """Fetch ground-truth tally session (or return zeroed default)."""
        clean_session = (session_name.strip() or "default")[:64]
        if self.backend == "postgres":
            with self._connect_postgres() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT session_name, potholes_passed, cracks_passed, distance_m, notes, updated_at "
                        "FROM tallies WHERE session_name = %s",
                        (clean_session,),
                    )
                    row = cur.fetchone()
                    if row:
                        return dict(row)
        else:
            with self._connect_sqlite() as conn:
                row = conn.execute(
                    "SELECT session_name, potholes_passed, cracks_passed, distance_m, notes, updated_at "
                    "FROM tallies WHERE session_name = ?",
                    (clean_session,),
                ).fetchone()
                if row:
                    return dict(row)
        return {
            "session_name": clean_session,
            "potholes_passed": 0,
            "cracks_passed": 0,
            "distance_m": 0.0,
            "notes": "",
            "updated_at": None,
        }
