"""WebSocket connection manager for real-time report broadcasts and heartbeats."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import WebSocket

logger = logging.getLogger("app.realtime")


class ConnectionManager:
    """Tracks connected dashboard WebSocket clients and broadcasts JSON events."""

    def __init__(self) -> None:
        self._active: set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._active.add(ws)
        logger.debug("WebSocket connected (active=%d)", len(self._active))

    def disconnect(self, ws: WebSocket) -> None:
        self._active.discard(ws)
        logger.debug("WebSocket disconnected (active=%d)", len(self._active))

    @property
    def client_count(self) -> int:
        return len(self._active)

    async def broadcast_json(self, payload: dict[str, Any]) -> None:
        """Broadcast payload to all connected clients, dropping stale sockets."""
        stale: list[WebSocket] = []
        for ws in list(self._active):
            try:
                await ws.send_json(payload)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self._active.discard(ws)
