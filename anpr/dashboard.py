"""Live dashboard: a stdlib HTTP server over the ticket database."""
from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

from .store import Store
from .tariff import Tariff

WEB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web")


def _state(store: Store, tariff: Tariff, frame_path: Optional[str]) -> dict:
    now = datetime.now()
    inside = store.inside()
    rows = []
    for t in inside:
        entry = datetime.fromisoformat(t["entry_ts"])
        quote = tariff.quote(entry, now)
        rows.append({
            "ticket": t["id"], "plate_arabic": t["plate_arabic"],
            "plate_latin": t["plate_latin"], "entry": entry.strftime("%H:%M:%S"),
            "minutes": quote["duration_minutes"], "fee": quote["total"],
            "confidence": round((t["confidence"] or 0) * 100, 1),
        })
    return {
        "now": now.strftime("%Y-%m-%d %H:%M:%S"),
        "summary": store.summary(now.strftime("%Y-%m-%d")),
        "inside": rows,
        "events": store.recent_events(24),
        "tickets": store.recent_tickets(12),
        "tariff": {"currency": tariff.currency, "first_hour": tariff.first_hour,
                   "subsequent_hour": tariff.subsequent_hour,
                   "grace_minutes": tariff.grace_minutes, "daily_cap": tariff.daily_cap},
        "frame": os.path.basename(frame_path) if frame_path else None,
    }


def serve(store: Store, tariff: Tariff, frame_path: Optional[str] = None,
          port: int = 8080, once: bool = False) -> None:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body: bytes, ctype="application/json; charset=utf-8"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/api/state":
                self._send(200, json.dumps(_state(store, tariff, frame_path),
                                           ensure_ascii=False).encode())
                return
            if path == "/frame.jpg" and frame_path and os.path.exists(frame_path):
                with open(frame_path, "rb") as fh:
                    self._send(200, fh.read(), "image/jpeg")
                return
            name = "index.html" if path in ("/", "") else path.lstrip("/")
            full = os.path.join(WEB_DIR, name)
            if not os.path.exists(full) or not os.path.abspath(full).startswith(WEB_DIR):
                self._send(404, b"not found", "text/plain")
                return
            ctype = {"html": "text/html; charset=utf-8", "css": "text/css; charset=utf-8",
                     "js": "application/javascript; charset=utf-8",
                     "svg": "image/svg+xml"}.get(name.rsplit(".", 1)[-1], "application/octet-stream")
            with open(full, "rb") as fh:
                self._send(200, fh.read(), ctype)

    srv = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"dashboard on http://127.0.0.1:{port}")
    if once:
        return srv
    srv.serve_forever()
