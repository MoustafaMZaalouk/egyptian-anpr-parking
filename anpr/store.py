"""SQLite persistence: tickets, plate reads, events."""
from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime
from typing import Dict, List, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS tickets (
    id TEXT PRIMARY KEY,
    plate_latin TEXT, plate_arabic TEXT,
    entry_ts TEXT NOT NULL, exit_ts TEXT,
    duration_min REAL, fee REAL,
    status TEXT NOT NULL,
    track_id INTEGER, gate TEXT, confidence REAL, detail TEXT
);
CREATE TABLE IF NOT EXISTS plate_reads (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT, track_id INTEGER, plate TEXT, confidence REAL, raw TEXT
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT, kind TEXT, plate TEXT, track_id INTEGER, detail TEXT
);
CREATE INDEX IF NOT EXISTS idx_tickets_status ON tickets(status);
"""


class Store:
    def __init__(self, path: str = "parking.db"):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.db.commit()

    # -- tickets ------------------------------------------------------------
    def open_ticket(self, plate_latin: str, plate_arabic: str, ts: datetime,
                    track_id: int, gate: str, confidence: float, detail: dict) -> str:
        seq = self.db.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] + 1
        tid = f"TKT-{ts:%Y%m%d}-{seq:04d}"
        self.db.execute(
            "INSERT INTO tickets (id, plate_latin, plate_arabic, entry_ts, status,"
            " track_id, gate, confidence, detail) VALUES (?,?,?,?,?,?,?,?,?)",
            (tid, plate_latin, plate_arabic, ts.isoformat(), "open", track_id, gate,
             confidence, json.dumps(detail, ensure_ascii=False)))
        self.db.commit()
        return tid

    def close_ticket(self, ticket_id: str, ts: datetime, quote: dict) -> None:
        self.db.execute(
            "UPDATE tickets SET exit_ts=?, duration_min=?, fee=?, status=?, detail=?"
            " WHERE id=?",
            (ts.isoformat(), quote["duration_minutes"], quote["total"], "closed",
             json.dumps(quote, ensure_ascii=False), ticket_id))
        self.db.commit()

    def open_ticket_for_track(self, track_id: int) -> Optional[sqlite3.Row]:
        cur = self.db.execute("SELECT * FROM tickets WHERE track_id=? AND status='open'"
                              " ORDER BY entry_ts DESC LIMIT 1", (track_id,))
        return cur.fetchone()

    def open_ticket_for_plate(self, plate_latin: str) -> Optional[sqlite3.Row]:
        cur = self.db.execute("SELECT * FROM tickets WHERE plate_latin=? AND status='open'"
                              " ORDER BY entry_ts DESC LIMIT 1", (plate_latin,))
        return cur.fetchone()

    def ticket(self, ticket_id: str):
        return self.db.execute("SELECT * FROM tickets WHERE id=?", (ticket_id,)).fetchone()

    # -- reads / events -----------------------------------------------------
    def add_read(self, ts: datetime, track_id: int, plate: str, conf: float, raw: str):
        self.db.execute("INSERT INTO plate_reads (ts, track_id, plate, confidence, raw)"
                        " VALUES (?,?,?,?,?)",
                        (ts.isoformat(), track_id, plate, conf, raw))
        self.db.commit()

    def add_event(self, ts: datetime, kind: str, plate: str = "", track_id: int = 0,
                  detail: dict | None = None):
        self.db.execute("INSERT INTO events (ts, kind, plate, track_id, detail)"
                        " VALUES (?,?,?,?,?)",
                        (ts.isoformat(), kind, plate, track_id,
                         json.dumps(detail or {}, ensure_ascii=False)))
        self.db.commit()

    # -- dashboard queries --------------------------------------------------
    def inside(self) -> List[dict]:
        rows = self.db.execute("SELECT * FROM tickets WHERE status='open'"
                               " ORDER BY entry_ts").fetchall()
        return [dict(r) for r in rows]

    def recent_events(self, limit: int = 30) -> List[dict]:
        rows = self.db.execute("SELECT * FROM events ORDER BY id DESC LIMIT ?",
                               (limit,)).fetchall()
        return [dict(r) for r in rows]

    def recent_tickets(self, limit: int = 20) -> List[dict]:
        rows = self.db.execute("SELECT * FROM tickets ORDER BY entry_ts DESC LIMIT ?",
                               (limit,)).fetchall()
        return [dict(r) for r in rows]

    def summary(self, day_prefix: str) -> Dict[str, object]:
        closed = self.db.execute(
            "SELECT COUNT(*) n, COALESCE(SUM(fee),0) fee FROM tickets"
            " WHERE status='closed' AND exit_ts LIKE ?", (day_prefix + "%",)).fetchone()
        inside = self.db.execute("SELECT COUNT(*) n FROM tickets WHERE status='open'").fetchone()
        reads = self.db.execute("SELECT COUNT(*) n FROM plate_reads").fetchone()
        return {"exits_today": closed["n"], "revenue_today": round(closed["fee"], 2),
                "inside": inside["n"], "plate_reads": reads["n"]}
