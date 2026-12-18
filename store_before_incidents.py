"""store.py - SQLite alert history (replaces the rewrite-everything alerts.json)."""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime
from typing import Any, Dict, List, Optional


def iso(ts: float) -> str:
    return datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds")


class AlertStore:
    def __init__(self, path: str = "aeroshield.db") -> None:
        self.path = path
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        with self._lock:
            self._db.execute("""
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    icao TEXT, callsign TEXT, attack TEXT, severity TEXT,
                    ml_score REAL, rule_score REAL, if_score REAL,
                    source TEXT, reason TEXT, lat REAL, lon REAL, alt_ft REAL,
                    details TEXT, session TEXT
                )""")
            self._db.execute("CREATE INDEX IF NOT EXISTS idx_alerts_ts ON alerts(ts)")
            self._db.commit()

    @staticmethod
    def _row(r: sqlite3.Row, airport: str) -> Dict[str, Any]:
        d = dict(r)
        d["details"] = json.loads(d["details"]) if d.get("details") else {}
        d["timestamp"] = iso(d["ts"])
        d["airport"] = airport
        return d

    def add(self, alert: Dict[str, Any], session: str) -> int:
        with self._lock:
            cur = self._db.execute(
                """INSERT INTO alerts (ts, icao, callsign, attack, severity, ml_score, rule_score,
                   if_score, source, reason, lat, lon, alt_ft, details, session)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (alert["ts"], alert["icao"], alert.get("callsign"), alert["attack"], alert["severity"],
                 alert["ml_score"], alert.get("rule_score"), alert.get("if_score"), alert.get("source"),
                 alert.get("reason"), alert.get("lat"), alert.get("lon"), alert.get("alt_ft"),
                 json.dumps(alert.get("details", {})), session))
            self._db.commit()
            lastrowid = cur.lastrowid
            if lastrowid is None:
                raise RuntimeError("INSERT did not return a row ID")
            return int(lastrowid)

    def recent(self, limit: int = 100, airport: str = "DNMM") -> List[Dict[str, Any]]:
        """Last `limit` alerts in chronological order (oldest first), like the old alerts.json."""
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM alerts ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [self._row(r, airport) for r in reversed(rows)]

    def max_id(self) -> int:
        with self._lock:
            r = self._db.execute("SELECT COALESCE(MAX(id), 0) FROM alerts").fetchone()
        return int(r[0])

    def count(self) -> int:
        with self._lock:
            return int(self._db.execute("SELECT COUNT(*) FROM alerts").fetchone()[0])

    def by_severity(self) -> Dict[str, int]:
        with self._lock:
            rows = self._db.execute("SELECT severity, COUNT(*) FROM alerts GROUP BY severity").fetchall()
        return {r[0]: int(r[1]) for r in rows}

    def clear(self) -> None:
        with self._lock:
            self._db.execute("DELETE FROM alerts")
            self._db.commit()
