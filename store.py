
"""store.py - SQLite storage for raw ADS-B detections and correlated incidents."""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime
from typing import Any, Dict, List


def iso(ts: float) -> str:
    return datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds")


class AlertStore:
    def __init__(self, path: str = "aeroshield.db") -> None:
        self.path = path
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row

        with self._lock:
            self._db.execute("PRAGMA foreign_keys = ON")

            self._db.execute("""
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    icao TEXT, callsign TEXT, attack TEXT, severity TEXT,
                    ml_score REAL, rule_score REAL, if_score REAL,
                    source TEXT, reason TEXT, lat REAL, lon REAL, alt_ft REAL,
                    details TEXT, session TEXT
                )
            """)

            self._db.execute("""
                CREATE TABLE IF NOT EXISTS incidents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session TEXT NOT NULL,
                    icao TEXT,
                    callsign TEXT,
                    attack TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    first_ts REAL NOT NULL,
                    last_ts REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    primary_alert_id INTEGER,
                    evidence_count INTEGER NOT NULL DEFAULT 1,
                    status TEXT NOT NULL DEFAULT 'OPEN',
                    FOREIGN KEY(primary_alert_id) REFERENCES alerts(id)
                )
            """)

            self._db.execute("""
                CREATE TABLE IF NOT EXISTS incident_evidence (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    incident_id INTEGER NOT NULL,
                    alert_id INTEGER NOT NULL UNIQUE,
                    added_at REAL NOT NULL,
                    FOREIGN KEY(incident_id) REFERENCES incidents(id)
                        ON DELETE CASCADE,
                    FOREIGN KEY(alert_id) REFERENCES alerts(id)
                        ON DELETE CASCADE
                )
            """)

            self._db.execute("""
                CREATE TABLE IF NOT EXISTS store_meta (
                    key TEXT PRIMARY KEY,
                    value INTEGER NOT NULL
                )
            """)

            self._db.execute("""
                INSERT OR IGNORE INTO store_meta (key, value)
                VALUES ('change_version', 0)
            """)

            self._db.execute(
                "CREATE INDEX IF NOT EXISTS idx_alerts_ts ON alerts(ts)"
            )
            self._db.execute(
                "CREATE INDEX IF NOT EXISTS idx_incidents_session "
                "ON incidents(session, last_ts)"
            )
            self._db.execute(
                "CREATE INDEX IF NOT EXISTS idx_evidence_incident "
                "ON incident_evidence(incident_id)"
            )

            self._db.commit()

    def _bump_version(self) -> None:
        self._db.execute("""
            UPDATE store_meta
            SET value = value + 1
            WHERE key = 'change_version'
        """)

    @staticmethod
    def _row(r: sqlite3.Row, airport: str) -> Dict[str, Any]:
        d = dict(r)
        d["details"] = json.loads(d["details"]) if d.get("details") else {}
        d["timestamp"] = iso(d["ts"])
        d["airport"] = airport
        return d

    def add(self, alert: Dict[str, Any], session: str) -> int:
        """Save one immutable raw detection."""
        with self._lock:
            cur = self._db.execute(
                """INSERT INTO alerts (
                    ts, icao, callsign, attack, severity, ml_score,
                    rule_score, if_score, source, reason, lat, lon,
                    alt_ft, details, session
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    alert["ts"], alert["icao"], alert.get("callsign"),
                    alert["attack"], alert["severity"], alert["ml_score"],
                    alert.get("rule_score"), alert.get("if_score"),
                    alert.get("source"), alert.get("reason"),
                    alert.get("lat"), alert.get("lon"), alert.get("alt_ft"),
                    json.dumps(alert.get("details", {})), session
                )
            )
            self._db.commit()

            if cur.lastrowid is None:
                raise RuntimeError("INSERT did not return a row ID")

            return int(cur.lastrowid)

    def find_correlated_incident(
        self, session: str, icao: str, attack: str,
        ts: float, window_s: float = 30.0
    ) -> int | None:
        """Find a recent incident matching session, aircraft and attack type."""
        with self._lock:
            row = self._db.execute(
                """SELECT id FROM incidents
                   WHERE session = ?
                     AND icao = ?
                     AND attack = ?
                     AND last_ts <= ?
                     AND last_ts >= ?
                   ORDER BY last_ts DESC, id DESC
                   LIMIT 1""",
                (session, icao, attack, ts, ts - window_s)
            ).fetchone()

        return int(row["id"]) if row else None

    def create_incident(
        self, alert: Dict[str, Any], session: str, alert_id: int
    ) -> int:
        """Create an incident and attach its first raw detection."""
        ts = float(alert["ts"])

        with self._lock:
            cur = self._db.execute(
                """INSERT INTO incidents (
                    session, icao, callsign, attack, severity,
                    first_ts, last_ts, updated_at, primary_alert_id,
                    evidence_count, status
                ) VALUES (?,?,?,?,?,?,?,?,?,1,'OPEN')""",
                (
                    session, alert.get("icao"), alert.get("callsign"),
                    alert["attack"], alert["severity"],
                    ts, ts, ts, alert_id
                )
            )

            if cur.lastrowid is None:
                raise RuntimeError("INSERT did not return a row ID")

            incident_id = int(cur.lastrowid)

            self._db.execute(
                """INSERT INTO incident_evidence
                   (incident_id, alert_id, added_at)
                   VALUES (?,?,?)""",
                (incident_id, alert_id, ts)
            )

            self._bump_version()
            self._db.commit()
            return incident_id

    
    def add_evidence(
        self, incident_id: int, alert: Dict[str, Any], alert_id: int
    ) -> None:
        """Attach evidence and promote incident details when severity increases."""
        ts = float(alert["ts"])
        severity_rank = {
            "LOW": 1,
            "MEDIUM": 2,
            "HIGH": 3,
            "CRITICAL": 4,
        }

        new_severity = str(alert.get("severity", "LOW")).upper()

        with self._lock:
            cur = self._db.execute(
                """INSERT OR IGNORE INTO incident_evidence
                (incident_id, alert_id, added_at)
                VALUES (?,?,?)""",
                (incident_id, alert_id, ts)
            )

            if cur.rowcount:
                incident = self._db.execute(
                    """SELECT severity
                    FROM incidents
                    WHERE id = ?""",
                    (incident_id,)
                ).fetchone()

                if incident is None:
                    self._db.commit()
                    return

                old_severity = str(incident["severity"]).upper()

                promote = (
                    severity_rank.get(new_severity, 0)
                    > severity_rank.get(old_severity, 0)
                )

                if promote:
                    self._db.execute(
                        """UPDATE incidents
                        SET last_ts = MAX(last_ts, ?),
                            updated_at = ?,
                            evidence_count = evidence_count + 1,
                            severity = ?,
                            primary_alert_id = ?
                        WHERE id = ?""",
                        (
                            ts, ts, new_severity,
                            alert_id, incident_id
                        )
                    )
                else:
                    self._db.execute(
                        """UPDATE incidents
                        SET last_ts = MAX(last_ts, ?),
                            updated_at = ?,
                            evidence_count = evidence_count + 1
                        WHERE id = ?""",
                        (ts, ts, incident_id)
                    )

                self._bump_version()

            self._db.commit()


    def recent_incidents(
        self, limit: int = 100
    ) -> List[Dict[str, Any]]:
        """Return consolidated incidents with primary detection details."""
        with self._lock:
            rows = self._db.execute(
                """SELECT
                       i.*,
                       a.reason,
                       a.ml_score,
                       a.rule_score,
                       a.if_score,
                       a.source,
                       a.lat,
                       a.lon,
                       a.alt_ft,
                       a.details
                   FROM incidents i
                   LEFT JOIN alerts a ON a.id = i.primary_alert_id
                   ORDER BY i.last_ts DESC, i.id DESC
                   LIMIT ?""",
                (limit,)
            ).fetchall()

        results = []
        for row in reversed(rows):
            item = dict(row)
            item["timestamp"] = iso(item["first_ts"])
            item["updated_timestamp"] = iso(item["updated_at"])
            item["details"] = (
                json.loads(item["details"])
                if item.get("details") else {}
            )
            results.append(item)

        return results

    def incident_evidence(self, incident_id: int) -> List[Dict[str, Any]]:
        """Return the original detections attached to one incident."""
        with self._lock:
            rows = self._db.execute(
                """SELECT a.*
                   FROM alerts a
                   JOIN incident_evidence e ON e.alert_id = a.id
                   WHERE e.incident_id = ?
                   ORDER BY a.ts ASC, a.id ASC""",
                (incident_id,)
            ).fetchall()

        return [self._row(row, "DNMM") for row in rows]

    def change_version(self) -> int:
        """Version changes whenever an incident is created or updated."""
        with self._lock:
            row = self._db.execute(
                "SELECT value FROM store_meta WHERE key = 'change_version'"
            ).fetchone()
        return int(row[0]) if row else 0

    def recent(self, limit: int = 100, airport: str = "DNMM") -> List[Dict[str, Any]]:
        """Return raw detections in chronological order."""
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM alerts ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()

        return [self._row(row, airport) for row in reversed(rows)]

    def max_id(self) -> int:
        with self._lock:
            row = self._db.execute(
                "SELECT COALESCE(MAX(id), 0) FROM alerts"
            ).fetchone()
        return int(row[0])

    def count(self) -> int:
        with self._lock:
            return int(self._db.execute(
                "SELECT COUNT(*) FROM alerts"
            ).fetchone()[0])

    def by_severity(self) -> Dict[str, int]:
        with self._lock:
            rows = self._db.execute(
                "SELECT severity, COUNT(*) FROM alerts GROUP BY severity"
            ).fetchall()
        return {row[0]: int(row[1]) for row in rows}

    def clear(self) -> None:
        """Clear raw detections and incidents."""
        with self._lock:
            self._db.execute("DELETE FROM incident_evidence")
            self._db.execute("DELETE FROM incidents")
            self._db.execute("DELETE FROM alerts")
            self._bump_version()
            self._db.commit()
