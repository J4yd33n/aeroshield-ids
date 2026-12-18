"""
engine.py - live pipeline: simulator -> detector -> alert store.

Runs as a background thread inside the Flask process (python api.py), 1 tick per second.
"""
from __future__ import annotations

import logging
import random
import threading
import time
from typing import Any, Dict, List, Optional

from adsb_sim import ATTACK_TYPES, CENTER_LAT, CENTER_LON, RANGE_NM, Simulator
from detector import Detector
from evaluate import score_run
import ml_model
from store import AlertStore, iso

log = logging.getLogger("aeroshield.engine")


class Engine:
    def __init__(self, store: AlertStore, airport: str = "DNMM", n_aircraft: int = 18,
                 auto_attacks: bool = True, seed: Optional[int] = None,
                 model: Optional[Any] = None) -> None:
        self.store = store
        self.airport = airport
        self.auto_attacks = auto_attacks
        self.model = model if model is not None else ml_model.train_baseline()
        self.sim = Simulator(n_aircraft=n_aircraft, seed=seed)
        self.detector = Detector(model=self.model, use_iforest=False)
        self.session = f"s{int(time.time())}"
        self.session_alerts: List[Dict[str, Any]] = []
        self.started = time.time()
        self.msg_total = 0
        self._rate_win: List[tuple] = []
        self._rng = random.Random(seed)
        self._next_auto = time.time() + 25
        self.clock = time.time()
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # ── lifecycle ─────────────────────────────────────────────────
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        # pre-roll 40 s of clean traffic so the picture, track histories and detector are warm
        # (otherwise attacks injected in the first seconds are classified differently)
        t0 = time.time() - 40
        for k in range(40):
            self.tick(t0 + k)
        self._next_auto = self.clock + 25
        self._thread = threading.Thread(target=self._run, name="aeroshield-engine", daemon=True)
        self._thread.start()
        log.info("Engine started (baseline trained on %d clean messages)", self.model.n_train)

    def stop(self) -> None:
        self._stop.set()

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def _run(self) -> None:
        # The simulation clock advances in exact 1.0 s steps (like the clean training data);
        # wall-clock jitter would otherwise add noise to the implied-speed features.
        next_wall = time.time()
        while not self._stop.is_set():
            try:
                self.tick(self.clock + 1.0)
            except Exception:
                log.exception("tick failed")
            next_wall += 1.0
            time.sleep(max(0.0, next_wall - time.time()))
            if next_wall < time.time() - 5:          # fell far behind: resync
                next_wall = time.time()
                self.clock = time.time() - 1.0

    def tick(self, now: float) -> None:
        with self._lock:
            self.clock = now
            if self.auto_attacks and now >= self._next_auto:
                self.sim.start_attack(self._rng.choice(ATTACK_TYPES), now)
                self._next_auto = now + self._rng.uniform(40, 80)
            msgs = [m for m, _ in self.sim.step(1.0, now)]
            alerts = self.detector.process_batch(msgs)
            self.msg_total += len(msgs)
            self._rate_win.append((now, len(msgs)))
            self._rate_win = [x for x in self._rate_win if now - x[0] <= 10]
            for a in alerts:
                # Preserve every original detection for investigation and evaluation.
                alert_id = self.store.add(a, self.session)
                a["id"] = alert_id
                self.session_alerts.append(a)

                # Correlate detections with a recent incident.
                incident_id = self.store.find_correlated_incident(
                    session=self.session,
                    icao=str(a.get("icao", "")),
                    attack=str(a.get("attack", "UNKNOWN")),
                    ts=float(a["ts"]),
                    window_s=30.0,
                )

                if incident_id is None:
                    incident_id = self.store.create_incident(
                        a, self.session, alert_id
                    )
                else:
                    self.store.add_evidence(
                        incident_id, a, alert_id
                    )

                a["incident_id"] = incident_id

                log.warning(
                    "[%s] %s %s score=%.2f incident=%s | %s",
                    a["severity"], a["attack"], a["icao"],
                    a["ml_score"], incident_id, a["reason"]
                )
            if len(self.session_alerts) > 5000:
                del self.session_alerts[:1000]

    # ── API-facing helpers ────────────────────────────────────────
    def inject(self, attack_type: str, icao: Optional[str] = None) -> Optional[Dict[str, Any]]:
        with self._lock:
            atk = self.sim.start_attack(attack_type, self.clock + 1.0, icao=icao.upper() if icao else None)
            if atk is None:
                return None
            return {"attack_id": atk.id, "type": atk.type, "icao": atk.icao, "duration_s": atk.duration}

    def aircraft(self) -> Dict[str, Any]:
        with self._lock:
            now = self.clock
            tracks = self.detector.snapshot(now)
        return {"ts": now, "center": {"lat": CENTER_LAT, "lon": CENTER_LON},
                "range_nm": RANGE_NM, "aircraft": tracks}

    def msg_rate(self) -> float:
        with self._lock:
            if not self._rate_win:
                return 0.0
            span = max(1.0, self._rate_win[-1][0] - self._rate_win[0][0] + 1.0)
            return round(sum(n for _, n in self._rate_win) / span, 1)

    def metrics(self) -> Dict[str, Any]:
        with self._lock:
            res = score_run(self.sim.attacks, self.session_alerts, now=self.clock)
        res.pop("rows", None)
        res["note"] = "Scored against simulator ground truth for this session."
        return res

    def incidents(self) -> List[Dict[str, Any]]:
        with self._lock:
            res = score_run(self.sim.attacks, self.session_alerts, now=self.clock)
        return res["rows"]

    def reset(self) -> None:
        with self._lock:
            self.store.clear()
            self.session_alerts.clear()
            self.sim.attacks = [a for a in self.sim.attacks if a.end is None]
            self.detector.active.clear()
            self.session = f"s{int(time.time())}"

    def health(self) -> Dict[str, Any]:
        with self._lock:
            tracks = len(self.detector.tracks)
        return {
            "status": "ok" if self.running else "stopped",
            "engine_running": self.running,
            "uptime_s": int(time.time() - self.started),
            "server_time": time.time(),
            "messages_total": self.msg_total,
            "msg_rate": self.msg_rate(),
            "tracks": tracks,
            "alerts_count": self.store.count(),
            "alerts_by_severity": self.store.by_severity(),
            "model_trained_on": self.model.n_train,
            "auto_attacks": self.auto_attacks,
        }
