"""
detector.py - hybrid ADS-B intrusion detector.

Layer 1  Protocol / physics validation (explainable rules)
Layer 2  Isolation Forest behavioural baseline (ml_model.BaselineModel)
Layer 3  Score fusion -> one alert with a score, severity and a human-readable reason

The detector only ever sees decoded ADS-B messages. It never sees ground-truth labels.
"""
from __future__ import annotations

import math
import re
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple

from adsb_sim import dist_from_center_nm

# â”€â”€ thresholds (all in one place so they can be justified / tuned) â”€â”€â”€â”€â”€â”€â”€â”€â”€
MAX_SPEED_KT = 900.0        # implied ground speed above this is impossible for airliners
MIN_JUMP_NM = 1.0           # ignore tiny displacements (receiver noise)
HEADING_TOL_DEG = 8.0       # reported heading vs bearing actually travelled
HEADING_LOOKBACK_S = 2.5
HEADING_MIN_DISP_NM = 0.15
RATE_WINDOW_S = 2.0
RATE_LIMIT = 6              # msgs per ICAO per RATE_WINDOW_S (normal is about 2)
BIRTH_MAX_RADIUS_NM = 140.0 # high-altitude aircraft are visible far beyond this
BIRTH_MIN_ALT_FT = 15000.0
WARMUP_S = 20.0             # no "new track" alerts while the initial picture builds
TRACK_TTL_S = 60.0
COOLDOWN_S = 30.0
DUP_WINDOW_S = 8.0
IF_PERSIST = 3              # consecutive Isolation-Forest flags needed for an IF-only alert

FEATURE_NAMES = ["log_speed_resid", "heading_resid_deg", "dt_s",
                 "rate_2s", "track_age_s", "dist_center_nm"]

ICAO_RE = re.compile(r"^[0-9A-F]{6}$")


def severity(score: float) -> str:
    if score > 0.90:
        return "CRITICAL"
    if score > 0.80:
        return "HIGH"
    if score > 0.65:
        return "MEDIUM"
    return "LOW"


_SEV_RANK = {"LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}


def _delta_nm(lat1: float, lon1: float, lat2: float, lon2: float) -> Tuple[float, float]:
    dy = (lat2 - lat1) * 60.0
    dx = (lon2 - lon1) * 60.0 * math.cos(math.radians((lat1 + lat2) / 2.0))
    return dx, dy


def _bearing(dx: float, dy: float) -> float:
    return math.degrees(math.atan2(dx, dy)) % 360.0


def _ang_diff(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


@dataclass
class Finding:
    attack: str
    score: float
    reason: str
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Track:
    icao: str
    callsign: str
    first_ts: float
    last_ts: float
    suspect_birth: bool
    msgs: Deque[Dict[str, Any]] = field(default_factory=lambda: deque(maxlen=12))
    rate: Deque[float] = field(default_factory=lambda: deque(maxlen=200))
    jumps: Deque[float] = field(default_factory=lambda: deque(maxlen=8))
    if_streak: int = 0
    last: Optional[Dict[str, Any]] = None


@dataclass
class _Pending:
    m: Dict[str, Any]
    tr: Optional[Track]
    findings: List[Finding]
    features: Optional[List[float]]


class Detector:
    def __init__(self, model=None, use_rules: bool = True, use_iforest: bool = True,
                 collect_features: bool = False) -> None:
        self.model = model
        self.use_rules = use_rules
        self.use_iforest = bool(
            use_iforest and model is not None and getattr(model, "ready", False)
        )
        self.collect_features = collect_features
        self.collected: List[Tuple[float, List[float]]] = []
        self.tracks: Dict[str, Track] = {}
        self.clock = 0.0
        self.first_ts: Optional[float] = None
        self._cool: Dict[Tuple[str, str], Tuple[float, float]] = {}
        self._jump_pending: Dict[str, Tuple[_Pending, float, float]] = {}
        self.active: Dict[str, Dict[str, Any]] = {}
        self.msg_total = 0

    # â”€â”€ public API â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    def process(self, m: Dict[str, Any]) -> List[Dict[str, Any]]:
        return self.process_batch([m])

    def process_batch(self, msgs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        pend = [self._ingest(m) for m in msgs]
        rows = [p.features for p in pend if p.features is not None]
        scores = self.model.score_batch(rows) if (
            self.model is not None and self.use_iforest and rows
        ) else []

        si = iter(scores)
        scored = {}
        for p in pend:
            scored[id(p)] = (
                next(si) if (p.features is not None and self.use_iforest) else 0.0
            )

        alerts: List[Dict[str, Any]] = []

        # Find duplication confirmations in this batch.
        duplications = {}
        for p in pend:
            for f in p.findings:
                if f.attack == "ICAO_DUPLICATION":
                    duplications[str(p.m.get("icao"))] = f

        # Upgrade an earlier provisional jump when duplication is confirmed.
        for icao, finding in duplications.items():
            pending = self._jump_pending.pop(icao, None)
            if pending is not None:
                old_p, old_deadline, old_score = pending
                old_p.findings = [finding]
                alert = self._finalize(old_p, old_score)
                if alert:
                    alerts.append(alert)

        now = max(
            (float(p.m.get("ts", self.clock)) for p in pend),
            default=self.clock
        )

        # Release provisional findings whose confirmation window expired.
        expired = [
            icao for icao, (_, deadline, _) in self._jump_pending.items()
            if now >= deadline
        ]
        for icao in expired:
            old_p, _, old_score = self._jump_pending.pop(icao)
            alert = self._finalize(old_p, old_score)
            if alert:
                alerts.append(alert)

        # Process this batch's findings.
        for p in pend:
            icao = str(p.m.get("icao"))
            s_if = scored[id(p)]

            top = max(p.findings, key=lambda f: f.score) if p.findings else None
            is_provisional_jump = (
                top is not None
                and top.attack in ("REPLAY_ATTACK", "POSITION_SPOOFING")
                and "jump_nm" in top.details
                and "implied_kt" in top.details
                and icao not in duplications
            )

            if is_provisional_jump:
                # Do not overwrite an earlier pending finding without releasing it.
                previous = self._jump_pending.pop(icao, None)
                if previous is not None:
                    old_p, _, old_score = previous
                    alert = self._finalize(old_p, old_score)
                    if alert:
                        alerts.append(alert)

                ts = float(p.m.get("ts", self.clock))
                self._jump_pending[icao] = (p, ts + 2.5, s_if)
                continue

            alert = self._finalize(p, s_if)
            if alert:
                alerts.append(alert)

        return alerts

    def snapshot(self, now: float, max_age: float = 12.0) -> List[Dict[str, Any]]:
        out = []
        for tr in self.tracks.values():
            if tr.last is None or now - tr.last_ts > max_age:
                continue
            m = tr.last
            dy = (m["lat"] - 6.5774) * 60.0
            dx = (m["lon"] - 3.3212) * 60.0 * math.cos(math.radians(6.5774))
            act = self.active.get(tr.icao)
            alert = None
            if act and now - act["ts"] <= 30.0:
                alert = {k: act[k] for k in ("severity", "attack", "score", "reason")}
            out.append({
                "icao": tr.icao, "callsign": tr.callsign,
                "lat": m["lat"], "lon": m["lon"],
                "x_nm": round(dx, 2), "y_nm": round(dy, 2),
                "alt_ft": m["alt_ft"], "speed_kt": m["speed_kt"], "heading": m["heading"],
                "age_s": round(now - tr.first_ts, 1), "alert": alert,
            })
        return out

    # â”€â”€ phase 1: state update + rules â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    def _valid(self, m: Dict[str, Any]) -> Optional[str]:
        try:
            if not ICAO_RE.match(str(m["icao"])):
                return "ICAO address is not a 24-bit hex value"
            if not (-90 <= m["lat"] <= 90 and -180 <= m["lon"] <= 180):
                return "Latitude/longitude out of range"
            if not (-1500 <= m["alt_ft"] <= 60000):
                return "Altitude out of range"
            if not (0 <= m["speed_kt"] <= 700):
                return "Ground speed out of range"
            if not (0 <= m["heading"] <= 360):
                return "Heading out of range"
        except (KeyError, TypeError):
            return "Malformed message (missing or non-numeric field)"
        return None

    def _expire(self) -> None:
        dead = [k for k, t in self.tracks.items() if self.clock - t.last_ts > TRACK_TTL_S]
        for k in dead:
            del self.tracks[k]

    def _ingest(self, m: Dict[str, Any]) -> _Pending:
        self.msg_total += 1
        bad = self._valid(m)
        if bad:
            return _Pending(m, None, [Finding("PROTOCOL_VIOLATION", 0.7, bad)], None)

        ts = float(m["ts"])
        if self.first_ts is None:
            self.first_ts = ts
        if ts > self.clock:
            self.clock = ts
            self._expire()
        findings: List[Finding] = []
        icao = m["icao"]
        dist_c = dist_from_center_nm(m["lat"], m["lon"])

        tr = self.tracks.get(icao)
        if tr is None:
            armed = (ts - self.first_ts) > WARMUP_S
            suspect = armed and dist_c < BIRTH_MAX_RADIUS_NM and m["alt_ft"] >= BIRTH_MIN_ALT_FT
            tr = Track(icao, m["callsign"], ts, ts, suspect)
            self.tracks[icao] = tr
            if suspect:
                findings.append(Finding(
                    "GHOST_AIRCRAFT", 0.60,
                    f"New track appeared {dist_c:.0f} NM from the site at {m['alt_ft']:,} ft "
                    f"with no approach (aircraft at this altitude are visible beyond {BIRTH_MAX_RADIUS_NM:.0f} NM)",
                    {"dist_nm": round(dist_c, 1)}))
        age = ts - tr.first_ts

        # message rate per ICAO
        tr.rate.append(ts)
        while tr.rate and ts - tr.rate[0] > RATE_WINDOW_S:
            tr.rate.popleft()
        rate = len(tr.rate)
        if rate > RATE_LIMIT:
            findings.append(Finding(
                "MESSAGE_FLOODING", 0.90,
                f"{rate} messages from one ICAO in {RATE_WINDOW_S:.0f} s (normal is about 2)",
                {"msgs": rate}))

        dt = None
        implied = None
        head_res = None
        prev = tr.msgs[-1] if tr.msgs else None
        reset_track = False

        if prev is not None and ts >= prev["ts"]:
            dt = ts - prev["ts"]
            dx, dy = _delta_nm(prev["lat"], prev["lon"], m["lat"], m["lon"])
            dist = math.hypot(dx, dy)
            implied = dist / max(dt, 0.5) * 3600.0

            # impossible position change
            if implied > MAX_SPEED_KT and dist > MIN_JUMP_NM:
                tr.jumps.append(ts)
                recent = [t for t in tr.jumps if ts - t <= DUP_WINDOW_S]
                rel = _ang_diff(_bearing(dx, dy), m["heading"])
                ev = {"jump_nm": round(dist, 1), "implied_kt": int(implied)}
                if len(recent) >= 2:
                    findings.append(Finding(
                        "ICAO_DUPLICATION", 0.90,
                        f"Same ICAO reported from two places {dist:.0f} NM apart "
                        f"({len(recent)} jumps in {DUP_WINDOW_S:.0f} s): two transmitters share this address", ev))
                elif rel > 150:
                    findings.append(Finding(
                        "REPLAY_ATTACK", 0.82,
                        f"Position jumped {dist:.1f} NM backwards along the aircraft's own track "
                        f"(stale position, consistent with replayed messages)", ev))
                else:
                    findings.append(Finding(
                        "POSITION_SPOOFING", 0.88,
                        f"Position changed {dist:.0f} NM in {max(dt, 0.5):.1f} s "
                        f"(implies {int(implied)} kt, limit {int(MAX_SPEED_KT)} kt)", ev))
                reset_track = True

            # altitude rate
            if dt >= 0.9 and not reset_track:
                vr = abs(m["alt_ft"] - prev["alt_ft"]) / dt * 60.0
                if vr > 9000:
                    findings.append(Finding(
                        "POSITION_SPOOFING", 0.75,
                        f"Altitude changed at {int(vr):,} ft/min (physically implausible)", {"vrate_fpm": int(vr)}))

        # reported heading vs bearing actually travelled
        if not reset_track:
            ref = None
            for old in reversed(tr.msgs):
                if old["ts"] <= ts - HEADING_LOOKBACK_S:
                    ref = old
                    break
            if ref is not None:
                dx, dy = _delta_nm(ref["lat"], ref["lon"], m["lat"], m["lon"])
                if math.hypot(dx, dy) >= HEADING_MIN_DISP_NM:
                    head_res = _ang_diff(_bearing(dx, dy), m["heading"])
                    if head_res > HEADING_TOL_DEG:
                        brg = _bearing(dx, dy)
                        if tr.suspect_birth and age < 60:
                            findings.append(Finding(
                                "GHOST_AIRCRAFT", 0.84,
                                f"Reports heading {m['heading']:.0f} deg but moves toward {brg:.0f} deg, "
                                f"and the track appeared from nowhere inside coverage",
                                {"heading_err_deg": round(head_res, 1)}))
                        else:
                            findings.append(Finding(
                                "POSITION_SPOOFING", 0.78,
                                f"Reports heading {m['heading']:.0f} deg but position moves toward {brg:.0f} deg "
                                f"({head_res:.0f} deg error)", {"heading_err_deg": round(head_res, 1)}))

        feats = None
        if prev is not None and dt is not None:
            resid = abs((implied or 0.0) - m["speed_kt"])
            feats = [math.log1p(min(resid, 5000.0)), head_res or 0.0, min(max(dt, 0.0), 10.0),
                     float(rate), min(age, 120.0), dist_c]
            if self.collect_features:
                self.collected.append((ts, feats))

        if reset_track:
            tr.msgs.clear()
        tr.msgs.append(m)
        tr.last = m
        tr.last_ts = ts
        tr.callsign = m["callsign"]
        return _Pending(m, tr, findings, feats)

    # â”€â”€ phase 3: fusion + alert emission â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    def _finalize(self, p: _Pending, s_if: float) -> Optional[Dict[str, Any]]:
        m, tr = p.m, p.tr
        findings = p.findings if self.use_rules else []
        # the forest was trained on established tracks; ignore it while the first picture builds
        if self.first_ts is None or float(m.get("ts", 0)) - self.first_ts < 30.0:
            s_if = 0.0
            if tr is not None:
                tr.if_streak = 0

        if (tr is not None and p.features is not None and self.use_iforest
                and self.first_ts is not None and float(m.get("ts", 0)) - self.first_ts >= 30.0):
            tr.if_streak = tr.if_streak + 1 if s_if > 0 else 0

        if findings:
            top = max(findings, key=lambda f: f.score)
            rule = top.score
            final = 1.0 - (1.0 - rule) * (1.0 - 0.5 * s_if) if self.use_iforest else rule
            source = "RULES+ISOLATION_FOREST" if (self.use_iforest and s_if > 0) else "RULES"
            attack, reason, details = top.attack, top.reason, dict(top.details)
        elif tr is not None and self.use_iforest and tr.if_streak >= IF_PERSIST:
            final = min(0.5 + 0.35 * s_if, 0.85)
            source = "ISOLATION_FOREST"
            attack = "ANOMALOUS_BEHAVIOUR"
            reason = (f"Isolation Forest flagged {tr.if_streak} consecutive messages: "
                      f"kinematics outside the learned normal baseline")
            details = {"if_score": round(s_if, 3)}
            rule = 0.0
        else:
            return None

        ts = float(m.get("ts", self.clock))
        key = (str(m.get("icao")), attack)
        last = self._cool.get(key)
        if last and ts - last[0] <= COOLDOWN_S:
            previous_severity = severity(last[1])
            current_severity = severity(final)

            if _SEV_RANK[current_severity] <= _SEV_RANK[previous_severity]:
                return None

        self._cool[key] = (ts, final)
        if len(self._cool) > 5000:
            self._cool = {k: v for k, v in self._cool.items() if ts - v[0] < COOLDOWN_S}

        sev = severity(final)
        alert = {
            "ts": ts,
            "icao": m.get("icao"),
            "callsign": m.get("callsign"),
            "attack": attack,
            "severity": sev,
            "ml_score": round(final, 3),
            "rule_score": round(rule, 3),
            "if_score": round(s_if, 3),
            "source": source,
            "reason": reason,
            "lat": m.get("lat"), "lon": m.get("lon"), "alt_ft": m.get("alt_ft"),
            "details": details,
        }
        cur = self.active.get(str(m.get("icao")))
        if (cur is None or ts - cur["ts"] > 30.0
                or _SEV_RANK[sev] >= _SEV_RANK[cur["severity"]]):
            self.active[str(m.get("icao"))] = {
                "ts": ts, "severity": sev, "attack": attack, "score": round(final, 3), "reason": reason}
        return alert


