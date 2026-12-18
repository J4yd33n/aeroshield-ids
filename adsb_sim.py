"""
adsb_sim.py - simulated ADS-B traffic with controlled, labelled attack scenarios.

Message schema (what a receiver would decode):
    icao, callsign, lat, lon, alt_ft, speed_kt, heading, ts

Ground truth (which messages belong to an attack) stays inside the simulator.
Only the evaluator reads it; the detector never sees labels.
"""
from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple

# Receiver site: DNMM, Murtala Muhammed International Airport, Lagos
CENTER_LAT, CENTER_LON = 6.5774, 3.3212
RANGE_NM = 252.0          # radar display range
DESPAWN_NM = 200.0        # aircraft leaving this radius are replaced
POS_NOISE_DEG = 0.00006   # ~0.004 NM of receiver position noise

AIRLINES = ["ETH", "QTR", "NGA", "KQA", "UAL", "DLH", "AFR", "BAW",
            "THY", "MSR", "ASL", "ARA", "SKY", "RAM", "SAA"]

ATTACK_TYPES = [
    "GHOST_AIRCRAFT",
    "POSITION_SPOOFING",
    "ICAO_DUPLICATION",
    "REPLAY_ATTACK",
    "MESSAGE_FLOODING",
]
ATTACK_DURATION = {
    "GHOST_AIRCRAFT": 25,
    "POSITION_SPOOFING": 20,
    "ICAO_DUPLICATION": 20,
    "REPLAY_ATTACK": 20,
    "MESSAGE_FLOODING": 8,
}
VICTIM_TYPES = {"POSITION_SPOOFING", "ICAO_DUPLICATION", "REPLAY_ATTACK"}


def move(lat: float, lon: float, hdg_deg: float, dist_nm: float) -> Tuple[float, float]:
    r = math.radians(hdg_deg)
    lat2 = lat + dist_nm * math.cos(r) / 60.0
    lon2 = lon + dist_nm * math.sin(r) / (60.0 * math.cos(math.radians(lat)))
    return lat2, lon2


def dist_from_center_nm(lat: float, lon: float) -> float:
    dy = (lat - CENTER_LAT) * 60.0
    dx = (lon - CENTER_LON) * 60.0 * math.cos(math.radians(CENTER_LAT))
    return math.hypot(dx, dy)


def _msg(icao: str, callsign: str, lat: float, lon: float, alt: float,
         spd: float, hdg: float, ts: float, rng: random.Random,
         noise: bool = True) -> Dict[str, Any]:
    if noise:
        lat += rng.gauss(0, POS_NOISE_DEG)
        lon += rng.gauss(0, POS_NOISE_DEG)
        spd += rng.gauss(0, 1.5)
    return {
        "icao": icao,
        "callsign": callsign,
        "lat": round(lat, 6),
        "lon": round(lon, 6),
        "alt_ft": int(round(alt / 25.0) * 25),
        "speed_kt": round(spd, 1),
        "heading": round(hdg % 360.0, 1),
        "ts": ts,
    }


@dataclass
class Aircraft:
    icao: str
    callsign: str
    lat: float
    lon: float
    alt_ft: float
    speed_kt: float
    hdg: float
    vrate: float = 0.0
    history: Deque[Tuple[float, float, float, float, float]] = field(
        default_factory=lambda: deque(maxlen=240))

    def advance(self, dt: float, rng: random.Random) -> None:
        self.hdg = (self.hdg + rng.gauss(0, 0.15)) % 360.0
        self.speed_kt = min(max(self.speed_kt + rng.gauss(0, 0.8), 230.0), 500.0)
        self.lat, self.lon = move(self.lat, self.lon, self.hdg,
                                  self.speed_kt * dt / 3600.0)
        self.vrate = max(-1500.0, min(1500.0, self.vrate + rng.gauss(0, 40)))
        self.alt_ft = min(max(self.alt_ft + self.vrate * dt / 60.0, 3000.0), 41000.0)
        self.history.append((self.lat, self.lon, self.alt_ft, self.speed_kt, self.hdg))

    def message(self, ts: float, rng: random.Random) -> Dict[str, Any]:
        return _msg(self.icao, self.callsign, self.lat, self.lon, self.alt_ft,
                    self.speed_kt, self.hdg, ts, rng)


@dataclass
class Attack:
    id: str
    type: str
    icao: str
    start: float
    duration: float
    end: Optional[float] = None
    state: Dict[str, Any] = field(default_factory=dict)


class Simulator:
    def __init__(self, n_aircraft: int = 18, seed: Optional[int] = None) -> None:
        self.rng = random.Random(seed)
        self.aircraft: Dict[str, Aircraft] = {}
        self.attacks: List[Attack] = []   # ground truth, read by the evaluator only
        self._attack_counter = 0
        for _ in range(n_aircraft):
            self._spawn(initial=True)

    # ── helpers ───────────────────────────────────────────────────
    def _taken(self) -> set:
        return set(self.aircraft) | {a.icao for a in self.attacks}

    def _new_hex(self) -> str:
        taken = self._taken()
        while True:
            h = "".join(self.rng.choice("0123456789ABCDEF") for _ in range(6))
            if h not in taken:
                return h

    def _callsign(self) -> str:
        return f"{self.rng.choice(AIRLINES)}{self.rng.randint(100, 999)}"

    def _spawn(self, initial: bool = False) -> Aircraft:
        rng = self.rng
        bearing = rng.uniform(0, 360)
        dist = rng.uniform(25, 170) if initial else rng.uniform(160, 185)
        lat, lon = move(CENTER_LAT, CENTER_LON, bearing, dist)
        ac = Aircraft(
            icao=self._new_hex(),
            callsign=self._callsign(),
            lat=lat, lon=lon,
            alt_ft=float(rng.choice(range(8000, 39001, 1000))),
            speed_kt=rng.uniform(250, 480),
            hdg=(bearing + 180 + rng.uniform(-45, 45)) % 360,
        )
        self.aircraft[ac.icao] = ac
        return ac

    # ── attacks ───────────────────────────────────────────────────
    def start_attack(self, attack_type: str, now: float,
                     icao: Optional[str] = None) -> Optional[Attack]:
        rng = self.rng
        if attack_type not in ATTACK_TYPES:
            return None
        busy = {a.icao for a in self.attacks if a.end is None}
        state: Dict[str, Any] = {}

        if attack_type in ("GHOST_AIRCRAFT", "MESSAGE_FLOODING"):
            lat, lon = move(CENTER_LAT, CENTER_LON, rng.uniform(0, 360), rng.uniform(30, 120))
            state = dict(
                lat=lat, lon=lon, hdg=rng.uniform(0, 360),
                spd=rng.uniform(380, 450),
                alt=float(rng.choice(range(20000, 38001, 1000))),
                callsign=self._callsign(),
                off=rng.choice([-1, 1]) * rng.uniform(100, 170),
            )
            target = self._new_hex()
        else:
            cands = [v for v in self.aircraft.values() if v.icao not in busy]
            if attack_type == "REPLAY_ATTACK":
                cands = [v for v in cands if len(v.history) > 25]
            victim = self.aircraft.get(icao) if icao else None
            if victim is None or victim.icao in busy:
                if not cands:
                    return None
                victim = rng.choice(cands)
            target = victim.icao
            if attack_type == "POSITION_SPOOFING":
                state = dict(mode=rng.choice(["jump", "drift"]),
                             jump_nm=rng.uniform(20, 40),
                             side=rng.choice([-1, 1]))
            elif attack_type == "ICAO_DUPLICATION":
                bearing = rng.uniform(0, 360)
                d = rng.uniform(30, 60)
                state = dict(dx=d * math.sin(math.radians(bearing)),
                             dy=d * math.cos(math.radians(bearing)))
            elif attack_type == "REPLAY_ATTACK":
                state = dict(lag=rng.randint(20, min(90, len(victim.history) - 2)))

        self._attack_counter += 1
        atk = Attack(id=f"A{self._attack_counter:03d}", type=attack_type, icao=target,
                     start=now, duration=ATTACK_DURATION[attack_type], state=state)
        self.attacks.append(atk)
        return atk

    def _attack_messages(self, a: Attack, now: float, dt: float
                         ) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
        rng, st = self.rng, a.state
        lab = {"attack_id": a.id, "type": a.type, "icao": a.icao}

        if a.type == "GHOST_AIRCRAFT":
            st["lat"], st["lon"] = move(st["lat"], st["lon"], st["hdg"], st["spd"] * dt / 3600.0)
            # sloppy attacker: reported heading does not match the motion
            m = _msg(a.icao, st["callsign"], st["lat"], st["lon"], st["alt"],
                     st["spd"], (st["hdg"] + st["off"]) % 360, now, rng)
            return [(m, lab)]

        if a.type == "MESSAGE_FLOODING":
            n, out = 30, []
            lat0, lon0 = st["lat"], st["lon"]
            for k in range(1, n + 1):
                f = k / n
                lat, lon = move(lat0, lon0, st["hdg"], st["spd"] * dt * f / 3600.0)
                m = _msg(a.icao, st["callsign"], lat, lon, st["alt"], st["spd"],
                         st["hdg"], now - dt + dt * f, rng, noise=False)
                out.append((m, lab))
            st["lat"], st["lon"] = move(lat0, lon0, st["hdg"], st["spd"] * dt / 3600.0)
            return out

        v = self.aircraft.get(a.icao)
        if v is None:
            return []

        if a.type == "POSITION_SPOOFING":
            el = now - a.start
            dist = st["jump_nm"] if st["mode"] == "jump" else 0.03 * (el + 1)
            lat, lon = move(v.lat, v.lon, v.hdg + 90 * st["side"], dist)
            return [(_msg(v.icao, v.callsign, lat, lon, v.alt_ft, v.speed_kt, v.hdg, now, rng), lab)]

        if a.type == "ICAO_DUPLICATION":
            lat = v.lat + st["dy"] / 60.0
            lon = v.lon + st["dx"] / (60.0 * math.cos(math.radians(v.lat)))
            return [(_msg(v.icao, v.callsign, lat, lon, v.alt_ft, v.speed_kt, v.hdg, now, rng), lab)]

        if a.type == "REPLAY_ATTACK":
            lag = min(st["lag"], len(v.history) - 1)
            lat, lon, alt, spd, hdg = v.history[-(lag + 1)]
            return [(_msg(v.icao, v.callsign, lat, lon, alt, spd, hdg, now, rng), lab)]

        return []

    # ── main step ─────────────────────────────────────────────────
    def step(self, dt: float, now: float
             ) -> List[Tuple[Dict[str, Any], Optional[Dict[str, Any]]]]:
        """Advance the world by dt seconds. Returns [(message, label_or_None)]."""
        rng = self.rng
        for ac in list(self.aircraft.values()):
            ac.advance(dt, rng)
            if dist_from_center_nm(ac.lat, ac.lon) > DESPAWN_NM:
                del self.aircraft[ac.icao]
                self._spawn(initial=False)

        suppressed = set()
        active: List[Attack] = []
        for a in self.attacks:
            if a.end is not None:
                continue
            if now >= a.start + a.duration:
                a.end = now
                continue
            if a.type in VICTIM_TYPES and a.icao not in self.aircraft:
                a.end = now
                continue
            active.append(a)
            if a.type in ("POSITION_SPOOFING", "REPLAY_ATTACK"):
                suppressed.add(a.icao)   # attacker overpowers the real transmitter

        out: List[Tuple[Dict[str, Any], Optional[Dict[str, Any]]]] = []
        for ac in self.aircraft.values():
            if ac.icao in suppressed:
                continue
            if rng.random() < 0.93:      # ~7% natural message loss
                out.append((ac.message(now, rng), None))
        for a in active:
            out.extend(self._attack_messages(a, now, dt))
        return out
