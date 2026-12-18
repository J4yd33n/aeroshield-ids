"""
evaluate.py - score alerts against simulator ground truth, and run benchmarks.

    python evaluate.py                # full benchmark + ablation (rules / forest / hybrid)
    python evaluate.py --quick        # one seed

The detector never sees labels. Only this module compares alerts to attacks.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from typing import Any, Dict, Iterable, List, Optional

from adsb_sim import ATTACK_TYPES, Simulator
from detector import Detector

GRACE_S = 6.0   # alerts raised this long after an attack ends still count (end-of-attack jump)


def score_run(attacks: Iterable[Any], alerts: List[Dict[str, Any]],
              grace: float = GRACE_S, now: Optional[float] = None) -> Dict[str, Any]:
    attacks = list(attacks)
    rows = []
    matched = set()
    for a in attacks:
        end = a.end if a.end is not None else (a.start + a.duration)
        if a.end is None and now is not None and now < end:
            end = now
        hits = []
        for i, al in enumerate(alerts):
            # simulator ticks are 1 s, so burst messages can be stamped up to 1 s before the tick
            if al["icao"] == a.icao and a.start - 1.0 <= al["ts"] <= end + grace:
                hits.append(al)
                matched.add(i)
        hits.sort(key=lambda x: x["ts"])
        rows.append({
            "id": a.id, "type": a.type, "icao": a.icao, "start": a.start,
            "detected": bool(hits),
            "delay_s": round(max(0.0, hits[0]["ts"] - a.start), 2) if hits else None,
            "classified": any(h["attack"] == a.type for h in hits),
            "alerts": len(hits),
            "active": a.end is None,
        })
    # attacks still running and not yet detected are not judged yet
    judged = [r for r in rows if not (r["active"] and not r["detected"])]
    det = [r for r in judged if r["detected"]]
    delays = [r["delay_s"] for r in det]
    tp = len(matched)
    total = len(alerts)
    per_type: Dict[str, Dict[str, Any]] = {}
    for t in ATTACK_TYPES:
        rs = [r for r in judged if r["type"] == t]
        if rs:
            d = [r for r in rs if r["detected"]]
            per_type[t] = {
                "attacks": len(rs), "detected": len(d),
                "classified": sum(1 for r in d if r["classified"]),
                "median_delay_s": round(statistics.median([r["delay_s"] for r in d]), 2) if d else None,
            }
    return {
        "attacks": len(judged),
        "detected": len(det),
        "recall": round(len(det) / len(judged), 3) if judged else None,
        "classified": sum(1 for r in det if r["classified"]),
        "classification_acc": round(sum(1 for r in det if r["classified"]) / len(det), 3) if det else None,
        "median_delay_s": round(statistics.median(delays), 2) if delays else None,
        "max_delay_s": round(max(delays), 2) if delays else None,
        "alerts": total,
        "true_alerts": tp,
        "false_alerts": total - tp,
        "precision": round(tp / total, 3) if total else None,
        "per_type": per_type,
        "rows": rows,
    }


def run_sim(model, seed: int, duration: int = 900, attack_every: int = 40,
            first_attack: int = 60, mode: str = "hybrid", clean: bool = False,
            n_aircraft: int = 18):
    use_rules = mode in ("hybrid", "rules")
    use_if = mode in ("hybrid", "iforest")
    det = Detector(model=model if use_if else None, use_rules=use_rules, use_iforest=use_if)
    sim = Simulator(n_aircraft=n_aircraft, seed=seed)
    t0 = 1_800_000_000.0
    alerts: List[Dict[str, Any]] = []
    nmsg = 0
    lat_ms: List[float] = []
    k_attack = 0
    for k in range(duration):
        now = t0 + k
        if not clean and k >= first_attack and (k - first_attack) % attack_every == 0:
            sim.start_attack(ATTACK_TYPES[k_attack % len(ATTACK_TYPES)], now)
            k_attack += 1
        msgs = [m for m, _ in sim.step(1.0, now)]
        nmsg += len(msgs)
        s = time.perf_counter()
        alerts.extend(det.process_batch(msgs))
        if msgs:
            lat_ms.append((time.perf_counter() - s) * 1000.0 / len(msgs))
    return sim, alerts, nmsg, lat_ms


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--json", default="benchmark_results.json")
    args = ap.parse_args()

    try:
        import ml_model
    except ImportError as exc:
        raise ImportError(
            "Could not import ml_model. "
            "Ensure ml_model.py defines and exports train_baseline."
        ) from exc
    train_baseline = getattr(ml_model, "train_baseline", None)
    if not callable(train_baseline):
        raise ImportError(
            "ml_model does not export a callable train_baseline function. "
            "Ensure ml_model.py defines and exports train_baseline."
        )
    t = time.time()
    model = train_baseline()
    n_train = getattr(model, "n_train", None)
    trained_on = f"{n_train:,}" if isinstance(n_train, int) else "an unknown number of"
    print(f"Baseline trained on {trained_on} clean messages in {time.time() - t:.1f}s\n")

    seeds = [101] if args.quick else [101, 202, 303, 404, 505]
    out: Dict[str, Any] = {"seeds": seeds, "modes": {}}
    for mode in ("rules", "iforest", "hybrid"):
        runs = []
        lat: List[float] = []
        for sd in seeds:
            sim, alerts, nmsg, l = run_sim(model, sd, mode=mode)
            runs.append(score_run(sim.attacks, alerts))
            lat.extend(l)
        n = sum(r["attacks"] for r in runs)
        d = sum(r["detected"] for r in runs)
        c = sum(r["classified"] for r in runs)
        ta = sum(r["true_alerts"] for r in runs)
        al = sum(r["alerts"] for r in runs)
        delays = [x["delay_s"] for r in runs for x in r["rows"] if x["detected"]]
        out["modes"][mode] = {
            "attacks": n, "detected": d, "recall": round(d / n, 3),
            "classified": c, "classification_acc": round(c / d, 3) if d else None,
            "alerts": al, "true_alerts": ta, "precision": round(ta / al, 3) if al else None,
            "median_delay_s": round(statistics.median(delays), 2) if delays else None,
            "median_ms_per_msg": round(statistics.median(lat), 3),
            "per_type": {},
        }
        for tname in ATTACK_TYPES:
            rs = [x for r in runs for x in r["rows"] if x["type"] == tname]
            dd = [x for x in rs if x["detected"]]
            out["modes"][mode]["per_type"][tname] = {
                "attacks": len(rs), "detected": len(dd),
                "classified": sum(1 for x in dd if x["classified"]),
                "median_delay_s": round(statistics.median([x["delay_s"] for x in dd]), 2) if dd else None,
            }

    # false-alarm rate on clean traffic
    hrs = 0.0
    fa = 0
    for sd in ([909] if args.quick else [909, 910, 911]):
        sim, alerts, nmsg, _ = run_sim(model, sd, duration=1800, clean=True, mode="hybrid")
        fa += len(alerts)
        hrs += 1800 / 3600.0
    out["clean_false_alerts_per_hour"] = round(fa / hrs, 2)
    out["clean_hours"] = hrs

    for mode, r in out["modes"].items():
        print(f"== {mode.upper():8s} recall {r['detected']}/{r['attacks']} ({r['recall']:.0%})  "
              f"type-correct {r['classified']}/{r['detected']}  precision {r['precision']}  "
              f"median delay {r['median_delay_s']}s  {r['median_ms_per_msg']} ms/msg")
    print(f"\nClean traffic ({hrs:.1f} h simulated): {out['clean_false_alerts_per_hour']} false alerts/hour")
    print("\nHybrid, per attack type:")
    for tname, v in out["modes"]["hybrid"]["per_type"].items():
        print(f"  {tname:20s} detected {v['detected']}/{v['attacks']}  "
              f"type-correct {v['classified']}/{v['detected']}  median delay {v['median_delay_s']}s")
    with open(args.json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {args.json}")


if __name__ == "__main__":
    main()
