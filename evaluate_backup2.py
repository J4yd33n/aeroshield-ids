
"""
evaluate.py - reliable benchmark for AeroShield IDS.

Features:
- One-to-one attack/alert matching
- Event-level precision, recall and F1
- Per-attack detection and classification
- Clean-traffic false alerts per hour
- Benign-message false-alert rate
- Processing time per message and batch
- Multiple independent random seeds

The detector never receives simulator ground-truth labels.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from typing import Any, Dict, List, Optional

from adsb_sim import ATTACK_TYPES, Simulator
from detector import Detector

GRACE_S = 6.0


def safe_median(values):
    return round(statistics.median(values), 3) if values else None


def f1_score(precision, recall):
    if precision is None or recall is None:
        return None
    if precision + recall == 0:
        return 0.0
    return round(2 * precision * recall / (precision + recall), 3)


def match_alerts(attacks, alerts, grace=GRACE_S):
    """
    Match each alert to at most one attack.
    Match only the same ICAO and attack time window.
    """

    candidates = []

    for attack_index, attack in enumerate(attacks):
        end = attack.end if attack.end is not None else (
            attack.start + attack.duration
        )

        for alert_index, alert in enumerate(alerts):
            if alert["icao"] != attack.icao:
                continue

            if attack.start - 1.0 <= alert["ts"] <= end + grace:
                candidates.append((
                    abs(alert["ts"] - attack.start),
                    attack_index,
                    alert_index
                ))

    candidates.sort()

    matched_attacks = {}
    matched_alerts = set()

    for _, attack_index, alert_index in candidates:
        if attack_index in matched_attacks:
            continue

        if alert_index in matched_alerts:
            continue

        matched_attacks[attack_index] = alert_index
        matched_alerts.add(alert_index)

    return matched_attacks, matched_alerts


def score_run(attacks, alerts, now=None):
    attacks = list(attacks)

    matched_attacks, matched_alerts = match_alerts(
        attacks, alerts
    )

    rows = []

    for i, attack in enumerate(attacks):
        end = attack.end if attack.end is not None else (
            attack.start + attack.duration
        )

        alert_index = matched_attacks.get(i)
        alert = alerts[alert_index] if alert_index is not None else None

        detected = alert is not None

        rows.append({
            "id": attack.id,
            "type": attack.type,
            "icao": attack.icao,
            "detected": detected,
            "classified": (
                detected and alert["attack"] == attack.type
            ),
            "delay_s": (
                round(max(0.0, alert["ts"] - attack.start), 2)
                if detected else None
            ),
            "alert_type": alert["attack"] if detected else None,
            "active": attack.end is None,
            "judged": not (
                attack.end is None
                and now is not None
                and now < end
                and not detected
            )
        })

    judged = [r for r in rows if r["judged"]]

    detected_rows = [r for r in judged if r["detected"]]

    true_positives = len(matched_alerts)
    false_positives = len(alerts) - true_positives

    precision = (
        true_positives / len(alerts)
        if alerts else None
    )

    recall = (
        len(detected_rows) / len(judged)
        if judged else None
    )

    classification_accuracy = (
        sum(r["classified"] for r in detected_rows)
        / len(detected_rows)
        if detected_rows else None
    )

    per_type = {}

    for attack_type in ATTACK_TYPES:
        group = [
            r for r in judged
            if r["type"] == attack_type
        ]

        detected_group = [
            r for r in group if r["detected"]
        ]

        per_type[attack_type] = {
            "attacks": len(group),
            "detected": len(detected_group),
            "recall": (
                round(len(detected_group) / len(group), 3)
                if group else None
            ),
            "classified": sum(
                r["classified"] for r in detected_group
            ),
        }

    return {
        "attacks": len(judged),
        "detected": len(detected_rows),
        "true_alerts": true_positives,
        "false_alerts": false_positives,
        "alerts": len(alerts),
        "precision": (
            round(precision, 3) if precision is not None else None
        ),
        "recall": (
            round(recall, 3) if recall is not None else None
        ),
        "f1": f1_score(precision, recall),
        "classification_accuracy": (
            round(classification_accuracy, 3)
            if classification_accuracy is not None else None
        ),
        "median_delay_s": safe_median([
            r["delay_s"] for r in detected_rows
        ]),
        "per_type": per_type,
        "rows": rows,
    }


def run_sim(
    model,
    seed,
    duration=900,
    attack_every=40,
    first_attack=60,
    mode="hybrid",
    clean=False,
    n_aircraft=18,
):
    use_rules = mode in ("hybrid", "rules")
    use_if = mode in ("hybrid", "iforest")

    det = Detector(
        model=model if use_if else None,
        use_rules=use_rules,
        use_iforest=use_if,
    )

    sim = Simulator(
        n_aircraft=n_aircraft,
        seed=seed,
    )

    t0 = 1_800_000_000.0

    alerts = []
    total_messages = 0
    batch_times = []
    message_times = []

    k_attack = 0

    for k in range(duration):
        now = t0 + k

        if (
            not clean
            and k >= first_attack
            and (k - first_attack) % attack_every == 0
        ):
            sim.start_attack(
                ATTACK_TYPES[k_attack % len(ATTACK_TYPES)],
                now,
            )
            k_attack += 1

        # Preserve the simulator's original batch boundaries.
        msgs = [
            message
            for message, _ in sim.step(1.0, now)
        ]

        total_messages += len(msgs)

        start = time.perf_counter()
        batch_alerts = det.process_batch(msgs)
        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000.0

        alerts.extend(batch_alerts)

        batch_times.append(elapsed_ms)

        if msgs:
            message_times.append(
                elapsed_ms / len(msgs)
            )

    return {
        "sim": sim,
        "alerts": alerts,
        "messages": total_messages,
        "batch_times": batch_times,
        "message_times": message_times,
        "duration": duration,
        "end_time": t0 + duration - 1,
    }


def aggregate_runs(runs):
    attacks = sum(r["attacks"] for r in runs)
    detected = sum(r["detected"] for r in runs)
    true_alerts = sum(r["true_alerts"] for r in runs)
    false_alerts = sum(r["false_alerts"] for r in runs)
    total_alerts = sum(r["alerts"] for r in runs)

    precision = (
        true_alerts / total_alerts
        if total_alerts else None
    )

    recall = (
        detected / attacks
        if attacks else None
    )

    return {
        "attacks": attacks,
        "detected": detected,
        "recall": round(recall, 3) if recall is not None else None,
        "true_alerts": true_alerts,
        "false_alerts": false_alerts,
        "alerts": total_alerts,
        "precision": (
            round(precision, 3)
            if precision is not None else None
        ),
        "f1": f1_score(precision, recall),
        "median_delay_s": safe_median([
            row["delay_s"]
            for run in runs
            for row in run["rows"]
            if row["detected"]
        ]),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--json",
        default="benchmark_results.json",
    )

    args = parser.parse_args()

    from ml_model import train_baseline

    start = time.perf_counter()
    model = train_baseline()

    print(
        f"Baseline trained on {model.n_train:,} clean messages "
        f"in {time.perf_counter() - start:.2f}s\n"
    )

    seeds = (
        [101]
        if args.quick
        else [101, 202, 303, 404, 505]
    )

    results = {
        "seeds": seeds,
        "modes": {},
        "clean_test": {},
    }

    for mode in ("rules", "iforest", "hybrid"):
        runs = []
        all_message_times = []
        all_batch_times = []

        print(f"Running {mode.upper()} benchmark...")

        for seed in seeds:
            result = run_sim(
                model=model,
                seed=seed,
                mode=mode,
            )

            scored = score_run(
                result["sim"].attacks,
                result["alerts"],
                now=result["end_time"],
            )

            runs.append(scored)
            all_message_times.extend(
                result["message_times"]
            )
            all_batch_times.extend(
                result["batch_times"]
            )

        aggregate = aggregate_runs(runs)

        aggregate["median_ms_per_message"] = safe_median(
            all_message_times
        )

        aggregate["median_ms_per_batch"] = safe_median(
            all_batch_times
        )

        aggregate["per_type"] = {}

        for attack_type in ATTACK_TYPES:
            group = [
                row
                for run in runs
                for row in run["rows"]
                if row["type"] == attack_type
                and row["judged"]
            ]

            detected_group = [
                row for row in group if row["detected"]
            ]

            aggregate["per_type"][attack_type] = {
                "attacks": len(group),
                "detected": len(detected_group),
                "classified": sum(
                    row["classified"]
                    for row in detected_group
                ),
                "recall": (
                    round(
                        len(detected_group) / len(group), 3
                    )
                    if group else None
                ),
            }

        results["modes"][mode] = aggregate

    # Independent clean-traffic evaluation.
    clean_seeds = (
        [909]
        if args.quick
        else [909, 910, 911]
    )

    clean_alerts = 0
    clean_messages = 0
    clean_hours = 0.0
    clean_batch_times = []
    clean_message_times = []

    for seed in clean_seeds:
        result = run_sim(
            model=model,
            seed=seed,
            duration=1800,
            clean=True,
            mode="hybrid",
        )

        clean_alerts += len(result["alerts"])
        clean_messages += result["messages"]
        clean_hours += result["duration"] / 3600.0

        clean_batch_times.extend(
            result["batch_times"]
        )
        clean_message_times.extend(
            result["message_times"]
        )

    results["clean_test"] = {
        "simulated_hours": clean_hours,
        "messages": clean_messages,
        "false_alerts": clean_alerts,
        "false_alerts_per_hour": round(
            clean_alerts / clean_hours, 3
        ),
        "false_alerts_per_10000_messages": round(
            clean_alerts / clean_messages * 10000, 3
        ) if clean_messages else None,
        "median_ms_per_message": safe_median(
            clean_message_times
        ),
        "median_ms_per_batch": safe_median(
            clean_batch_times
        ),
    }

    for mode, result in results["modes"].items():
        print(f"\n== {mode.upper()} ==")
        print(
            f"Attacks detected: {result['detected']}/"
            f"{result['attacks']}"
        )
        print(
            f"Precision: {result['precision']} | "
            f"Recall: {result['recall']} | "
            f"F1: {result['f1']}"
        )
        print(
            f"Median delay: {result['median_delay_s']}s"
        )
        print(
            f"Processing: {result['median_ms_per_message']} "
            f"ms/message"
        )

    print("\n== CLEAN TRAFFIC ==")
    print(
        f"Simulated hours: "
        f"{results['clean_test']['simulated_hours']}"
    )
    print(
        f"False alerts: "
        f"{results['clean_test']['false_alerts']}"
    )
    print(
        f"False alerts/hour: "
        f"{results['clean_test']['false_alerts_per_hour']}"
    )
    print(
        f"False alerts per 10,000 messages: "
        f"{results['clean_test']['false_alerts_per_10000_messages']}"
    )

    with open(args.json, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    print(f"\nSaved results to {args.json}")


if __name__ == "__main__":
    main()
