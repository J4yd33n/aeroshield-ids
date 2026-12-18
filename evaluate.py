
"""
evaluate.py - incident-aware AeroShield IDS benchmark.

Measures:
- Incident-level detection recall
- Notification-level precision
- Classification accuracy
- Duplicate notifications during known attack windows
- Unmatched notifications outside known attack windows
- Clean-traffic alert rate
- Processing performance
- Per-seed and per-attack diagnostic records

Ground-truth labels are never passed to the detector.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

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


def attack_end(attack):
    return attack.end if attack.end is not None else (
        attack.start + attack.duration
    )


def alert_details(alert):
    return {
        "ts": alert.get("ts"),
        "icao": alert.get("icao"),
        "callsign": alert.get("callsign"),
        "attack": alert.get("attack"),
        "severity": alert.get("severity"),
        "ml_score": alert.get("ml_score"),
        "rule_score": alert.get("rule_score"),
        "if_score": alert.get("if_score"),
        "source": alert.get("source"),
        "reason": alert.get("reason"),
        "lat": alert.get("lat"),
        "lon": alert.get("lon"),
    }


def match_alerts(attacks, alerts, grace=GRACE_S):
    """
    One-to-one matching.

    Prefer the earliest valid alert after attack start.
    Alerts must have the same ICAO and fall within the
    attack window, including the grace period.
    """

    candidates = []

    for attack_index, attack in enumerate(attacks):
        end = attack_end(attack)

        for alert_index, alert in enumerate(alerts):
            if str(alert.get("icao")) != str(attack.icao):
                continue

            if attack.start - 1.0 <= alert["ts"] <= end + grace:
                delay = alert["ts"] - attack.start

                candidates.append((
                    max(0.0, delay),
                    abs(delay),
                    attack_index,
                    alert_index,
                ))

    candidates.sort()

    matched_attacks = {}
    matched_alerts = set()

    for _, _, attack_index, alert_index in candidates:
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
        end = attack_end(attack)

        alert_index = matched_attacks.get(i)
        alert = alerts[alert_index] if alert_index is not None else None

        detected = alert is not None
        classified = (
            detected and alert["attack"] == attack.type
        )

        rows.append({
            "id": attack.id,
            "type": attack.type,
            "icao": attack.icao,
            "start": attack.start,
            "end": end,
            "detected": detected,
            "classified": classified,
            "delay_s": (
                round(max(0.0, alert["ts"] - attack.start), 2)
                if detected else None
            ),
            "alert": alert_details(alert) if detected else None,
            "active": attack.end is None,
            "judged": not (
                attack.end is None
                and now is not None
                and now < end
                and not detected
            ),
        })

    # Only count attacks whose evaluation window has completed.
    judged = [r for r in rows if r["judged"]]

    # All alerts not matched one-to-one to an attack.
    unmatched = [
        (i, alert)
        for i, alert in enumerate(alerts)
        if i not in matched_alerts
    ]

    duplicate_notifications = []
    outside_attack_window = []

    for alert_index, alert in unmatched:
        related = []

        for attack_index, attack in enumerate(attacks):
            end = attack_end(attack)

            if (
                str(alert.get("icao")) == str(attack.icao)
                and attack.start - 1.0 <= alert["ts"] <= end + GRACE_S
            ):
                related.append(attack_index)

        record = {
            "alert_index": alert_index,
            **alert_details(alert),
        }

        if related:
            record["related_attack_ids"] = [
                attacks[i].id for i in related
            ]
            duplicate_notifications.append(record)
        else:
            outside_attack_window.append(record)

    detected_rows = [
        r for r in judged if r["detected"]
    ]

    judged_ids = {
        r["id"] for r in judged
    }

    judged_matched_alerts = {
        matched_attacks[i]
        for i, attack in enumerate(attacks)
        if attack.id in judged_ids and i in matched_attacks
    }

    true_positives = len(judged_matched_alerts)

    # Unmatched notifications are not automatically false positives.
    # This field preserves the conventional unmatched-alert count.
    false_positives = len(alerts) - len(matched_alerts)

    judged_alert_count = (
        true_positives + false_positives
    )

    precision = (
        true_positives / judged_alert_count
        if judged_alert_count else None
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
            "classified": sum(
                r["classified"] for r in detected_group
            ),
            "recall": (
                round(len(detected_group) / len(group), 3)
                if group else None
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
        "duplicate_notifications": len(duplicate_notifications),
        "alerts_outside_attack_windows": len(outside_attack_window),
        "per_type": per_type,
        "rows": rows,
        "unmatched_alert_details": unmatched,
        "duplicate_notification_details": duplicate_notifications,
        "outside_attack_window_details": outside_attack_window,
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

        # Keep original batch boundaries.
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
        true_alerts / (true_alerts + false_alerts)
        if true_alerts + false_alerts else None
    )

    recall = detected / attacks if attacks else None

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
            if row["detected"] and row["judged"]
        ]),
        "duplicate_notifications": sum(
            r["duplicate_notifications"] for r in runs
        ),
        "alerts_outside_attack_windows": sum(
            r["alerts_outside_attack_windows"] for r in runs
        ),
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

    seeds = [101] if args.quick else [101, 202, 303, 404, 505]

    results = {
        "seeds": seeds,
        "modes": {},
        "run_details": {},
        "clean_test": {},
    }

    for mode in ("rules", "iforest", "hybrid"):
        runs = []
        all_message_times = []
        all_batch_times = []
        detailed_runs = []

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

            detailed_runs.append({
                "seed": seed,
                "attacks": scored["rows"],
                "alerts": [
                    alert_details(a)
                    for a in result["alerts"]
                ],
                "unmatched_alerts": scored["unmatched_alert_details"],
                "duplicate_notifications": scored[
                    "duplicate_notification_details"
                ],
                "outside_attack_windows": scored[
                    "outside_attack_window_details"
                ],
            })

            all_message_times.extend(result["message_times"])
            all_batch_times.extend(result["batch_times"])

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
                if row["type"] == attack_type and row["judged"]
            ]

            detected_group = [
                row for row in group if row["detected"]
            ]

            aggregate["per_type"][attack_type] = {
                "attacks": len(group),
                "detected": len(detected_group),
                "classified": sum(
                    row["classified"] for row in detected_group
                ),
                "recall": (
                    round(len(detected_group) / len(group), 3)
                    if group else None
                ),
            }

        results["modes"][mode] = aggregate
        results["run_details"][mode] = detailed_runs

    # Independent clean-traffic evaluation.
    clean_seeds = [909] if args.quick else [909, 910, 911]

    clean_alerts = 0
    clean_messages = 0
    clean_hours = 0.0
    clean_batch_times = []
    clean_message_times = []
    clean_details = []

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

        clean_batch_times.extend(result["batch_times"])
        clean_message_times.extend(result["message_times"])

        clean_details.append({
            "seed": seed,
            "alerts": [
                alert_details(a) for a in result["alerts"]
            ],
            "messages": result["messages"],
        })

    results["clean_test"] = {
        "simulated_hours": clean_hours,
        "messages": clean_messages,
        "false_alerts": clean_alerts,
        "false_alerts_per_hour": round(
            clean_alerts / clean_hours, 3
        ) if clean_hours else None,
        "false_alerts_per_10000_messages": round(
            clean_alerts / clean_messages * 10000, 3
        ) if clean_messages else None,
        "median_ms_per_message": safe_median(clean_message_times),
        "median_ms_per_batch": safe_median(clean_batch_times),
        "runs": clean_details,
    }

    for mode, result in results["modes"].items():
        print(f"\n== {mode.upper()} ==")
        print(
            f"Incidents detected: {result['detected']}/"
            f"{result['attacks']}"
        )
        print(
            f"Notification precision: {result['precision']} | "
            f"Recall: {result['recall']} | F1: {result['f1']}"
        )
        print(
            f"Duplicate notifications: "
            f"{result['duplicate_notifications']}"
        )
        print(
            f"Alerts outside attack windows: "
            f"{result['alerts_outside_attack_windows']}"
        )
        print(
            f"Median delay: {result['median_delay_s']}s"
        )
        print(
            f"Processing: {result['median_ms_per_message']} ms/message"
        )

    print("\n== CLEAN TRAFFIC ==")
    print(f"Simulated hours: {results['clean_test']['simulated_hours']}")
    print(f"Alerts: {results['clean_test']['false_alerts']}")
    print(
        f"Alerts/hour: "
        f"{results['clean_test']['false_alerts_per_hour']}"
    )

    with open(args.json, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    print(f"\nSaved detailed results to {args.json}")


if __name__ == "__main__":
    main()
