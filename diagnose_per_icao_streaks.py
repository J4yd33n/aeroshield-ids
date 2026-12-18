import numpy as np
from collections import defaultdict

from adsb_sim import Simulator
from detector import Detector, IF_PERSIST
from ml_model import train_baseline


DURATION = 3600
T0 = 1_900_000_000.0
PERCENTILES = [0.3, 0.5, 1.0, 2.0, 5.0]


class CapturingDetector(Detector):
    def __init__(self):
        super().__init__(model=None, collect_features=False)
        self.captured = []

    def _ingest(self, message):
        pending = super()._ingest(message)
        self.captured.append((pending.m, pending.features))
        return pending


def get_streak_stats(aircraft, threshold):
    total_streaks = 0
    aircraft_triggered = 0
    longest = 0
    streak_lengths = []

    for messages in aircraft.values():
        messages.sort(key=lambda item: item[0])
        current = 0
        aircraft_has_triggered = False

        for ts, decision in messages:
            if decision < threshold:
                current += 1
            else:
                if current:
                    streak_lengths.append(current)
                current = 0

            longest = max(longest, current)

            if current >= IF_PERSIST:
                aircraft_has_triggered = True

        if current:
            streak_lengths.append(current)

        if aircraft_has_triggered:
            aircraft_triggered += 1

    total_streaks = sum(
        length >= IF_PERSIST for length in streak_lengths
    )

    return {
        "aircraft_triggered": aircraft_triggered,
        "total_streaks": total_streaks,
        "longest": longest,
        "all_streaks": len(streak_lengths),
    }


print("Training baseline...")
model = train_baseline()

print("\nCollecting independent clean traffic...")
sim = Simulator(n_aircraft=18, seed=3030)
det = CapturingDetector()

records = []
sequence = 0

for k in range(DURATION):
    now = T0 + k
    pairs = sim.step(1.0, now)

    start = len(det.captured)
    det.process_batch([m for m, _ in pairs])

    for message, features in det.captured[start:]:
        if features is None or k < 30:
            continue

        records.append((
            str(message["icao"]),
            float(message["ts"]),
            sequence,
            features
        ))
        sequence += 1

print(f"Clean scored messages: {len(records):,}")

X = np.asarray([r[3] for r in records], dtype=float)
decisions = model.forest.decision_function(X)

aircraft_count = len(set(r[0] for r in records))

print(f"Aircraft observed: {aircraft_count}")
print(f"IF persistence requirement: {IF_PERSIST}")

print("\nPER-ICAO CLEAN TRAFFIC RESULTS")
print("=" * 65)

for percentile in PERCENTILES:
    threshold = float(np.percentile(decisions, percentile))

    aircraft = defaultdict(list)

    for record, decision in zip(records, decisions):
        icao, ts, seq, features = record
        aircraft[icao].append((ts, float(decision)))

    stats = get_streak_stats(aircraft, threshold)

    print(f"\nThreshold: {percentile}% ({threshold:.6f})")
    print(f"Aircraft with an IF alert streak: {stats['aircraft_triggered']}")
    print(f"Total qualifying streaks: {stats['total_streaks']}")
    print(f"Longest per-aircraft streak: {stats['longest']}")
    print(f"All per-aircraft streaks: {stats['all_streaks']}")

print("\nPer-ICAO diagnostic complete.")
print("No production detector files were modified.")
