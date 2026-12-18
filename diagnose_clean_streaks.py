import numpy as np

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


def streak_stats(flags):
    streaks = []
    current = 0

    for flagged in flags:
        if flagged:
            current += 1
        elif current:
            streaks.append(current)
            current = 0

    if current:
        streaks.append(current)

    return {
        "longest": max(streaks, default=0),
        "total": len(streaks),
        "2+": sum(s >= 2 for s in streaks),
        "3+": sum(s >= 3 for s in streaks),
        "5+": sum(s >= 5 for s in streaks),
        "10+": sum(s >= 10 for s in streaks),
    }


print("Training baseline...")
model = train_baseline()

print("\nCollecting independent clean traffic...")
sim = Simulator(n_aircraft=18, seed=3030)
det = CapturingDetector()
features = []

for k in range(DURATION):
    now = T0 + k
    pairs = sim.step(1.0, now)
    start = len(det.captured)
    det.process_batch([m for m, _ in pairs])

    for message, vector in det.captured[start:]:
        if vector is not None and k >= 30:
            features.append(vector)

X = np.asarray(features, dtype=float)
decisions = model.forest.decision_function(X)

print(f"Clean messages: {len(X):,}")
print(f"IF persistence requirement: {IF_PERSIST}")
print("\nCLEAN TRAFFIC STREAK RESULTS")
print("=" * 65)

for percentile in PERCENTILES:
    threshold = float(np.percentile(decisions, percentile))
    flags = decisions < threshold
    stats = streak_stats(flags)

    print(f"\nThreshold: {percentile:.1f}% ({threshold:.6f})")
    print(f"Flagged messages: {np.sum(flags):,} ({np.mean(flags)*100:.3f}%)")
    print(f"Longest streak: {stats['longest']}")
    print(f"Total streaks: {stats['total']}")
    print(f"Streaks 2+: {stats['2+']}")
    print(f"Streaks 3+: {stats['3+']}")
    print(f"Streaks 5+: {stats['5+']}")
    print(f"Streaks 10+: {stats['10+']}")
    print(
        f"Potential IF-only alert streaks "
        f"(>= {IF_PERSIST}): "
        f"{sum(s >= IF_PERSIST for s in [
            stats['longest']
        ]) if stats['longest'] >= IF_PERSIST else 0}"
    )

print("\nClean persistence diagnostic complete.")
print("No production detector files were modified.")
