import numpy as np

from adsb_sim import ATTACK_TYPES, Simulator
from detector import Detector
from ml_model import train_baseline


DURATION = 1800
ATTACK_START = 120
T0 = 1_800_000_000.0
PERCENTILES = [0.1, 0.3, 0.5, 1.0, 2.0, 5.0]


class CapturingDetector(Detector):
    def __init__(self):
        super().__init__(model=None, collect_features=False)
        self.captured = []

    def _ingest(self, message):
        pending = super()._ingest(message)
        self.captured.append((pending.m, pending.features))
        return pending


def longest_streak(values):
    longest = current = 0
    for value in values:
        if value:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


print("Training baseline...")
model = train_baseline()
print(f"Training threshold: {model.threshold:.6f}")

print("\nCollecting independent clean traffic...")
sim = Simulator(n_aircraft=18, seed=2026)
det = CapturingDetector()
clean_features = []

for k in range(DURATION):
    now = T0 + k
    pairs = sim.step(1.0, now)
    start = len(det.captured)
    det.process_batch([m for m, _ in pairs])

    for message, features in det.captured[start:]:
        if features is not None and k >= 30:
            clean_features.append(features)

clean_X = np.asarray(clean_features, dtype=float)
clean_decisions = model.forest.decision_function(clean_X)

print(f"Independent clean messages: {len(clean_X):,}")
print(f"Clean decision minimum: {clean_decisions.min():.6f}")
print(f"Clean decision median: {np.median(clean_decisions):.6f}")

thresholds = [
    (p, float(np.percentile(clean_decisions, p)))
    for p in PERCENTILES
]

print("\nCandidate thresholds from independent clean traffic:")
for p, threshold in thresholds:
    print(f"  {p:4.1f}th percentile: {threshold:.6f}")

attack_results = {}

for index, attack_type in enumerate(ATTACK_TYPES):
    print(f"\nCollecting {attack_type}...")
    sim = Simulator(n_aircraft=18, seed=1000 + index)
    det = CapturingDetector()
    attack_features = []

    for k in range(DURATION):
        now = T0 + k

        if k == ATTACK_START:
            sim.start_attack(attack_type, now)

        pairs = sim.step(1.0, now)
        labels = {
            id(message): label
            for message, label in pairs
            if label is not None
        }

        start = len(det.captured)
        det.process_batch([m for m, _ in pairs])

        for message, features in det.captured[start:]:
            if features is None or k < 30:
                continue

            label = labels.get(id(message))
            if label is not None and label.get("type") == attack_type:
                attack_features.append(features)

    X = np.asarray(attack_features, dtype=float)
    decisions = model.forest.decision_function(X)
    attack_results[attack_type] = decisions

print("\n" + "=" * 75)
print("THRESHOLD PERFORMANCE")
print("=" * 75)

for p, threshold in thresholds:
    clean_fp = np.mean(clean_decisions < threshold) * 100

    print(f"\nThreshold: {threshold:.6f} ({p:.1f}th clean percentile)")
    print(f"Clean false-positive rate: {clean_fp:.3f}%")

    for attack_type, decisions in attack_results.items():
        flagged = decisions < threshold
        rate = np.mean(flagged) * 100 if len(flagged) else 0
        streak = longest_streak(flagged)

        print(
            f"  {attack_type:22s} "
            f"detected={np.sum(flagged):3d}/{len(flagged):3d} "
            f"({rate:6.2f}%) "
            f"longest streak={streak}"
        )

print("\nThreshold evaluation complete.")
print("No production detector files were modified.")
