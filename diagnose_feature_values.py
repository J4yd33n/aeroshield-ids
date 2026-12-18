import numpy as np

from adsb_sim import ATTACK_TYPES, Simulator
from detector import Detector, FEATURE_NAMES


DURATION = 1800
ATTACK_START = 120
T0 = 1_800_000_000.0


class CapturingDetector(Detector):
    def __init__(self):
        super().__init__(model=None, collect_features=False)
        self.captured = []

    def _ingest(self, message):
        pending = super()._ingest(message)
        self.captured.append((pending.m, pending.features))
        return pending


def describe(name, vectors):
    X = np.asarray(vectors, dtype=float)

    print(f"\n{name}: {len(X):,} messages")

    if len(X) == 0:
        print("No feature vectors.")
        return

    for i, feature in enumerate(FEATURE_NAMES):
        values = X[:, i]
        print(
            f"  {feature:22s} "
            f"median={np.median(values):10.4f} "
            f"p95={np.percentile(values, 95):10.4f} "
            f"p99={np.percentile(values, 99):10.4f} "
            f"max={np.max(values):10.4f}"
        )


print("Collecting clean baseline features...")

sim = Simulator(n_aircraft=18, seed=12345)
det = Detector(model=None, collect_features=True)

for k in range(900):
    now = 1_700_000_000.0 + k
    det.process_batch([m for m, _ in sim.step(1.0, now)])

baseline = [
    features for ts, features in det.collected
    if ts - 1_700_000_000.0 > 30
]

describe("CLEAN TRAINING BASELINE", baseline)


for index, attack_type in enumerate(ATTACK_TYPES):
    print(f"\n{'=' * 65}")
    print(f"TESTING: {attack_type}")
    print("=" * 65)

    sim = Simulator(n_aircraft=18, seed=1000 + index)
    det = CapturingDetector()

    attack_features = []
    background_features = []

    for k in range(DURATION):
        now = T0 + k

        if k == ATTACK_START:
            attack = sim.start_attack(attack_type, now)
            if attack is None:
                print("Attack injection failed.")
                break

        pairs = sim.step(1.0, now)

        labels_by_id = {
            id(message): label
            for message, label in pairs
            if label is not None
        }

        start_index = len(det.captured)
        det.process_batch([message for message, _ in pairs])

        for message, features in det.captured[start_index:]:
            if features is None or k < 30:
                continue

            label = labels_by_id.get(id(message))

            if label is not None and label.get("type") == attack_type:
                attack_features.append(features)
            elif label is None:
                background_features.append(features)

    describe(f"{attack_type} ATTACK FEATURES", attack_features)
    describe(f"{attack_type} BACKGROUND FEATURES", background_features)


print("\nFeature-distribution diagnostic complete.")
print("No production detector files were modified.")
