import numpy as np

from adsb_sim import ATTACK_TYPES, Simulator
from detector import Detector
from ml_model import train_baseline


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


print("Training baseline...")
model = train_baseline()

print(f"Training samples: {model.n_train:,}")
print(f"Anomaly threshold: {model.threshold:.6f}")
print(f"Spread: {model.spread:.6f}")

train_decisions = model.forest.decision_function(
    np.asarray([], dtype=float).reshape(0, 6)
) if False else None

print("\nTesting attacks...")

for index, attack_type in enumerate(ATTACK_TYPES):
    sim = Simulator(n_aircraft=18, seed=1000 + index)
    det = CapturingDetector()
    attack_features = []

    for k in range(DURATION):
        now = T0 + k

        if k == ATTACK_START:
            sim.start_attack(attack_type, now)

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

    if not attack_features:
        print(f"\n{attack_type}: no attack features")
        continue

    X = np.asarray(attack_features, dtype=float)
    decisions = model.forest.decision_function(X)
    scores = model.score_batch(attack_features)

    print(f"\n{attack_type}")
    print(f"  Messages: {len(X)}")
    print(f"  Decision min:    {np.min(decisions):.6f}")
    print(f"  Decision median: {np.median(decisions):.6f}")
    print(f"  Decision max:    {np.max(decisions):.6f}")
    print(f"  Threshold:       {model.threshold:.6f}")
    print(f"  Below threshold: {np.sum(decisions < model.threshold)}")
    print(f"  Positive scores: {np.sum(np.asarray(scores) > 0)}")
    print(f"  Maximum score:   {np.max(scores):.6f}")

print("\nRaw decision diagnostic complete.")
