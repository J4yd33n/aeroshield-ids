import numpy as np

from adsb_sim import ATTACK_TYPES, Simulator
from detector import Detector
from ml_model import train_baseline


DURATION = 1800
ATTACK_START = 120
T0 = 1_800_000_000.0
THRESHOLDS = [0.00, 0.01, 0.05, 0.10, 0.15, 0.20]


class CapturingDetector(Detector):
    def __init__(self):
        super().__init__(model=None, collect_features=False)
        self.captured = []

    def _ingest(self, m):
        pending = super()._ingest(m)
        self.captured.append((pending.m, pending.features))
        return pending


def analyse(name, scores):
    scores = np.asarray(scores, dtype=float)

    print(f"\n{name}")
    print("-" * 55)

    if len(scores) == 0:
        print("No scored messages.")
        return

    print(f"Messages scored: {len(scores):,}")
    print(f"Positive scores: {np.sum(scores > 0):,}")
    print(f"Median: {np.percentile(scores, 50):.6f}")
    print(f"95th percentile: {np.percentile(scores, 95):.6f}")
    print(f"99th percentile: {np.percentile(scores, 99):.6f}")
    print(f"Maximum: {np.max(scores):.6f}")

    for threshold in THRESHOLDS:
        streak = 0
        maximum = 0
        occurrences = 0

        for flagged in scores > threshold:
            if flagged:
                streak += 1
                maximum = max(maximum, streak)
                if streak == 3:
                    occurrences += 1
            else:
                streak = 0

        print(
            f"> {threshold:.2f}: "
            f"{np.sum(scores > threshold):,} messages, "
            f"max streak={maximum}, "
            f"3-message streaks={occurrences}"
        )


print("Training baseline...")
model = train_baseline()

print(f"Baseline messages: {model.n_train:,}")
print(f"Threshold: {model.threshold:.6f}")
print(f"Spread: {model.spread:.6f}")

for index, attack_type in enumerate(ATTACK_TYPES):
    print(f"\nTesting {attack_type}...")

    sim = Simulator(n_aircraft=18, seed=1000 + index)
    det = CapturingDetector()

    attack_scores = []
    clean_scores = []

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
        captured = det.captured[start_index:]

        scored = [
            (message, features)
            for message, features in captured
            if features is not None and k >= 30
        ]

        if not scored:
            continue

        scores = model.score_batch(
            [features for _, features in scored]
        )

        for (message, features), score in zip(scored, scores):
            label = labels_by_id.get(id(message))

            if label is not None and label.get("type") == attack_type:
                attack_scores.append(score)
            elif label is None:
                clean_scores.append(score)

    analyse(f"{attack_type} attack messages", attack_scores)
    analyse(f"{attack_type} background clean messages", clean_scores)

print("\nCorrected attack-score diagnostic complete.")
print("No production detector files were modified.")
