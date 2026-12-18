import numpy as np

from adsb_sim import Simulator
from detector import Detector
from ml_model import train_baseline

print("Training clean baseline...")
model = train_baseline()
print(f"Training messages: {model.n_train:,}")
print(f"Threshold: {model.threshold:.6f}")
print(f"Spread: {model.spread:.6f}")

print("\nGenerating independent clean traffic...")
sim = Simulator(n_aircraft=18, seed=909)
det = Detector(model=None, collect_features=True)

t0 = 1_800_000_000.0

for k in range(1800):
    now = t0 + k
    msgs = [m for m, _ in sim.step(1.0, now)]
    det.process_batch(msgs)

features = [
    row for ts, row in det.collected
    if ts - t0 >= 30
]

scores = model.score_batch(features)
scores = np.asarray(scores, dtype=float)

print(f"\nClean messages scored: {len(scores):,}")

if len(scores) == 0:
    print("No feature vectors collected. Diagnostic cannot continue.")
    raise SystemExit(1)

print(f"Positive scores: {np.sum(scores > 0):,} ({np.mean(scores > 0)*100:.3f}%)")
print(f"Median: {np.percentile(scores, 50):.6f}")
print(f"95th percentile: {np.percentile(scores, 95):.6f}")
print(f"99th percentile: {np.percentile(scores, 99):.6f}")
print(f"Maximum: {np.max(scores):.6f}")

print("\nScore threshold distribution:")
for threshold in [0.00, 0.01, 0.05, 0.10, 0.15, 0.20]:
    count = int(np.sum(scores > threshold))
    print(f"> {threshold:.2f}: {count:,} ({count/len(scores)*100:.3f}%)")

print("\nConsecutive score analysis:")
for threshold in [0.00, 0.01, 0.05, 0.10, 0.15, 0.20]:
    streak = 0
    max_streak = 0
    streaks_3 = 0

    for score in scores:
        if score > threshold:
            streak += 1
            max_streak = max(max_streak, streak)
            if streak == 3:
                streaks_3 += 1
        else:
            streak = 0

    print(
        f"> {threshold:.2f}: "
        f"maximum streak={max_streak}, "
        f"3-message streak occurrences={streaks_3}"
    )

print("\nDiagnostic complete. No project detection files were modified.")
