from collections import Counter

from adsb_sim import Simulator
from detector import Detector
from ml_model import train_baseline


DURATION = 3600
T0 = 1_900_000_000.0
SEEDS = [3030, 4040, 5050]


print("Training baseline...")
model = train_baseline()

print(f"\nProduction threshold: {model.threshold:.6f}")
print(f"Production spread: {model.spread:.6f}")

total_messages = 0
total_alerts = 0
all_alerts = Counter()

for seed in SEEDS:
    print(f"\nTesting clean simulation, seed {seed}...")

    sim = Simulator(n_aircraft=18, seed=seed)
    det = Detector(model=model)

    message_count = 0
    alerts = []

    for k in range(DURATION):
        now = T0 + k
        pairs = sim.step(1.0, now)
        messages = [m for m, _ in pairs]

        message_count += len(messages)
        alerts.extend(det.process_batch(messages))

    if_alerts = [
        alert for alert in alerts
        if alert.get("attack") == "ANOMALOUS_BEHAVIOUR"
    ]

    counts = Counter(str(a.get("icao")) for a in if_alerts)

    print(f"Messages: {message_count:,}")
    print(f"Total alerts: {len(alerts)}")
    print(f"IF-only alerts: {len(if_alerts)}")
    print(f"Aircraft with IF-only alerts: {len(counts)}")

    if counts:
        print("IF-only alert counts by ICAO:")
        for icao, count in sorted(counts.items()):
            print(f"  {icao}: {count}")

    total_messages += message_count
    total_alerts += len(if_alerts)
    all_alerts.update(counts)

print("\nFINAL CLEAN-TRAFFIC RESULTS")
print("=" * 55)
print(f"Total messages: {total_messages:,}")
print(f"Total IF-only alerts: {total_alerts}")
print(f"Aircraft with IF-only alerts: {len(all_alerts)}")
print("\nDiagnostic complete. No production files modified.")
