"""
ml_model.py - Isolation Forest baseline for ADS-B message behaviour.

The model is fitted ONCE on clean (attack-free) traffic and then only scores.
It is never retrained on live data, so a sustained attack cannot become "normal".

Feature vector per message (see detector.FEATURE_NAMES):
    log1p |implied speed - reported speed|, heading residual, message interval,
    per-ICAO message rate, track age, distance from receiver.
"""
from __future__ import annotations

from typing import List, Sequence

import numpy as np  # type: ignore
from sklearn.ensemble import IsolationForest


class BaselineModel:
    def __init__(self, n_estimators: int = 150, seed: int = 7,
                 fp_percentile: float = 0.3) -> None:
        self.n_estimators = n_estimators
        self.seed = seed
        self.fp_percentile = fp_percentile
        self.forest: IsolationForest | None = None
        self.threshold = 0.0     # decision value below which a message counts as anomalous
        self.spread = 1.0
        self.n_train = 0

    @property
    def ready(self) -> bool:
        return self.forest is not None

    def fit(self, X: Sequence[Sequence[float]]) -> "BaselineModel":
        X_array = np.asarray(X, dtype=float)
        self.forest = IsolationForest(
            n_estimators=self.n_estimators, contamination="auto",
            random_state=self.seed, n_jobs=1,
        ).fit(X_array)
        d = self.forest.decision_function(X_array)
        self.threshold = float(np.percentile(d, self.fp_percentile))
        self.spread = max(float(np.median(d)) - self.threshold, 1e-3)
        self.n_train = len(X)
        return self

    def score_batch(self, X: Sequence[Sequence[float]]) -> List[float]:
        """Return anomaly scores in [0, 1]. 0 = inside the learned baseline."""
        if self.forest is None or len(X) == 0:
            return [0.0] * len(X)
        d = self.forest.decision_function(np.asarray(X, dtype=float))
        gap = np.maximum(0.0, self.threshold - d) / self.spread
        return [float(v) for v in (1.0 - np.exp(-gap))]


def train_baseline(minutes: float = 15.0, seed: int = 12345,
                   n_aircraft: int = 18) -> BaselineModel:
    """Train on a clean simulation run (no attacks)."""
    # imported here to avoid a circular import at module load
    from adsb_sim import Simulator
    from detector import Detector

    sim = Simulator(n_aircraft=n_aircraft, seed=seed)
    det = Detector(model=None, collect_features=True)
    t0 = 1_700_000_000.0
    for k in range(int(minutes * 60)):
        now = t0 + k
        det.process_batch([m for m, _ in sim.step(1.0, now)])
    # skip the first 30 s while tracks are being established
    X = [f for ts, f in det.collected if ts - t0 > 30]
    return BaselineModel().fit(X)
