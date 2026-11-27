"""Isolation Forest anomaly detector.

Why: unsupervised, fast on CPU, needs no failure labels, works on tabular sensor vectors.
How: random trees isolate points; anomalies need fewer splits. We train ONLY on normal
data and use the negated ``score_samples`` (higher = more anomalous).
Limits: it sees one feature vector at a time (temporal context only via rolling features),
and its threshold is a statistical choice, not a physical limit.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.models.anomaly_utils import FeatureProfile


class IsolationForestDetector:
    name = "isolation_forest"

    def __init__(
        self,
        n_estimators: int = 300,
        seed: int = 42,
        max_samples: float | int = 0.85,
        max_features: float | int = 0.2,
    ) -> None:
        # Subspace splits (max_features < 1) prevent single-sensor faults from being diluted by
        # normal sensors; high max_samples sharpens the normal manifold when training is clean.
        self._model = IsolationForest(
            n_estimators=n_estimators,
            max_samples=max_samples,
            max_features=max_features,
            random_state=seed,
            n_jobs=1,
        )
        self._profile = FeatureProfile()
        self.feature_names: list[str] = []

    def fit(self, x_normal: pd.DataFrame) -> IsolationForestDetector:
        self.feature_names = list(x_normal.columns)
        self._model.fit(x_normal)
        self._profile.fit(x_normal)
        return self

    def score(self, x: pd.DataFrame) -> np.ndarray:
        return -self._model.score_samples(x[self.feature_names])

    def feature_scores(self, x: pd.DataFrame) -> pd.DataFrame:
        """Per-feature |z-score| against normal data (attribution for flagged rows)."""
        return self._profile.z_scores(x[self.feature_names])

    def save(self, path: Path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> IsolationForestDetector:
        return joblib.load(path)
