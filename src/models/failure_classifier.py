"""Candidate failure classifiers: Logistic Regression (baseline), Random Forest, XGBoost.

Why these three:
- Logistic Regression: a transparent linear baseline. If a complex model cannot beat it
  clearly, the complexity is not justified.
- Random Forest: robust on small tabular data, handles non-linear rules, little tuning.
- XGBoost: usually the strongest tabular learner; supports ``scale_pos_weight`` for imbalance.

Class imbalance (~3% failures) is handled with class weights during fitting, and the
deployed tree model is wrapped with out-of-fold Platt scaling so predicted probabilities
are calibrated without leaking validation or test rows (while keeping the base tree model
exposed for exact TreeExplainer SHAP values).
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import Ai4iConfig

TREE_MODELS = ("random_forest", "xgboost")
ALL_MODELS = ("logistic_regression", *TREE_MODELS)


def _logit(probabilities: np.ndarray) -> np.ndarray:
    clipped = np.clip(probabilities, 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped)).reshape(-1, 1)


class PlattCalibratedClassifier:
    """Wrap a fitted classifier with out-of-fold Platt scaling fitted on TRAIN only."""

    def __init__(self, base_estimator: BaseEstimator, seed: int = 42) -> None:
        self.base_estimator = base_estimator
        self.seed = seed
        self._calibrator: LogisticRegression | None = None

    def fit_calibrator(self, x_train, y_train) -> PlattCalibratedClassifier:
        y_arr = np.asarray(y_train).astype(int)
        n_pos = int(y_arr.sum())
        n_neg = int(len(y_arr) - n_pos)
        if min(n_pos, n_neg) < 2:
            self._calibrator = None
            return self
        n_splits = min(5, n_pos, n_neg)
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.seed)
        oof_probs = cross_val_predict(
            clone(self.base_estimator), x_train, y_arr, cv=cv, method="predict_proba"
        )[:, 1]
        self._calibrator = LogisticRegression(C=1e6, solver="lbfgs").fit(_logit(oof_probs), y_arr)
        return self

    def predict_proba(self, x) -> np.ndarray:
        raw = self.base_estimator.predict_proba(x)
        if self._calibrator is None:
            return raw
        return self._calibrator.predict_proba(_logit(raw[:, 1]))

    def predict(self, x) -> np.ndarray:
        return (self.predict_proba(x)[:, 1] >= 0.5).astype(int)


def build_model(
    name: str,
    config: Ai4iConfig,
    seed: int,
    scale_pos_weight: float = 1.0,
    params_override: dict | None = None,
):
    """Create an unfitted model by name, optionally overriding config hyperparameters."""
    overrides = dict(params_override or {})
    if name == "logistic_regression":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)),
        ])
    if name == "random_forest":
        rf = config.random_forest
        params = {
            "n_estimators": rf.n_estimators,
            "max_depth": rf.max_depth,
            "min_samples_leaf": rf.min_samples_leaf,
            "class_weight": "balanced_subsample",
            "n_jobs": 1,
            "random_state": seed,
            **overrides,
        }
        return RandomForestClassifier(**params)
    if name == "xgboost":
        from xgboost import XGBClassifier  # imported lazily: heavy dependency

        xgb = config.xgboost
        params = {
            "n_estimators": xgb.n_estimators,
            "max_depth": xgb.max_depth,
            "learning_rate": xgb.learning_rate,
            "subsample": xgb.subsample,
            "colsample_bytree": xgb.colsample_bytree,
            "scale_pos_weight": scale_pos_weight,
            "eval_metric": "aucpr",
            "n_jobs": 1,
            "random_state": seed,
            **overrides,
        }
        return XGBClassifier(**params)
    raise ValueError(f"Unknown model '{name}'. Options: {ALL_MODELS}")
