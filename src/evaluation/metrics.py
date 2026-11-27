"""Evaluation metrics and threshold selection."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(y_true, y_score, threshold: float) -> dict[str, float]:
    """Metrics at a given decision threshold, plus threshold-free PR-AUC / ROC-AUC."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    has_both_classes = len(np.unique(y_true)) == 2
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "pr_auc": float(min(1.0, average_precision_score(y_true, y_score))) if has_both_classes else float("nan"),
        "roc_auc": float(roc_auc_score(y_true, y_score)) if has_both_classes else float("nan"),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def select_fbeta_threshold(y_true, y_score, beta: float = 2.0) -> float:
    """Threshold maximising F-beta (beta>1 weights recall more than precision).

    Must be called on VALIDATION data, never on the test set.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    p, r = precision[:-1], recall[:-1]
    denominator = beta**2 * p + r
    fbeta = np.divide((1 + beta**2) * p * r, denominator, out=np.zeros_like(p), where=denominator > 0)
    return float(thresholds[int(np.argmax(fbeta))])


def select_recall_threshold(y_true, y_score, recall_target: float) -> float:
    """Highest threshold whose recall is still >= ``recall_target`` (validation data)."""
    _, recall, thresholds = precision_recall_curve(y_true, y_score)
    valid = np.where(recall[:-1] >= recall_target)[0]
    if len(valid) == 0:
        return float(thresholds.min())
    return float(thresholds[valid].max())


def choose_risk_thresholds(
    y_val, p_val, beta: float, medium_recall_target: float
) -> dict[str, float]:
    """Risk thresholds learned on validation data.

    decision (high risk / failure predicted): maximises F-beta.
    medium: where recall reaches the target; forced to be <= decision.
    """
    decision = select_fbeta_threshold(y_val, p_val, beta)
    medium = min(select_recall_threshold(y_val, p_val, medium_recall_target), decision)
    return {"medium": float(medium), "decision": float(decision)}


def risk_level(probability: float, thresholds: dict[str, float]) -> str:
    """Map a failure probability to Low / Medium / High."""
    if probability >= thresholds["decision"]:
        return "High"
    if probability >= thresholds["medium"]:
        return "Medium"
    return "Low"


def brier_score(y_true, y_prob) -> float:
    """Mean squared probability calibration error (lower is better)."""
    return float(brier_score_loss(np.asarray(y_true).astype(int), np.clip(y_prob, 0.0, 1.0)))


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """MAE, RMSE and the asymmetric NASA scoring function (late predictions cost more)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    error = y_pred - y_true
    nasa = np.where(error < 0, np.exp(-error / 13.0) - 1.0, np.exp(error / 10.0) - 1.0)
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "nasa_score": float(nasa.sum()),
    }
