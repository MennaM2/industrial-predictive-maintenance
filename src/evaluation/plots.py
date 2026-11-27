"""Matplotlib figures saved to artifacts/ (headless backend)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_confusion_matrix(metrics: dict, path: Path, title: str) -> Path:
    matrix = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(matrix, cmap="Blues")
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, str(value), ha="center", va="center", fontsize=14)
    ax.set_xticks([0, 1], ["Pred: OK", "Pred: Fail"])
    ax.set_yticks([0, 1], ["True: OK", "True: Fail"])
    ax.set_title(title)
    return _save(fig, path)


def plot_pr_curves(curves: dict[str, tuple], path: Path, title: str) -> Path:
    """curves: name -> (y_true, y_score)."""
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for name, (y_true, y_score) in curves.items():
        precision, recall, _ = precision_recall_curve(y_true, y_score)
        ax.plot(recall, precision, label=name)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    return _save(fig, path)


def plot_rul_scatter(y_true, y_pred, path: Path, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_true, y_pred, s=18, alpha=0.7)
    limit = max(float(np.max(y_true)), float(np.max(y_pred)))
    ax.plot([0, limit], [0, limit], "k--", linewidth=1)
    ax.set_xlabel("True RUL (cycles)")
    ax.set_ylabel("Predicted RUL (cycles)")
    ax.set_title(title)
    return _save(fig, path)


def plot_score_distributions(
    normal_scores, anomaly_scores, threshold: float, path: Path, title: str
) -> Path:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(normal_scores, bins=60, alpha=0.6, label="normal", density=True)
    if len(anomaly_scores):
        ax.hist(anomaly_scores, bins=60, alpha=0.6, label="injected anomaly", density=True)
    ax.axvline(threshold, color="red", linestyle="--", label="threshold")
    ax.set_xlabel("Anomaly score")
    ax.set_title(title)
    ax.legend()
    return _save(fig, path)
