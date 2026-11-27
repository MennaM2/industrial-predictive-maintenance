"""SHAP explanations for the failure model.

TreeExplainer computes exact Shapley values for tree ensembles. A SHAP value tells
how much a feature pushed THIS prediction up (+) or down (-) from the average
prediction. Explanations describe the model's behaviour, not physical causality.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.features.ai4i_features import FEATURE_DESCRIPTIONS


class FailureExplainer:
    def __init__(self, model, feature_names: list[str]) -> None:
        import shap  # lazy: heavy import

        self._shap = shap
        self._explainer = shap.TreeExplainer(model)
        self.feature_names = feature_names

    def shap_values(self, x: pd.DataFrame) -> np.ndarray:
        """SHAP values for the positive (failure) class, shape (n_rows, n_features)."""
        values = self._explainer.shap_values(x[self.feature_names])
        if isinstance(values, list):  # older shap: one array per class
            values = values[1]
        values = np.asarray(values)
        if values.ndim == 3:  # newer shap: (n, features, classes)
            values = values[:, :, 1]
        return values

    def explain_row(self, x_row: pd.DataFrame, top_k: int = 5) -> list[dict]:
        """Top contributing features for a single row, sorted by absolute impact."""
        values = self.shap_values(x_row)[0]
        order = np.argsort(-np.abs(values))[:top_k]
        return [
            {
                "feature": self.feature_names[i],
                "value": float(x_row.iloc[0][self.feature_names[i]]),
                "shap_value": float(values[i]),
                "direction": "increases risk" if values[i] > 0 else "decreases risk",
            }
            for i in order
        ]

    def global_importance(self, x: pd.DataFrame) -> pd.DataFrame:
        """Mean absolute SHAP value per feature (global importance)."""
        importance = np.abs(self.shap_values(x)).mean(axis=0)
        return (
            pd.DataFrame({"feature": self.feature_names, "mean_abs_shap": importance})
            .sort_values("mean_abs_shap", ascending=False)
            .reset_index(drop=True)
        )


def describe_contributions(contributions: list[dict], probability: float) -> str:
    """Plain-language explanation of a risk score from SHAP contributions."""
    if not contributions:
        return f"Failure probability {probability:.1%}. No feature explanation available."
    parts = []
    for item in contributions[:3]:
        label = FEATURE_DESCRIPTIONS.get(item["feature"], item["feature"])
        parts.append(f"{label} = {item['value']:.2f} ({item['direction']})")
    return f"Failure probability {probability:.1%}. Main drivers: " + "; ".join(parts) + "."


def save_global_plots(explainer: FailureExplainer, x_sample: pd.DataFrame, out_dir: Path) -> None:
    """Save global importance CSV + bar chart + SHAP beeswarm summary."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    importance = explainer.global_importance(x_sample)
    importance.to_csv(out_dir / "shap_global_importance.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 4))
    ordered = importance.iloc[::-1]
    ax.barh(ordered["feature"], ordered["mean_abs_shap"])
    ax.set_xlabel("mean |SHAP value|")
    ax.set_title("Global feature importance (failure model)")
    fig.tight_layout()
    fig.savefig(out_dir / "shap_global_importance.png", dpi=130)
    plt.close(fig)

    shap_values = explainer.shap_values(x_sample)
    explainer._shap.summary_plot(shap_values, x_sample[explainer.feature_names], show=False)
    plt.tight_layout()
    plt.savefig(out_dir / "shap_summary.png", dpi=130)
    plt.close()
