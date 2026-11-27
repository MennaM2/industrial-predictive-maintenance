"""EDA for AI4I: summary tables and figures saved to artifacts/eda/.

Run: python -m src.evaluation.eda
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import get_settings  # noqa: E402
from src.data.loaders import load_ai4i  # noqa: E402
from src.data.schema import AI4I_LEAKAGE_COLUMNS, AI4I_NUMERIC_FEATURES, AI4I_TARGET  # noqa: E402
from src.logging_setup import get_logger, setup_logging  # noqa: E402
from src.preprocessing.cleaning import clean_ai4i, iqr_outlier_report  # noqa: E402

logger = get_logger(__name__)


def run_eda(df: pd.DataFrame, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "n_rows": len(df),
        "failure_rate": float(df[AI4I_TARGET].mean()),
        "failure_rate_by_type": df.groupby("product_type")[AI4I_TARGET].mean().to_dict(),
        # shows why the failure-mode columns must NOT be used as features
        "failures_explained_by_mode_flags": int(
            (df[AI4I_TARGET] == (df[AI4I_LEAKAGE_COLUMNS].max(axis=1))).sum()),
    }
    (out_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2))
    df[AI4I_NUMERIC_FEATURES].describe().T.to_csv(out_dir / "numeric_summary.csv")
    iqr_outlier_report(df, AI4I_NUMERIC_FEATURES).to_csv(out_dir / "outlier_report.csv", index=False)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, column in zip(axes.ravel(), AI4I_NUMERIC_FEATURES, strict=False):
        for label, group in df.groupby(AI4I_TARGET):
            ax.hist(group[column], bins=40, alpha=0.6, density=True,
                    label="failure" if label else "no failure")
        ax.set_title(column)
        ax.legend()
    axes.ravel()[-1].axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "feature_distributions_by_failure.png", dpi=120)
    plt.close(fig)

    corr = df[[*AI4I_NUMERIC_FEATURES, AI4I_TARGET]].corr()
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    fig.tight_layout()
    fig.savefig(out_dir / "correlation.png", dpi=120)
    plt.close(fig)
    return summary


def main() -> None:
    settings = get_settings()
    setup_logging(settings.logging.level)
    summary = run_eda(clean_ai4i(load_ai4i(settings)), settings.paths.artifacts / "eda")
    logger.info("EDA summary: %s", summary)


if __name__ == "__main__":
    main()
