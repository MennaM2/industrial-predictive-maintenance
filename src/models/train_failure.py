"""Train and compare failure classifiers on AI4I.

Run:  python -m src.models.train_failure

Protocol (no leakage):
  1. Stratified train / validation / test split (60/20/20) BEFORE anything is fitted.
  2. Every model is fitted on train only (applying tuned params if available for that pair).
  3. The winning tree model is probability-calibrated on out-of-fold TRAIN predictions only.
  4. Decision/medium thresholds are chosen on calibrated VALIDATION probabilities.
  5. The test set is used once, at the end, with the validation-chosen thresholds.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import Settings, get_settings
from src.data.loaders import load_ai4i
from src.data.schema import AI4I_TARGET
from src.evaluation.metrics import brier_score, choose_risk_thresholds, classification_metrics
from src.evaluation.plots import plot_confusion_matrix, plot_pr_curves
from src.evaluation.tracking import tracked_run
from src.features.ai4i_features import FEATURE_SETS, build_failure_features
from src.logging_setup import get_logger, setup_logging
from src.models.failure_classifier import (
    ALL_MODELS,
    TREE_MODELS,
    PlattCalibratedClassifier,
    build_model,
)
from src.preprocessing.cleaning import clean_ai4i

logger = get_logger(__name__)


def split_dataset(
    df: pd.DataFrame, test_size: float, val_size: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified train/validation/test split on the failure label."""
    train_val, test = train_test_split(
        df, test_size=test_size, stratify=df[AI4I_TARGET], random_state=seed
    )
    relative_val = val_size / (1.0 - test_size)
    train, val = train_test_split(
        train_val, test_size=relative_val, stratify=train_val[AI4I_TARGET], random_state=seed
    )
    return train, val, test


def _load_tuned_params(tuning_path: Path | None) -> tuple[str, str, dict] | None:
    if tuning_path is None or not tuning_path.exists():
        return None
    payload = json.loads(tuning_path.read_text())
    return payload["model"], payload["feature_set"], payload["best_params"]


def run_training(
    df: pd.DataFrame,
    settings: Settings,
    models_dir: Path,
    artifacts_dir: Path,
    model_names: tuple[str, ...] = ALL_MODELS,
    use_mlflow: bool = True,
    compute_shap: bool = True,
    use_tuned: bool = True,
) -> dict:
    """Train all candidates, calibrate the deployed tree model, and save bundle + reports."""
    seed = settings.project.seed
    cfg = settings.ai4i
    train, val, test = split_dataset(df, cfg.test_size, cfg.val_size, seed)
    y_train, y_val, y_test = (d[AI4I_TARGET].to_numpy() for d in (train, val, test))
    scale_pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    logger.info(
        "Split sizes train/val/test = %d/%d/%d | failures = %d/%d/%d",
        len(train), len(val), len(test), y_train.sum(), y_val.sum(), y_test.sum(),
    )

    tuned_entry = _load_tuned_params(artifacts_dir / "failure_tuning.json" if use_tuned else None)
    results: list[dict] = []
    fitted: dict[tuple[str, str], object] = {}
    probabilities: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    feature_matrices: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] = {}

    with tracked_run("failure_classification", "compare_models", settings.paths.mlruns,
                     enabled=use_mlflow) as tracker:
        tracker.log_params({"seed": seed, "n_train": len(train), "n_val": len(val),
                            "n_test": len(test), "scale_pos_weight": scale_pos_weight})
        for feature_set in FEATURE_SETS:
            x_train = build_failure_features(train, feature_set)
            x_val = build_failure_features(val, feature_set)
            x_test = build_failure_features(test, feature_set)
            feature_matrices[feature_set] = (x_train, x_val, x_test)
            for name in model_names:
                override = (
                    tuned_entry[2]
                    if tuned_entry and tuned_entry[0] == name and tuned_entry[1] == feature_set
                    else None
                )
                model = build_model(name, cfg, seed, scale_pos_weight, params_override=override)
                model.fit(x_train, y_train)
                p_val = model.predict_proba(x_val)[:, 1]
                p_test = model.predict_proba(x_test)[:, 1]
                thresholds = choose_risk_thresholds(
                    y_val, p_val, cfg.threshold_beta, cfg.medium_recall_target
                )
                val_m = {**classification_metrics(y_val, p_val, thresholds["decision"]),
                         "brier": brier_score(y_val, p_val)}
                test_m = {**classification_metrics(y_test, p_test, thresholds["decision"]),
                          "brier": brier_score(y_test, p_test)}
                key = (name, feature_set)
                fitted[key] = model
                probabilities[key] = (p_val, p_test)
                results.append({
                    "model": name, "feature_set": feature_set, "thresholds": thresholds,
                    "tuned": override is not None,
                    **{f"val_{k}": v for k, v in val_m.items()},
                    **{f"test_{k}": v for k, v in test_m.items()},
                })
                tracker.log_metrics(
                    {f"{name}_{feature_set}_val_pr_auc": val_m["pr_auc"],
                     f"{name}_{feature_set}_test_pr_auc": test_m["pr_auc"],
                     f"{name}_{feature_set}_test_recall": test_m["recall"]}
                )
                logger.info(
                    "%-20s %-10s%s | val PR-AUC %.3f | test PR-AUC %.3f recall %.3f precision %.3f brier %.4f",
                    name, feature_set, " (tuned)" if override else "",
                    val_m["pr_auc"], test_m["pr_auc"], test_m["recall"],
                    test_m["precision"], test_m["brier"],
                )

        comparison = pd.DataFrame(results)
        candidates = comparison[comparison["model"].isin(TREE_MODELS)]
        best = candidates.sort_values("val_pr_auc", ascending=False).iloc[0]
        best_key = (best["model"], best["feature_set"])
        raw_best_model = fitted[best_key]
        x_tr_best, x_va_best, x_te_best = feature_matrices[best["feature_set"]]

        calibrated_model = PlattCalibratedClassifier(raw_best_model, seed=seed).fit_calibrator(
            x_tr_best, y_train
        )
        p_val_cal = calibrated_model.predict_proba(x_va_best)[:, 1]
        p_test_cal = calibrated_model.predict_proba(x_te_best)[:, 1]
        thresholds = choose_risk_thresholds(
            y_val, p_val_cal, cfg.threshold_beta, cfg.medium_recall_target
        )
        val_cal_m = {**classification_metrics(y_val, p_val_cal, thresholds["decision"]),
                     "brier": brier_score(y_val, p_val_cal)}
        test_cal_m = {**classification_metrics(y_test, p_test_cal, thresholds["decision"]),
                      "brier": brier_score(y_test, p_test_cal)}
        logger.info(
            "Deployed model: %s (%s) | Brier %.4f -> %.4f (calibrated) | test PR-AUC %.3f F1 %.3f",
            *best_key, best["test_brier"], test_cal_m["brier"],
            test_cal_m["pr_auc"], test_cal_m["f1"],
        )

        models_dir.mkdir(parents=True, exist_ok=True)
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        feature_names = list(FEATURE_SETS[best["feature_set"]])
        joblib.dump(
            {
                "model": calibrated_model,
                "explainer_model": raw_best_model,
                "feature_set": best["feature_set"],
                "feature_names": feature_names,
            },
            models_dir / "failure_model.joblib",
        )
        meta = {
            "model_name": best["model"],
            "feature_set": best["feature_set"],
            "feature_names": feature_names,
            "tuned": bool(best["tuned"]),
            "calibrated": True,
            "uncalibrated_test_brier": float(best["test_brier"]),
            "thresholds": thresholds,
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "seed": seed,
            "n_rows_after_cleaning": int(len(df)),
            "split_sizes": {"train": len(train), "val": len(val), "test": len(test)},
            "validation_metrics": val_cal_m,
            "test_metrics": test_cal_m,
            "data_note": "Trained on AI4I 2020 (a synthetic benchmark dataset, not real plant data).",
        }
        (models_dir / "failure_meta.json").write_text(json.dumps(meta, indent=2, default=float))

        comparison.drop(columns=["thresholds"]).assign(
            medium_threshold=[r["thresholds"]["medium"] for r in results],
            decision_threshold=[r["thresholds"]["decision"] for r in results],
        ).to_csv(artifacts_dir / "failure_model_comparison.csv", index=False)
        (artifacts_dir / "failure_metrics.json").write_text(json.dumps(meta, indent=2, default=float))

        plot_confusion_matrix(
            test_cal_m,
            artifacts_dir / "failure_confusion_matrix.png",
            f"{best['model']} calibrated (test)",
        )
        plot_pr_curves(
            {f"{n} / {fs}": (y_test, probabilities[(n, fs)][1]) for (n, fs) in probabilities},
            artifacts_dir / "failure_pr_curves.png", "Precision-Recall (test set)",
        )
        for artifact in ("failure_confusion_matrix.png", "failure_pr_curves.png",
                         "failure_model_comparison.csv"):
            tracker.log_artifact(artifacts_dir / artifact)

        if compute_shap:
            _save_global_shap(raw_best_model, x_te_best, artifacts_dir)
            tracker.log_artifact(artifacts_dir / "shap_global_importance.csv")
    return meta


def _save_global_shap(model, x_test: pd.DataFrame, artifacts_dir: Path) -> None:
    try:
        from src.explainability.shap_explainer import FailureExplainer, save_global_plots

        explainer = FailureExplainer(model, list(x_test.columns))
        sample = x_test.sample(min(len(x_test), 1000), random_state=0)
        save_global_plots(explainer, sample, artifacts_dir)
    except ImportError:
        logger.warning("shap not installed; skipping global explanations.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AI4I failure classifiers.")
    parser.add_argument("--no-mlflow", action="store_true", help="disable MLflow tracking")
    parser.add_argument("--no-shap", action="store_true", help="skip SHAP global plots")
    parser.add_argument("--no-tuned", action="store_true", help="ignore failure_tuning.json")
    args = parser.parse_args()

    settings = get_settings()
    setup_logging(settings.logging.level)
    df = clean_ai4i(load_ai4i(settings))
    meta = run_training(
        df, settings, settings.paths.models, settings.paths.artifacts,
        use_mlflow=not args.no_mlflow, compute_shap=not args.no_shap, use_tuned=not args.no_tuned,
    )
    logger.info("Test metrics of deployed model: %s", meta["test_metrics"])


if __name__ == "__main__":
    main()
