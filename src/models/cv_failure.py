"""Repeated stratified cross-validation (+ optional tuning) for the failure classifiers.

Why: the held-out test set has only ~68 failures, so one split cannot tell whether
RandomForest vs XGBoost, or one feature set vs another, is really better. Repeated CV
gives mean +/- std of PR-AUC. The TEST split is never touched here: CV runs on train+val.

Run:  python -m src.models.cv_failure              # compare models x feature sets
      python -m src.models.cv_failure --tune 25    # + randomized search on the best pair
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, RepeatedStratifiedKFold, cross_validate

from src.config import Settings, get_settings
from src.data.loaders import load_ai4i
from src.data.schema import AI4I_TARGET
from src.features.ai4i_features import FEATURE_SETS, build_failure_features
from src.logging_setup import get_logger, setup_logging
from src.models.failure_classifier import TREE_MODELS, build_model
from src.models.train_failure import split_dataset
from src.preprocessing.cleaning import clean_ai4i

logger = get_logger(__name__)
SCORING = {"pr_auc": "average_precision", "roc_auc": "roc_auc", "recall": "recall",
           "precision": "precision"}


def _development_data(df: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """train + validation rows only (the test split stays untouched)."""
    train, val, _ = split_dataset(df, settings.ai4i.test_size, settings.ai4i.val_size,
                                  settings.project.seed)
    return pd.concat([train, val], ignore_index=True)


def compare_with_cv(
    df: pd.DataFrame, settings: Settings, model_names: tuple[str, ...] = TREE_MODELS,
    n_splits: int = 5, n_repeats: int = 3,
) -> pd.DataFrame:
    seed = settings.project.seed
    dev = _development_data(df, settings)
    y = dev[AI4I_TARGET].to_numpy()
    spw = float((y == 0).sum() / max((y == 1).sum(), 1))
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    rows = []
    for feature_set in FEATURE_SETS:
        x = build_failure_features(dev, feature_set)
        for name in model_names:
            model = build_model(name, settings.ai4i, seed, spw)
            scores = cross_validate(model, x, y, cv=cv, scoring=SCORING, n_jobs=1)
            row = {"model": name, "feature_set": feature_set}
            for metric in SCORING:
                values = scores[f"test_{metric}"]
                row[f"{metric}_mean"], row[f"{metric}_std"] = values.mean(), values.std()
            rows.append(row)
            logger.info("%-14s %-16s PR-AUC %.3f +/- %.3f | recall %.3f | precision %.3f",
                        name, feature_set, row["pr_auc_mean"], row["pr_auc_std"],
                        row["recall_mean"], row["precision_mean"])
    return pd.DataFrame(rows).sort_values("pr_auc_mean", ascending=False).reset_index(drop=True)


def _search_space(name: str) -> dict:
    if name == "random_forest":
        return {"n_estimators": [200, 300, 500], "max_depth": [6, 8, 12, 16, None],
                "min_samples_leaf": [1, 2, 4, 8], "max_features": ["sqrt", 0.5, 1.0]}
    return {"n_estimators": [200, 300, 500], "max_depth": [3, 4, 5, 6],
            "learning_rate": [0.02, 0.05, 0.1], "subsample": [0.7, 0.8, 1.0],
            "colsample_bytree": [0.6, 0.8, 1.0], "min_child_weight": [1, 3, 5]}


def tune_best(df: pd.DataFrame, settings: Settings, name: str, feature_set: str,
              n_iter: int) -> dict:
    """Randomized search on train+val, scored by PR-AUC. Returns the best parameters."""
    seed = settings.project.seed
    dev = _development_data(df, settings)
    y = dev[AI4I_TARGET].to_numpy()
    spw = float((y == 0).sum() / max((y == 1).sum(), 1))
    search = RandomizedSearchCV(
        build_model(name, settings.ai4i, seed, spw), _search_space(name), n_iter=n_iter,
        scoring="average_precision",
        cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=seed),
        random_state=seed, n_jobs=1,
    )
    search.fit(build_failure_features(dev, feature_set), y)
    return {"model": name, "feature_set": feature_set, "best_cv_pr_auc": float(search.best_score_),
            "best_params": search.best_params_}


def main() -> None:
    parser = argparse.ArgumentParser(description="CV comparison / tuning for failure models.")
    parser.add_argument("--tune", type=int, default=0, help="randomized-search iterations")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    settings = get_settings()
    setup_logging(settings.logging.level)
    df = clean_ai4i(load_ai4i(settings))
    results = compare_with_cv(df, settings, n_repeats=args.repeats)
    out_dir: Path = settings.paths.artifacts
    out_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_dir / "failure_cv_results.csv", index=False)
    print(results[["model", "feature_set", "pr_auc_mean", "pr_auc_std", "recall_mean",
                   "precision_mean"]].to_string())
    if args.tune:
        best = results.iloc[0]
        tuned = tune_best(df, settings, best["model"], best["feature_set"], args.tune)
        (out_dir / "failure_tuning.json").write_text(json.dumps(tuned, indent=2, default=float))
        print("Tuned:", tuned)


if __name__ == "__main__":
    main()