"""Train and compare anomaly detectors on the synthetic stream.

Run:  python -m src.models.train_anomaly [--skip-autoencoder]

Protocol:
  * Train stream:      NORMAL data only (no injected anomalies)  -> fit detectors
  * Validation stream: NORMAL data only, different machines/seed -> set threshold
  * Test stream:       anomalies INJECTED by the simulator       -> evaluation only

CAUTION: ground truth comes from our own simulator, so the scores below show the pipeline
works, not how it would perform on real plant data.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import Settings, get_settings
from src.data.schema import ANOMALY_SENSORS
from src.data.synthetic_generator import generate_stream
from src.evaluation.metrics import classification_metrics
from src.evaluation.plots import plot_score_distributions
from src.evaluation.tracking import tracked_run
from src.features.timeseries_features import anomaly_feature_names, build_anomaly_features
from src.logging_setup import get_logger, setup_logging
from src.models.anomaly_isolation_forest import IsolationForestDetector
from src.models.anomaly_utils import threshold_from_normal_scores

logger = get_logger(__name__)


def _episode_metrics(test_df: pd.DataFrame, scores: np.ndarray, threshold: float) -> dict[str, float]:
    """Episode-level recall and mean detection delay (cycles) across injected anomaly episodes."""
    flagged = scores >= threshold
    total, detected, delays = 0, 0, []
    for _, group in test_df.groupby("machine_id", sort=False):
        y = group["is_anomaly"].to_numpy(dtype=int)
        group_flagged = flagged[group.index.to_numpy()]
        starts = np.where((y == 1) & (np.r_[0, y[:-1]] == 0))[0]
        ends = np.where((y == 1) & (np.r_[y[1:], 0] == 0))[0]
        for s, e in zip(starts, ends):
            total += 1
            hits = np.where(group_flagged[s:e + 1])[0]
            if len(hits) > 0:
                detected += 1
                delays.append(float(hits[0]))
    return {
        "n_episodes": int(total),
        "episodes_detected": int(detected),
        "episode_recall": float(detected / total) if total else float("nan"),
        "mean_detection_delay_cycles": float(np.mean(delays)) if delays else float("nan"),
    }


def run_training(
    settings: Settings,
    models_dir: Path,
    artifacts_dir: Path,
    include_autoencoder: bool = True,
    use_mlflow: bool = True,
    cycles_override: int | None = None,
) -> dict:
    seed = settings.project.seed
    syn, anom = settings.synthetic, settings.anomaly
    cycles = cycles_override or syn.cycles_per_machine
    window = anom.rolling_window

    train_df = generate_stream(syn.n_train_machines, cycles, seed, 0.0, first_machine_index=1)
    val_df = generate_stream(syn.n_val_machines, cycles, seed + 1, 0.0, first_machine_index=101)
    test_df = generate_stream(syn.n_test_machines, cycles, seed + 2, syn.anomaly_probability,
                              first_machine_index=201)

    def features(df: pd.DataFrame) -> pd.DataFrame:
        return build_anomaly_features(df, ANOMALY_SENSORS, window)

    x_train, x_val, x_test = features(train_df), features(val_df), features(test_df)
    y_test = test_df["is_anomaly"].to_numpy()
    logger.info("Test stream: %d rows, %.1f%% injected anomalies", len(test_df), 100 * y_test.mean())

    detectors: dict[str, object] = {}
    if_cfg = anom.isolation_forest
    forest = IsolationForestDetector(
        if_cfg.n_estimators,
        seed,
        max_samples=if_cfg.max_samples,
        max_features=if_cfg.max_features,
    ).fit(x_train)
    detectors[forest.name] = forest
    if include_autoencoder:
        from src.models.anomaly_autoencoder import AutoencoderDetector

        ae_cfg = anom.autoencoder
        autoencoder = AutoencoderDetector(ae_cfg.hidden_size, ae_cfg.bottleneck_size, seed).fit(
            x_train, x_val, ae_cfg.epochs, ae_cfg.batch_size, ae_cfg.learning_rate, ae_cfg.patience
        )
        detectors[autoencoder.name] = autoencoder

    meta: dict = {
        "sensors": ANOMALY_SENSORS, "rolling_window": window,
        "feature_names": anomaly_feature_names(ANOMALY_SENSORS, window),
        "primary_detector": anom.primary_detector, "critical_severity": anom.critical_severity,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(), "seed": seed,
        "data_note": "Trained and evaluated on a SYNTHETIC stream with injected anomalies.",
        "detectors": {},
    }
    models_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    with tracked_run("anomaly_detection", "compare_detectors", settings.paths.mlruns,
                     enabled=use_mlflow) as tracker:
        for name, detector in detectors.items():
            limits = threshold_from_normal_scores(detector.score(x_val), anom.threshold_percentile)
            test_scores = detector.score(x_test)
            metrics = classification_metrics(y_test, test_scores, limits["threshold"])
            ep_metrics = _episode_metrics(test_df, test_scores, limits["threshold"])
            meta["detectors"][name] = {**limits, "test_metrics": metrics, "episode_metrics": ep_metrics}
            tracker.log_metrics({f"{name}_{k}": v for k, v in metrics.items()
                                 if k in ("precision", "recall", "f1", "pr_auc", "roc_auc")})
            logger.info(
                "%-16s precision %.3f recall %.3f F1 %.3f PR-AUC %.3f ROC-AUC %.3f | "
                "episodes %d/%d (%.1f%%, delay %.1f cycles)",
                name, metrics["precision"], metrics["recall"], metrics["f1"],
                metrics["pr_auc"], metrics["roc_auc"],
                ep_metrics["episodes_detected"], ep_metrics["n_episodes"],
                100 * ep_metrics["episode_recall"], ep_metrics["mean_detection_delay_cycles"],
            )
            plot_score_distributions(
                test_scores[y_test == 0], test_scores[y_test == 1], limits["threshold"],
                artifacts_dir / f"anomaly_scores_{name}.png", f"{name}: test score distribution",
            )
            if name == "isolation_forest":
                detector.save(models_dir / "anomaly_isolation_forest.joblib")
            else:
                detector.save(models_dir)

    (models_dir / "anomaly_meta.json").write_text(json.dumps(meta, indent=2, default=float))
    (artifacts_dir / "anomaly_metrics.json").write_text(json.dumps(meta, indent=2, default=float))
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Train anomaly detectors.")
    parser.add_argument("--skip-autoencoder", action="store_true", help="Isolation Forest only")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()
    settings = get_settings()
    setup_logging(settings.logging.level)
    run_training(settings, settings.paths.models, settings.paths.artifacts,
                 include_autoencoder=not args.skip_autoencoder, use_mlflow=not args.no_mlflow)


if __name__ == "__main__":
    main()
