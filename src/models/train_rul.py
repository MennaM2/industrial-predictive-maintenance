"""Train the LSTM RUL model on NASA C-MAPSS (default FD001) and compare with a baseline.

Run locally (small sample):  python -m src.models.train_rul --max-engines 30 --epochs 5
Run fully (Colab recommended): python -m src.models.train_rul --device auto

No-leakage protocol:
  * Engines (not rows) are split into train / validation.
  * Sensor selection and the MinMax scaler are fitted on TRAIN engines only.
  * Test engines are evaluated once, at their last observed cycle, against RUL_FDxxx.txt.
  * Baseline: XGBoost on window summary features (last, mean, std, slope), same windows.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import Settings, get_settings
from src.data.loaders import load_cmapss
from src.data.schema import CMAPSS_SENSOR_COLUMNS
from src.evaluation.metrics import classification_metrics, regression_metrics
from src.evaluation.plots import plot_rul_scatter
from src.evaluation.tracking import tracked_run
from src.logging_setup import get_logger, setup_logging
from src.preprocessing.cmapss_prep import add_rul_labels, select_informative_sensors, split_engines
from src.preprocessing.scaling import apply_scaler, fit_scaler
from src.preprocessing.windowing import (
    build_training_windows,
    last_window_per_group,
    make_windows,
    pad_to_window,
    window_summary_features,
)

logger = get_logger(__name__)


def _resolve_device(requested: str) -> str:
    import torch

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


def run_training(
    settings: Settings,
    models_dir: Path,
    artifacts_dir: Path,
    device: str = "auto",
    max_engines: int | None = None,
    epochs: int | None = None,
    use_mlflow: bool = True,
) -> dict:
    from src.models.rul_lstm import build_rul_network, fit_lstm, predict_lstm

    cfg, seed = settings.cmapss, settings.project.seed
    epochs = epochs or cfg.epochs
    device = _resolve_device(device)
    window, clip = cfg.window_size, cfg.rul_clip

    train_raw, test_raw, rul_truth = load_cmapss(cfg.subset, settings)
    if max_engines:
        keep = sorted(train_raw["unit"].unique())[:max_engines]
        train_raw = train_raw[train_raw["unit"].isin(keep)]
        logger.info("Development sample: using %d training engines", len(keep))
    train_raw = add_rul_labels(train_raw, clip)

    train_units, val_units = split_engines(train_raw["unit"].to_numpy(), cfg.val_engine_fraction, seed)
    train_part = train_raw[train_raw["unit"].isin(train_units)]
    val_part = train_raw[train_raw["unit"].isin(val_units)]

    sensors = select_informative_sensors(train_part, CMAPSS_SENSOR_COLUMNS, cfg.min_sensor_std)
    logger.info("Using %d/%d sensors: %s", len(sensors), len(CMAPSS_SENSOR_COLUMNS), sensors)
    scaler = fit_scaler(train_part, sensors, "minmax")
    train_s, val_s = apply_scaler(train_part, sensors, scaler), apply_scaler(val_part, sensors, scaler)
    test_s = apply_scaler(test_raw, sensors, scaler)

    x_train, y_train, _ = build_training_windows(train_s, sensors, "rul_clipped", window)
    x_val, y_val, _ = build_training_windows(val_s, sensors, "rul_clipped", window)
    logger.info("Windows: train %s, val %s", x_train.shape, x_val.shape)

    x_test, test_units = last_window_per_group(test_s, sensors, window)
    y_test = np.minimum(rul_truth.loc[test_units].to_numpy(dtype=float), clip)

    with tracked_run("rul_prediction", f"lstm_{cfg.subset}", settings.paths.mlruns,
                     enabled=use_mlflow) as tracker:
        tracker.log_params({"subset": cfg.subset, "window": window, "rul_clip": clip,
                            "hidden": cfg.hidden_size, "layers": cfg.num_layers,
                            "epochs": epochs, "device": device, "n_sensors": len(sensors)})
        network = build_rul_network(len(sensors), cfg.hidden_size, cfg.num_layers, cfg.dropout)
        history = fit_lstm(
            network, x_train, (y_train / clip).astype(np.float32),
            x_val, (y_val / clip).astype(np.float32),
            epochs, cfg.batch_size, cfg.learning_rate, cfg.patience, device, seed,
        )
        lstm_pred = np.clip(predict_lstm(network, x_test, device) * clip, 0, clip)
        lstm_metrics = regression_metrics(y_test, lstm_pred)

        baseline_pred, baseline_metrics = _run_baseline(
            x_train, y_train, x_val, y_val, x_test, y_test, seed
        )

        horizon = cfg.near_term_horizon
        near_term = {
            name: classification_metrics(
                (y_test <= horizon).astype(int), -pred, -float(horizon)
            ) for name, pred in (("lstm", lstm_pred), ("xgboost_baseline", baseline_pred))
        }
        tracker.log_metrics({f"lstm_{k}": v for k, v in lstm_metrics.items()})
        tracker.log_metrics({f"baseline_{k}": v for k, v in baseline_metrics.items()})

        models_dir.mkdir(parents=True, exist_ok=True)
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        import torch

        torch.save(network.state_dict(), models_dir / "rul_lstm.pt")
        joblib.dump(scaler, models_dir / "rul_scaler.joblib")
        report = {
            "subset": cfg.subset, "window": window, "rul_clip": clip, "sensors": sensors,
            "hidden_size": cfg.hidden_size, "num_layers": cfg.num_layers,
            "dropout": cfg.dropout, "device": device, "epochs_run": len(history),
            "trained_at_utc": datetime.now(timezone.utc).isoformat(), "seed": seed,
            "test_metrics_lstm": lstm_metrics, "test_metrics_xgboost_baseline": baseline_metrics,
            "near_term_failure_rul_le_horizon": {"horizon": horizon, **near_term["lstm"]},
            "near_term_failure_xgboost_baseline": {
                "horizon": horizon, **near_term["xgboost_baseline"]
            },
            "n_test_engines": int(len(y_test)),
            "note": "Test RUL is evaluated at the last cycle of each test engine; "
                    "true RUL is clipped at rul_clip for comparison.",
        }
        (models_dir / "rul_meta.json").write_text(json.dumps(report, indent=2, default=float))
        (artifacts_dir / "rul_metrics.json").write_text(json.dumps(report, indent=2, default=float))
        pd.DataFrame(history).to_csv(artifacts_dir / "rul_training_history.csv", index=False)
        pd.DataFrame({"unit": test_units, "true_rul": y_test, "predicted_rul": lstm_pred}).to_csv(
            artifacts_dir / "rul_test_predictions.csv", index=False)
        _save_trajectories(network, test_s, rul_truth, sensors, window, clip, device,
                           predict_lstm, artifacts_dir / "rul_trajectories.csv")
        plot_rul_scatter(y_test, lstm_pred, artifacts_dir / "rul_scatter.png",
                         f"LSTM RUL, {cfg.subset} test engines")
        tracker.log_artifact(artifacts_dir / "rul_scatter.png")
    logger.info("LSTM test: %s | XGBoost baseline test: %s", lstm_metrics, baseline_metrics)
    return report


def _run_baseline(
    x_train, y_train, x_val, y_val, x_test, y_test, seed: int
) -> tuple[np.ndarray, dict[str, float]]:
    from xgboost import XGBRegressor

    model = XGBRegressor(
        n_estimators=500, max_depth=5, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, eval_metric="rmse", early_stopping_rounds=25,
        n_jobs=1, random_state=seed,
    )
    model.fit(
        window_summary_features(x_train), y_train,
        eval_set=[(window_summary_features(x_val), y_val)], verbose=False,
    )
    prediction = np.clip(model.predict(window_summary_features(x_test)), 0, None)
    return prediction, regression_metrics(y_test, prediction)


def _save_trajectories(network, test_scaled, rul_truth, sensors, window, clip, device,
                       predict_fn, path: Path) -> None:
    """Replay each test engine cycle by cycle (used by the dashboard's RUL page)."""
    rows = []
    for unit, group in test_scaled.groupby("unit"):
        group = group.sort_values("cycle")
        values = group[sensors].to_numpy(dtype=np.float32)
        windows = make_windows(pad_to_window(values, window), window)
        predictions = np.clip(predict_fn(network, windows, device) * clip, 0, clip)
        cycles = group["cycle"].to_numpy()[-len(predictions):]
        final_cycle = int(group["cycle"].max())
        true_rul = np.minimum(final_cycle - cycles + float(rul_truth.loc[unit]), clip)
        rows.append(pd.DataFrame({"unit": unit, "cycle": cycles, "true_rul": true_rul,
                                  "predicted_rul": predictions}))
    pd.concat(rows).to_csv(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the C-MAPSS LSTM RUL model.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--max-engines", type=int, default=None,
                        help="use only the first N training engines (fast development runs)")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()
    settings = get_settings()
    setup_logging(settings.logging.level)
    run_training(settings, settings.paths.models, settings.paths.artifacts, args.device,
                 args.max_engines, args.epochs, not args.no_mlflow)


if __name__ == "__main__":
    main()
