"""PyTorch Autoencoder anomaly detector (CPU-friendly, tiny network).

Why: learns to reconstruct NORMAL sensor vectors; abnormal vectors reconstruct poorly,
so reconstruction error is the anomaly score. Per-feature error also tells which sensors
look unusual.
Input/output: standardised feature vector -> same-size reconstruction.
Limits: threshold depends on the normal data seen in training; it can also reconstruct
some anomalies well if they resemble normal patterns; needs retraining if normal
behaviour drifts.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.logging_setup import get_logger

logger = get_logger(__name__)


def _build_network(n_features: int, hidden: int, bottleneck: int):
    from torch import nn

    return nn.Sequential(
        nn.Linear(n_features, hidden), nn.ReLU(),
        nn.Linear(hidden, bottleneck), nn.ReLU(),
        nn.Linear(bottleneck, hidden), nn.ReLU(),
        nn.Linear(hidden, n_features),
    )


class AutoencoderDetector:
    name = "autoencoder"

    def __init__(self, hidden_size: int = 16, bottleneck_size: int = 4, seed: int = 42) -> None:
        self.hidden_size = hidden_size
        self.bottleneck_size = bottleneck_size
        self.seed = seed
        self.feature_names: list[str] = []
        self._scaler = StandardScaler()
        self._network = None
        self._normal_feature_error: np.ndarray | None = None

    def _to_tensor(self, x: pd.DataFrame):
        import torch

        scaled = self._scaler.transform(x[self.feature_names])
        return torch.tensor(scaled, dtype=torch.float32)

    def fit(
        self, x_train_normal: pd.DataFrame, x_val_normal: pd.DataFrame,
        epochs: int = 60, batch_size: int = 256, learning_rate: float = 1e-3, patience: int = 8,
    ) -> AutoencoderDetector:
        import torch
        from torch import nn

        torch.manual_seed(self.seed)
        self.feature_names = list(x_train_normal.columns)
        self._scaler.fit(x_train_normal)
        train_t, val_t = self._to_tensor(x_train_normal), self._to_tensor(x_val_normal)
        self._network = _build_network(len(self.feature_names), self.hidden_size,
                                       self.bottleneck_size)
        optimizer = torch.optim.Adam(self._network.parameters(), lr=learning_rate)
        loss_fn = nn.MSELoss()
        best_loss, best_state, bad_epochs = float("inf"), None, 0

        for epoch in range(epochs):
            self._network.train()
            permutation = torch.randperm(len(train_t))
            for start in range(0, len(train_t), batch_size):
                batch = train_t[permutation[start:start + batch_size]]
                optimizer.zero_grad()
                loss = loss_fn(self._network(batch), batch)
                loss.backward()
                optimizer.step()
            self._network.eval()
            with torch.no_grad():
                val_loss = float(loss_fn(self._network(val_t), val_t))
            if val_loss < best_loss - 1e-6:
                best_loss, bad_epochs = val_loss, 0
                best_state = {k: v.clone() for k, v in self._network.state_dict().items()}
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    logger.info("Autoencoder early stop at epoch %d (val loss %.5f)", epoch, best_loss)
                    break
        self._network.load_state_dict(best_state)
        self._normal_feature_error = self._feature_errors(val_t).mean(axis=0) + 1e-9
        return self

    def _feature_errors(self, tensor) -> np.ndarray:
        import torch

        self._network.eval()
        with torch.no_grad():
            return ((self._network(tensor) - tensor) ** 2).numpy()

    def score(self, x: pd.DataFrame) -> np.ndarray:
        """Mean squared reconstruction error per row."""
        return self._feature_errors(self._to_tensor(x)).mean(axis=1)

    def feature_scores(self, x: pd.DataFrame) -> pd.DataFrame:
        """Per-feature reconstruction error relative to its normal level (ratio)."""
        errors = self._feature_errors(self._to_tensor(x)) / self._normal_feature_error
        return pd.DataFrame(errors, columns=self.feature_names, index=x.index)

    def save(self, directory: Path) -> None:
        import torch

        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self._network.state_dict(), directory / "autoencoder.pt")
        joblib.dump(self._scaler, directory / "autoencoder_scaler.joblib")
        (directory / "autoencoder_meta.json").write_text(json.dumps({
            "feature_names": self.feature_names, "hidden_size": self.hidden_size,
            "bottleneck_size": self.bottleneck_size, "seed": self.seed,
            "normal_feature_error": self._normal_feature_error.tolist(),
        }, indent=2))

    @staticmethod
    def load(directory: Path) -> AutoencoderDetector:
        import torch

        meta = json.loads((directory / "autoencoder_meta.json").read_text())
        detector = AutoencoderDetector(meta["hidden_size"], meta["bottleneck_size"], meta["seed"])
        detector.feature_names = meta["feature_names"]
        detector._scaler = joblib.load(directory / "autoencoder_scaler.joblib")
        detector._network = _build_network(len(detector.feature_names), meta["hidden_size"],
                                           meta["bottleneck_size"])
        detector._network.load_state_dict(torch.load(directory / "autoencoder.pt"))
        detector._network.eval()
        detector._normal_feature_error = np.array(meta["normal_feature_error"])
        return detector
