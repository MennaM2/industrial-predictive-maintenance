"""LSTM regressor for Remaining Useful Life (PyTorch, CPU-friendly).

Why: RUL depends on how sensors evolve over many cycles; an LSTM reads a window of
cycles and keeps a memory of the degradation trend.
Input:  (batch, window, n_sensors) scaled sensor windows.
Output: RUL in cycles (the network predicts RUL / clip, rescaled afterwards).
Limits: C-MAPSS is simulated; FD001 has one operating condition and one fault mode, so
results do not transfer automatically to real engines or other conditions.
"""
from __future__ import annotations

import numpy as np

from src.logging_setup import get_logger

logger = get_logger(__name__)


def build_rul_network(n_features: int, hidden_size: int, num_layers: int, dropout: float):
    from torch import nn

    class RulLstm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lstm = nn.LSTM(
                n_features, hidden_size, num_layers, batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.head = nn.Sequential(nn.Linear(hidden_size, 32), nn.ReLU(), nn.Linear(32, 1))

        def forward(self, x):
            output, _ = self.lstm(x)
            return self.head(output[:, -1, :]).squeeze(-1)

    return RulLstm()


def fit_lstm(
    network, x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray,
    epochs: int, batch_size: int, learning_rate: float, patience: int, device: str, seed: int,
) -> list[dict]:
    """Train with Adam + MSE and early stopping on validation loss. Returns the history."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    network.to(device)
    xt, yt = torch.tensor(x_train), torch.tensor(y_train)
    xv, yv = torch.tensor(x_val).to(device), torch.tensor(y_val).to(device)
    optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(1, patience // 2)
    )
    loss_fn = nn.SmoothL1Loss(beta=0.05)
    best_loss, best_state, bad_epochs = float("inf"), None, 0
    history: list[dict] = []

    for epoch in range(epochs):
        network.train()
        permutation = torch.randperm(len(xt))
        running = 0.0
        for start in range(0, len(xt), batch_size):
            index = permutation[start:start + batch_size]
            xb, yb = xt[index].to(device), yt[index].to(device)
            optimizer.zero_grad()
            loss = loss_fn(network(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), max_norm=1.0)
            optimizer.step()
            running += float(loss) * len(index)
        network.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(network(xv), yv))
        scheduler.step(val_loss)
        history.append({"epoch": epoch + 1, "train_loss": running / len(xt), "val_loss": val_loss})
        logger.info("epoch %2d | train %.5f | val %.5f", epoch + 1, running / len(xt), val_loss)
        if val_loss < best_loss - 1e-6:
            best_loss, bad_epochs = val_loss, 0
            best_state = {k: v.detach().clone() for k, v in network.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                logger.info("Early stopping at epoch %d", epoch + 1)
                break
    if best_state is not None:
        network.load_state_dict(best_state)
    return history


def predict_lstm(network, windows: np.ndarray, device: str, batch_size: int = 1024) -> np.ndarray:
    import torch

    network.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(windows), batch_size):
            batch = torch.tensor(windows[start:start + batch_size]).to(device)
            outputs.append(network(batch).cpu().numpy())
    return np.concatenate(outputs)
