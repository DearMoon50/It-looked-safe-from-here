"""Train the LSTM autoencoder detector on clean telemetry and calibrate its
anomaly threshold at the 95th percentile of clean-validation reconstruction
error (TECHNICAL_SPEC.md section 3 convention).

Usage: python detector/train_detector.py
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn

from detector.model import LSTMAutoencoder, SEQ_LEN

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "lstm_detector.pt")
CONFIG_PATH = os.path.join(HERE, "detector_config.json")


def make_windows(episodes: np.ndarray, seq_len: int = SEQ_LEN) -> np.ndarray:
    """episodes: (n_episodes, episode_len, n_features) -> sliding windows
    (n_windows, seq_len, n_features), windows don't cross episode boundaries."""
    windows = []
    for ep in episodes:
        for start in range(0, ep.shape[0] - seq_len + 1):
            windows.append(ep[start : start + seq_len])
    return np.array(windows, dtype=np.float32)


def train(epochs: int = 30, batch_size: int = 64, lr: float = 1e-3, seed: int = 0):
    torch.manual_seed(seed)
    train_eps = np.load(os.path.join(HERE, "telemetry_train.npy"))
    val_eps = np.load(os.path.join(HERE, "telemetry_val.npy"))

    # Normalize using train-set statistics only (standard practice: val/test
    # must not leak into normalization stats).
    flat = train_eps.reshape(-1, train_eps.shape[-1])
    mean, std = flat.mean(axis=0), flat.std(axis=0)
    std[std < 1e-6] = 1e-6

    train_windows = (make_windows(train_eps) - mean) / std
    val_windows = (make_windows(val_eps) - mean) / std

    model = LSTMAutoencoder()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    train_t = torch.tensor(train_windows)
    val_t = torch.tensor(val_windows)

    n = train_t.shape[0]
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n)
        total_loss = 0.0
        for i in range(0, n, batch_size):
            batch = train_t[perm[i : i + batch_size]]
            opt.zero_grad()
            recon = model(batch)
            loss = loss_fn(recon, batch)
            loss.backward()
            opt.step()
            total_loss += loss.item() * batch.shape[0]
        avg_loss = total_loss / n

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(val_t), val_t).item()
        print(f"epoch {epoch+1:2d}/{epochs}  train_mse={avg_loss:.5f}  val_mse={val_loss:.5f}")

    model.eval()
    with torch.no_grad():
        val_scores = model.reconstruction_error(val_t).numpy()
    threshold = float(np.percentile(val_scores, 95))
    print(f"\nThreshold (95th pct of clean-val reconstruction error): {threshold:.5f}")
    print(f"Clean-val false-positive rate at this threshold: {(val_scores > threshold).mean():.2%}")

    torch.save(model.state_dict(), MODEL_PATH)
    with open(CONFIG_PATH, "w") as f:
        json.dump(
            {
                "mean": mean.tolist(),
                "std": std.tolist(),
                "threshold": threshold,
                "seq_len": SEQ_LEN,
            },
            f,
            indent=2,
        )
    print(f"Saved model to {MODEL_PATH}, config to {CONFIG_PATH}")


if __name__ == "__main__":
    train()
