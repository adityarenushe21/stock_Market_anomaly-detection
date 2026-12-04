"""Train the autoencoder on the NSE stocks the dashboard actually shows.

Run:  python train.py
Writes artifacts/model.pth and artifacts/meta.json.
"""
import json
from datetime import datetime, timezone

import numpy as np
import torch

from config import (ARTIFACT_DIR, FEATURES, HIDDEN_DIM, LATENT_DIM, META_PATH, MODEL_PATH,
                    SEQ_LEN, TICKERS, TRAIN_PERIOD)
from data_loader import get_data
from features import add_features
from model import LSTMAutoencoder
from prepare import create_sequences, standardize

EPOCHS = 100
BATCH_SIZE = 64
PATIENCE = 8
VAL_FRACTION = 0.2


def _collect(tickers):
    """Per ticker: chronological split, so validation is always 'later' data."""
    train_parts, val_parts = [], []
    for t in tickers:
        data = get_data(t, TRAIN_PERIOD)
        if data.empty:
            print(f"  skip {t}: no data")
            continue
        feats = add_features(data)[FEATURES].to_numpy(dtype=np.float64)
        if len(feats) < 5 * SEQ_LEN:
            print(f"  skip {t}: only {len(feats)} rows")
            continue
        cut = int(len(feats) * (1 - VAL_FRACTION))
        train_parts.append(feats[:cut])
        val_parts.append(feats[cut:])
        print(f"  {t}: {cut} train rows, {len(feats) - cut} val rows")
    return train_parts, val_parts


def _errors(model, X):
    with torch.no_grad():
        out = model(X)
    return torch.mean((out - X) ** 2, dim=(1, 2)).numpy()


def train(tickers=TICKERS):
    torch.manual_seed(42)
    np.random.seed(42)

    print("Downloading data...")
    train_parts, val_parts = _collect(tickers)
    if not train_parts:
        raise RuntimeError("No training data downloaded. Check internet / yfinance.")

    all_train = np.concatenate(train_parts)
    mean = all_train.mean(axis=0)
    std = all_train.std(axis=0)
    std[std == 0] = 1.0

    # Sequences are built per ticker so no window mixes two stocks.
    X_train = np.concatenate([create_sequences(standardize(p, mean, std), SEQ_LEN) for p in train_parts])
    X_val = np.concatenate([create_sequences(standardize(p, mean, std), SEQ_LEN) for p in val_parts])
    X_train_t = torch.tensor(X_train)
    X_val_t = torch.tensor(X_val)
    print(f"Train windows: {len(X_train)}, val windows: {len(X_val)}")

    model = LSTMAutoencoder(len(FEATURES), HIDDEN_DIM, LATENT_DIM)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    best_val, best_state, bad_epochs = float("inf"), None, 0
    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(X_train_t))
        total = 0.0
        for i in range(0, len(perm), BATCH_SIZE):
            batch = X_train_t[perm[i:i + BATCH_SIZE]]
            loss = torch.mean((model(batch) - batch) ** 2)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)

        model.eval()
        val_loss = float(_errors(model, X_val_t).mean())
        print(f"Epoch {epoch + 1:02d}  train {total / len(X_train_t):.4f}  val {val_loss:.4f}")

        if val_loss < best_val - 1e-5:
            best_val, bad_epochs = val_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print("Early stopping.")
                break

    model.load_state_dict(best_state)
    model.eval()

    # Thresholds come from held-out data, so "anomaly" means "rarer than 95% of unseen days".
    val_err = _errors(model, X_val_t)
    vol_idx = FEATURES.index("volatility")
    meta = {
        "features": FEATURES,
        "seq_len": SEQ_LEN,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "error_threshold": float(np.percentile(val_err, 95)),
        "error_p99": float(np.percentile(val_err, 99)),
        "vol_p05": float(np.percentile(all_train[:, vol_idx], 5)),
        "vol_p95": float(np.percentile(all_train[:, vol_idx], 95)),
        "trained_on": list(tickers),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)
    META_PATH.write_text(json.dumps(meta, indent=2))
    print(f"Saved {MODEL_PATH} and {META_PATH}")
    return meta


if __name__ == "__main__":
    train()
