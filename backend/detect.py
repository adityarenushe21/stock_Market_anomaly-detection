import json

import numpy as np
import torch

from config import FEATURES, HIDDEN_DIM, LATENT_DIM, META_PATH, MODEL_PATH
from model import LSTMAutoencoder

RETURN_IDX = FEATURES.index("log_return")


def load_artifacts():
    """Load once at startup. weights_only=True blocks pickle code execution;
    the scaler lives in plain JSON instead of a pickle file."""
    meta = json.loads(META_PATH.read_text())
    model = LSTMAutoencoder(len(FEATURES), HIDDEN_DIM, LATENT_DIM)
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    model.eval()
    return model, meta


def reconstruction_errors(model, X: np.ndarray):
    X_tensor = torch.tensor(X, dtype=torch.float32)
    with torch.no_grad():
        output = model(X_tensor)
    errors = torch.mean((output - X_tensor) ** 2, dim=(1, 2)).numpy()
    return errors, output.numpy()


def detect_anomaly(model, X: np.ndarray, meta: dict):
    """Returns (errors, anomalies, labels) — always 3 values."""
    errors, output = reconstruction_errors(model, X)
    anomalies = errors > meta["error_threshold"]  # fixed threshold from training, not mean+1std

    labels = []
    for i, is_anom in enumerate(anomalies):
        if not is_anom:
            labels.append("Normal")
            continue
        # Direction hint: was the latest day's return above or below what the model expected?
        diff = X[i, -1, RETURN_IDX] - output[i, -1, RETURN_IDX]
        labels.append("Positive Anomaly" if diff > 0 else "Negative Anomaly")
    return errors, anomalies, labels
