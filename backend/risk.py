"""Risk score on a fixed scale (from training data), so scores can be compared across stocks."""
import numpy as np


def _scale(x, low, high):
    span = high - low
    if span <= 0:
        return np.zeros_like(x, dtype=float)
    return np.clip((x - low) / span, 0.0, 1.0)


def calculate_risk(errors: np.ndarray, volatility: np.ndarray, meta: dict) -> np.ndarray:
    anomaly_score = _scale(errors, 0.0, meta["error_p99"])
    vol_score = _scale(volatility, meta["vol_p05"], meta["vol_p95"])
    return (0.6 * anomaly_score + 0.4 * vol_score) * 100
