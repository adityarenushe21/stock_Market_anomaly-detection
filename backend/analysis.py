"""One shared pipeline used by the API and the CLI, so they can never drift apart again."""
import numpy as np

from config import FEATURES
from data_loader import get_data
from detect import detect_anomaly
from features import add_features
from prepare import create_sequences, standardize
from risk import calculate_risk


def analyze_ticker(ticker: str, model, meta: dict, period: str = "1y"):
    """Returns a dict with latest risk + per-day history, or None if there is not enough data."""
    raw = get_data(ticker, period)
    if raw.empty:
        return None

    data = add_features(raw)
    seq_len = meta["seq_len"]
    if len(data) < seq_len + 5:
        return None

    feats = standardize(data[FEATURES].to_numpy(dtype=np.float64), meta["mean"], meta["std"])
    X = create_sequences(feats, seq_len)

    errors, anomalies, labels = detect_anomaly(model, X, meta)

    # Window i ends on row i + seq_len - 1, so that's the day each score belongs to.
    end_rows = data.iloc[seq_len - 1:]
    volatility = end_rows["volatility"].to_numpy()
    risk = calculate_risk(errors, volatility, meta)

    history = [
        {
            "date": idx.strftime("%Y-%m-%d"),
            "price": float(row["Close"]),
            "error": float(errors[i]),
            "anomaly": bool(anomalies[i]),
            "label": labels[i],
            "volatility": float(row["volatility"]),
            "risk": float(risk[i]),
        }
        for i, (idx, row) in enumerate(end_rows.iterrows())
    ]

    return {
        "ticker": ticker,
        "price": float(data["Close"].iloc[-1]),
        "current_risk": float(risk[-1]),
        "is_anomaly": bool(anomalies[-1]),
        "label": labels[-1],
        "history": history,
    }
