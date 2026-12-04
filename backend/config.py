"""Shared settings for training and serving."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = Path(os.getenv("ARTIFACT_DIR", BASE_DIR / "artifacts"))
MODEL_PATH = ARTIFACT_DIR / "model.pth"
META_PATH = ARTIFACT_DIR / "meta.json"   # scaler stats + thresholds (plain JSON, no pickle)

TICKERS = [
    "RELIANCE.NS", "TCS.NS", "INFY.NS",
    "HDFCBANK.NS", "ICICIBANK.NS",
    "LT.NS", "SBIN.NS", "AXISBANK.NS",
    "KOTAKBANK.NS", "ITC.NS",
    "BAJFINANCE.NS", "MARUTI.NS",
]

FEATURES = ["log_return", "volatility", "volume_change", "price_vs_ma"]
SEQ_LEN = 20
HIDDEN_DIM = 32
LATENT_DIM = 8

TRAIN_PERIOD = "5y"      # history used for training
SERVE_PERIOD = "1y"      # history shown in the dashboard
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "1800"))

# Comma-separated list of allowed frontend URLs, e.g. "https://stock-risk-ui.onrender.com"
ALLOWED_ORIGINS = [
    o.strip().rstrip("/") for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:5173").split(",") if o.strip()
]
