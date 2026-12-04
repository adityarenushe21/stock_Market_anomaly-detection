"""Scale-free features, so one model works for any stock (₹100 or ₹12,000, any volume)."""
import numpy as np
import pandas as pd


def add_features(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()  # never modify the caller's frame (avoids SettingWithCopy issues)
    close = data["Close"].astype(float)
    volume = data["Volume"].astype(float).replace(0, np.nan)

    data["log_return"] = np.log(close).diff()
    data["volatility"] = data["log_return"].rolling(5).std()
    data["volume_change"] = np.log(volume / volume.rolling(20).mean())
    data["price_vs_ma"] = close / close.rolling(20).mean() - 1

    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    return data
