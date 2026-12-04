import pandas as pd
import yfinance as yf


def get_data(ticker: str, period: str = "1y") -> pd.DataFrame:
    """Download daily Close/Volume for one ticker. Returns an empty frame on failure."""
    df = yf.download(ticker, period=period, interval="1d", auto_adjust=True, progress=False)
    if df is None or df.empty:
        return pd.DataFrame()

    # yfinance can return MultiIndex columns like ('Close', 'TCS.NS')
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    if not {"Close", "Volume"}.issubset(df.columns):
        return pd.DataFrame()

    return df[["Close", "Volume"]].dropna().copy()
