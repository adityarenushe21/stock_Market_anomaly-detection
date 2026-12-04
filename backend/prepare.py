import numpy as np


def create_sequences(data, seq_len: int) -> np.ndarray:
    """Sliding windows. Window i covers rows i .. i+seq_len-1.

    `+ 1` keeps the most recent window (the old code dropped it, so "today" was really yesterday).
    """
    n = len(data) - seq_len + 1
    if n <= 0:
        return np.empty((0, seq_len, data.shape[1]), dtype=np.float32)
    return np.stack([data[i:i + seq_len] for i in range(n)]).astype(np.float32)


def standardize(features: np.ndarray, mean, std) -> np.ndarray:
    return (features - np.asarray(mean)) / np.asarray(std)
