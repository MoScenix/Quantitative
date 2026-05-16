from __future__ import annotations

import numpy as np
import pandas as pd


def add_daily_sequence_features(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result["open_return"] = result["open"] / result["close"].shift(1) - 1.0
    result["high_return"] = result["high"] / result["close"].shift(1) - 1.0
    result["low_return"] = result["low"] / result["close"].shift(1) - 1.0
    result["close_return"] = result["close"].pct_change()
    result["volume_change"] = result["volume"].pct_change()

    close_ma5 = result["close"].rolling(window=5, min_periods=5).mean()
    result["close_ma5_ratio"] = result["close"] / close_ma5 - 1.0
    result = result.replace([np.inf, -np.inf], np.nan)
    return result


def default_sequence_feature_columns() -> list[str]:
    return [
        "open_return",
        "high_return",
        "low_return",
        "close_return",
        "volume_change",
        "close_ma5_ratio",
    ]


def build_sequence_dataset(
    df: pd.DataFrame,
    feature_columns: list[str],
    label_column: str,
    lookback_days: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features = df[feature_columns].to_numpy(dtype=np.float32)
    labels = df[label_column].to_numpy(dtype=np.float32)
    valid_rows = df[feature_columns + [label_column]].notna().all(axis=1).to_numpy()

    X: list[np.ndarray] = []
    y: list[float] = []
    row_indices: list[int] = []

    for end_index in range(lookback_days - 1, len(df)):
        start_index = end_index - lookback_days + 1
        if not valid_rows[start_index : end_index + 1].all():
            continue
        window = features[start_index : end_index + 1].T
        X.append(window)
        y.append(float(labels[end_index]))
        row_indices.append(end_index)

    return (
        np.stack(X).astype(np.float32),
        np.array(y, dtype=np.float32),
        np.array(row_indices, dtype=int),
    )


def split_sequence_dataset_by_time(
    X: np.ndarray,
    y: np.ndarray,
    row_indices: np.ndarray,
    train_ratio: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0 and 1")
    split_index = int(len(X) * train_ratio)
    return (
        X[:split_index],
        y[:split_index],
        X[split_index:],
        y[split_index:],
        row_indices[split_index:],
    )


def standardize_sequence_train(
    X: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = X.mean(axis=(0, 2), keepdims=True)
    std = X.std(axis=(0, 2), keepdims=True)
    std = np.where(std == 0, 1.0, std)
    return (X - mean) / std, mean, std


def standardize_sequence_apply(
    X: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    return (X - mean) / std
