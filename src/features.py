from __future__ import annotations

import pandas as pd


def add_tabular_features(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()

    result["close_return_1d"] = result["close"].pct_change()
    result["close_return_3d"] = result["close"].pct_change(3)
    result["close_return_5d"] = result["close"].pct_change(5)

    result["high_low_range"] = result["high"] / result["low"] - 1.0
    result["close_open_return"] = result["close"] / result["open"] - 1.0

    for window in [5, 10, 20]:
        close_ma = result["close"].rolling(window=window, min_periods=window).mean()
        volume_ma = result["volume"].rolling(window=window, min_periods=window).mean()
        result[f"close_ma{window}_ratio"] = result["close"] / close_ma - 1.0
        result[f"volume_ma{window}_ratio"] = result["volume"] / volume_ma - 1.0

    return result


def default_feature_columns() -> list[str]:
    return [
        "close_return_1d",
        "close_return_3d",
        "close_return_5d",
        "high_low_range",
        "close_open_return",
        "close_ma5_ratio",
        "close_ma10_ratio",
        "volume_ma5_ratio",
        "volume_ma10_ratio",
    ]
