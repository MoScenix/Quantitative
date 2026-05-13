from __future__ import annotations

import pandas as pd

from src.indicators import moving_average


def moving_average_crossover(
    df: pd.DataFrame,
    price_column: str,
    fast_window: int,
    slow_window: int,
) -> pd.Series:
    fast_ma = moving_average(df[price_column], fast_window)
    slow_ma = moving_average(df[price_column], slow_window)
    signal = (fast_ma > slow_ma).astype(int)
    return signal.where(slow_ma.notna(), 0)
