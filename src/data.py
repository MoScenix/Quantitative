from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_ohlcv(path: str | Path, date_column: str = "date") -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [column.strip().lower().replace(" ", "_") for column in df.columns]
    df[date_column] = pd.to_datetime(df[date_column])
    df = df.sort_values(date_column).reset_index(drop=True)
    return df
