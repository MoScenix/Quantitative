from __future__ import annotations

from pathlib import Path

import pandas as pd


def get_data_entries(cfg: dict) -> list[dict]:
    if "data" in cfg:
        return cfg["data"]
    if "data_path" in cfg:
        return [{"ticker": "UNKNOWN", "path": cfg["data_path"]}]
    raise KeyError("config must contain data or data_path")


def get_primary_data_entry(cfg: dict) -> dict:
    entries = get_data_entries(cfg)
    if not entries:
        raise ValueError("config data list must not be empty")
    return entries[0]


def load_ohlcv(path: str | Path, date_column: str = "date") -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [column.strip().lower().replace(" ", "_") for column in df.columns]
    df[date_column] = pd.to_datetime(df[date_column])
    df = df.sort_values(date_column).reset_index(drop=True)
    return df


def load_ohlcv_entry(entry: dict, date_column: str = "date") -> pd.DataFrame:
    df = load_ohlcv(entry["path"], date_column)
    df["ticker"] = entry.get("ticker", Path(entry["path"]).stem).upper()
    return df
