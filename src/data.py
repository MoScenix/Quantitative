from __future__ import annotations

from pathlib import Path

import pandas as pd


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result.columns = [column.strip().lower().replace(" ", "_") for column in result.columns]
    return result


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
    df = normalize_columns(df)
    df[date_column] = pd.to_datetime(df[date_column])
    df = df.sort_values(date_column).reset_index(drop=True)
    return df


def load_ohlcv_entry(entry: dict, date_column: str = "date") -> pd.DataFrame:
    df = load_ohlcv(entry["path"], date_column)
    df["ticker"] = entry.get("ticker", Path(entry["path"]).stem).upper()
    return df


def load_panel_ohlcv(cfg: dict) -> pd.DataFrame:
    if "dataset" in cfg:
        dataset_cfg = cfg["dataset"]
        df = pd.read_csv(dataset_cfg["path"])
        df = normalize_columns(df)
        date_column = cfg["date_column"]
        ticker_column = dataset_cfg.get("ticker_column", "ticker")
        df[date_column] = pd.to_datetime(df[date_column])
        df[ticker_column] = df[ticker_column].astype(str).str.upper()
        counts = df.groupby(ticker_column).size().sort_values(ascending=False)
        min_rows = int(dataset_cfg.get("min_rows_per_ticker", 0))
        if min_rows > 0:
            counts = counts[counts >= min_rows]
        ticker_limit = dataset_cfg.get("ticker_limit")
        if ticker_limit is not None:
            counts = counts.head(int(ticker_limit))
        selected_tickers = set(counts.index)
        df = df[df[ticker_column].isin(selected_tickers)].copy()
        if ticker_column != "ticker":
            df = df.rename(columns={ticker_column: "ticker"})
        return df.sort_values(["ticker", date_column]).reset_index(drop=True)

    frames = [load_ohlcv_entry(entry, cfg["date_column"]) for entry in get_data_entries(cfg)]
    return pd.concat(frames, ignore_index=True).sort_values(["ticker", cfg["date_column"]])
