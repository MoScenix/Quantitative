from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="data/peers")
    parser.add_argument("--output-combined", default="data/peers/combined_ohlcv.csv")
    parser.add_argument("--output-similarity", default="data/peers/peer_similarity.csv")
    parser.add_argument("--base-ticker", default="AAPL")
    return parser.parse_args()


def load_peer_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [column.strip().lower().replace(" ", "_") for column in df.columns]
    df["date"] = pd.to_datetime(df["date"])
    df["ticker"] = path.stem.upper()
    return df[["ticker", "date", "open", "high", "low", "close", "volume"]]


def build_similarity(combined: pd.DataFrame, base_ticker: str) -> pd.DataFrame:
    prices = combined.pivot(index="date", columns="ticker", values="close").sort_index()
    returns = prices.pct_change().dropna(how="all")
    base_returns = returns[base_ticker]

    rows = []
    for ticker in returns.columns:
        if ticker == base_ticker:
            continue
        aligned = pd.concat([base_returns, returns[ticker]], axis=1).dropna()
        aligned.columns = [base_ticker, ticker]
        correlation = aligned[base_ticker].corr(aligned[ticker])
        rows.append(
            {
                "base_ticker": base_ticker,
                "ticker": ticker,
                "return_correlation": correlation,
                "overlap_days": len(aligned),
            }
        )

    return pd.DataFrame(rows).sort_values(
        ["return_correlation", "overlap_days"],
        ascending=[False, False],
    )


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    paths = sorted(input_dir.glob("*.csv"))
    paths = [path for path in paths if path.name not in {"combined_ohlcv.csv", "peer_similarity.csv"}]
    if not paths:
        raise FileNotFoundError(f"No CSV files found in {input_dir}")

    combined = pd.concat([load_peer_csv(path) for path in paths], ignore_index=True)
    combined = combined.sort_values(["ticker", "date"]).reset_index(drop=True)

    output_combined = Path(args.output_combined)
    output_combined.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_combined, index=False)

    similarity = build_similarity(combined, args.base_ticker.upper())
    output_similarity = Path(args.output_similarity)
    similarity.to_csv(output_similarity, index=False)

    summary = combined.groupby("ticker").agg(
        start_date=("date", "min"),
        end_date=("date", "max"),
        rows=("date", "count"),
    )
    print(summary)
    print()
    print(similarity)
    print(f"saved: {output_combined}")
    print(f"saved: {output_similarity}")


if __name__ == "__main__":
    main()
