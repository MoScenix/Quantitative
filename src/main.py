from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.backtest import run_long_only_backtest
from src.costs import load_trading_cost_config, round_trip_cost_threshold
from src.data import get_primary_data_entry, load_ohlcv_entry
from src.labels import add_future_return_label
from src.metrics import summarize_backtest
from src.split import chronological_train_test_split
from src.strategies import moving_average_crossover


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.json")
    return parser.parse_args()


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    cost_cfg = load_trading_cost_config(cfg["costs"])

    df = load_ohlcv_entry(get_primary_data_entry(cfg), cfg["date_column"])
    signal = moving_average_crossover(
        df,
        price_column=cfg["price_column"],
        fast_window=cfg["fast_window"],
        slow_window=cfg["slow_window"],
    )
    result = run_long_only_backtest(
        df,
        signal=signal,
        price_column=cfg["price_column"],
        cost_cfg=cost_cfg,
    )

    output_path = Path(cfg["output_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)

    summary = summarize_backtest(result)
    for key, value in summary.items():
        print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")
    print(f"saved: {output_path}")

    label_cfg = cfg["labels"]
    cost_threshold = round_trip_cost_threshold(cost_cfg)
    labeled = add_future_return_label(
        df,
        price_column=cfg["price_column"],
        horizon=int(label_cfg["horizon_days"]),
        cost_threshold=cost_threshold,
    ).dropna(subset=[f"future_return_{label_cfg['horizon_days']}d"])

    train_df, test_df = chronological_train_test_split(
        labeled,
        train_ratio=float(label_cfg["train_ratio"]),
    )
    label_output_path = Path(label_cfg["output_path"])
    label_output_path.parent.mkdir(parents=True, exist_ok=True)
    labeled.to_csv(label_output_path, index=False)

    label_column = f"label_return_gt_cost_{label_cfg['horizon_days']}d"
    print(f"cost_threshold: {cost_threshold:.4f}")
    print(f"label_positive_rate: {labeled[label_column].mean():.4f}")
    print(f"train_rows: {len(train_df)}")
    print(f"test_rows: {len(test_df)}")
    print(f"saved: {label_output_path}")


if __name__ == "__main__":
    main()
