from __future__ import annotations

import pandas as pd

from src.costs import TradingCostConfig, trade_cost_rate


def run_long_only_backtest(
    df: pd.DataFrame,
    signal: pd.Series,
    price_column: str,
    cost_cfg: TradingCostConfig,
) -> pd.DataFrame:
    result = df.copy()
    result["asset_return"] = result[price_column].pct_change().fillna(0.0)

    result["signal"] = signal.astype(int)
    result["position"] = result["signal"].shift(1).fillna(0).astype(int)
    position_change = result["position"].diff().fillna(result["position"])
    result["trade"] = position_change.abs()
    result["trade_side"] = "hold"
    result.loc[position_change > 0, "trade_side"] = "buy"
    result.loc[position_change < 0, "trade_side"] = "sell"

    gross_return = result["position"] * result["asset_return"]
    cost = [
        trade_cost_rate(trade, side, cost_cfg)
        for trade, side in zip(result["trade"], result["trade_side"], strict=True)
    ]
    result["transaction_cost"] = cost
    result["strategy_return"] = gross_return - cost
    result["equity_curve"] = (1.0 + result["strategy_return"]).cumprod()

    return result
