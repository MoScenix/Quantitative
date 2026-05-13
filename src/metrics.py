from __future__ import annotations

import numpy as np
import pandas as pd


def max_drawdown(equity_curve: pd.Series) -> float:
    peak = equity_curve.cummax()
    drawdown = equity_curve / peak - 1.0
    return float(drawdown.min())


def annualized_sharpe(returns: pd.Series, periods_per_year: int = 252) -> float:
    volatility = returns.std(ddof=0)
    if volatility == 0 or np.isnan(volatility):
        return 0.0
    return float((returns.mean() / volatility) * np.sqrt(periods_per_year))


def summarize_backtest(result: pd.DataFrame) -> dict:
    strategy_returns = result["strategy_return"]
    equity_curve = result["equity_curve"]
    total_return = equity_curve.iloc[-1] - 1.0
    return {
        "total_return": float(total_return),
        "max_drawdown": max_drawdown(equity_curve),
        "sharpe": annualized_sharpe(strategy_returns),
        "trade_count": int(result["trade"].sum()),
    }
