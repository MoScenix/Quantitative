from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TradingCostConfig:
    commission_rate: float
    min_commission: float
    stamp_tax_rate: float
    slippage_rate: float
    notional: float


def load_trading_cost_config(cfg: dict) -> TradingCostConfig:
    return TradingCostConfig(
        commission_rate=float(cfg.get("commission_rate", 0.0)),
        min_commission=float(cfg.get("min_commission", 0.0)),
        stamp_tax_rate=float(cfg.get("stamp_tax_rate", 0.0)),
        slippage_rate=float(cfg.get("slippage_rate", 0.0)),
        notional=float(cfg.get("notional", 1.0)),
    )


def commission_cost(turnover: float, cost_cfg: TradingCostConfig) -> float:
    if turnover <= 0:
        return 0.0
    return max(turnover * cost_cfg.commission_rate, cost_cfg.min_commission)


def trade_cost_amount(
    turnover: float,
    side: str,
    cost_cfg: TradingCostConfig,
) -> float:
    commission = commission_cost(turnover, cost_cfg)
    slippage = turnover * cost_cfg.slippage_rate
    stamp_tax = turnover * cost_cfg.stamp_tax_rate if side == "sell" else 0.0
    return commission + slippage + stamp_tax


def trade_cost_rate(
    turnover_rate: float,
    side: str,
    cost_cfg: TradingCostConfig,
) -> float:
    turnover = cost_cfg.notional * abs(turnover_rate)
    if cost_cfg.notional <= 0:
        raise ValueError("cost notional must be positive")
    return trade_cost_amount(turnover, side, cost_cfg) / cost_cfg.notional


def round_trip_cost_threshold(cost_cfg: TradingCostConfig) -> float:
    buy_cost = trade_cost_rate(1.0, "buy", cost_cfg)
    sell_cost = trade_cost_rate(1.0, "sell", cost_cfg)
    return buy_cost + sell_cost
