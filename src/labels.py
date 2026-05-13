from __future__ import annotations

import pandas as pd


def add_future_return_label(
    df: pd.DataFrame,
    price_column: str,
    horizon: int,
    cost_threshold: float,
) -> pd.DataFrame:
    result = df.copy()
    future_price = result[price_column].shift(-horizon)
    result[f"future_return_{horizon}d"] = future_price / result[price_column] - 1.0
    label_column = f"label_return_gt_cost_{horizon}d"
    result[label_column] = (
        result[f"future_return_{horizon}d"] > cost_threshold
    ).astype("Int64")
    result.loc[result[f"future_return_{horizon}d"].isna(), label_column] = pd.NA
    result["cost_threshold"] = cost_threshold
    return result
