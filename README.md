# Quantitative Learning Starter

This project is for learning quantitative trading research, not for live trading.

Current goal:

```text
Build a minimal backtest loop before adding machine learning.
```

## First Baseline

Strategy:

```text
Moving average crossover
```

Signal:

```text
fast_ma > slow_ma  -> hold 1 unit
fast_ma <= slow_ma -> hold 0 unit
```

This is a baseline, not a profitable strategy.

## Data

Current real-data CSV:

```text
data/aapl_daily.csv
```

Source:

```text
https://huggingface.co/datasets/chrisaydat/applestockpricehistory
```

Rows:

```text
10665 daily rows, 1980-12-12 to 2023-03-31
```

## Project Structure

```text
configs/
  baseline.json
data/
  sample_ohlcv.csv
src/
  costs.py
  data.py
  features.py
  indicators.py
  labels.py
  logistic_regression.py
  classification_metrics.py
  metrics.py
  split.py
  strategies.py
  backtest.py
  main.py
  train_logistic.py
```

## Run

```bash
python -m src.main --config configs/baseline.json
```

Run the first machine learning baseline:

```bash
python -m src.train_logistic --config configs/baseline.json
```

Current AAPL-data result:

```text
train_rows: 7455
test_rows: 3196
initial_loss: 0.6931
final_loss: 0.6926
test_accuracy: 0.5523
test_f1: 0.7090
naive_test_f1: 0.7108
```

The logistic regression model is not meaningfully better than always predicting the positive class. This is a useful baseline result: the current features are too weak to claim predictive skill.

## Experiment: Logistic Regression Baseline

### 操作

本次使用 AAPL 日线数据，构造“未来 5 日收益是否覆盖交易成本”的二分类标签，并用逻辑回归训练第一个机器学习 baseline。

数据处理方式：

- 按时间顺序切分数据，前 70% 作为训练集，后 30% 作为测试集。
- 使用训练集统计量做标准化，测试集复用训练集的 `mean/std`，避免测试集信息泄漏。
- 使用 naive always-positive baseline 作为对照，检查模型是否真的超过“永远预测正类”的简单策略。

### 分析

当前 `x[t]` 是第 `t` 天已经能看到的历史行情统计值，不是过去 N 天的完整序列矩阵。

特征含义：

| 特征 | 含义 |
|---|---|
| `close_return_1d` | 最近 1 天收盘价涨跌幅，表示昨天到今天是涨还是跌。 |
| `close_return_3d` | 最近 3 天累计涨跌幅，表示短期 3 日动量。 |
| `close_return_5d` | 最近 5 天累计涨跌幅，表示一周左右的短期趋势。 |
| `high_low_range` | 当天最高价到最低价的振幅，表示当天波动有多大。 |
| `close_open_return` | 当天从开盘到收盘的涨跌幅，表示日内走势偏强还是偏弱。 |
| `close_ma5_ratio` | 收盘价相对 5 日均线的位置，表示价格是否在短期均线上方。 |
| `close_ma10_ratio` | 收盘价相对 10 日均线的位置，表示稍长一点的短期趋势位置。 |
| `volume_ma5_ratio` | 成交量相对 5 日均量的变化，表示今天是否明显放量或缩量。 |
| `volume_ma10_ratio` | 成交量相对 10 日均量的变化，表示成交量相对近期水平是否异常。 |

实验结果：

```text
train_rows: 7455
test_rows: 3196
initial_loss: 0.6931
final_loss: 0.6926
train_accuracy: 0.5117
train_precision: 0.5125
train_recall: 0.9704
train_f1: 0.6708
test_accuracy: 0.5523
test_precision: 0.5525
test_recall: 0.9892
test_f1: 0.7090
naive_test_accuracy: 0.5513
naive_test_precision: 0.5513
naive_test_recall: 1.0000
naive_test_f1: 0.7108
```

### 结论

这版逻辑回归没有证明有效预测能力。

核心原因：

- 逻辑回归 `test_f1 = 0.7090`。
- “永远预测正类”的朴素基线 `naive_test_f1 = 0.7108`。
- 当前模型没有超过最简单对照。
- 模型在测试集上预测正类比例约 `98.7%`，所以高 recall 不代表它真的学会了判断。

本次实验的价值是跑通了真实数据上的机器学习流程，并暴露出当前特征太弱。

下一步应把逻辑回归预测概率转成交易信号，接回回测框架，用收益、最大回撤和 Sharpe 判断它是否有交易价值。

## Key Concepts

- `close`: closing price.
- `return`: daily percentage change.
- `signal`: raw strategy decision.
- `position`: actual holding used for return calculation.
- `transaction_cost`: cost paid when position changes.
- `trade_side`: buy, sell, or hold.
- `equity_curve`: cumulative account value.
- `max_drawdown`: largest drop from historical peak.
- `sharpe`: return divided by volatility, annualized.
- `future_return_5d`: return from today's close to the close 5 trading days later.
- `label_return_gt_cost_5d`: binary label, 1 means future return is greater than estimated round-trip cost.
- `logistic regression`: a linear binary classifier that learns feature weights and outputs a probability through sigmoid.
- `BCE loss`: binary cross entropy, the training loss for binary classification.

## Current Learning Decisions

The first machine learning task will be binary classification:

```text
Input: past N days of OHLCV and derived features
Label: whether future 5-day return is greater than estimated trading cost
```

Initial label idea:

```text
future_return_5d = close[t + 5] / close[t] - 1
y = 1 if future_return_5d > cost_threshold else 0
```

Trading cost should not be treated as only a flat percentage forever. A realistic first version should include:

```text
commission = max(turnover * commission_rate, min_commission)
stamp_tax = sell_turnover * stamp_tax_rate
slippage = turnover * slippage_rate
```

Current discussion assumptions:

```text
commission_rate: 0.0005
min_commission: 5 CNY
stamp_tax: sell side only
slippage: hidden execution loss caused by worse actual fill price
notional: 10000 CNY for converting minimum commission into a return-rate cost
```

Current implemented cost threshold:

```text
buy_cost = max(notional * commission_rate, min_commission) + notional * slippage_rate
sell_cost = max(notional * commission_rate, min_commission) + notional * stamp_tax_rate + notional * slippage_rate
cost_threshold = (buy_cost + sell_cost) / notional
```

With the current sample config:

```text
cost_threshold = 0.0019
```

Important correction:

```text
CNN is not limited to images. For OHLCV tables, a 1D-CNN can consume sequence input shaped like [batch, features, time].
```

But the current order remains:

```text
1. Backtest baseline
2. Realistic cost model
3. Binary labels for future 5-day return greater than cost
4. Simple model sanity check
5. 1D-CNN after the data and label pipeline are verified
```

## Next Steps

1. Convert OHLCV history into sequence features.
2. Add more technical indicators.
3. Compare logistic regression with a small 1D-CNN.
4. Add stronger features and compare against the naive always-positive baseline.
