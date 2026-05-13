# 逻辑回归实验报告

## 操作

本次实验使用 AAPL 日线 OHLCV 数据，训练一个逻辑回归二分类 baseline。任务是判断：

```text
未来 5 个交易日收益是否覆盖一次买入加一次卖出的交易成本
```

数据范围：

```text
1980-12-12 至 2023-03-31
共 10665 行日线数据
```

数据来源：

```text
https://huggingface.co/datasets/chrisaydat/applestockpricehistory
```

本次实验流程：

- 读取 AAPL 日线 OHLCV 数据。
- 计算交易成本阈值。
- 构造未来 5 日二分类标签。
- 生成 9 个历史行情统计特征。
- 按时间顺序切分数据，前 70% 为训练集，后 30% 为测试集。
- 使用训练集统计量做标准化，测试集复用训练集的 `mean/std`，避免测试集信息泄漏。
- 用逻辑回归训练二分类模型。
- 与 naive always-positive baseline 对比，检查模型是否超过“永远预测正类”的简单策略。

## 分析

### 标签

第 `t` 天的未来 5 日收益：

```text
future_return_5d[t] = close[t + 5] / close[t] - 1
```

交易成本阈值：

```text
buy_cost = max(notional * commission_rate, min_commission) + notional * slippage_rate
sell_cost = max(notional * commission_rate, min_commission) + notional * stamp_tax_rate + notional * slippage_rate
cost_threshold = (buy_cost + sell_cost) / notional
```

当前配置：

```text
commission_rate = 0.0005
min_commission = 5.0
stamp_tax_rate = 0.0005
slippage_rate = 0.0002
notional = 10000.0
```

因此：

```text
cost_threshold = 0.0019
```

二分类标签：

```text
label_return_gt_cost_5d[t] = 1, if future_return_5d[t] > cost_threshold
label_return_gt_cost_5d[t] = 0, otherwise
```

含义是：如果未来 5 个交易日收益率超过约 `0.19%`，则记为正样本。

### 特征

当前 `x[t]` 是第 `t` 天已经能看到的历史行情统计值，不是过去 N 天的完整序列矩阵。

| 特征 | 计算公式 | 含义 |
|---|---|---|
| `close_return_1d` | `close[t] / close[t-1] - 1` | 最近 1 天收盘价涨跌幅，表示昨天到今天是涨还是跌。 |
| `close_return_3d` | `close[t] / close[t-3] - 1` | 最近 3 天累计涨跌幅，表示短期 3 日动量。 |
| `close_return_5d` | `close[t] / close[t-5] - 1` | 最近 5 天累计涨跌幅，表示一周左右的短期趋势。 |
| `high_low_range` | `high[t] / low[t] - 1` | 当天最高价到最低价的振幅，表示当天波动有多大。 |
| `close_open_return` | `close[t] / open[t] - 1` | 当天从开盘到收盘的涨跌幅，表示日内走势偏强还是偏弱。 |
| `close_ma5_ratio` | `close[t] / ma5[t] - 1` | 收盘价相对 5 日均线的位置，表示价格是否在短期均线上方。 |
| `close_ma10_ratio` | `close[t] / ma10[t] - 1` | 收盘价相对 10 日均线的位置，表示稍长一点的短期趋势位置。 |
| `volume_ma5_ratio` | `volume[t] / volume_ma5[t] - 1` | 成交量相对 5 日均量的变化，表示今天是否明显放量或缩量。 |
| `volume_ma10_ratio` | `volume[t] / volume_ma10[t] - 1` | 成交量相对 10 日均量的变化，表示成交量相对近期水平是否异常。 |

这些特征只使用 `t` 当天及以前的数据，不使用 `t+1` 之后的数据，因此不会直接产生未来函数。

### 模型

逻辑回归学习的是：

```text
z[t] = w1*x1[t] + w2*x2[t] + ... + wn*xn[t] + b
p[t] = sigmoid(z[t])
```

其中：

```text
p[t] = 模型认为未来 5 日收益超过交易成本的概率
```

训练目标是最小化二分类交叉熵：

```text
loss = - y[t] * log(p[t]) - (1 - y[t]) * log(1 - p[t])
```

当前实现使用 `numpy` 写 batch gradient descent，不依赖 `scikit-learn`。

### 结果

训练与测试样本数：

```text
train_rows = 7455
test_rows = 3196
```

训练损失：

```text
initial_loss = 0.6931
final_loss = 0.6926
```

训练集指标：

```text
train_accuracy = 0.5117
train_precision = 0.5125
train_recall = 0.9704
train_f1 = 0.6708
```

测试集指标：

```text
test_accuracy = 0.5523
test_precision = 0.5525
test_recall = 0.9892
test_f1 = 0.7090
```

naive always-positive baseline：

```text
naive_test_accuracy = 0.5513
naive_test_precision = 0.5513
naive_test_recall = 1.0000
naive_test_f1 = 0.7108
```

指标含义：

| 指标 | 含义 |
|---|---|
| `train_rows` | 训练集样本数。 |
| `test_rows` | 测试集样本数。 |
| `initial_loss` | 训练开始时的二分类交叉熵损失。接近 `0.6931` 说明初始预测大约接近随机概率 `0.5`。 |
| `final_loss` | 训练结束后的二分类交叉熵损失。它只从 `0.6931` 降到 `0.6926`，说明模型几乎没有学到明显有效的分类边界。 |
| `accuracy` | 预测正确的样本比例。金融二分类里不能只看 accuracy，因为类别比例和交易价值都可能误导判断。 |
| `precision` | 模型预测为正类的样本里，真实正类占多少。对应“模型说可以买/看涨时，有多少是真的未来 5 日覆盖成本”。 |
| `recall` | 所有真实正类里，被模型找出来的比例。对应“真实未来 5 日覆盖成本的机会里，模型捕捉到了多少”。 |
| `f1` | precision 和 recall 的综合指标。它会惩罚 precision 或 recall 任一过低的情况，但仍然需要和 naive baseline 对比。 |
| `naive_test_*` | 永远预测正类时的测试集指标，用来判断模型是否超过最简单对照。 |

本次结果的关键含义：

- 测试集 `test_recall = 0.9892` 很高，说明真实正类大多被模型预测成正类。
- 但模型预测正类比例约 `98.7%`，接近“几乎全部预测为正类”。
- 因此高 recall 并不代表模型判断能力强，而是因为模型很少预测负类。
- `test_f1 = 0.7090` 低于 `naive_test_f1 = 0.7108`，说明逻辑回归没有超过“永远预测正类”的朴素基线。
- `final_loss` 几乎没有下降，也支持“当前特征没有提供足够有效信号”的判断。

## 结论

这版逻辑回归没有证明有效预测能力。

核心原因：

- 逻辑回归 `test_f1 = 0.7090`。
- “永远预测正类”的朴素基线 `naive_test_f1 = 0.7108`。
- 当前模型没有超过最简单对照。
- 模型在测试集上预测正类比例约 `98.7%`，所以高 recall 不代表它真的学会了判断。

本次实验的价值是跑通了真实数据上的机器学习流程：

```text
真实数据读取 -> 标签生成 -> 特征生成 -> 时间切分 -> 标准化 -> 训练 -> 指标评估 -> naive baseline 对照
```

当前主要问题是特征太弱，逻辑回归几乎退化成“总是预测正类”。

下一步应把逻辑回归预测概率转成交易信号，接回回测框架，用收益、最大回撤和 Sharpe 判断它是否有交易价值。
# 1D-CNN 实验报告

## 操作

本次实验使用 AAPL 日线 OHLCV 数据，训练一个从头搭建的小型 1D-CNN 二分类模型。任务是判断：

```text
未来 5 个交易日收益是否覆盖一次买入加一次卖出的交易成本
```

数据范围：

```text
1980-12-12 至 2023-03-31
共 10665 行日线数据
```

数据来源：

```text
https://huggingface.co/datasets/chrisaydat/applestockpricehistory
```

本次实验流程：

- 读取 AAPL 日线 OHLCV 数据。
- 计算交易成本阈值。
- 构造未来 5 日二分类标签。
- 将过去 20 天行情构造成序列输入。
- 按时间顺序切分数据，前 70% 为训练集，后 30% 为测试集。
- 使用训练集统计量做标准化，测试集复用训练集的 `mean/std`，避免测试集信息泄漏。
- 从头搭建小型 1D-CNN。
- 与 naive always-positive baseline 对比，检查模型是否超过“永远预测正类”的简单策略。

## 分析

### 标签

第 `t` 天的未来 5 日收益：

```text
future_return_5d[t] = close[t + 5] / close[t] - 1
```

交易成本阈值：

```text
buy_cost = max(notional * commission_rate, min_commission) + notional * slippage_rate
sell_cost = max(notional * commission_rate, min_commission) + notional * stamp_tax_rate + notional * slippage_rate
cost_threshold = (buy_cost + sell_cost) / notional
```

当前配置：

```text
commission_rate = 0.0005
min_commission = 5.0
stamp_tax_rate = 0.0005
slippage_rate = 0.0002
notional = 10000.0
```

因此：

```text
cost_threshold = 0.0019
```

二分类标签：

```text
label_return_gt_cost_5d[t] = 1, if future_return_5d[t] > cost_threshold
label_return_gt_cost_5d[t] = 0, otherwise
```

含义是：如果未来 5 个交易日收益率超过约 `0.19%`，则记为正样本。

### 输入

逻辑回归使用的是一行人工统计特征，1D-CNN 使用的是过去 20 天的序列矩阵。

第 `t` 天的 CNN 输入：

```text
X[t].shape = [features, lookback_days]
lookback_days = 20
features = 6
```

也就是：

```text
X[t].shape = [6, 20]
```

6 个特征含义：

| 特征 | 计算公式 | 含义 |
|---|---|---|
| `open_return` | `open[t] / close[t-1] - 1` | 今日开盘价相对昨日收盘价的变化，反映隔夜跳空。 |
| `high_return` | `high[t] / close[t-1] - 1` | 今日最高价相对昨日收盘价的变化，反映日内最高冲高幅度。 |
| `low_return` | `low[t] / close[t-1] - 1` | 今日最低价相对昨日收盘价的变化，反映日内最低下探幅度。 |
| `close_return` | `close[t] / close[t-1] - 1` | 今日收盘价相对昨日收盘价的涨跌幅。 |
| `volume_change` | `volume[t] / volume[t-1] - 1` | 今日成交量相对昨日成交量的变化。 |
| `close_ma5_ratio` | `close[t] / ma5[t] - 1` | 收盘价相对 5 日均线的位置。 |

每个样本不是只看当天，而是保存过去 20 天的这些特征：

```text
X[t] = [
  feature_1[t-19], feature_1[t-18], ..., feature_1[t],
  feature_2[t-19], feature_2[t-18], ..., feature_2[t],
  ...
  feature_6[t-19], feature_6[t-18], ..., feature_6[t]
]
```

在 PyTorch 中实际输入形状是：

```text
[batch, features, days]
```

例如：

```text
[64, 6, 20]
```

### 模型

本次没有使用预训练模型，而是从头搭建小型 1D-CNN。

原因：

- OHLCV 日线没有类似 ImageNet 那样通用可靠的预训练基础模型。
- 当前目标是验证序列建模流程，而不是直接追求复杂模型。
- 逻辑回归还没有超过 naive baseline，说明更应该先做小模型 sanity check。

模型结构：

```text
Conv1d(6 -> 32, kernel_size=3)
ReLU
Dropout(0.2)
Conv1d(32 -> 64, kernel_size=3)
ReLU
AdaptiveAvgPool1d(1)
Linear(64 -> 1)
```

这不是单层网络。它包含两层卷积层和一层线性输出层：

- 第一层卷积学习短期局部形态。
- 第二层卷积组合更高层的时间模式。
- 最后的线性层输出一个 logit。

模型输出：

```text
logit[t]
prob[t] = sigmoid(logit[t])
```

其中：

```text
prob[t] = 模型认为未来 5 日收益超过交易成本的概率
```

训练目标是最小化二分类交叉熵：

```text
loss = - y[t] * log(prob[t]) - (1 - y[t]) * log(1 - prob[t])
```

### 结果

训练与测试样本数：

```text
train_rows = 7431
test_rows = 3186
```

训练损失：

```text
first_epoch_loss = 0.6931
final_epoch_loss = 0.6712
```

训练集指标：

```text
train_accuracy = 0.5913
train_precision = 0.5675
train_recall = 0.8601
train_f1 = 0.6838
```

测试集指标：

```text
test_accuracy = 0.5552
test_precision = 0.5560
test_recall = 0.9567
test_f1 = 0.7032
```

naive always-positive baseline：

```text
naive_test_accuracy = 0.5508
naive_test_precision = 0.5508
naive_test_recall = 1.0000
naive_test_f1 = 0.7104
```

指标含义：

| 指标 | 含义 |
|---|---|
| `train_rows` | 训练集序列样本数。 |
| `test_rows` | 测试集序列样本数。 |
| `first_epoch_loss` | 第一轮训练后的二分类交叉熵损失。 |
| `final_epoch_loss` | 最后一轮训练后的二分类交叉熵损失。损失下降说明模型确实在拟合训练数据。 |
| `accuracy` | 预测正确的样本比例。 |
| `precision` | 模型预测为正类的样本里，真实正类占多少。 |
| `recall` | 所有真实正类里，被模型找出来的比例。 |
| `f1` | precision 和 recall 的综合指标。 |
| `naive_test_*` | 永远预测正类时的测试集指标，用来判断模型是否超过最简单对照。 |

本次结果的关键含义：

- CNN 的训练损失从 `0.6931` 降到 `0.6712`，说明模型能在训练集上学到一些模式。
- 测试集 `test_accuracy = 0.5552`，略高于 naive baseline 的 `0.5508`。
- 但测试集 `test_f1 = 0.7032`，低于 naive baseline 的 `0.7104`。
- CNN 测试集预测正类比例约 `94.8%`，仍然非常接近“几乎总是预测正类”。
- 因此 CNN 目前没有证明有效预测能力。

## 结论

本次从头搭建的小型 1D-CNN 已经跑通，但没有超过 naive always-positive baseline。

与逻辑回归相比，CNN 的输入更接近真实时间序列：

```text
逻辑回归：一行人工统计特征
1D-CNN：过去 20 天的 [features, days] 序列矩阵
```

但从结果看，当前 CNN 仍然没有学到足够有效的交易信号。

核心判断：

- 小型 1D-CNN 可以拟合训练数据，loss 有下降。
- 测试集表现没有超过最简单的“永远预测正类”基线。
- 当前问题更可能在标签、特征、单只股票样本、阈值和评估方式，而不是模型不够复杂。

下一步不应该直接堆更深 CNN。更合理的方向是：

- 把 CNN 和逻辑回归的预测概率接回回测。
- 比较模型信号、均线信号、永远持有策略的收益、最大回撤和 Sharpe。
- 增加更有意义的特征，例如波动率、回撤位置、趋势斜率、RSI、MACD。
- 后续再考虑 TCN 或更复杂序列模型。
