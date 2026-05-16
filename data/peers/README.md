# Peer Stock Data

当前 peer 数据用于量化机器学习实验中的“同类型企业”和“K 线相似性”扩展。

数据来源：

```text
https://huggingface.co/datasets/AdityaaXD/Multi-Agent_Reinforcement_Learning_Trading_System_Data
```

当前包含：

```text
AAPL
MSFT
GOOGL
```

选择理由：

- 三者都是大型美国科技/平台公司。
- 数据字段一致，均包含 `Date`、`Open`、`High`、`Low`、`Close`、`Volume`。
- 时间范围一致，适合做多股票样本合并和横向对比。

第一版 K 线相似性使用日收益率相关性：

```text
return[t] = close[t] / close[t-1] - 1
similarity = corr(return_base, return_peer)
```

这只是第一版粗筛标准。后续可以加入波动率、回撤、趋势斜率、成交量结构等更完整的相似性指标。
