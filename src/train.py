from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.classification_metrics import binary_classification_metrics
from src.model import SmallTemporalCNN
from src.costs import load_trading_cost_config, round_trip_cost_threshold
from src.data import get_primary_data_entry, load_ohlcv_entry
from src.labels import add_future_return_label
from src.sequence_features import (
    add_daily_sequence_features,
    build_sequence_dataset,
    default_sequence_feature_columns,
    standardize_sequence_apply,
    standardize_sequence_train,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.json")
    return parser.parse_args()


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def predict_proba(
    model: nn.Module,
    X: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    probs: list[np.ndarray] = []
    dataset = TensorDataset(torch.from_numpy(X))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for (features,) in loader:
            logits = model(features)
            probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    cnn_cfg = cfg["cnn_baseline"]
    label_cfg = cfg["labels"]
    set_seed(int(cnn_cfg["seed"]))

    df = load_ohlcv_entry(get_primary_data_entry(cfg), cfg["date_column"])
    df = add_daily_sequence_features(df)

    cost_cfg = load_trading_cost_config(cfg["costs"])
    horizon = int(label_cfg["horizon_days"])
    label_column = f"label_return_gt_cost_{horizon}d"
    future_return_column = f"future_return_{horizon}d"
    labeled = add_future_return_label(
        df,
        price_column=cfg["price_column"],
        horizon=horizon,
        cost_threshold=round_trip_cost_threshold(cost_cfg),
    )

    feature_columns = cnn_cfg.get("feature_columns") or default_sequence_feature_columns()
    X, y, row_indices = build_sequence_dataset(
        labeled,
        feature_columns=feature_columns,
        label_column=label_column,
        lookback_days=int(cnn_cfg["lookback_days"]),
    )

    split_index = int(len(X) * float(label_cfg["train_ratio"]))
    X_train, X_test = X[:split_index], X[split_index:]
    y_train, y_test = y[:split_index], y[split_index:]
    test_row_indices = row_indices[split_index:]

    X_train, mean, std = standardize_sequence_train(X_train)
    X_test = standardize_sequence_apply(X_test, mean, std)

    train_dataset = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(y_train),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(cnn_cfg["batch_size"]),
        shuffle=True,
    )

    model = SmallTemporalCNN(
        in_channels=len(feature_columns),
        hidden_channels=int(cnn_cfg["hidden_channels"]),
        dropout=float(cnn_cfg["dropout"]),
    )
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cnn_cfg["learning_rate"]),
        weight_decay=float(cnn_cfg["weight_decay"]),
    )

    epoch_losses: list[float] = []
    for _ in range(int(cnn_cfg["epochs"])):
        model.train()
        batch_losses: list[float] = []
        for features, labels in train_loader:
            optimizer.zero_grad()
            logits = model(features)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.item()))
        epoch_losses.append(float(np.mean(batch_losses)))

    train_prob = predict_proba(model, X_train, int(cnn_cfg["batch_size"]))
    test_prob = predict_proba(model, X_test, int(cnn_cfg["batch_size"]))

    threshold = float(cnn_cfg["threshold"])
    train_metrics = binary_classification_metrics(y_train, train_prob, threshold)
    test_metrics = binary_classification_metrics(y_test, test_prob, threshold)
    naive_train_metrics = binary_classification_metrics(
        y_train,
        np.ones_like(y_train),
        threshold,
    )
    naive_test_metrics = binary_classification_metrics(
        y_test,
        np.ones_like(y_test),
        threshold,
    )

    prediction_df = labeled.iloc[test_row_indices][
        [cfg["date_column"], cfg["price_column"], future_return_column, label_column]
    ].copy()
    prediction_df["pred_prob"] = test_prob
    prediction_df["pred_label"] = (prediction_df["pred_prob"] >= threshold).astype(int)

    output_path = Path(cnn_cfg["prediction_output_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prediction_df.to_csv(output_path, index=False)

    metrics = {
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "lookback_days": int(cnn_cfg["lookback_days"]),
        "feature_columns": feature_columns,
        "first_epoch_loss": epoch_losses[0],
        "final_epoch_loss": epoch_losses[-1],
        "train": train_metrics,
        "test": test_metrics,
        "naive_always_positive_train": naive_train_metrics,
        "naive_always_positive_test": naive_test_metrics,
    }
    metrics_path = Path(cnn_cfg["metrics_output_path"])
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"train_rows: {len(X_train)}")
    print(f"test_rows: {len(X_test)}")
    print(f"first_epoch_loss: {epoch_losses[0]:.4f}")
    print(f"final_epoch_loss: {epoch_losses[-1]:.4f}")
    for prefix, metric in [("train", train_metrics), ("test", test_metrics)]:
        print(
            f"{prefix}_accuracy: {metric['accuracy']:.4f} "
            f"{prefix}_precision: {metric['precision']:.4f} "
            f"{prefix}_recall: {metric['recall']:.4f} "
            f"{prefix}_f1: {metric['f1']:.4f}"
        )
    print(
        f"naive_test_accuracy: {naive_test_metrics['accuracy']:.4f} "
        f"naive_test_precision: {naive_test_metrics['precision']:.4f} "
        f"naive_test_recall: {naive_test_metrics['recall']:.4f} "
        f"naive_test_f1: {naive_test_metrics['f1']:.4f}"
    )
    print(f"saved: {output_path}")
    print(f"saved: {metrics_path}")


if __name__ == "__main__":
    main()
