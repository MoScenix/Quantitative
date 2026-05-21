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
from tqdm import tqdm

from src.classification_metrics import binary_classification_metrics
from src.model import SmallTemporalCNN
from src.costs import load_trading_cost_config, round_trip_cost_threshold
from src.data import load_panel_ohlcv
from src.labels import add_future_return_label
from src.sequence_features import (
    add_daily_sequence_features,
    build_sequence_dataset,
    default_sequence_feature_columns,
    split_sequence_dataset_by_time,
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
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")

    try:
        test_tensor = torch.zeros(1, device="cuda")
        _ = test_tensor + 1
        torch.cuda.synchronize()
    except Exception as exc:
        print(f"cuda unavailable, fallback to cpu: {exc}")
        return torch.device("cpu")

    return torch.device("cuda")


def predict_proba(
    model: nn.Module,
    X: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    probs: list[np.ndarray] = []
    dataset = TensorDataset(torch.from_numpy(X))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for (features,) in loader:
            features = features.to(device)
            logits = model(features)
            probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs)


def build_ticker_dataset(
    ticker: str,
    ticker_df: pd.DataFrame,
    cfg: dict,
    feature_columns: list[str],
    cost_threshold: float,
) -> dict:
    label_cfg = cfg["labels"]
    cnn_cfg = cfg["cnn_baseline"]
    horizon = int(label_cfg["horizon_days"])
    label_column = f"label_return_gt_cost_{horizon}d"

    df = add_daily_sequence_features(ticker_df)
    labeled = add_future_return_label(
        df,
        price_column=cfg["price_column"],
        horizon=horizon,
        cost_threshold=cost_threshold,
    )
    X, y, row_indices = build_sequence_dataset(
        labeled,
        feature_columns=feature_columns,
        label_column=label_column,
        lookback_days=int(cnn_cfg["lookback_days"]),
    )
    X_train, y_train, X_test, y_test, test_row_indices = split_sequence_dataset_by_time(
        X,
        y,
        row_indices,
        train_ratio=float(label_cfg["train_ratio"]),
    )
    return {
        "ticker": ticker,
        "labeled": labeled,
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "test_row_indices": test_row_indices,
    }


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    cnn_cfg = cfg["cnn_baseline"]
    label_cfg = cfg["labels"]
    set_seed(int(cnn_cfg["seed"]))
    device = get_device()
    print(f"device: {device}")

    cost_cfg = load_trading_cost_config(cfg["costs"])
    horizon = int(label_cfg["horizon_days"])
    label_column = f"label_return_gt_cost_{horizon}d"
    future_return_column = f"future_return_{horizon}d"

    feature_columns = cnn_cfg.get("feature_columns") or default_sequence_feature_columns()
    panel_df = load_panel_ohlcv(cfg)
    ticker_datasets = [
        build_ticker_dataset(
            ticker,
            ticker_df.reset_index(drop=True),
            cfg=cfg,
            feature_columns=feature_columns,
            cost_threshold=round_trip_cost_threshold(cost_cfg),
        )
        for ticker, ticker_df in panel_df.groupby("ticker", sort=True)
    ]

    X_train = np.concatenate([dataset["X_train"] for dataset in ticker_datasets])
    y_train = np.concatenate([dataset["y_train"] for dataset in ticker_datasets])
    X_test = np.concatenate([dataset["X_test"] for dataset in ticker_datasets])
    y_test = np.concatenate([dataset["y_test"] for dataset in ticker_datasets])

    test_tickers = np.concatenate(
        [
            np.full(len(dataset["X_test"]), dataset["ticker"])
            for dataset in ticker_datasets
        ]
    )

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
    ).to(device)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cnn_cfg["learning_rate"]),
        weight_decay=float(cnn_cfg["weight_decay"]),
    )

    epoch_losses: list[float] = []
    epochs = int(cnn_cfg["epochs"])
    total_steps = epochs * len(train_loader)
    with tqdm(total=total_steps, desc="training") as progress:
        for epoch in range(epochs):
            model.train()
            batch_losses: list[float] = []
            for features, labels in train_loader:
                features = features.to(device)
                labels = labels.to(device)
                optimizer.zero_grad()
                logits = model(features)
                loss = loss_fn(logits, labels)
                loss.backward()
                optimizer.step()
                batch_loss = float(loss.item())
                batch_losses.append(batch_loss)
                progress.update(1)
                progress.set_postfix(
                    epoch=f"{epoch + 1}/{epochs}",
                    loss=f"{np.mean(batch_losses):.4f}",
                )
            epoch_loss = float(np.mean(batch_losses))
            epoch_losses.append(epoch_loss)
            print(f"epoch={epoch + 1} train_loss={epoch_loss:.4f}")

    train_prob = predict_proba(model, X_train, int(cnn_cfg["batch_size"]), device)
    test_prob = predict_proba(model, X_test, int(cnn_cfg["batch_size"]), device)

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

    per_ticker_metrics = {}
    for ticker in sorted(set(test_tickers)):
        ticker_mask = test_tickers == ticker
        per_ticker_metrics[ticker] = binary_classification_metrics(
            y_test[ticker_mask],
            test_prob[ticker_mask],
            threshold,
        )

    prediction_parts = []
    prob_start = 0
    for dataset in ticker_datasets:
        prob_end = prob_start + len(dataset["X_test"])
        ticker_prob = test_prob[prob_start:prob_end]
        ticker_prediction_df = dataset["labeled"].iloc[dataset["test_row_indices"]][
            [cfg["date_column"], cfg["price_column"], future_return_column, label_column]
        ].copy()
        ticker_prediction_df["ticker"] = dataset["ticker"]
        ticker_prediction_df["pred_prob"] = ticker_prob
        ticker_prediction_df["pred_label"] = (
            ticker_prediction_df["pred_prob"] >= threshold
        ).astype(int)
        prediction_parts.append(ticker_prediction_df)
        prob_start = prob_end

    prediction_df = (
        pd.concat(prediction_parts, ignore_index=True)
        .sort_values([cfg["date_column"], "ticker"])
        .reset_index(drop=True)
    )

    output_path = Path(cnn_cfg["prediction_output_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prediction_df.to_csv(output_path, index=False)

    metrics = {
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "device": str(device),
        "train_rows_by_ticker": {
            dataset["ticker"]: len(dataset["X_train"]) for dataset in ticker_datasets
        },
        "test_rows_by_ticker": {
            dataset["ticker"]: len(dataset["X_test"]) for dataset in ticker_datasets
        },
        "lookback_days": int(cnn_cfg["lookback_days"]),
        "feature_columns": feature_columns,
        "first_epoch_loss": epoch_losses[0],
        "final_epoch_loss": epoch_losses[-1],
        "train": train_metrics,
        "test": test_metrics,
        "test_by_ticker": per_ticker_metrics,
        "naive_always_positive_train": naive_train_metrics,
        "naive_always_positive_test": naive_test_metrics,
    }
    metrics_path = Path(cnn_cfg["metrics_output_path"])
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"train_rows: {len(X_train)}")
    print(f"test_rows: {len(X_test)}")
    for dataset in ticker_datasets:
        print(
            f"{dataset['ticker']}_train_rows: {len(dataset['X_train'])} "
            f"{dataset['ticker']}_test_rows: {len(dataset['X_test'])}"
        )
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
    for ticker, metric in per_ticker_metrics.items():
        print(
            f"{ticker}_test_accuracy: {metric['accuracy']:.4f} "
            f"{ticker}_test_precision: {metric['precision']:.4f} "
            f"{ticker}_test_recall: {metric['recall']:.4f} "
            f"{ticker}_test_f1: {metric['f1']:.4f}"
        )
    print(f"saved: {output_path}")
    print(f"saved: {metrics_path}")


if __name__ == "__main__":
    main()
