from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.classification_metrics import binary_classification_metrics
from src.costs import load_trading_cost_config, round_trip_cost_threshold
from src.data import load_ohlcv
from src.features import add_tabular_features, default_feature_columns
from src.labels import add_future_return_label
from src.logistic_regression import fit_logistic_regression, predict_proba
from src.split import chronological_train_test_split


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
    ml_cfg = cfg["ml_baseline"]
    label_cfg = cfg["labels"]

    df = load_ohlcv(cfg["data_path"], cfg["date_column"])
    df = add_tabular_features(df)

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

    feature_columns = ml_cfg.get("feature_columns") or default_feature_columns()
    model_df = labeled.dropna(subset=feature_columns + [label_column]).copy()
    train_df, test_df = chronological_train_test_split(
        model_df,
        train_ratio=float(label_cfg["train_ratio"]),
    )

    X_train = train_df[feature_columns].to_numpy(dtype=float)
    y_train = train_df[label_column].to_numpy(dtype=float)
    X_test = test_df[feature_columns].to_numpy(dtype=float)
    y_test = test_df[label_column].to_numpy(dtype=float)

    model, losses = fit_logistic_regression(
        X_train,
        y_train,
        learning_rate=float(ml_cfg["learning_rate"]),
        epochs=int(ml_cfg["epochs"]),
        l2=float(ml_cfg["l2"]),
    )

    train_prob = predict_proba(model, X_train)
    test_prob = predict_proba(model, X_test)

    threshold = float(ml_cfg["threshold"])
    train_metrics = binary_classification_metrics(y_train, train_prob, threshold)
    test_metrics = binary_classification_metrics(y_test, test_prob, threshold)
    naive_train_metrics = binary_classification_metrics(
        y_train,
        pd.Series(1.0, index=train_df.index).to_numpy(dtype=float),
        threshold,
    )
    naive_test_metrics = binary_classification_metrics(
        y_test,
        pd.Series(1.0, index=test_df.index).to_numpy(dtype=float),
        threshold,
    )

    prediction_df = test_df[
        [cfg["date_column"], cfg["price_column"], future_return_column, label_column]
    ].copy()
    prediction_df["pred_prob"] = test_prob
    prediction_df["pred_label"] = (prediction_df["pred_prob"] >= threshold).astype(int)

    output_path = Path(ml_cfg["prediction_output_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prediction_df.to_csv(output_path, index=False)

    metrics = {
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "feature_columns": feature_columns,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "train": train_metrics,
        "test": test_metrics,
        "naive_always_positive_train": naive_train_metrics,
        "naive_always_positive_test": naive_test_metrics,
    }
    metrics_path = Path(ml_cfg["metrics_output_path"])
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"train_rows: {len(train_df)}")
    print(f"test_rows: {len(test_df)}")
    print(f"initial_loss: {losses[0]:.4f}")
    print(f"final_loss: {losses[-1]:.4f}")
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
