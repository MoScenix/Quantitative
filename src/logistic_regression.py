from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LogisticRegressionModel:
    weights: np.ndarray
    bias: float
    feature_mean: np.ndarray
    feature_std: np.ndarray


def sigmoid(logits: np.ndarray) -> np.ndarray:
    logits = np.clip(logits, -50, 50)
    return 1.0 / (1.0 + np.exp(-logits))


def standardize_train(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std == 0, 1.0, std)
    return (X - mean) / std, mean, std


def standardize_apply(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (X - mean) / std


def binary_cross_entropy(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    eps = 1e-12
    y_prob = np.clip(y_prob, eps, 1.0 - eps)
    loss = -(y_true * np.log(y_prob) + (1.0 - y_true) * np.log(1.0 - y_prob))
    return float(loss.mean())


def fit_logistic_regression(
    X: np.ndarray,
    y: np.ndarray,
    learning_rate: float,
    epochs: int,
    l2: float,
) -> tuple[LogisticRegressionModel, list[float]]:
    X_scaled, mean, std = standardize_train(X)
    n_samples, n_features = X_scaled.shape
    weights = np.zeros(n_features, dtype=float)
    bias = 0.0
    losses: list[float] = []

    for _ in range(epochs):
        logits = X_scaled @ weights + bias
        y_prob = sigmoid(logits)
        error = y_prob - y

        grad_w = (X_scaled.T @ error) / n_samples + l2 * weights
        grad_b = float(error.mean())

        weights -= learning_rate * grad_w
        bias -= learning_rate * grad_b

        losses.append(binary_cross_entropy(y, y_prob))

    model = LogisticRegressionModel(
        weights=weights,
        bias=bias,
        feature_mean=mean,
        feature_std=std,
    )
    return model, losses


def predict_proba(model: LogisticRegressionModel, X: np.ndarray) -> np.ndarray:
    X_scaled = standardize_apply(X, model.feature_mean, model.feature_std)
    return sigmoid(X_scaled @ model.weights + model.bias)
