"""Functions for calculating and analyzing metrics."""
from typing import Any, Dict
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def calculate_all_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_pred_proba: np.ndarray = None
) -> Dict[str, float]:
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
    }
    if y_pred_proba is not None:
        metrics["roc_auc"] = roc_auc_score(y_true, y_pred_proba)
        metrics["log_loss"] = log_loss(y_true, y_pred_proba)
    return metrics


def calculate_loss_comparison(
    models: Dict[str, Any], X_train: Any, y_train: np.ndarray, X_val: Any, y_val: np.ndarray
) -> Dict[str, Dict[str, float]]:
    loss_data = {}
    for model_name, clf in models.items():
        train_loss = log_loss(y_train, clf.predict_proba(X_train))
        val_loss = log_loss(y_val, clf.predict_proba(X_val))
        loss_data[model_name] = {"train": train_loss, "val": val_loss, "gap": val_loss - train_loss}
    return loss_data
