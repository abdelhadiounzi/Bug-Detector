"""Functions for evaluating model performance and generating metrics."""
from typing import Any, Dict, Tuple
import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from core.logging import logger


class ModelEvaluator:
    """Class for evaluating traditional ML models."""

    @staticmethod
    def evaluate_model(
        model: Any, X: Any, y: np.ndarray, dataset_name: str = "Dataset", threshold: float = 0.5
    ) -> Dict[str, Any]:
        y_pred_proba = model.predict_proba(X)[:, 1]
        y_pred = (y_pred_proba >= threshold).astype(int)

        roc_auc = roc_auc_score(y, y_pred_proba)
        precision = precision_score(y, y_pred, pos_label=1, zero_division=0)
        recall = recall_score(y, y_pred, pos_label=1, zero_division=0)
        f1 = f1_score(y, y_pred, pos_label=1, zero_division=0)
        loss = log_loss(y, y_pred_proba)
        cm = confusion_matrix(y, y_pred)

        logger.info(
            f"{dataset_name} (threshold={threshold:.3f}) -> ROC-AUC: {roc_auc:.4f}, F1: {f1:.4f}"
        )
        return {
            "y_pred": y_pred,
            "y_pred_proba": y_pred_proba,
            "confusion_matrix": cm,
            "roc_auc": roc_auc,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "log_loss": loss,
            "threshold": threshold,
            "classification_report": classification_report(
                y, y_pred, target_names=["Secure", "Buggy"], output_dict=True
            ),
        }

    @staticmethod
    def calculate_losses(
        model: Any, X_train: Any, y_train: np.ndarray, X_val: Any, y_val: np.ndarray
    ) -> Tuple[float, float]:
        train_proba = model.predict_proba(X_train)
        val_proba = model.predict_proba(X_val)
        return log_loss(y_train, train_proba), log_loss(y_val, val_proba)

    @staticmethod
    def evaluate_all_models(
        models: Dict[str, Any],
        X_val: Any,
        y_val: np.ndarray,
        X_train: Any = None,
        y_train: np.ndarray = None,
        thresholds: Dict[str, float] = None,
    ) -> Dict[str, Dict]:
        results = {}
        for model_name, clf in models.items():
            threshold = thresholds.get(model_name, 0.5) if thresholds else 0.5
            val_results = ModelEvaluator.evaluate_model(
                clf, X_val, y_val, f"VALIDATION - {model_name}", threshold=threshold
            )
            if X_train is not None and y_train is not None:
                train_loss, val_loss = ModelEvaluator.calculate_losses(
                    clf, X_train, y_train, X_val, y_val
                )
                val_results["train_loss"] = train_loss
                val_results["val_loss"] = val_loss
            results[model_name] = {"model": clf, **val_results}
        return results

    @staticmethod
    def select_best_model(results: Dict[str, Dict], metric: str = "roc_auc") -> Tuple[str, Any]:
        best_model_name = max(results, key=lambda x: results[x][metric])
        return best_model_name, results[best_model_name]["model"]
