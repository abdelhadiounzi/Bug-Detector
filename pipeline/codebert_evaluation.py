"""Evaluation functions for CodeBERT models."""
from typing import Dict
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


class CodeBERTEvaluator:
    """Evaluator for CodeBERT models."""

    @staticmethod
    def evaluate_model(model, data_loader, device, criterion=None) -> Dict:
        model.eval()
        losses, all_preds, all_labels, all_probs = [], [], [], []
        with torch.no_grad():
            for batch in data_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["label"].to(device)
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                if criterion:
                    losses.append(criterion(logits, labels).item())
                probs = torch.softmax(logits, dim=1)
                preds = torch.argmax(logits, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs[:, 1].cpu().numpy())

        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)
        results = {
            "accuracy": accuracy_score(all_labels, all_preds),
            "roc_auc": roc_auc_score(all_labels, all_probs),
            "precision": precision_score(all_labels, all_preds, pos_label=1, zero_division=0),
            "recall": recall_score(all_labels, all_preds, pos_label=1, zero_division=0),
            "f1_score": f1_score(all_labels, all_preds, pos_label=1, zero_division=0),
            "confusion_matrix": confusion_matrix(all_labels, all_preds),
            "predictions": all_preds,
            "probabilities": all_probs,
            "labels": all_labels,
            "classification_report": classification_report(
                all_labels, all_preds, target_names=["Secure", "Buggy"], output_dict=True
            ),
        }
        if losses:
            results["loss"] = float(np.mean(losses))
        return results
