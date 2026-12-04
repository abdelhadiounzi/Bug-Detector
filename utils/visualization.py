"""Functions for generating plots and visualizations."""
from pathlib import Path
from typing import Dict, Tuple
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


class Visualizer:
    """Class for creating training and evaluation visualizations."""

    def __init__(self, figsize: Tuple[int, int] = (18, 10)):
        self.figsize = figsize
        sns.set_theme(style="whitegrid")

    def create_comprehensive_report(
        self,
        loss_data: Dict[str, Dict[str, float]],
        results: Dict[str, Dict],
        cm_test: np.ndarray,
        best_model_name: str,
        y_train: np.ndarray,
        y_val: np.ndarray,
        y_test: np.ndarray,
        save_path: Path,
    ):
        fig, axes = plt.subplots(2, 2, figsize=self.figsize)
        model_names = list(results.keys())
        roc_scores = [results[m]["roc_auc"] for m in model_names]

        axes[0, 0].barh(model_names, roc_scores, color="#38BDF8")
        axes[0, 0].set_title("ROC-AUC par modèle")
        axes[0, 0].set_xlim([0.5, 1.0])

        sns.heatmap(cm_test, annot=True, fmt="d", cmap="Blues", ax=axes[0, 1])
        axes[0, 1].set_title(f"Matrice de confusion ({best_model_name})")

        train_losses = [loss_data[m]["train"] for m in model_names]
        val_losses = [loss_data[m]["val"] for m in model_names]
        x = np.arange(len(model_names))
        axes[1, 0].bar(x - 0.18, train_losses, 0.35, label="Train", color="#0EA5E9")
        axes[1, 0].bar(x + 0.18, val_losses, 0.35, label="Val", color="#94A3B8")
        axes[1, 0].set_xticks(x)
        axes[1, 0].set_xticklabels(model_names, rotation=20, ha="right")
        axes[1, 0].set_title("Log Loss")
        axes[1, 0].legend()

        counts = [[(y_train == 0).sum(), (y_train == 1).sum()], [(y_val == 0).sum(), (y_val == 1).sum()], [(y_test == 0).sum(), (y_test == 1).sum()]]
        axes[1, 1].bar(["Train", "Val", "Test"], [c[0] for c in counts], label="Secure", color="#38BDF8")
        axes[1, 1].bar(["Train", "Val", "Test"], [c[1] for c in counts], bottom=[c[0] for c in counts], label="Buggy", color="#0284C7")
        axes[1, 1].set_title("Distribution des classes")
        axes[1, 1].legend()

        plt.tight_layout()
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=200)
        plt.close()
