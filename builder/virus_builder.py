"""Builder Design Pattern for the AI diagnosis pipeline (Chapitre 9 exercise).

The procedural pipeline is refactored step by step:

- VirusDiagnosisSystem : the final complex product, assembled by the builder.
- VirusModelBuilder    : the builder, constructing the model step by step
                         (data loading, feature preparation, hyperparameter
                         tuning, ensemble training, threshold optimization).
- Director             : train.py, which orchestrates the construction order.
"""
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from core.data_loader import DataLoader
from core.models import ModelFactory, get_hyperparameter_grids
from core.config import settings
from core.logging import logger
from pipeline.evaluation import ModelEvaluator
from pipeline.training import TrainingPipeline
from utils.metrics import calculate_loss_comparison


class VirusDiagnosisSystem:
    """Final product: a complete, ready-to-use AI diagnosis system."""

    def __init__(self):
        self.data_loader: Optional[DataLoader] = None
        self.pipeline: Optional[TrainingPipeline] = None
        self.models: Dict[str, Any] = {}
        self.best_model: Any = None
        self.best_model_name: Optional[str] = None
        self.optimal_thresholds: Dict[str, float] = {}
        self.datasets: Optional[Tuple] = None  # (X_train, X_val, X_test, y_train, y_val, y_test)
        self.loss_data: Optional[Any] = None
        self.results: Optional[Dict[str, Any]] = None
        self.test_results: Optional[Dict[str, Any]] = None
        self._built = False

    def diagnose(self, X: Any, threshold: Optional[float] = None) -> np.ndarray:
        """Diagnose samples: 1 = buggy, 0 = secure."""
        if self.best_model is None:
            raise RuntimeError("The diagnosis system has not been built yet.")
        t = threshold if threshold is not None else self.optimal_thresholds.get(self.best_model_name, 0.5)
        proba = self.best_model.predict_proba(X)[:, 1]
        return (proba >= t).astype(int)

    def evaluate(self) -> Dict[str, Any]:
        """Evaluate all models on the validation set."""
        if not self._built:
            raise RuntimeError("The diagnosis system has not been built yet.")
        X_train, X_val, X_test, y_train, y_val, y_test = self.datasets
        return ModelEvaluator.evaluate_all_models(
            self.models, X_val, y_val, X_train, y_train, thresholds=self.optimal_thresholds
        )

    def save(self, model_dir: Optional[Path] = None) -> None:
        """Persist the trained artifacts (best model, vectorizer, features)."""
        if not self._built:
            raise RuntimeError("The diagnosis system has not been built yet.")
        self.pipeline.save_models(model_dir)

    def summary(self) -> str:
        if not self._built:
            return "VirusDiagnosisSystem (not built)"
        return (
            f"VirusDiagnosisSystem[best_model={self.best_model_name}, "
            f"threshold={self.optimal_thresholds.get(self.best_model_name):.3f}, "
            f"models={list(self.models)}]"
        )


class VirusModelBuilder:
    """Builder: constructs a VirusDiagnosisSystem step by step.

    Each step is an isolated, independently testable method, so the
    construction is decoupled, readable and extensible.
    """

    def __init__(self):
        self.reset()

    def reset(self) -> "VirusModelBuilder":
        """Restart a fresh construction."""
        self._product = VirusDiagnosisSystem()
        return self

    # ----- Construction steps -------------------------------------------------

    def load_data(self) -> "VirusModelBuilder":
        """Step 1: load patient (train/val/test) datasets."""
        logger.info("[Builder] Step 1: loading datasets...")
        self._product.data_loader = DataLoader()
        self._product.raw_data = self._product.data_loader.load_all()
        return self

    def prepare_features(self) -> "VirusModelBuilder":
        """Step 2: build TF-IDF + code complexity features, balance classes."""
        df_train, df_val, df_test = self._product.raw_data
        logger.info("[Builder] Step 2: preparing features...")
        self._product.pipeline = TrainingPipeline()
        X_train, X_val, X_test, y_train, y_val, y_test = (
            self._product.pipeline.prepare_features(df_train, df_val, df_test)
        )
        self._product.datasets = (X_train, X_val, X_test, y_train, y_val, y_test)
        return self

    def tune_hyperparameters(self) -> "VirusModelBuilder":
        """Step 3: tune base classifiers with GridSearchCV."""
        logger.info("[Builder] Step 3: tuning hyperparameters...")
        X_train, _, _, y_train, _, _ = self._product.datasets
        self._product.base_models = self._product.pipeline.tune_hyperparameters(X_train, y_train)
        return self

    def train_ensembles(self) -> "VirusModelBuilder":
        """Step 4: train Voting and Stacking ensembles on top of base models."""
        logger.info("[Builder] Step 4: training ensembles...")
        X_train, _, _, y_train, _, _ = self._product.datasets
        base_models = self._product.base_models
        ensembles = self._product.pipeline.train_ensembles(base_models, X_train, y_train)
        self._product.models = {**base_models, **ensembles}
        self._product.pipeline.models = self._product.models
        return self

    def optimize_thresholds(self) -> "VirusModelBuilder":
        """Step 5: find the optimal F1 decision threshold for each model."""
        logger.info("[Builder] Step 5: optimizing decision thresholds...")
        _, X_val, _, _, y_val, _ = self._product.datasets
        self._product.optimal_thresholds = self._product.pipeline.optimize_thresholds(
            self._product.models, X_val, y_val
        )
        return self

    def select_best_model(self) -> "VirusModelBuilder":
        """Step 6: select the best model and compute evaluation artifacts."""
        logger.info("[Builder] Step 6: selecting the best model...")
        X_train, X_val, _, y_train, y_val, _ = self._product.datasets
        self._product.results = ModelEvaluator.evaluate_all_models(
            self._product.models, X_val, y_val, X_train, y_train,
            thresholds=self._product.optimal_thresholds,
        )
        self._product.loss_data = calculate_loss_comparison(
            self._product.models, X_train, y_train, X_val, y_val
        )
        self._product.best_model_name, self._product.best_model = (
            ModelEvaluator.select_best_model(self._product.results)
        )
        self._product.pipeline.best_model = self._product.best_model
        self._product.pipeline.best_model_name = self._product.best_model_name
        self._product._built = True
        return self

    # ----- Product retrieval --------------------------------------------------

    def get_result(self) -> VirusDiagnosisSystem:
        """Return the fully constructed diagnosis system."""
        if not self._product._built:
            raise RuntimeError("Construction incomplete: call all build steps first.")
        return self._product


def build_virus_diagnosis_system(
    with_visualization: bool = True, output_dir: Path = None
) -> VirusDiagnosisSystem:
    """Director: the canonical construction order for the diagnosis system."""
    from utils.visualization import Visualizer

    builder = VirusModelBuilder()
    product = (
        builder.load_data()
        .prepare_features()
        .tune_hyperparameters()
        .train_ensembles()
        .optimize_thresholds()
        .select_best_model()
        .get_result()
    )

    # Final test-set evaluation of the selected model.
    logger.info("[Director] Final evaluation on the test set...")
    _, _, X_test, _, _, y_test = product.datasets
    product.test_results = ModelEvaluator.evaluate_model(
        product.best_model, X_test, y_test, "TEST SET",
        threshold=product.optimal_thresholds[product.best_model_name],
    )

    if with_visualization:
        out = output_dir or Path("outputs")
        out.mkdir(exist_ok=True)
        X_train, X_val, _, y_train, y_val, y_test = product.datasets
        Visualizer().create_comprehensive_report(
            loss_data=product.loss_data,
            results=product.results,
            cm_test=product.test_results["confusion_matrix"],
            best_model_name=product.best_model_name,
            y_train=y_train,
            y_val=y_val,
            y_test=y_test,
            save_path=out / "comprehensive_bug_detection_results.png",
        )

    return product
