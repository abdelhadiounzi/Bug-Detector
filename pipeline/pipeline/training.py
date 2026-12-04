"""Model training pipeline and architecture."""
from pathlib import Path
from typing import Any, Dict, Tuple
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack, vstack as sparse_vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV

from core.config import settings
from core.logging import logger
from core.models import ModelFactory, get_hyperparameter_grids
from core.preprocessing import CodeFeatureExtractor, CodePreprocessor


class TrainingPipeline:
    """Complete training pipeline for traditional ML bug detection models."""

    def __init__(self):
        self.tfidf = None
        self.code_feature_extractor = None
        self.code_preprocessor = None
        self.models: Dict[str, Any] = {}
        self.best_model = None
        self.best_model_name = None

    def prepare_features(
        self, df_train: pd.DataFrame, df_val: pd.DataFrame, df_test: pd.DataFrame
    ) -> Tuple[Any, Any, Any, np.ndarray, np.ndarray, np.ndarray]:
        """Prepare TF-IDF + static code complexity features with class balancing."""
        self.code_preprocessor = CodePreprocessor()
        self.code_feature_extractor = CodeFeatureExtractor()

        tr_clean = self.code_preprocessor.transform(df_train["func"])
        va_clean = self.code_preprocessor.transform(df_val["func"])
        te_clean = self.code_preprocessor.transform(df_test["func"])

        self.code_feature_extractor.fit(df_train["func"])
        train_features = self.code_feature_extractor.transform(df_train["func"])
        val_features = self.code_feature_extractor.transform(df_val["func"])
        test_features = self.code_feature_extractor.transform(df_test["func"])

        self.tfidf = TfidfVectorizer(
            max_features=settings.tfidf_max_features,
            min_df=settings.tfidf_min_df,
            max_df=settings.tfidf_max_df,
            ngram_range=settings.tfidf_ngram_range,
            sublinear_tf=True,
            token_pattern=r"\b\w+\b",
        )

        X_train_tfidf = self.tfidf.fit_transform(tr_clean)
        X_val_tfidf = self.tfidf.transform(va_clean)
        X_test_tfidf = self.tfidf.transform(te_clean)

        X_train = hstack([X_train_tfidf, train_features.values]).tocsr()
        X_val = hstack([X_val_tfidf, val_features.values]).tocsr()
        X_test = hstack([X_test_tfidf, test_features.values]).tocsr()

        y_train = df_train["target"].astype(int).values
        y_val = df_val["target"].astype(int).values
        y_test = df_test["target"].astype(int).values

        # Handle class imbalance via upsampling
        majority_indices = np.where(y_train == 0)[0]
        minority_indices = np.where(y_train == 1)[0]
        n_to_sample = max(0, len(majority_indices) - len(minority_indices))

        if n_to_sample > 0:
            np.random.seed(settings.random_state)
            upsampled_indices = np.random.choice(minority_indices, size=n_to_sample, replace=True)
            X_train_balanced = sparse_vstack([X_train, X_train[upsampled_indices]])
            y_train_balanced = np.concatenate([y_train, y_train[upsampled_indices]])
        else:
            X_train_balanced = X_train
            y_train_balanced = y_train

        return X_train_balanced, X_val, X_test, y_train_balanced, y_val, y_test

    def tune_hyperparameters(self, X_train: Any, y_train: np.ndarray) -> Dict[str, Any]:
        """Tune hyperparameters for base classifiers using GridSearchCV."""
        param_grids = get_hyperparameter_grids()
        tuned_models: Dict[str, Any] = {}

        logger.info("Tuning Logistic Regression...")
        lr = ModelFactory.create_logistic_regression(solver="liblinear")
        lr_grid = GridSearchCV(
            lr, param_grids["logistic_regression"], cv=settings.cv_folds, scoring="roc_auc", n_jobs=-1
        )
        lr_grid.fit(X_train, y_train)
        tuned_models["Logistic Regression"] = lr_grid.best_estimator_

        logger.info("Tuning Random Forest...")
        rf = ModelFactory.create_random_forest()
        rf_grid = GridSearchCV(
            rf, param_grids["random_forest"], cv=settings.cv_folds, scoring="roc_auc", n_jobs=-1
        )
        rf_grid.fit(X_train, y_train)
        tuned_models["Random Forest"] = rf_grid.best_estimator_

        logger.info("Tuning XGBoost...")
        xgb = ModelFactory.create_xgboost()
        xgb_grid = GridSearchCV(
            xgb, param_grids["xgboost"], cv=settings.cv_folds, scoring="roc_auc", n_jobs=-1
        )
        xgb_grid.fit(X_train, y_train)
        tuned_models["XGBoost"] = xgb_grid.best_estimator_

        return tuned_models

    def train_ensembles(
        self, base_models: Dict[str, Any], X_train: Any, y_train: np.ndarray
    ) -> Dict[str, Any]:
        """Train Voting and Stacking ensemble classifiers."""
        ensembles: Dict[str, Any] = {}
        estimator_map = {k.lower().replace(" ", "_"): v for k, v in base_models.items()}

        logger.info("Training Voting Classifier...")
        voting = ModelFactory.create_voting_classifier(estimator_map)
        voting.fit(X_train, y_train)
        ensembles["Voting Ensemble"] = voting

        logger.info("Training Stacking Classifier...")
        stacking = ModelFactory.create_stacking_classifier(estimator_map)
        stacking.fit(X_train, y_train)
        ensembles["Stacking Ensemble"] = stacking

        return ensembles

    def optimize_thresholds(
        self, models: Dict[str, Any], X_val: Any, y_val: np.ndarray
    ) -> Dict[str, float]:
        """Find optimal F1 probability threshold for each model."""
        optimal_thresholds: Dict[str, float] = {}
        for model_name, clf in models.items():
            y_pred_proba = clf.predict_proba(X_val)[:, 1]
            thresholds = np.linspace(0.3, 0.7, 20)
            f1_scores = [f1_score(y_val, (y_pred_proba >= t).astype(int)) for t in thresholds]
            best_idx = int(np.argmax(f1_scores))
            optimal_thresholds[model_name] = float(thresholds[best_idx])
        return optimal_thresholds

    def train_all(
        self, df_train: pd.DataFrame, df_val: pd.DataFrame, df_test: pd.DataFrame
    ) -> Tuple[Dict[str, Any], Any, Any, Any, np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
        """Execute full traditional ML training pipeline."""
        X_train, X_val, X_test, y_train, y_val, y_test = self.prepare_features(
            df_train, df_val, df_test
        )
        base_models = self.tune_hyperparameters(X_train, y_train)
        ensemble_models = self.train_ensembles(base_models, X_train, y_train)
        all_models = {**base_models, **ensemble_models}
        self.models = all_models
        optimal_thresholds = self.optimize_thresholds(all_models, X_val, y_val)
        return all_models, X_train, X_val, X_test, y_train, y_val, y_test, optimal_thresholds

    def save_models(self, model_dir: Path = None):
        """Save trained model, TF-IDF vectorizer, and feature names."""
        target_dir = model_dir or settings.model_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        if self.best_model is not None:
            joblib.dump(self.best_model, target_dir / "best_bug_detector.pkl")
        if self.tfidf is not None:
            joblib.dump(self.tfidf, target_dir / "tfidf_vectorizer.pkl")
        if self.code_feature_extractor is not None:
            joblib.dump(self.code_feature_extractor.feature_names_, target_dir / "code_features_names.pkl")
        logger.info(f"Traditional ML artifacts saved to {target_dir}")
