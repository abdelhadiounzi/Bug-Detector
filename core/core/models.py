"""Model definitions and factory functions."""
from typing import Any, Dict
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from core.config import settings


class ModelFactory:
    """Factory class for creating and configuring ML models."""

    @staticmethod
    def create_logistic_regression(**kwargs) -> LogisticRegression:
        default_params = {
            "class_weight": "balanced",
            "random_state": settings.random_state,
            "max_iter": 1000,
        }
        default_params.update(kwargs)
        return LogisticRegression(**default_params)

    @staticmethod
    def create_random_forest(**kwargs) -> RandomForestClassifier:
        default_params = {
            "class_weight": "balanced",
            "random_state": settings.random_state,
            "n_jobs": -1,
        }
        default_params.update(kwargs)
        return RandomForestClassifier(**default_params)

    @staticmethod
    def create_svm(**kwargs) -> SVC:
        default_params = {
            "class_weight": "balanced",
            "random_state": settings.random_state,
            "probability": True,
        }
        default_params.update(kwargs)
        return SVC(**default_params)

    @staticmethod
    def create_xgboost(y_train=None, **kwargs) -> XGBClassifier:
        default_params = {
            "random_state": settings.random_state,
            "eval_metric": "logloss",
        }
        if y_train is not None:
            pos = max((y_train == 1).sum(), 1)
            default_params["scale_pos_weight"] = (y_train == 0).sum() / pos
        default_params.update(kwargs)
        return XGBClassifier(**default_params)

    @staticmethod
    def create_voting_classifier(base_models: Dict[str, Any]) -> VotingClassifier:
        estimators = list(base_models.items())
        weights = [1, 2, 2] if len(estimators) == 3 else None
        return VotingClassifier(estimators=estimators, voting="soft", weights=weights)

    @staticmethod
    def create_stacking_classifier(base_models: Dict[str, Any]) -> StackingClassifier:
        estimators = list(base_models.items())
        final_estimator = LogisticRegression(class_weight="balanced", max_iter=1000)
        return StackingClassifier(
            estimators=estimators,
            final_estimator=final_estimator,
            cv=settings.cv_folds,
        )


def get_hyperparameter_grids() -> Dict[str, Dict]:
    """Get hyperparameter grids for GridSearchCV."""
    return {
        "logistic_regression": {"C": [0.1, 1, 10], "max_iter": [2000]},
        "random_forest": {
            "n_estimators": [200, 300],
            "max_depth": [20, 25],
            "min_samples_split": [2, 5],
        },
        "svm": {"C": [0.1, 1, 10], "kernel": ["rbf"], "gamma": ["scale"]},
        "xgboost": {
            "n_estimators": [200, 300],
            "max_depth": [6, 8],
            "learning_rate": [0.05, 0.1],
        },
    }
