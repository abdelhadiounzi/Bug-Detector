"""Configuration management using pydantic-settings."""
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_default_model_dir() -> Path:
    """Resolve the model directory, preferring existing bug_detector_models."""
    candidates = [
        PROJECT_ROOT / "bug_detector_models",
        PROJECT_ROOT.parent / "bug_detector_models",
        PROJECT_ROOT / "models",
    ]
    for candidate in candidates:
        if candidate.exists() and (
            (candidate / "codebert_bug_detector").exists()
            or (candidate / "best_bug_detector.pkl").exists()
        ):
            return candidate
    return PROJECT_ROOT / "models"


DEFAULT_MODEL_DIR = _resolve_default_model_dir()


class Settings(BaseSettings):
    """Project-wide configuration settings."""

    # Data paths
    data_dir: Path = Field(default=PROJECT_ROOT / "data" / "raw", description="Directory containing raw data")
    train_path: Path = Field(default=PROJECT_ROOT / "data" / "raw" / "train-00000-of-00001.parquet")
    val_path: Path = Field(default=PROJECT_ROOT / "data" / "raw" / "validation-00000-of-00001.parquet")
    test_path: Path = Field(default=PROJECT_ROOT / "data" / "raw" / "test-00000-of-00001.parquet")

    # Model paths (uses bug_detector_models by default when present)
    model_dir: Path = Field(default=DEFAULT_MODEL_DIR, description="Directory containing trained models")
    codebert_dir: Path = Field(default=DEFAULT_MODEL_DIR / "codebert_bug_detector")
    best_model_path: Path = Field(default=DEFAULT_MODEL_DIR / "best_bug_detector.pkl")
    tfidf_vectorizer_path: Path = Field(default=DEFAULT_MODEL_DIR / "tfidf_vectorizer.pkl")
    code_features_path: Path = Field(default=DEFAULT_MODEL_DIR / "code_features_names.pkl")

    # Feature extraction settings
    tfidf_max_features: int = Field(default=8000, description="Maximum TF-IDF features")
    tfidf_min_df: int = Field(default=3, description="Minimum document frequency")
    tfidf_max_df: float = Field(default=0.85, description="Maximum document frequency")
    tfidf_ngram_range: tuple = Field(default=(1, 3), description="N-gram range for TF-IDF")

    # Model hyperparameters
    random_state: int = Field(default=42, description="Random state for reproducibility")
    cv_folds: int = Field(default=3, description="Number of CV folds for hyperparameter tuning")

    # Logging
    log_level: str = Field(default="INFO", description="Logging level")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


settings = Settings()
