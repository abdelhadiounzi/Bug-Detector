"""General-purpose utility functions."""
import uuid
import numpy as np


def generate_id() -> str:
    return str(uuid.uuid4())


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    return default if denominator == 0 else numerator / denominator


def format_percentage(value: float, decimals: int = 2) -> str:
    return f"{value * 100:.{decimals}f}%"


def get_class_distribution(y: np.ndarray) -> dict:
    unique, counts = np.unique(y, return_counts=True)
    total = len(y)
    return {
        int(cls): {"count": int(count), "percentage": count / total}
        for cls, count in zip(unique, counts)
    }
