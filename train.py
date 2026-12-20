"""Main training script for traditional ML bug detection pipeline.

Refactored (Chapitre 9 exercise) to use the Builder Design Pattern:
VirusModelBuilder constructs the VirusDiagnosisSystem step by step,
replacing the former procedural construction.
"""
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

from builder.virus_builder import build_virus_diagnosis_system
from core.logging import logger


def main():
    logger.info("Starting traditional ML training pipeline (Builder pattern)...")

    # Director: builds the complete system step by step.
    system = build_virus_diagnosis_system(with_visualization=True)

    system.save(Path("models"))

    logger.info(
        f"Training complete! {system.summary()} "
        f"(Test ROC-AUC={system.test_results['roc_auc']:.4f})"
    )
    return system


if __name__ == "__main__":
    main()
