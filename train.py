"""Main training script for traditional ML bug detection pipeline."""
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

from core.data_loader import DataLoader
from core.logging import logger
from pipeline.evaluation import ModelEvaluator
from pipeline.training import TrainingPipeline
from utils.metrics import calculate_loss_comparison
from utils.visualization import Visualizer


def main():
    logger.info("Starting traditional ML training pipeline...")
    df_train, df_val, df_test = DataLoader().load_all()

    training_pipeline = TrainingPipeline()
    all_models, X_train, X_val, X_test, y_train, y_val, y_test, optimal_thresholds = (
        training_pipeline.train_all(df_train, df_val, df_test)
    )

    results = ModelEvaluator.evaluate_all_models(
        all_models, X_val, y_val, X_train, y_train, thresholds=optimal_thresholds
    )
    loss_data = calculate_loss_comparison(all_models, X_train, y_train, X_val, y_val)

    best_model_name, best_model = ModelEvaluator.select_best_model(results)
    training_pipeline.best_model = best_model
    training_pipeline.best_model_name = best_model_name

    test_results = ModelEvaluator.evaluate_model(
        best_model, X_test, y_test, "TEST SET", threshold=optimal_thresholds[best_model_name]
    )

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)
    Visualizer().create_comprehensive_report(
        loss_data=loss_data,
        results=results,
        cm_test=test_results["confusion_matrix"],
        best_model_name=best_model_name,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        save_path=output_dir / "comprehensive_bug_detection_results.png",
    )

    training_pipeline.save_models()
    logger.info(f"Training complete! Best model: {best_model_name} (Test ROC-AUC={test_results['roc_auc']:.4f})")


if __name__ == "__main__":
    main()
