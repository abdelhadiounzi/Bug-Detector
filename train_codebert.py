"""Main training script for CodeBERT bug detection model."""
import warnings
import torch
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

from core.data_loader import DataLoader
from core.logging import logger
from pipeline.codebert_training import CodeBERTTrainer


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Starting CodeBERT training on {device}")

    df_train, df_val, df_test = DataLoader().load_all()

    trainer = CodeBERTTrainer(
        model_name="microsoft/codebert-base",
        max_length=256,
        batch_size=16,
        learning_rate=2e-5,
        epochs=4,
        device=device,
    )
    train_loader, val_loader, test_loader = trainer.prepare_data(df_train, df_val, df_test)
    optimizer, scheduler, criterion = trainer.setup_training(train_loader, df_train)
    trainer.train(train_loader, val_loader, optimizer, scheduler, criterion)

    _, test_acc, _, test_labels, test_probs = trainer.evaluate(test_loader, criterion)
    test_auc = roc_auc_score(test_labels, test_probs)
    logger.info(f"CodeBERT Test Acc={test_acc:.4f} | Test ROC-AUC={test_auc:.4f}")

    trainer.save_model()


if __name__ == "__main__":
    main()
