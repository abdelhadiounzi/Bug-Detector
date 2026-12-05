"""CodeBERT model wrapper and utilities."""
from pathlib import Path
from typing import Optional
import torch
from transformers import AutoTokenizer, RobertaForSequenceClassification
from core.logging import logger


class CodeBERTModel:
    """Wrapper class for CodeBERT sequence classification model."""

    def __init__(
        self,
        model_name: str = "microsoft/codebert-base",
        num_labels: int = 2,
        device: Optional[torch.device] = None,
    ):
        self.model_name = model_name
        self.num_labels = num_labels
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.tokenizer = None

    def load_tokenizer(self):
        """Load and return CodeBERT tokenizer."""
        logger.info(f"Loading CodeBERT tokenizer: {self.model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        return self.tokenizer

    def load_model(self) -> RobertaForSequenceClassification:
        """Load CodeBERT model for sequence classification."""
        logger.info(f"Loading CodeBERT model: {self.model_name}")
        self.model = RobertaForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=self.num_labels,
            output_attentions=False,
            output_hidden_states=False,
        )
        self.model = self.model.to(self.device)
        return self.model

    def save_model(self, save_path: Path):
        """Save model and tokenizer to disk."""
        if self.model is None or self.tokenizer is None:
            raise ValueError("Model and tokenizer must be loaded before saving.")
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        logger.info(f"CodeBERT model and tokenizer saved to {save_path}")

    def load_from_checkpoint(self, checkpoint_path: Path):
        """Load fine-tuned model and tokenizer from local checkpoint directory."""
        checkpoint_path = Path(checkpoint_path)
        logger.info(f"Loading CodeBERT checkpoint from {checkpoint_path}")
        self.model = RobertaForSequenceClassification.from_pretrained(str(checkpoint_path))
        self.tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_path))
        self.model = self.model.to(self.device)
        logger.info("CodeBERT checkpoint loaded successfully")
