"""CodeBERT model predictor for FastAPI."""
from pathlib import Path
from typing import Optional
import torch

from core.codebert_model import CodeBERTModel
from core.config import settings
from core.logging import logger


class CodeBERTPredictor:
    """Predictor wrapper around fine-tuned CodeBERT checkpoint."""

    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.loaded = False
        self.model_path: Optional[Path] = None

    def load_model(self, model_path: Optional[Path] = None) -> bool:
        """Load CodeBERT model and tokenizer from disk."""
        target_path = Path(model_path or settings.codebert_dir)
        if not target_path.exists() or not (target_path / "config.json").exists():
            logger.warning(f"CodeBERT checkpoint not found at {target_path}")
            return False

        try:
            codebert = CodeBERTModel(device=self.device)
            codebert.load_from_checkpoint(target_path)
            self.model = codebert.model
            self.tokenizer = codebert.tokenizer
            self.model.eval()
            self.loaded = True
            self.model_path = target_path
            logger.info(f"CodeBERT loaded from {target_path} on {self.device}")
            return True
        except Exception as exc:
            logger.error(f"Error loading CodeBERT model from {target_path}: {exc}")
            self.loaded = False
            return False

    def predict(self, code: str) -> dict:
        """Predict whether a C code snippet contains a bug."""
        if not self.loaded or self.model is None or self.tokenizer is None:
            raise RuntimeError("CodeBERT model is not loaded.")

        encoding = self.tokenizer(
            code,
            add_special_tokens=True,
            max_length=256,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )

        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)

        with torch.no_grad():
            logits = self.model(input_ids=input_ids, attention_mask=attention_mask).logits
            probs = torch.softmax(logits, dim=1)

        bug_prob = float(probs[0, 1].item())
        is_buggy = bool(torch.argmax(probs, dim=1)[0].item() == 1)

        return {
            "is_buggy": is_buggy,
            "probability": bug_prob,
            "confidence": round((bug_prob if is_buggy else (1.0 - bug_prob)) * 100, 2),
        }
