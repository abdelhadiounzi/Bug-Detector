"""CodeBERT training pipeline."""
import copy
from pathlib import Path
from typing import Optional
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from core.codebert_dataset import CodeDataset
from core.codebert_model import CodeBERTModel
from core.config import settings
from core.logging import logger


class CodeBERTTrainer:
    """Training pipeline for CodeBERT model."""

    def __init__(
        self,
        model_name: str = "microsoft/codebert-base",
        max_length: int = 256,
        batch_size: int = 16,
        learning_rate: float = 2e-5,
        epochs: int = 3,
        device: Optional[torch.device] = None,
    ):
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.codebert = CodeBERTModel(model_name=model_name, device=self.device)
        self.model = None
        self.tokenizer = None
        self.history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_roc_auc": []}
        self.best_val_roc_auc = 0.0
        self.best_model_state = None

    def prepare_data(self, df_train, df_val, df_test, train_size: Optional[int] = None):
        self.tokenizer = self.codebert.load_tokenizer()
        df_tr = df_train.sample(n=train_size, random_state=42) if train_size and train_size < len(df_train) else df_train

        train_ds = CodeDataset(df_tr["func"].values, df_tr["target"].values, self.tokenizer, self.max_length)
        val_ds = CodeDataset(df_val["func"].values, df_val["target"].values, self.tokenizer, self.max_length)
        test_ds = CodeDataset(df_test["func"].values, df_test["target"].values, self.tokenizer, self.max_length)

        return (
            DataLoader(train_ds, batch_size=self.batch_size, shuffle=True),
            DataLoader(val_ds, batch_size=self.batch_size),
            DataLoader(test_ds, batch_size=self.batch_size),
        )

    def setup_training(self, train_loader: DataLoader, df_train_subset):
        self.model = self.codebert.load_model()
        optimizer = AdamW(self.model.parameters(), lr=self.learning_rate, eps=1e-8)
        total_steps = len(train_loader) * self.epochs
        scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

        class_counts = df_train_subset["target"].astype(int).value_counts().sort_index().values
        class_weights = torch.tensor([1.0 / class_counts[0], 1.0 / class_counts[1]], dtype=torch.float).to(self.device)
        class_weights = class_weights / class_weights.sum()
        criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
        return optimizer, scheduler, criterion

    def train_epoch(self, train_loader: DataLoader, optimizer, scheduler, criterion):
        self.model.train()
        losses, correct = [], 0
        for batch in tqdm(train_loader, desc="Training"):
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["label"].to(self.device)

            logits = self.model(input_ids=input_ids, attention_mask=attention_mask).logits
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            losses.append(loss.item())
            correct += (torch.argmax(logits, dim=1) == labels).sum().item()
        return float(np.mean(losses)), correct / len(train_loader.dataset)

    def evaluate(self, data_loader: DataLoader, criterion):
        self.model.eval()
        losses, all_preds, all_labels, all_probs = [], [], [], []
        correct = 0
        with torch.no_grad():
            for batch in tqdm(data_loader, desc="Evaluating"):
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["label"].to(self.device)
                logits = self.model(input_ids=input_ids, attention_mask=attention_mask).logits
                losses.append(criterion(logits, labels).item())
                probs = torch.softmax(logits, dim=1)
                preds = torch.argmax(logits, dim=1)
                correct += (preds == labels).sum().item()
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs[:, 1].cpu().numpy())
        return float(np.mean(losses)), correct / len(data_loader.dataset), np.array(all_preds), np.array(all_labels), np.array(all_probs)

    def train(self, train_loader: DataLoader, val_loader: DataLoader, optimizer, scheduler, criterion):
        for epoch in range(self.epochs):
            tr_loss, tr_acc = self.train_epoch(train_loader, optimizer, scheduler, criterion)
            val_loss, val_acc, _, val_labels, val_probs = self.evaluate(val_loader, criterion)
            val_auc = roc_auc_score(val_labels, val_probs)
            self.history["train_loss"].append(tr_loss)
            self.history["train_acc"].append(tr_acc)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)
            self.history["val_roc_auc"].append(val_auc)
            logger.info(f"Epoch {epoch+1}/{self.epochs} - Val ROC-AUC: {val_auc:.4f}")
            if val_auc > self.best_val_roc_auc:
                self.best_val_roc_auc = val_auc
                self.best_model_state = copy.deepcopy(self.model.state_dict())
        if self.best_model_state:
            self.model.load_state_dict(self.best_model_state)

    def save_model(self, save_path: Optional[Path] = None):
        target = save_path or (settings.model_dir / "codebert_bug_detector")
        self.codebert.model = self.model
        self.codebert.tokenizer = self.tokenizer
        self.codebert.save_model(target)
