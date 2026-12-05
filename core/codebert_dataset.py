"""Dataset class for CodeBERT model training."""
from typing import List, Union
import torch
from torch.utils.data import Dataset


class CodeDataset(Dataset):
    """PyTorch Dataset for code snippets with CodeBERT tokenization."""

    def __init__(
        self,
        code_snippets: Union[List[str], "pd.Series"],
        labels: Union[List[int], "np.ndarray"],
        tokenizer,
        max_length: int = 256,
    ):
        self.code_snippets = list(code_snippets)
        self.labels = [int(x) for x in labels]
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.code_snippets)

    def __getitem__(self, idx: int) -> dict:
        encoding = self.tokenizer(
            str(self.code_snippets[idx]),
            add_special_tokens=True,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }
