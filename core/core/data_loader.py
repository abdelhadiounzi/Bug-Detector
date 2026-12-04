"""Classes for loading data from various sources."""
from pathlib import Path
from typing import Optional, Tuple
import pandas as pd
from core.config import settings
from core.logging import logger


class DataLoader:
    """Class for loading bug detection datasets."""

    def __init__(
        self,
        train_path: Optional[Path] = None,
        val_path: Optional[Path] = None,
        test_path: Optional[Path] = None,
    ):
        self.train_path = train_path or settings.train_path
        self.val_path = val_path or settings.val_path
        self.test_path = test_path or settings.test_path

    def load_train(self) -> pd.DataFrame:
        """Load training dataset."""
        logger.info(f"Loading training data from {self.train_path}")
        df = pd.read_parquet(self.train_path)
        logger.info(f"Loaded {df.shape[0]} training samples")
        return df

    def load_val(self) -> pd.DataFrame:
        """Load validation dataset."""
        logger.info(f"Loading validation data from {self.val_path}")
        df = pd.read_parquet(self.val_path)
        logger.info(f"Loaded {df.shape[0]} validation samples")
        return df

    def load_test(self) -> pd.DataFrame:
        """Load test dataset."""
        logger.info(f"Loading test data from {self.test_path}")
        df = pd.read_parquet(self.test_path)
        logger.info(f"Loaded {df.shape[0]} test samples")
        return df

    def load_all(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Load train, validation, and test datasets."""
        df_train = self.load_train()
        df_val = self.load_val()
        df_test = self.load_test()
        logger.info(f"Dataset loaded: Train={df_train.shape}, Val={df_val.shape}, Test={df_test.shape}")
        return df_train, df_val, df_test
