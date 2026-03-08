"""
dataset.py — PyTorch Dataset wrapper for tokenized email data.
Note: DistilBERT does not use token_type_ids unlike BERT.
"""

import torch
import pandas as pd
from torch.utils.data import Dataset
from transformers import DistilBertTokenizerFast
from config import MODEL_NAME, MAX_LENGTH


class PhishingEmailDataset(Dataset):
    """
    Tokenizes and wraps email text + labels for DistilBERT fine-tuning.

    Args:
        dataframe : pd.DataFrame with columns ['text', 'label']
        tokenizer : HuggingFace tokenizer instance
        max_length: Maximum token sequence length
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        tokenizer: DistilBertTokenizerFast,
        max_length: int = MAX_LENGTH,
    ):
        self.texts      = dataframe["text"].tolist()
        self.labels     = dataframe["label"].tolist()
        self.tokenizer  = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":      encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            # no token_type_ids — DistilBERT doesn't use them
            "labels":         torch.tensor(self.labels[idx], dtype=torch.long),
        }


def load_tokenizer() -> DistilBertTokenizerFast:
    """Load the DistilBERT tokenizer (downloads on first run, cached after)."""
    return DistilBertTokenizerFast.from_pretrained(MODEL_NAME)


def load_splits(processed_dir: str, tokenizer: DistilBertTokenizerFast):
    """
    Load train/val/test CSVs and return Dataset objects.

    Returns:
        (train_dataset, val_dataset, test_dataset)
    """
    from pathlib import Path
    base = Path(processed_dir)

    train_df = pd.read_csv(base / "train.csv")
    val_df   = pd.read_csv(base / "val.csv")
    test_df  = pd.read_csv(base / "test.csv")

    return (
        PhishingEmailDataset(train_df, tokenizer),
        PhishingEmailDataset(val_df,   tokenizer),
        PhishingEmailDataset(test_df,  tokenizer),
    )