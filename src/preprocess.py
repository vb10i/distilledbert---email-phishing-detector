"""
preprocess.py — Load raw email datasets, clean text, and save processed splits.

Usage:
  python src/preprocess.py --input data/raw/CEAS_08.csv --format ceas2008
"""

import re
import argparse
import logging
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from config import (
    DATA_RAW, DATA_PROCESSED,
    TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT,
    LABEL2ID, SEED
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)


def clean_email_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    text = text.replace("&nbsp;", " ").replace("&quot;", '"')
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"^(From|To|Cc|Bcc|Date|Subject|Message-ID|MIME|Content)[^\n]*\n",
                  "", text, flags=re.MULTILINE | re.IGNORECASE)
    text = re.sub(r"https?://\S+|www\.\S+", "[URL]", text)
    text = re.sub(r"\S+@\S+\.\S+", "[EMAIL]", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"\s+", " ", text).strip()
    return text[:2000]


def normalize_label(label) -> int:
    if isinstance(label, int):
        return label
    label = str(label).strip().lower()
    if label in ("phishing", "spam", "scam", "1", "yes", "fraud"):
        return LABEL2ID["phishing"]
    return LABEL2ID["legitimate"]


def load_ceas2008(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath, encoding="utf-8", on_bad_lines="skip")
    log.info(f"Loaded {len(df)} rows. Columns: {list(df.columns)}")

    required = {"subject", "body", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected CEAS 2008 columns: {missing}. Found: {list(df.columns)}")

    df["text"] = (
        df["subject"].fillna("").astype(str)
        + " [SEP] "
        + df["body"].fillna("").astype(str)
    )
    df["label"] = df["label"].apply(normalize_label)

    log.info(f"Label distribution:\n{df['label'].value_counts()}")
    return df[["text", "label"]].dropna()


def load_csv(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath, encoding="utf-8", on_bad_lines="skip")
    log.info(f"Loaded {len(df)} rows. Columns: {list(df.columns)}")

    text_col = None
    for candidate in ["text", "body", "email", "message", "content", "Email Text"]:
        if candidate in df.columns:
            text_col = candidate
            break
    if text_col is None:
        raise ValueError(f"Cannot find text column. Available: {list(df.columns)}")

    if "subject" in df.columns and text_col in ("body", "message"):
        df["text"] = df["subject"].fillna("") + " [SEP] " + df[text_col].fillna("")
    else:
        df["text"] = df[text_col].fillna("")

    label_col = None
    for candidate in ["label", "Label", "class", "spam", "phishing", "Category"]:
        if candidate in df.columns:
            label_col = candidate
            break
    if label_col is None:
        raise ValueError(f"Cannot find label column. Available: {list(df.columns)}")

    df["label"] = df[label_col].apply(normalize_label)
    return df[["text", "label"]].dropna()


def load_eml_directory(directory: str) -> pd.DataFrame:
    records = []
    base = Path(directory)
    for label_name, label_id in LABEL2ID.items():
        folder = base / label_name
        if not folder.exists():
            log.warning(f"Folder not found: {folder}")
            continue
        for eml_file in folder.glob("*.eml"):
            try:
                text = eml_file.read_text(encoding="utf-8", errors="ignore")
                records.append({"text": text, "label": label_id})
            except Exception as e:
                log.warning(f"Could not read {eml_file}: {e}")
    log.info(f"Loaded {len(records)} .eml files from {directory}")
    return pd.DataFrame(records)


def preprocess_and_split(df: pd.DataFrame, output_dir: str):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    log.info("Cleaning email text...")
    df["text"] = df["text"].apply(clean_email_text)

    before = len(df)
    df = df[df["text"].str.len() > 10].reset_index(drop=True)
    log.info(f"Dropped {before - len(df)} empty rows. Remaining: {len(df)}")

    dist = df["label"].value_counts()
    log.info(f"Final class distribution:\n{dist}")
    ratio = dist.min() / dist.max()
    if ratio < 0.4:
        log.warning(f"Class imbalance detected (ratio={ratio:.2f}). Consider class weights in training.")

    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)

    train_df, temp_df = train_test_split(
        df, test_size=(1 - TRAIN_SPLIT), stratify=df["label"], random_state=SEED
    )
    relative_val = VAL_SPLIT / (VAL_SPLIT + TEST_SPLIT)
    val_df, test_df = train_test_split(
        temp_df, test_size=(1 - relative_val), stratify=temp_df["label"], random_state=SEED
    )

    log.info(f"Split -> train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

    train_df.to_csv(output_path / "train.csv", index=False)
    val_df.to_csv(output_path / "val.csv",     index=False)
    test_df.to_csv(output_path / "test.csv",   index=False)
    log.info(f"Saved splits to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  required=True)
    parser.add_argument("--format", choices=["ceas2008", "csv", "eml"], default="ceas2008")
    parser.add_argument("--output", default=str(DATA_PROCESSED))
    args = parser.parse_args()

    if args.format == "ceas2008":
        df = load_ceas2008(args.input)
    elif args.format == "csv":
        df = load_csv(args.input)
    else:
        df = load_eml_directory(args.input)

    preprocess_and_split(df, args.output)