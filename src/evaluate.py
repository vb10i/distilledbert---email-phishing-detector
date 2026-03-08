"""
evaluate.py — Load the saved model and run detailed evaluation on the test set.

Usage:
  python src/evaluate.py
"""

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, auc,
)
from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast
import torch

from config import DATA_PROCESSED, MODEL_DIR, LOG_DIR, MAX_LENGTH
from dataset import PhishingEmailDataset
from torch.utils.data import DataLoader


def evaluate(data_dir: str, model_dir: str):
    model_path = Path(model_dir) / "best_model"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    tokenizer = DistilBertTokenizerFast.from_pretrained(str(model_path))
    model = DistilBertForSequenceClassification.from_pretrained(str(model_path))
    model.to(device)
    model.eval()

    # Load test data
    test_df = pd.read_csv(Path(data_dir) / "test.csv")
    test_ds = PhishingEmailDataset(test_df, tokenizer, MAX_LENGTH)
    loader  = DataLoader(test_ds, batch_size=32)

    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for batch in loader:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["labels"]

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            probs = torch.softmax(outputs.logits, dim=-1).cpu()
            preds = probs.argmax(dim=-1)

            all_preds.extend(preds.numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs[:, 1].numpy())

    # ─── Text Report ──────────────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("CLASSIFICATION REPORT — TEST SET")
    print("=" * 55)
    print(classification_report(all_labels, all_preds,
                                target_names=["legitimate", "phishing"]))

    # ─── Plots ────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0],
                xticklabels=["Predicted: Legit", "Predicted: Phishing"],
                yticklabels=["Actual: Legit",    "Actual: Phishing"])
    axes[0].set_title("Confusion Matrix — DistilBERT")

    # ROC curve
    fpr, tpr, _ = roc_curve(all_labels, all_probs)
    roc_auc = auc(fpr, tpr)
    axes[1].plot(fpr, tpr, color="steelblue", lw=2,
                 label=f"ROC AUC = {roc_auc:.4f}")
    axes[1].plot([0, 1], [0, 1], color="grey", linestyle="--")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].set_title("ROC Curve — DistilBERT")
    axes[1].legend(loc="lower right")

    plt.tight_layout()
    out_path = Path(LOG_DIR) / "evaluation.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    print(f"Plots saved -> {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",  default=str(DATA_PROCESSED))
    parser.add_argument("--model_dir", default=str(MODEL_DIR))
    args = parser.parse_args()
    evaluate(args.data_dir, args.model_dir)