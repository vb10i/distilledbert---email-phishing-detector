"""
train.py — Fine-tune distilbert-base-uncased for binary phishing detection.

Usage:
  python src/train.py
  python src/train.py --epochs 6 --batch_size 32 --lr 3e-5
"""

import argparse
import logging
import time
import numpy as np
import torch
from pathlib import Path
from transformers import (
    DistilBertForSequenceClassification,
    TrainingArguments,
    Trainer,
    TrainerCallback,
    EarlyStoppingCallback,
)
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, roc_auc_score, classification_report,
)

from config import (
    MODEL_NAME, NUM_LABELS, LABEL2ID, ID2LABEL,
    DATA_PROCESSED, MODEL_DIR, LOG_DIR,
    BATCH_SIZE, EPOCHS, LEARNING_RATE, WEIGHT_DECAY,
    WARMUP_RATIO, SEED, LOGGING_STEPS, EVAL_STEPS, SAVE_STEPS,
)
from dataset import load_tokenizer, load_splits

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)


# ─── Progress Callback ────────────────────────────────────────────────────────

class DetailedProgressCallback(TrainerCallback):

    def __init__(self):
        self.train_start = None
        self.total_steps = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.train_start = time.time()
        self.total_steps = state.max_steps
        print("\n" + "=" * 70)
        print(f"  Training started — {self.total_steps} total steps")
        print(f"  Epochs: {args.num_train_epochs}  |  "
              f"Batch size: {args.per_device_train_batch_size}  |  "
              f"LR: {args.learning_rate}")
        print("=" * 70 + "\n")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None or self.train_start is None:
            return

        step        = state.global_step
        elapsed     = time.time() - self.train_start
        steps_done  = max(step, 1)
        sps         = steps_done / elapsed
        steps_left  = self.total_steps - steps_done
        eta_seconds = steps_left / sps if sps > 0 else 0

        eta_m, eta_s = divmod(int(eta_seconds), 60)
        eta_h, eta_m = divmod(eta_m, 60)
        eta_str      = f"{eta_h:02d}h {eta_m:02d}m {eta_s:02d}s"

        el_m, el_s  = divmod(int(elapsed), 60)
        el_h, el_m  = divmod(el_m, 60)
        elapsed_str = f"{el_h:02d}h {el_m:02d}m {el_s:02d}s"

        loss      = logs.get("loss",      None)
        eval_loss = logs.get("eval_loss", None)
        epoch     = logs.get("epoch",     "—")

        if loss is not None:
            print(f"  Step {step:>5}/{self.total_steps}  "
                  f"| Epoch {epoch}  "
                  f"| Loss: {loss:.4f}  "
                  f"| Elapsed: {elapsed_str}  "
                  f"| ETA: {eta_str}  "
                  f"| {sps:.2f} steps/sec")

        if eval_loss is not None:
            print(f"  {'─'*50}")
            print(f"  EVAL  | Eval Loss: {eval_loss:.4f}")
            print(f"  {'─'*50}\n")

    def on_train_end(self, args, state, control, **kwargs):
        total = time.time() - self.train_start
        m, s  = divmod(int(total), 60)
        h, m  = divmod(m, 60)
        print(f"\n{'='*70}")
        print(f"  Training complete! Total time: {h:02d}h {m:02d}m {s:02d}s")
        print(f"{'='*70}\n")


# ─── Metrics ──────────────────────────────────────────────────────────────────

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds  = np.argmax(logits, axis=-1)
    probs  = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()

    return {
        "accuracy":  accuracy_score(labels, preds),
        "f1":        f1_score(labels, preds, zero_division=0),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall":    recall_score(labels, preds, zero_division=0),
        "roc_auc":   roc_auc_score(labels, probs),
    }


# ─── Main ─────────────────────────────────────────────────────────────────────

def train(args):
    log.info("=== distilbert-phishing-detector | Training ===")

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info(f"Device: {device}")

    log.info("Loading tokenizer and datasets...")
    tokenizer = load_tokenizer()
    train_ds, val_ds, test_ds = load_splits(args.data_dir, tokenizer)
    log.info(f"Samples -> train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")

    log.info("Loading DistilBERT model...")
    model = DistilBertForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        learning_rate=args.lr,
        weight_decay=WEIGHT_DECAY,
        warmup_ratio=WARMUP_RATIO,
        evaluation_strategy="steps",
        eval_steps=EVAL_STEPS,
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        logging_dir=str(LOG_DIR),
        logging_steps=LOGGING_STEPS,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        fp16=True,
        seed=SEED,
        report_to="tensorboard",
        push_to_hub=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=3),
            DetailedProgressCallback(),
        ],
    )

    trainer.train()

    # Save best model
    best_model_path = Path(args.output_dir) / "best_model"
    trainer.save_model(str(best_model_path))
    tokenizer.save_pretrained(str(best_model_path))
    log.info(f"Best model saved to {best_model_path}")

    # Test set evaluation
    log.info("Evaluating on test set...")
    test_results = trainer.predict(test_ds)
    preds  = np.argmax(test_results.predictions, axis=-1)
    labels = test_results.label_ids

    print("\n" + "=" * 50)
    print("TEST SET RESULTS")
    print("=" * 50)
    print(classification_report(labels, preds, target_names=["legitimate", "phishing"]))


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",   default=str(DATA_PROCESSED))
    parser.add_argument("--output_dir", default=str(MODEL_DIR))
    parser.add_argument("--epochs",     type=int,   default=EPOCHS)
    parser.add_argument("--batch_size", type=int,   default=BATCH_SIZE)
    parser.add_argument("--lr",         type=float, default=LEARNING_RATE)
    args = parser.parse_args()

    train(args)