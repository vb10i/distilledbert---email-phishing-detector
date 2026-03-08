"""
config.py — Central configuration for distilbert-phishing-detector.
"""

from pathlib import Path

# ─── Paths ────────────────────────────────────────────────────────────────────
ROOT_DIR        = Path(__file__).resolve().parent.parent
DATA_RAW        = ROOT_DIR / "data" / "raw"
DATA_PROCESSED  = ROOT_DIR / "data" / "processed"
MODEL_DIR       = ROOT_DIR / "models"
LOG_DIR         = ROOT_DIR / "logs"

# ─── Model ────────────────────────────────────────────────────────────────────
MODEL_NAME      = "distilbert-base-uncased"   # lighter, 40% faster than BERT
NUM_LABELS      = 2
MAX_LENGTH      = 128

# ─── Training Hyperparameters ─────────────────────────────────────────────────
BATCH_SIZE      = 6          # can go higher than BERT since DistilBERT uses less VRAM
EPOCHS          = 5
LEARNING_RATE   = 2e-5
WEIGHT_DECAY    = 0.01
WARMUP_RATIO    = 0.1
SEED            = 42

# ─── Train / Val / Test Split ─────────────────────────────────────────────────
TRAIN_SPLIT     = 0.80
VAL_SPLIT       = 0.10
TEST_SPLIT      = 0.10

# ─── Labels ───────────────────────────────────────────────────────────────────
LABEL2ID        = {"legitimate": 0, "phishing": 1}
ID2LABEL        = {0: "legitimate", 1: "phishing"}

# ─── Logging ──────────────────────────────────────────────────────────────────
LOGGING_STEPS   = 50
EVAL_STEPS      = 500
SAVE_STEPS      = 500