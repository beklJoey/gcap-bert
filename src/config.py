# src/config.py
# Single source of truth for every constant.
# Nothing is hardcoded elsewhere.

# ── Runtime ─────────────────────────────────────────────────
FAST_MODE = False  # Set True only for debugging; False before submission

SEEDS = [42, 43, 44]
FAST_MODE_SEEDS = [42]

# ── Task ────────────────────────────────────────────────────
# MAMS-ACSA uses aspect *categories*, not aspect *terms*
ASPECT_CATEGORIES = [
    "food",
    "service",
    "staff",
    "price",
    "ambience",
    "menu",
    "place",
    "miscellaneous",
]

LABELS = {"negative": 0, "neutral": 1, "positive": 2}
ID_TO_LABEL = {0: "negative", 1: "neutral", 2: "positive"}

# ── Paths: raw data ─────────────────────────────────────────
# MAMS-ACSA comes with its own train/val/test splits — use them directly.
MAMS_TRAIN_PATH = "data/MAMS-ACSA/raw/train.xml"
MAMS_VAL_PATH   = "data/MAMS-ACSA/raw/val.xml"
MAMS_TEST_PATH  = "data/MAMS-ACSA/raw/test.xml"

EXPECTED_RAW_FILES = {
    "train": MAMS_TRAIN_PATH,
    "val":   MAMS_VAL_PATH,
    "test":  MAMS_TEST_PATH,
}

# GloVe (optional — LSTM is skipped gracefully if missing)
GLOVE_PATH = "data/raw/glove/glove.6B.100d.txt"

# Sentiment dictionary for Model 4 warm-start (from MAMS-for-ABSA repo)
# Skipped gracefully if not found.
SENTIMENT_DICT_PATH = "data/sentiment_dict.json"

# ── Paths: processed data ────────────────────────────────────
PROCESSED_RAW_PATH      = "data/processed/mams_acsa_raw.csv"
PROCESSED_FILTERED_PATH = "data/processed/mams_acsa_filtered.csv"

# Splits come from MAMS directly (no random re-split needed),
# but we keep per-seed copies so seeds still control training order / sampling.
SPLITS_DIR = "data/processed/splits"

# ── Paths: storage & artifacts ──────────────────────────────
DB_PATH       = "data/absa.sqlite3"
ARTIFACTS_DIR = "artifacts"

# ── Model hyperparameters ───────────────────────────────────
MAX_LEN    = 128
BATCH_SIZE = 16

LSTM_EPOCHS = 10
BERT_EPOCHS = 3

LSTM_LR = 1e-3
BERT_LR = 2e-5
BERT_WARMUP_RATIO = 0.1

USE_CLASS_WEIGHTS = True
USE_SENTIMENT_INIT = False  # If True, warm-start Model 4 classifier from sentiment dict (ablation only)

# ── Ablation ────────────────────────────────────────────────
DATA_FRACTIONS           = [0.1, 0.5, 1.0]
FAST_MODE_DATA_FRACTIONS = [1.0]

# ── Visualisation ───────────────────────────────────────────
TSNE_RANDOM_STATE = 42
TSNE_PERPLEXITY   = 30
TSNE_MAX_POINTS   = 500   # MAMS test set is smaller than SemEval

# ── Scoring layer ───────────────────────────────────────────
# Downstream restaurant aspect scoring (simulated restaurant_id / customer_type)
SCORING_K = 5          # smoothing factor for sample-size confidence
CUSTOMER_WEIGHT = {
    "first_time": 1.0,
    "returning":  1.2,
}
SENTIMENT_VALUE = {"negative": -1, "neutral": 0, "positive": 1}