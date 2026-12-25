"""Configuration constants and filesystem paths for AdaptReview."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
DATA_DIR = BASE_DIR / "data"

MODEL_BUNDLE_PATH = ARTIFACTS_DIR / "model_bundle.joblib"
FEEDBACK_HISTORY_PATH = DATA_DIR / "feedback_history.json"
CORRECTIONS_LOG_PATH = DATA_DIR / "corrections_log.json"
EVALUATION_CACHE_PATH = DATA_DIR / "evaluation_cache.json"
SETTINGS_PATH = DATA_DIR / "settings.json"

# Paper Table III defaults
DEFAULT_W_UNCERTAINTY = 0.50
DEFAULT_W_HISTORY = 0.50
DEFAULT_REVIEW_THRESHOLD = 0.35

# Stratified validation split carved from BANKING77 train split (Audit fix L1)
VALIDATION_SPLIT_RATIO = 0.20
RANDOM_STATE = 42
ECE_NUM_BINS = 10
RANDOM_AUDIT_RATE = 0.05
