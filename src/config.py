from pathlib import Path


# =============================================================================
# LXE-IDS project configuration
# Task: IoT intrusion detection, binary classification
# Label convention: Normal = 0, Attack = 1
# Main dataset: TON-IoT Network Traffic
# Auxiliary dataset: official UNSW-NB15 Training and Testing Sets
# =============================================================================


# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
RAW_DATA_DIR = Path("data/raw/")
TON_IOT_RAW_DIR = RAW_DATA_DIR / "ton_iot"
# UNSW-NB15 official files are stored directly under data/raw/.
# Keep this alias pointed at RAW_DATA_DIR so ensure_dirs() does not create a
# misleading empty data/raw/auxiliary directory for the current project layout.
AUX_RAW_DATA_DIR = RAW_DATA_DIR
EDGE_RAW_DIR = RAW_DATA_DIR / "edge"
PROCESSED_DATA_DIR = Path("data/processed/")
SPLIT_DIR = Path("data/splits/")

OUTPUT_FIGURE_DIR = Path("outputs/figures/")
OUTPUT_TABLE_DIR = Path("outputs/tables/")
MODEL_DIR = Path("outputs/models/")
NOTEBOOK_DIR = Path("notebooks/")
SRC_DIR = Path("src/")
PAPER_DIR = Path("paper/")

# Dataset names.
MAIN_DATASET_NAME = "TON-IoT"
AUX_DATASET_NAME = "UNSW-NB15"
EDGE_DATASET_NAME = "Edge-IIoTset"
EDGE_DATASET_KEY = "edge"

# Main dataset path. Current official TON-IoT Network Traffic file.
TON_IOT_NETWORK_FILE = TON_IOT_RAW_DIR / "train_test_network.csv"

# Optional merged main-dataset file for manual workflows.
MERGED_CSV = TON_IOT_RAW_DIR / "TON_IoT_Network_merged.csv"

# Auxiliary UNSW-NB15 official train/test split files.
UNSW_TRAIN_CSV = RAW_DATA_DIR / "UNSW_NB15_training-set.csv"
UNSW_TEST_CSV = RAW_DATA_DIR / "UNSW_NB15_testing-set.csv"
UNSW_MERGED_CSV = RAW_DATA_DIR / "UNSW_NB15.csv"
UNSW_OFFICIAL_TRAIN_ROWS = 175_341
UNSW_OFFICIAL_TEST_ROWS = 82_332
USE_UNSW_OFFICIAL_TEST = True

# Backward-compatible aliases used by current UNSW downloader/EDA scripts.
TRAIN_CSV = UNSW_TRAIN_CSV
TEST_CSV = UNSW_TEST_CSV
OFFICIAL_TRAIN_ROWS = UNSW_OFFICIAL_TRAIN_ROWS
OFFICIAL_TEST_ROWS = UNSW_OFFICIAL_TEST_ROWS
USE_OFFICIAL_TEST_AS_FINAL_TEST = USE_UNSW_OFFICIAL_TEST

# Backward-compatible aliases used by early scripts.
RAW_DATA = TON_IOT_NETWORK_FILE
AUX_DATA = None
PROCESSED_DATA = PROCESSED_DATA_DIR / "data_clean.csv"
FIGURE_DIR = OUTPUT_FIGURE_DIR
TABLE_DIR = OUTPUT_TABLE_DIR


# -----------------------------------------------------------------------------
# Data split ratios
# -----------------------------------------------------------------------------
# v2.11-final protocol for datasets without an official split:
# train 60%, val_select 15%, val_calib 10%, test 15%.
# For the auxiliary UNSW-NB15 benchmark, the official testing-set file is kept
# as the final held-out test set and the official training-set file can be split
# internally into train / val_select / val_calib using the normalized ratios
# below so the relative 60:15:10 budget is preserved without touching test.
TRAIN_RATIO = 0.60
VAL_SELECT_RATIO = 0.15
VAL_CALIB_RATIO = 0.10
TEST_RATIO = 0.15
OFFICIAL_TRAIN_SPLIT_TOTAL = TRAIN_RATIO + VAL_SELECT_RATIO + VAL_CALIB_RATIO
TRAIN_INTERNAL_RATIO = TRAIN_RATIO / OFFICIAL_TRAIN_SPLIT_TOTAL
VAL_SELECT_INTERNAL_RATIO = VAL_SELECT_RATIO / OFFICIAL_TRAIN_SPLIT_TOTAL
VAL_CALIB_INTERNAL_RATIO = VAL_CALIB_RATIO / OFFICIAL_TRAIN_SPLIT_TOTAL
RANDOM_STATE = 42


# -----------------------------------------------------------------------------
# Lightweight constraints
# -----------------------------------------------------------------------------
MAX_FEATURES = 40
# Single-thread CPU-only edge-oriented proxy latency target (ms/sample).
# This is a design target, not a real edge-device deployment guarantee.
MAX_LATENCY_MS = 10
MAX_MODEL_SIZE_MB = 5


# -----------------------------------------------------------------------------
# v3.1 single-thread CPU-only edge-oriented proxy latency protocol
# -----------------------------------------------------------------------------
INFERENCE_N_JOBS = 1  # all inference must run single-thread
LATENCY_REPETITIONS = 10  # minimum repeated measurements per candidate
LATENCY_DROP_WARMUP = True  # drop the first run as warm-up


# -----------------------------------------------------------------------------
# Feature selection (v3.1: type-aware hybrid redundancy filtering)
# -----------------------------------------------------------------------------
# v3.1 type-aware hybrid redundancy filtering
REDUNDANCY_TAU = 0.90  # default threshold for redundancy decision
REDUNDANCY_TAU_SWEEP = [0.85, 0.90, 0.95]  # sensitivity sweep
REDUNDANCY_METRIC_NUMERIC = "pearson"  # alternative: "spearman" for skewed
REDUNDANCY_METRIC_CATEGORICAL = "cramers_v"  # alternative: "theils_u" for asymmetric
REDUNDANCY_METRIC_MIXED = "correlation_ratio"  # numeric-categorical pairs

# Backward-compatible aliases (do not remove; legacy code may import)
CORR_THRESHOLD = REDUNDANCY_TAU
CORR_THRESHOLD_SWEEP = REDUNDANCY_TAU_SWEEP

K_CANDIDATES = [5, 10, 15, 20, 25, 30, 35, 40]
ALPHA = 0.60
ALPHA_SWEEP = [0.5, 0.6, 0.7]
SCORE_EPS = 1e-6


# -----------------------------------------------------------------------------
# LightGBM tuning
# -----------------------------------------------------------------------------
LGBM_PARAM_DIST = {
    "n_estimators": [100, 200, 300],
    "max_depth": [4, 6, 8],
    "learning_rate": [0.05, 0.1, 0.2],
    "num_leaves": [31, 63, 127],
    "class_weight": ["balanced"],
}
LGBM_N_ITER = 20
LGBM_CV = 3
LGBM_SCORING = "f1_macro"


# -----------------------------------------------------------------------------
# SHAP
# -----------------------------------------------------------------------------
SHAP_TRAIN_SAMPLE = 10000
SHAP_STABILITY_SEEDS = [42, 123, 456]
SHAP_INTERACTION_SAMPLE = 500


# -----------------------------------------------------------------------------
# Calibration
# -----------------------------------------------------------------------------
# v3.1 probability calibration protocol
CALIBRATION_CANDIDATES = ["platt", "isotonic"]
CALIBRATION_INTERNAL_FOLDS = 3  # OOF-ECE selection inside val_calib
CALIB_CV_FOLDS = 3


# -----------------------------------------------------------------------------
# Sample checks
# -----------------------------------------------------------------------------
MIN_ATTACK_SAMPLES = 50


# -----------------------------------------------------------------------------
# Cross-dataset evaluation
# -----------------------------------------------------------------------------
CROSS_DATASET_GAP_THRESHOLD = 0.05


# -----------------------------------------------------------------------------
# Label detection and binary label mapping
# -----------------------------------------------------------------------------
LABEL_COL = "label"
ATTACK_CAT_COL = "attack_cat"
TYPE_COL = "type"
ID_COL = "id"
TON_IOT_NON_FEATURE_COLS = ["src_ip", "dst_ip", LABEL_COL, TYPE_COL]
UNSW_NON_FEATURE_COLS = [ID_COL, ATTACK_CAT_COL, LABEL_COL]
TON_IOT_HIGH_CARDINALITY_COLS = [
    "dns_query",
    "ssl_subject",
    "ssl_issuer",
    "http_uri",
    "http_user_agent",
]
DATASET_NON_FEATURE_COLS = {
    "main": TON_IOT_NON_FEATURE_COLS,
    "ton_iot": TON_IOT_NON_FEATURE_COLS,
    "aux": UNSW_NON_FEATURE_COLS,
    "unsw": UNSW_NON_FEATURE_COLS,
    "unsw_nb15": UNSW_NON_FEATURE_COLS,
}
DATASET_HIGH_CARDINALITY_COLS = {
    "main": TON_IOT_HIGH_CARDINALITY_COLS,
    "ton_iot": TON_IOT_HIGH_CARDINALITY_COLS,
    "aux": [],
    "unsw": [],
    "unsw_nb15": [],
}

# Legacy/default only. Pipeline code must use DATASET_NON_FEATURE_COLS instead.
NON_FEATURE_COLS = UNSW_NON_FEATURE_COLS
LABEL_CANDIDATES = ["label", "type", "attack_cat", "category", "class", "attack"]
NORMAL_LABELS = ["normal", "benign", "0", 0]
ATTACK_LABEL_VALUE = 1
NORMAL_LABEL_VALUE = 0
BINARY_LABEL_MAPPING = {
    NORMAL_LABEL_VALUE: "Normal",
    ATTACK_LABEL_VALUE: "Attack",
}


# -----------------------------------------------------------------------------
# Edge-IIoTset label/column detection candidates
# -----------------------------------------------------------------------------
EDGE_LABEL_CANDIDATES = ["attack_label", "label", "class", "attack"]
EDGE_ATTACK_TYPE_CANDIDATES = ["attack_type", "category", "attack_cat"]


# -----------------------------------------------------------------------------
# Edge-IIoTset feature exclusion thresholds
# -----------------------------------------------------------------------------
HIGH_CARDINALITY_UNIQUE_RATIO = 0.5  # unique_values / total_rows
HIGH_CARDINALITY_UNIQUE_COUNT = 1000  # absolute unique value count
MIN_SAMPLES_PER_STRATUM = 10  # minimum samples per stratum for composite stratification


# -----------------------------------------------------------------------------
# Missing-like tokens (applied before type inference)
# -----------------------------------------------------------------------------
MISSING_LIKE_TOKENS = ["-", "", "NaN", "nan", "NAN", "null", "NULL", "Null", "None", "none", "?"]


# -----------------------------------------------------------------------------
# Forbidden column detection rules (segment-based, NOT simple substring)
# -----------------------------------------------------------------------------
# IP address: must match "ip" segment AND one of (src, dst, addr, host)
# MAC address: must match "mac" segment AND one of (src, dst, addr, hw)
# Timestamp: must match "timestamp" OR ("time" but NOT "time_delta"/"time_relative")
# Date: exact match "date" or ends with "_date"
# IDs: exact match "flow_id", "session_id", "record_id"
# Payload: must contain "payload" segment
# NOTE: "ip.proto", "tcp.time_delta", "frame.time_delta" are NOT forbidden
FORBIDDEN_COL_RULES = {
    "ip_address": {
        "description": "IP address fields",
        "rule": "column segments contain 'ip' AND any of ('src', 'dst', 'addr', 'host')",
        "examples_excluded": ["ip.src_host", "src_ip", "dst_ip", "ip.dst_host"],
        "examples_kept": ["ip.proto", "ip.ttl", "ip.len"],
    },
    "mac_address": {
        "description": "MAC / Ethernet address fields",
        "rule": "column segments contain 'mac' AND any of ('src', 'dst', 'addr', 'hw'), OR segments contain 'eth' AND any of ('src', 'dst')",
        "examples_excluded": ["arp.src.hw_mac", "eth.src", "eth.dst"],
        "examples_kept": [],
    },
    "timestamp": {
        "description": "Timestamp / capture time fields",
        "rule": "normalized name == 'timestamp' OR (contains 'time' AND NOT 'time_delta' AND NOT 'time_relative')",
        "examples_excluded": ["frame.time", "timestamp", "frame.time_epoch"],
        "examples_kept": ["tcp.time_delta", "frame.time_delta", "frame.time_relative"],
    },
    "date": {
        "description": "Date fields",
        "rule": "normalized name == 'date' OR ends with '_date'",
        "examples_excluded": ["date", "start_date"],
        "examples_kept": [],
    },
    "flow_session_record_id": {
        "description": "Flow / session / record identifiers",
        "rule": "exact match after normalization: flow_id, session_id, record_id",
        "examples_excluded": ["flow_id", "session_id", "record_id"],
        "examples_kept": [],
    },
    "payload": {
        "description": "Raw payload fields",
        "rule": "column segments contain 'payload'",
        "examples_excluded": ["tcp.payload", "http.file_data", "raw_payload"],
        "examples_kept": [],
    },
}


def ensure_dirs() -> None:
    """Create project directories required by the pipeline."""
    dirs = [
        RAW_DATA_DIR,
        TON_IOT_RAW_DIR,
        AUX_RAW_DATA_DIR,
        EDGE_RAW_DIR,
        PROCESSED_DATA_DIR,
        SPLIT_DIR,
        NOTEBOOK_DIR,
        SRC_DIR,
        OUTPUT_FIGURE_DIR,
        OUTPUT_TABLE_DIR,
        MODEL_DIR,
        PAPER_DIR,
    ]

    for directory in dirs:
        directory.mkdir(parents=True, exist_ok=True)
