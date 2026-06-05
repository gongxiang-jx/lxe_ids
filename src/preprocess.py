from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder

import config


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


MISSING_CATEGORY_TOKEN = "__MISSING__"


def _normalize_value(value: object) -> str:
    return str(value).strip().lower()


def load_raw_dataset(path: Path) -> pd.DataFrame:
    """Load a raw CSV dataset for preprocessing.

    Raises:
        FileNotFoundError: if the CSV path does not exist.
        ValueError: if pandas cannot parse the CSV.
    """
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset file not found: {path}")

    try:
        return pd.read_csv(path, low_memory=False)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"CSV file is empty: {path}") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"Failed to parse CSV file: {path}") from exc


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with leading/trailing whitespace removed from column names."""
    result = df.copy()
    result.columns = [str(column).strip() for column in result.columns]
    return result


def drop_duplicate_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop duplicate rows before any train/validation/test split."""
    before = len(df)
    result = df.drop_duplicates().reset_index(drop=True)
    return result, before - len(result)


def replace_infinite_with_nan(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Replace positive and negative infinity with NaN and return replacement count."""
    result = df.copy()
    infinite_count = 0
    numeric_cols = result.select_dtypes(include=[np.number]).columns
    for column in numeric_cols:
        values = pd.to_numeric(result[column], errors="coerce").to_numpy(dtype=float)
        infinite_count += int(np.isinf(values).sum())

    if infinite_count:
        result = result.replace([np.inf, -np.inf], np.nan)
    return result, infinite_count


def map_binary_labels(
    df: pd.DataFrame,
    label_col: str = "label",
    normal_labels: list | None = None,
) -> pd.DataFrame:
    """Map labels to binary values: Normal = 0, Attack = 1."""
    if label_col not in df.columns:
        raise KeyError(f"Label column not found: {label_col}")

    normal_values = normal_labels or [0, "0", "normal", "benign"]
    normal_set = {_normalize_value(value) for value in normal_values}

    result = df.copy()
    normalized_labels = result[label_col].map(_normalize_value)
    result[label_col] = normalized_labels.map(
        lambda value: config.NORMAL_LABEL_VALUE
        if value in normal_set
        else config.ATTACK_LABEL_VALUE
    ).astype(int)
    return result


def verify_label_category_consistency(
    df: pd.DataFrame,
    category_col: str,
    label_col: str = "label",
) -> None:
    """Verify category normality strictly matches binary label 0.

    For TON-IoT this checks ``type == normal`` against ``label == 0``.
    For UNSW-NB15 this checks ``attack_cat == Normal`` against ``label == 0``.
    """
    if category_col not in df.columns:
        raise KeyError(f"Category column not found: {category_col}")
    if label_col not in df.columns:
        raise KeyError(f"Label column not found: {label_col}")

    normal_set = {_normalize_value(value) for value in config.NORMAL_LABELS}
    category_is_normal = df[category_col].map(_normalize_value).isin(normal_set)
    label_is_normal = df[label_col] == config.NORMAL_LABEL_VALUE
    inconsistent_count = int((category_is_normal != label_is_normal).sum())
    if inconsistent_count:
        raise ValueError(
            f"{category_col}=normal and {label_col}=0 consistency check failed: "
            f"{inconsistent_count} inconsistent rows"
        )


def get_non_feature_cols(dataset: str) -> list[str]:
    """Return dataset-specific columns that must never enter model inputs."""
    key = dataset.strip().lower()
    try:
        return list(config.DATASET_NON_FEATURE_COLS[key])
    except KeyError as exc:
        valid = ", ".join(sorted(config.DATASET_NON_FEATURE_COLS))
        raise ValueError(f"Unsupported dataset '{dataset}'. Expected one of: {valid}") from exc


def identify_feature_columns(
    df: pd.DataFrame,
    dataset: str,
    exclude_high_cardinality: bool = True,
) -> list[str]:
    """Identify model input feature columns with leakage controls."""
    key = dataset.strip().lower()
    excluded = set(get_non_feature_cols(key))
    if exclude_high_cardinality:
        excluded.update(config.DATASET_HIGH_CARDINALITY_COLS.get(key, []))

    feature_cols = [column for column in df.columns if column not in excluded]
    leaked = sorted(set(feature_cols) & excluded)
    if leaked:
        raise AssertionError(f"Forbidden columns leaked into feature set: {leaked}")
    return feature_cols


def identify_categorical_columns(
    df: pd.DataFrame,
    feature_cols: list[str],
    max_unique_for_categorical: int = 50,
) -> list[str]:
    """Identify categorical input features among selected feature columns.

    Object, category, and bool columns are treated as categorical. Low-cardinality
    integer features are left numeric unless later experiments justify changing
    that policy.
    """
    del max_unique_for_categorical
    categorical_cols: list[str] = []
    for column in feature_cols:
        dtype = df[column].dtype
        if pd.api.types.is_object_dtype(dtype) or isinstance(dtype, pd.CategoricalDtype):
            categorical_cols.append(column)
        elif pd.api.types.is_bool_dtype(dtype):
            categorical_cols.append(column)
    return categorical_cols


def _fill_categorical_missing(df: pd.DataFrame, categorical_cols: list[str]) -> pd.DataFrame:
    result = df.copy()
    existing_cols = [column for column in categorical_cols if column in result.columns]
    for column in existing_cols:
        result[column] = result[column].astype("object").where(
            result[column].notna(),
            MISSING_CATEGORY_TOKEN,
        )
    return result


def encode_categorical_features(
    train_df: pd.DataFrame,
    other_dfs: list[pd.DataFrame],
    categorical_cols: list[str],
) -> tuple[pd.DataFrame, list[pd.DataFrame], dict]:
    """Ordinal-encode categorical columns without leakage.

    The encoder is fit on the training split only. The placeholder "-" is
    preserved as a legal protocol-specific category; only pandas NaN values are
    filled with ``__MISSING__`` before encoding.
    """
    encoded_train = _fill_categorical_missing(train_df, categorical_cols)
    encoded_others = [_fill_categorical_missing(df, categorical_cols) for df in other_dfs]
    existing_cols = [column for column in categorical_cols if column in encoded_train.columns]

    if not existing_cols:
        return encoded_train, encoded_others, {"encoder": None, "categorical_cols": []}

    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    encoded_train[existing_cols] = encoder.fit_transform(
        encoded_train[existing_cols].astype(str)
    )

    for df in encoded_others:
        df[existing_cols] = encoder.transform(df[existing_cols].astype(str))

    categories = {
        column: [str(value) for value in values]
        for column, values in zip(existing_cols, encoder.categories_)
    }
    return encoded_train, encoded_others, {
        "encoder": encoder,
        "categorical_cols": existing_cols,
        "categories": categories,
    }


def fit_numeric_imputer(train_df: pd.DataFrame, feature_cols: list[str]) -> pd.Series:
    """Fit median imputation values on training numeric feature columns only."""
    existing_cols = [column for column in feature_cols if column in train_df.columns]
    numeric_cols = train_df[existing_cols].select_dtypes(include=[np.number]).columns
    if len(numeric_cols) == 0:
        return pd.Series(dtype=float)

    medians = train_df[numeric_cols].median()
    medians = medians.fillna(0)
    return medians


def apply_numeric_imputer(df: pd.DataFrame, medians: pd.Series) -> pd.DataFrame:
    """Apply training-set medians to fill numeric NaN values in any split."""
    result = df.copy()
    for column, value in medians.items():
        if column in result.columns:
            result[column] = result[column].fillna(value)
    return result


def prepare_model_ready_splits(
    train_df: pd.DataFrame,
    val_select_df: pd.DataFrame,
    val_calib_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    categorical_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Create numeric model-ready splits using train-only preprocessing state."""
    selected_cols = feature_cols + [config.LABEL_COL]
    splits = {
        "train": train_df,
        "val_select": val_select_df,
        "val_calib": val_calib_df,
        "test": test_df,
    }
    for name, split_df in splits.items():
        missing_cols = [column for column in selected_cols if column not in split_df.columns]
        if missing_cols:
            raise KeyError(f"{name} split is missing required columns: {missing_cols}")

    train_model = train_df[selected_cols].copy()
    val_select_model = val_select_df[selected_cols].copy()
    val_calib_model = val_calib_df[selected_cols].copy()
    test_model = test_df[selected_cols].copy()

    categorical_cols = [column for column in categorical_cols if column in feature_cols]
    numeric_cols = [column for column in feature_cols if column not in categorical_cols]

    # Build v3.1 feature_type_registry from train-only data
    feature_type_registry: list[dict] = []
    for col in feature_cols:
        if col in train_model.columns:
            col_dtype = str(train_model[col].dtype)
            col_unique = int(train_model[col].nunique())
        else:
            col_dtype = "unknown"
            col_unique = 0
        final_type = "categorical" if col in categorical_cols else "numeric"
        feature_type_registry.append({
            "feature": col,
            "raw_dtype": col_dtype,
            "unique_count": col_unique,
            "final_type": final_type,
            "reason": f"classified as {final_type} via dtype-based detection",
            "semantic_hint": "",
            "human_review_required": False,
            "leakage_risk_note": "",
            "placeholder_dominated": False,
            "near_constant": col_unique <= 5,
        })

    encoded_train, encoded_others, encoder_info = encode_categorical_features(
        train_model,
        [val_select_model, val_calib_model, test_model],
        categorical_cols,
    )
    encoded_val_select, encoded_val_calib, encoded_test = encoded_others

    medians = fit_numeric_imputer(encoded_train, numeric_cols)
    ready_train = apply_numeric_imputer(encoded_train, medians)
    ready_val_select = apply_numeric_imputer(encoded_val_select, medians)
    ready_val_calib = apply_numeric_imputer(encoded_val_calib, medians)
    ready_test = apply_numeric_imputer(encoded_test, medians)

    for frame in [ready_train, ready_val_select, ready_val_calib, ready_test]:
        frame[config.LABEL_COL] = frame[config.LABEL_COL].astype(int)

    metadata = {
        "feature_type_registry_version": "v3.1",
        "feature_type_registry": feature_type_registry,
        "feature_columns": feature_cols,
        "categorical_columns": categorical_cols,
        "numeric_columns": numeric_cols,
        "numeric_medians": {column: float(value) for column, value in medians.items()},
        "categorical_encoder": {
            "type": "OrdinalEncoder",
            "handle_unknown": "use_encoded_value",
            "unknown_value": -1,
            "missing_token": MISSING_CATEGORY_TOKEN,
            "categories": encoder_info.get("categories", {}),
        },
        "placeholder_policy": "The '-' placeholder is preserved as a legal category.",
    }

    return ready_train, ready_val_select, ready_val_calib, ready_test, metadata


def validate_model_ready_split(
    name: str,
    df: pd.DataFrame,
    feature_cols: list[str],
    forbidden_cols: list[str] | set[str],
) -> None:
    """Validate a saved split can be consumed by later training stages."""
    forbidden_without_label = set(forbidden_cols) - {config.LABEL_COL}
    forbidden_present = sorted(forbidden_without_label & set(df.columns))
    if forbidden_present:
        raise AssertionError(f"{name}: forbidden columns present: {forbidden_present}")

    if config.LABEL_COL not in df.columns:
        raise AssertionError(f"{name}: missing label column")

    label_values = set(df[config.LABEL_COL].dropna().astype(int).unique().tolist())
    if not label_values.issubset({config.NORMAL_LABEL_VALUE, config.ATTACK_LABEL_VALUE}):
        raise AssertionError(f"{name}: label contains values outside 0/1: {label_values}")

    missing_features = [column for column in feature_cols if column not in df.columns]
    if missing_features:
        raise AssertionError(f"{name}: missing feature columns: {missing_features}")

    non_numeric = [
        column
        for column in feature_cols
        if not pd.api.types.is_numeric_dtype(df[column].dtype)
    ]
    if non_numeric:
        raise AssertionError(f"{name}: non-numeric feature columns remain: {non_numeric}")

    if df[feature_cols].isna().any().any():
        bad_cols = df[feature_cols].columns[df[feature_cols].isna().any()].tolist()
        raise AssertionError(f"{name}: NaN values remain in feature columns: {bad_cols}")

    values = df[feature_cols].to_numpy(dtype=float, copy=False)
    if np.isinf(values).any():
        raise AssertionError(f"{name}: infinite values remain in feature columns")

    if name in {"val_select", "val_calib", "test"}:
        if not check_sample_sufficiency(
            df,
            label_col=config.LABEL_COL,
            min_attack=config.MIN_ATTACK_SAMPLES,
        ):
            raise AssertionError(f"{name}: too few attack samples")


def save_model_ready_splits(
    dataset_key: str,
    train_df: pd.DataFrame,
    val_select_df: pd.DataFrame,
    val_calib_df: pd.DataFrame,
    test_df: pd.DataFrame,
    metadata: dict,
) -> dict[str, str]:
    """Save model-ready CSV splits and JSON preprocessing metadata."""
    config.SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    split_frames = {
        "train": train_df,
        "val_select": val_select_df,
        "val_calib": val_calib_df,
        "test": test_df,
    }

    saved_paths: dict[str, str] = {}
    for split_name, split_df in split_frames.items():
        path = config.SPLIT_DIR / f"{dataset_key}_{split_name}.csv"
        split_df.to_csv(path, index=False)
        saved_paths[split_name] = str(path)

    metadata_path = config.SPLIT_DIR / f"{dataset_key}_preprocess_metadata.json"
    metadata_to_save = dict(metadata)
    metadata_to_save["dataset_key"] = dataset_key
    metadata_to_save["saved_split_paths"] = saved_paths
    metadata_path.write_text(
        json.dumps(metadata_to_save, indent=2),
        encoding="utf-8",
    )
    saved_paths["metadata"] = str(metadata_path)

    print(f"Saved model-ready splits and metadata for dataset_key={dataset_key}")
    return saved_paths


def _stratify_series(df: pd.DataFrame, preferred_col: Optional[str]) -> pd.Series:
    if preferred_col and preferred_col in df.columns:
        return df[preferred_col]
    if config.LABEL_COL in df.columns:
        return df[config.LABEL_COL]
    raise KeyError("No valid stratification column found.")


def split_four_way(
    df: pd.DataFrame,
    stratify_col: str,
    train_ratio: float,
    val_select_ratio: float,
    val_calib_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create train / val_select / val_calib / test splits for TON-IoT."""
    ratio_sum = train_ratio + val_select_ratio + val_calib_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-8:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratio_sum}")

    train_val_df, test_df = train_test_split(
        df,
        test_size=test_ratio,
        random_state=seed,
        stratify=_stratify_series(df, stratify_col),
    )

    remaining_ratio = train_ratio + val_select_ratio + val_calib_ratio
    val_total_ratio = (val_select_ratio + val_calib_ratio) / remaining_ratio
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_total_ratio,
        random_state=seed,
        stratify=_stratify_series(train_val_df, stratify_col),
    )

    val_calib_relative = val_calib_ratio / (val_select_ratio + val_calib_ratio)
    val_select_df, val_calib_df = train_test_split(
        val_df,
        test_size=val_calib_relative,
        random_state=seed,
        stratify=_stratify_series(val_df, stratify_col),
    )

    splits = [
        train_df.reset_index(drop=True),
        val_select_df.reset_index(drop=True),
        val_calib_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    ]

    for name, split_df in zip(["train", "val_select", "val_calib", "test"], splits):
        summary = summarize_split(name, split_df, type_col=stratify_col)
        print(
            f"{name}: n={summary['n_rows']}, "
            f"normal={summary['normal_count']}, attack={summary['attack_count']}, "
            f"attack_ratio={summary['attack_ratio']:.4f}"
        )

    return tuple(splits)  # type: ignore[return-value]


def split_official_train_for_unsw(
    train_df: pd.DataFrame,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split official UNSW training set and preserve official test separately."""
    stratify_col = (
        config.ATTACK_CAT_COL
        if config.ATTACK_CAT_COL in train_df.columns
        else config.LABEL_COL
    )

    train_ratio = config.TRAIN_INTERNAL_RATIO
    val_select_ratio = config.VAL_SELECT_INTERNAL_RATIO
    val_calib_ratio = config.VAL_CALIB_INTERNAL_RATIO

    val_total_ratio = val_select_ratio + val_calib_ratio
    internal_train_df, val_df = train_test_split(
        train_df,
        test_size=val_total_ratio,
        random_state=seed,
        stratify=_stratify_series(train_df, stratify_col),
    )

    val_calib_relative = val_calib_ratio / (val_select_ratio + val_calib_ratio)
    val_select_df, val_calib_df = train_test_split(
        val_df,
        test_size=val_calib_relative,
        random_state=seed,
        stratify=_stratify_series(val_df, stratify_col),
    )

    return (
        internal_train_df.reset_index(drop=True),
        val_select_df.reset_index(drop=True),
        val_calib_df.reset_index(drop=True),
    )


def check_sample_sufficiency(
    df: pd.DataFrame,
    label_col: str = "label",
    min_attack: int = 50,
) -> bool:
    """Return True if the split contains at least ``min_attack`` attack samples."""
    if label_col not in df.columns:
        raise KeyError(f"Label column not found: {label_col}")

    attack_count = int((df[label_col] == config.ATTACK_LABEL_VALUE).sum())
    if attack_count < min_attack:
        print(
            f"[WARNING] Too few attack samples: {attack_count} < {min_attack} "
            f"for label column '{label_col}'."
        )
        return False
    return True


def summarize_split(
    name: str,
    df: pd.DataFrame,
    label_col: str = "label",
    type_col: str | None = "type",
) -> dict:
    """Summarize split size, binary label counts, and optional type distribution."""
    if label_col not in df.columns:
        raise KeyError(f"Label column not found: {label_col}")

    normal_count = int((df[label_col] == config.NORMAL_LABEL_VALUE).sum())
    attack_count = int((df[label_col] == config.ATTACK_LABEL_VALUE).sum())
    n_rows = int(len(df))
    summary = {
        "split": name,
        "n_rows": n_rows,
        "normal_count": normal_count,
        "attack_count": attack_count,
        "attack_ratio": (attack_count / n_rows) if n_rows else 0.0,
    }

    if type_col and type_col in df.columns:
        summary["type_distribution"] = json.dumps(
            {str(k): int(v) for k, v in df[type_col].value_counts().items()},
            sort_keys=True,
        )

    return summary


def _write_split_summary(
    path: Path,
    summaries: list[dict],
    *,
    dataset: str,
    duplicate_rows_removed: int,
    infinite_values_replaced: int,
    candidate_feature_count: int,
    model_input_feature_count: int,
    categorical_feature_count: int,
    feature_columns: list[str],
    split_paths: dict[str, str],
    extra_columns: dict | None = None,
) -> None:
    table = pd.DataFrame(summaries)
    table.insert(0, "dataset", dataset)
    table["duplicate_rows_removed"] = duplicate_rows_removed
    table["infinite_values_replaced"] = infinite_values_replaced
    table["candidate_feature_count"] = candidate_feature_count
    table["model_input_feature_count"] = model_input_feature_count
    table["categorical_feature_count"] = categorical_feature_count
    table["feature_columns"] = json.dumps(feature_columns)
    table["saved_split_path"] = table["split"].map(split_paths)

    if extra_columns:
        for column, value in extra_columns.items():
            table[column] = value

    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    print(f"Saved split summary: {path}")


def build_main_dataset_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build TON-IoT model-ready splits and write preprocessing summaries."""
    df = load_raw_dataset(config.TON_IOT_NETWORK_FILE)
    print(f"Loaded TON-IoT raw data: {df.shape}")
    df = normalize_column_names(df)
    df = map_binary_labels(df, label_col=config.LABEL_COL)
    verify_label_category_consistency(
        df,
        category_col=config.TYPE_COL,
        label_col=config.LABEL_COL,
    )
    print("Verified TON-IoT type/label consistency.")

    df, removed_count = drop_duplicate_rows(df)
    print(f"Removed duplicate rows before split: {removed_count}")

    df, infinite_count = replace_infinite_with_nan(df)
    print(f"Replaced infinite values with NaN: {infinite_count}")

    candidate_cols = identify_feature_columns(
        df,
        dataset="main",
        exclude_high_cardinality=False,
    )
    feature_cols = identify_feature_columns(
        df,
        dataset="main",
        exclude_high_cardinality=True,
    )
    categorical_cols = identify_categorical_columns(df, feature_cols)

    # v3.1: Semantic reclassification of pre-numericized categorical fields.
    # These int64 fields are genuinely categorical enums, not continuous numerics.
    _TON_IOT_SEMANTIC_CATEGORICAL_INTS = {
        "http_status_code",   # HTTP status code enum (200, 404, 500, ...)
        "dns_qclass",         # DNS query class
        "dns_qtype",          # DNS query type (A, MX, ...)
        "dns_rcode",          # DNS response code
    }
    for col in _TON_IOT_SEMANTIC_CATEGORICAL_INTS:
        if col in feature_cols and col not in categorical_cols:
            categorical_cols.append(col)

    forbidden_cols = set(config.TON_IOT_NON_FEATURE_COLS) | set(
        config.TON_IOT_HIGH_CARDINALITY_COLS
    )

    train_raw, val_select_raw, val_calib_raw, test_raw = split_four_way(
        df,
        stratify_col=config.TYPE_COL if config.TYPE_COL in df.columns else config.LABEL_COL,
        train_ratio=config.TRAIN_RATIO,
        val_select_ratio=config.VAL_SELECT_RATIO,
        val_calib_ratio=config.VAL_CALIB_RATIO,
        test_ratio=config.TEST_RATIO,
        seed=config.RANDOM_STATE,
    )

    (
        train_ready,
        val_select_ready,
        val_calib_ready,
        test_ready,
        metadata,
    ) = prepare_model_ready_splits(
        train_raw,
        val_select_raw,
        val_calib_raw,
        test_raw,
        feature_cols,
        categorical_cols,
    )
    metadata.update(
        {
            "dataset": config.MAIN_DATASET_NAME,
            "raw_file": str(config.TON_IOT_NETWORK_FILE),
            "duplicate_rows_removed": removed_count,
            "infinite_values_replaced": infinite_count,
            "candidate_feature_count": len(candidate_cols),
            "model_input_feature_count": len(feature_cols),
        }
    )

    for name, split_df in [
        ("train", train_ready),
        ("val_select", val_select_ready),
        ("val_calib", val_calib_ready),
        ("test", test_ready),
    ]:
        validate_model_ready_split(name, split_df, feature_cols, forbidden_cols)

    split_paths = save_model_ready_splits(
        "main",
        train_ready,
        val_select_ready,
        val_calib_ready,
        test_ready,
        metadata,
    )

    summaries = [
        summarize_split("train", train_raw, type_col=config.TYPE_COL),
        summarize_split("val_select", val_select_raw, type_col=config.TYPE_COL),
        summarize_split("val_calib", val_calib_raw, type_col=config.TYPE_COL),
        summarize_split("test", test_raw, type_col=config.TYPE_COL),
    ]
    _write_split_summary(
        config.OUTPUT_TABLE_DIR / "preprocess_split_summary_main.csv",
        summaries,
        dataset=config.MAIN_DATASET_NAME,
        duplicate_rows_removed=removed_count,
        infinite_values_replaced=infinite_count,
        candidate_feature_count=len(candidate_cols),
        model_input_feature_count=len(feature_cols),
        categorical_feature_count=len(categorical_cols),
        feature_columns=feature_cols,
        split_paths=split_paths,
    )

    print(f"Candidate features after excluding IPs and labels: {len(candidate_cols)}")
    print(f"Model input features after high-cardinality exclusion: {len(feature_cols)}")
    print(f"Categorical model input features: {len(categorical_cols)}")

    return train_ready, val_select_ready, val_calib_ready, test_ready


def build_aux_dataset_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build UNSW-NB15 auxiliary model-ready splits and summary."""
    train_source = normalize_column_names(load_raw_dataset(config.UNSW_TRAIN_CSV))
    test_raw = normalize_column_names(load_raw_dataset(config.UNSW_TEST_CSV))
    train_source = map_binary_labels(train_source, label_col=config.LABEL_COL)
    test_raw = map_binary_labels(test_raw, label_col=config.LABEL_COL)

    verify_label_category_consistency(
        train_source,
        category_col=config.ATTACK_CAT_COL,
        label_col=config.LABEL_COL,
    )
    verify_label_category_consistency(
        test_raw,
        category_col=config.ATTACK_CAT_COL,
        label_col=config.LABEL_COL,
    )
    print("Verified UNSW-NB15 attack_cat/label consistency.")

    train_source, duplicate_train = drop_duplicate_rows(train_source)
    test_raw, duplicate_test = drop_duplicate_rows(test_raw)
    duplicate_total = duplicate_train + duplicate_test
    print(f"Removed duplicate rows from official train: {duplicate_train}")
    print(f"Removed duplicate rows from official test: {duplicate_test}")

    train_source, infinite_train = replace_infinite_with_nan(train_source)
    test_raw, infinite_test = replace_infinite_with_nan(test_raw)
    infinite_total = infinite_train + infinite_test
    print(f"Replaced infinite values with NaN: {infinite_total}")

    train_raw, val_select_raw, val_calib_raw = split_official_train_for_unsw(
        train_source,
        seed=config.RANDOM_STATE,
    )
    test_raw = test_raw.reset_index(drop=True)

    feature_cols = identify_feature_columns(train_source, dataset="aux")
    categorical_cols = identify_categorical_columns(train_source, feature_cols)
    forbidden_cols = set(config.UNSW_NON_FEATURE_COLS)

    (
        train_ready,
        val_select_ready,
        val_calib_ready,
        test_ready,
        metadata,
    ) = prepare_model_ready_splits(
        train_raw,
        val_select_raw,
        val_calib_raw,
        test_raw,
        feature_cols,
        categorical_cols,
    )
    metadata.update(
        {
            "dataset": config.AUX_DATASET_NAME,
            "raw_train_file": str(config.UNSW_TRAIN_CSV),
            "raw_test_file": str(config.UNSW_TEST_CSV),
            "official_test_preserved": True,
            "duplicate_rows_removed_train": duplicate_train,
            "duplicate_rows_removed_test": duplicate_test,
            "duplicate_rows_removed_total": duplicate_total,
            "infinite_values_replaced": infinite_total,
            "original_feature_count": len(feature_cols),
            "model_input_feature_count": len(feature_cols),
        }
    )

    for name, split_df in [
        ("train", train_ready),
        ("val_select", val_select_ready),
        ("val_calib", val_calib_ready),
        ("test", test_ready),
    ]:
        validate_model_ready_split(name, split_df, feature_cols, forbidden_cols)

    split_paths = save_model_ready_splits(
        "aux",
        train_ready,
        val_select_ready,
        val_calib_ready,
        test_ready,
        metadata,
    )

    summaries = [
        summarize_split("train", train_raw, type_col=config.ATTACK_CAT_COL),
        summarize_split("val_select", val_select_raw, type_col=config.ATTACK_CAT_COL),
        summarize_split("val_calib", val_calib_raw, type_col=config.ATTACK_CAT_COL),
        summarize_split("test", test_raw, type_col=config.ATTACK_CAT_COL),
    ]
    _write_split_summary(
        config.OUTPUT_TABLE_DIR / "preprocess_split_summary_aux.csv",
        summaries,
        dataset=config.AUX_DATASET_NAME,
        duplicate_rows_removed=duplicate_total,
        infinite_values_replaced=infinite_total,
        candidate_feature_count=len(feature_cols),
        model_input_feature_count=len(feature_cols),
        categorical_feature_count=len(categorical_cols),
        feature_columns=feature_cols,
        split_paths=split_paths,
        extra_columns={
            "duplicate_rows_removed_train": duplicate_train,
            "duplicate_rows_removed_test": duplicate_test,
            "duplicate_rows_removed_total": duplicate_total,
            "official_test_preserved": True,
            "original_feature_count": len(feature_cols),
        },
    )

    return train_ready, val_select_ready, val_calib_ready, test_ready


# =============================================================================
# Edge-IIoTset label detection and binary mapping
# =============================================================================


def detect_edge_label_column(
    normalized_columns: list[str],
    original_to_normalized: dict[str, str] | None = None,
) -> tuple[str, str | None]:
    """Detect the label column for Edge-IIoTset from normalized column names.

    Iterates ``EDGE_LABEL_CANDIDATES`` in order; first match wins.

    Parameters
    ----------
    normalized_columns : list[str]
        List of column names after normalization.
    original_to_normalized : dict[str, str] | None
        Mapping from original column names to normalized names. If provided,
        the original name corresponding to the detected column is returned.

    Returns
    -------
    tuple[str, str | None]
        (normalized label column name, original column name or None if mapping not provided)

    Raises
    ------
    ValueError
        If no column matches any candidate in ``EDGE_LABEL_CANDIDATES``.
    """
    normalized_set = set(normalized_columns)
    for candidate in config.EDGE_LABEL_CANDIDATES:
        if candidate in normalized_set:
            original_name = None
            if original_to_normalized is not None:
                # Reverse lookup: find original name that maps to this candidate
                for orig, norm in original_to_normalized.items():
                    if norm == candidate:
                        original_name = orig
                        break
            return candidate, original_name

    raise ValueError(
        f"Cannot auto-detect label column for Edge-IIoTset. "
        f"None of the expected candidates {config.EDGE_LABEL_CANDIDATES} "
        f"were found in the normalized column names: {normalized_columns}. "
        f"Please configure the label column name manually."
    )


def detect_edge_attack_type_column(
    normalized_columns: list[str],
    original_to_normalized: dict[str, str] | None = None,
) -> tuple[str | None, str | None]:
    """Detect the attack type column for Edge-IIoTset from normalized column names.

    Iterates ``EDGE_ATTACK_TYPE_CANDIDATES`` in order; first match wins.
    Returns None if no match (degraded mode, non-fatal).

    Parameters
    ----------
    normalized_columns : list[str]
        List of column names after normalization.
    original_to_normalized : dict[str, str] | None
        Mapping from original column names to normalized names.

    Returns
    -------
    tuple[str | None, str | None]
        (normalized attack_type column name or None, original column name or None)
    """
    normalized_set = set(normalized_columns)
    for candidate in config.EDGE_ATTACK_TYPE_CANDIDATES:
        if candidate in normalized_set:
            original_name = None
            if original_to_normalized is not None:
                for orig, norm in original_to_normalized.items():
                    if norm == candidate:
                        original_name = orig
                        break
            return candidate, original_name

    return None, None


def map_edge_binary_labels(
    df: pd.DataFrame,
    label_col: str,
    attack_type_col: str | None = None,
) -> pd.DataFrame:
    """Map Edge-IIoTset labels to binary 0/1 and produce a standardized 'label' column.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame containing the label column.
    label_col : str
        Name of the detected label column (normalized).
    attack_type_col : str | None
        Name of the detected attack type column (normalized), or None.

    Returns
    -------
    pd.DataFrame
        DataFrame with the original label column replaced by a standardized
        ``"label"`` column containing only int 0 (normal) and 1 (attack).

    Raises
    ------
    ValueError
        If label column contains integer 0/1 values but semantics cannot be
        confirmed (no attack_type column available for cross-reference).
    """
    if label_col not in df.columns:
        raise KeyError(f"Label column not found: {label_col}")

    result = df.copy()
    label_values = result[label_col]

    # Determine if label column contains integer 0/1 values
    # Only treat as numeric binary if the column's actual dtype is numeric
    # (not object/string that happens to contain "0"/"1" strings)
    is_numeric_binary = False
    if pd.api.types.is_numeric_dtype(label_values.dtype):
        try:
            numeric_vals = pd.to_numeric(label_values, errors="coerce")
            non_nan_vals = numeric_vals.dropna()
            unique_numeric = non_nan_vals.unique()
            if len(non_nan_vals) > 0 and len(non_nan_vals) == len(label_values) and set(unique_numeric).issubset({0, 1, 0.0, 1.0}):
                is_numeric_binary = True
        except (TypeError, ValueError):
            pass

    if is_numeric_binary:
        # Integer 0/1 case: need to confirm semantics
        if attack_type_col is not None and attack_type_col in result.columns:
            # Cross-reference: rows where attack_type normalizes to "normal"/"benign"
            # should have label=0
            normal_labels_set = {"normal", "benign"}
            attack_type_normalized = result[attack_type_col].map(_normalize_value)
            is_normal_by_type = attack_type_normalized.isin(normal_labels_set)
            label_numeric = pd.to_numeric(label_values, errors="coerce").astype(int)
            is_normal_by_label = label_numeric == 0

            # Check consistency
            inconsistent = (is_normal_by_type != is_normal_by_label).sum()
            if inconsistent > 0:
                raise ValueError(
                    f"Label column '{label_col}' contains 0/1 values but "
                    f"{inconsistent} rows are inconsistent with attack_type column "
                    f"'{attack_type_col}' (rows where attack_type is 'normal'/'benign' "
                    f"should have label=0)."
                )
            # Semantics confirmed
            mapped = label_numeric
        else:
            # No attack_type column to cross-reference
            raise ValueError(
                f"Label column '{label_col}' contains integer 0/1 values but "
                f"semantics cannot be verified without an attack_type column. "
                f"Cannot confirm whether 0 means 'normal' or 'attack'. "
                f"Please provide an attack_type column or configure label semantics manually."
            )
    else:
        # String label case: map based on value
        normal_string_values = {"normal", "benign", "0"}
        mapped = label_values.map(
            lambda v: config.NORMAL_LABEL_VALUE
            if _normalize_value(v) in normal_string_values
            else config.ATTACK_LABEL_VALUE
        ).astype(int)

    # Replace original label column with standardized "label" column
    if label_col != config.LABEL_COL:
        result = result.drop(columns=[label_col])
    result[config.LABEL_COL] = mapped.astype(int)

    return result


# =============================================================================
# Edge-IIoTset forbidden column and high-cardinality detection
# =============================================================================


def is_forbidden_column(original_name: str, normalized_name: str) -> tuple[bool, str]:
    """Check if a column is forbidden based on segment-based pattern matching.

    Splits both original_name and normalized_name on '.' and '_' to extract
    segments, then applies ``FORBIDDEN_COL_RULES`` from config.

    Parameters
    ----------
    original_name : str
        The original column name before normalization.
    normalized_name : str
        The column name after normalization.

    Returns
    -------
    tuple[bool, str]
        (is_forbidden, reason) where reason is empty string if not forbidden.
    """
    # Extract segments from both names (split on '.' and '_')
    def _get_segments(name: str) -> set[str]:
        # Split on '.' first, then split each part on '_'
        parts = name.lower().split(".")
        segments: set[str] = set()
        for part in parts:
            for sub in part.split("_"):
                if sub:
                    segments.add(sub)
        return segments

    orig_segments = _get_segments(original_name)
    norm_segments = _get_segments(normalized_name)
    all_segments = orig_segments | norm_segments

    # Also keep the full normalized name for exact-match rules
    norm_lower = normalized_name.lower()

    # --- IP address rule ---
    # segments contain 'ip' AND any of ('src', 'dst', 'addr', 'host')
    if "ip" in all_segments:
        ip_indicators = {"src", "dst", "addr", "host"}
        if all_segments & ip_indicators:
            return True, "IP address field (segment match: 'ip' + one of src/dst/addr/host)"

    # --- MAC address rule ---
    # segments contain 'mac' AND any of ('src', 'dst', 'addr', 'hw')
    # OR segments contain 'eth' AND any of ('src', 'dst') — Ethernet MAC fields
    if "mac" in all_segments:
        mac_indicators = {"src", "dst", "addr", "hw"}
        if all_segments & mac_indicators:
            return True, "MAC address field (segment match: 'mac' + one of src/dst/addr/hw)"
    if "eth" in all_segments:
        eth_indicators = {"src", "dst"}
        if all_segments & eth_indicators:
            return True, "MAC/Ethernet address field (segment match: 'eth' + one of src/dst)"

    # --- Timestamp rule ---
    # normalized == 'timestamp' OR (contains 'time' AND NOT 'time_delta' AND NOT 'time_relative')
    if norm_lower == "timestamp":
        return True, "Timestamp field (exact match: 'timestamp')"
    if "time" in all_segments:
        # Check whitelisted compound forms: time_delta, time_relative
        # These are NOT forbidden
        if "time_delta" in norm_lower or "time_delta" in original_name.lower():
            pass  # whitelisted
        elif "time_relative" in norm_lower or "time_relative" in original_name.lower():
            pass  # whitelisted
        else:
            return True, "Timestamp field (segment contains 'time', not whitelisted)"

    # --- Date rule ---
    # normalized == 'date' OR ends with '_date'
    if norm_lower == "date":
        return True, "Date field (exact match: 'date')"
    if norm_lower.endswith("_date"):
        return True, "Date field (ends with '_date')"

    # --- Flow/Session/Record IDs rule ---
    # exact match after normalization: flow_id, session_id, record_id
    id_exact_matches = {"flow_id", "session_id", "record_id"}
    if norm_lower in id_exact_matches:
        return True, f"Identifier field (exact match: '{norm_lower}')"

    # --- Payload rule ---
    # segments contain 'payload'
    if "payload" in all_segments:
        return True, "Payload field (segment contains 'payload')"

    # --- ARP IPv4/IPv6 address fields ---
    # arp.src.proto_ipv4, arp.dst.proto_ipv4 contain IP addresses
    if ("arp" in all_segments and
            all_segments & {"src", "dst"} and
            all_segments & {"proto_ipv4", "proto_ipv6", "ipv4", "ipv6"}):
        return True, "ARP protocol IPv4/IPv6 address field"

    # --- Port fields (v3.1: removed — leakage-prone topology identifiers) ---
    # tcp.srcport, tcp.dstport, udp.port are removed.
    if all_segments & {"srcport", "dstport"}:
        return True, "Port field (segment contains srcport/dstport) — leakage-prone"
    if "udp" in all_segments and "port" in all_segments:
        return True, "UDP port field — leakage-prone"

    # --- ICMP transmit timestamp ---
    if "icmp" in all_segments and "transmit_timestamp" in norm_lower:
        return True, "ICMP transmit timestamp field"

    # --- HTTP file_data / URI fields ---
    # file_data may split into {file, data} — check norm_lower directly
    if "http" in all_segments and (
        "file_data" in norm_lower
        or "full_uri" in all_segments
        or "uri" in all_segments
    ):
        return True, "HTTP raw data / URI field"
    if "http" in all_segments and "query" in all_segments:
        return True, "HTTP URI query field"

    # --- MQTT raw msg (exact match, not msg_decoded_as or msgtype) ---
    if ("mqtt" in all_segments and "msg" in all_segments
            and "decoded_as" not in norm_lower
            and "msgtype" not in norm_lower):
        return True, "MQTT raw message payload field"

    # --- Generic URI / URL patterns ---
    if all_segments & {"uri", "url"}:
        return True, "URI/URL field"

    # --- DNS query name — leakage-prone identifier ---
    # dns.qry.name contains encoded domain names that may carry
    # environment-specific naming patterns, experiment topology, or
    # attack-script signatures. dns.qry.name.len (length) is kept.
    if ("dns" in all_segments and "name" in all_segments
            and "len" not in all_segments):
        return True, "DNS query name — leakage-prone identifier"

    return False, ""


def identify_high_cardinality_columns(
    df: pd.DataFrame,
    categorical_cols: list[str],
) -> list[dict]:
    """Identify high-cardinality categorical columns that should be excluded.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame to analyze.
    categorical_cols : list[str]
        List of categorical column names to check.

    Returns
    -------
    list[dict]
        List of dicts with keys: column, reason, category, unique_ratio, unique_count.
    """
    total_rows = len(df)
    if total_rows == 0:
        return []

    high_cardinality: list[dict] = []
    for col in categorical_cols:
        if col not in df.columns:
            continue
        unique_count = int(df[col].nunique())
        unique_ratio = unique_count / total_rows

        if (
            unique_ratio > config.HIGH_CARDINALITY_UNIQUE_RATIO
            or unique_count > config.HIGH_CARDINALITY_UNIQUE_COUNT
        ):
            reason_parts = []
            if unique_ratio > config.HIGH_CARDINALITY_UNIQUE_RATIO:
                reason_parts.append(
                    f"unique_ratio={unique_ratio:.4f} > {config.HIGH_CARDINALITY_UNIQUE_RATIO}"
                )
            if unique_count > config.HIGH_CARDINALITY_UNIQUE_COUNT:
                reason_parts.append(
                    f"unique_count={unique_count} > {config.HIGH_CARDINALITY_UNIQUE_COUNT}"
                )
            high_cardinality.append({
                "column": col,
                "reason": f"High cardinality: {'; '.join(reason_parts)}",
                "category": "high_cardinality",
                "unique_ratio": unique_ratio,
                "unique_count": unique_count,
            })

    return high_cardinality


def identify_edge_feature_columns(
    df: pd.DataFrame,
    label_col: str,
    attack_type_col: str | None,
    original_to_normalized: dict[str, str],
) -> tuple[list[str], list[dict]]:
    """Identify feature columns for Edge-IIoTset, excluding forbidden and high-cardinality.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with normalized column names.
    label_col : str
        Detected label column name (normalized).
    attack_type_col : str | None
        Detected attack type column name (normalized), or None.
    original_to_normalized : dict[str, str]
        Mapping from original column names to normalized names.

    Returns
    -------
    tuple[list[str], list[dict]]
        (final_feature_columns, excluded_columns) where excluded_columns is a
        list of dicts with keys: column, normalized, reason, category.
    """
    # Build reverse mapping: normalized -> original
    normalized_to_original: dict[str, str] = {}
    for orig, norm in original_to_normalized.items():
        normalized_to_original[norm] = orig

    excluded: list[dict] = []
    candidate_cols: list[str] = []

    for col in df.columns:
        original_name = normalized_to_original.get(col, col)

        # Exclude label column
        if col == label_col:
            excluded.append({
                "column": col,
                "normalized": col,
                "reason": "Label column",
                "category": "label",
            })
            continue

        # Exclude attack_type column
        if attack_type_col is not None and col == attack_type_col:
            excluded.append({
                "column": col,
                "normalized": col,
                "reason": "Attack type column",
                "category": "attack_type",
            })
            continue

        # Check forbidden column rules
        is_forbidden, reason = is_forbidden_column(original_name, col)
        if is_forbidden:
            excluded.append({
                "column": col,
                "normalized": col,
                "reason": reason,
                "category": "forbidden",
            })
            continue

        candidate_cols.append(col)

    # Identify categorical columns among candidates for high-cardinality check
    categorical_candidates = identify_categorical_columns(df, candidate_cols)

    # Check high-cardinality
    high_card_results = identify_high_cardinality_columns(df, categorical_candidates)
    high_card_names = set()
    for entry in high_card_results:
        high_card_names.add(entry["column"])
        excluded.append({
            "column": entry["column"],
            "normalized": entry["column"],
            "reason": entry["reason"],
            "category": "high_cardinality",
        })

    # Final feature columns: candidates minus high-cardinality
    final_feature_cols = [col for col in candidate_cols if col not in high_card_names]

    return final_feature_cols, excluded


def replace_missing_like_tokens(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Replace missing-like tokens with NaN in object/string columns.

    Scans all object-dtype columns for values matching ``MISSING_LIKE_TOKENS``
    from config (after stripping whitespace). Matched values are replaced with
    ``np.nan``. Numeric columns are not touched.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame (modified copy is returned).

    Returns
    -------
    tuple[pd.DataFrame, dict[str, int]]
        - DataFrame with missing-like tokens replaced by NaN
        - Dict mapping column name to count of replacements in that column
    """
    import numpy as np

    result = df.copy()
    replacement_counts: dict[str, int] = {}

    # Build set of missing-like tokens (stripped, for comparison)
    token_set = set(config.MISSING_LIKE_TOKENS)

    for col in result.columns:
        # Only process object/string columns
        if result[col].dtype != object:
            continue

        # Identify cells that match a missing-like token after stripping
        mask = result[col].map(
            lambda v: isinstance(v, str) and v.strip() in token_set,
            na_action="ignore",
        )
        count = int(mask.sum())
        if count > 0:
            result.loc[mask, col] = np.nan
            replacement_counts[col] = count

    return result, replacement_counts


def infer_numeric_columns(
    df: pd.DataFrame,
    feature_cols: list[str],
    threshold: float = 0.90,
) -> tuple[list[str], list[str], list[dict]]:
    """Infer which feature columns are numeric vs categorical.

    For each column, attempts ``pd.to_numeric(errors="coerce")`` and checks
    what fraction of non-NaN values convert successfully. If the fraction
    meets or exceeds ``threshold``, the column is classified as numeric.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame (should have missing-like tokens already replaced with NaN).
    feature_cols : list[str]
        List of feature column names to classify.
    threshold : float
        Minimum fraction of successfully converted non-NaN values to classify
        a column as numeric. Default 0.90.

    Returns
    -------
    tuple[list[str], list[str], list[dict]]
        - numeric_cols: columns classified as numeric
        - categorical_cols: columns classified as categorical
        - metadata: list of dicts with per-column inference details
    """
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    metadata: list[dict] = []

    for col in feature_cols:
        if col not in df.columns:
            categorical_cols.append(col)
            metadata.append({
                "column": col,
                "non_missing_count": 0,
                "converted_count": 0,
                "conversion_ratio": 0.0,
                "inferred_type": "categorical",
                "reason": "column not found in DataFrame",
            })
            continue

        series = df[col]
        non_missing = series.dropna()
        non_missing_count = len(non_missing)

        if non_missing_count == 0:
            # All NaN or empty column → default to categorical
            categorical_cols.append(col)
            metadata.append({
                "column": col,
                "non_missing_count": 0,
                "converted_count": 0,
                "conversion_ratio": 0.0,
                "inferred_type": "categorical",
                "reason": "all values are NaN or column is empty",
            })
            continue

        # Attempt numeric conversion
        converted = pd.to_numeric(non_missing, errors="coerce")
        converted_count = int(converted.notna().sum())
        conversion_ratio = converted_count / non_missing_count

        if conversion_ratio >= threshold:
            numeric_cols.append(col)
            inferred_type = "numeric"
            reason = f"conversion_ratio={conversion_ratio:.4f} >= {threshold}"
        else:
            categorical_cols.append(col)
            inferred_type = "categorical"
            reason = f"conversion_ratio={conversion_ratio:.4f} < {threshold}"

        metadata.append({
            "column": col,
            "non_missing_count": non_missing_count,
            "converted_count": converted_count,
            "conversion_ratio": round(conversion_ratio, 4),
            "inferred_type": inferred_type,
            "reason": reason,
        })

    return numeric_cols, categorical_cols, metadata


# =============================================================================
# Edge-IIoTset train-only numeric imputer
# =============================================================================


def fit_edge_numeric_imputer(
    train_df: pd.DataFrame,
    numeric_cols: list[str],
) -> dict[str, float]:
    """Fit median imputer on edge training split numeric columns only.

    Parameters
    ----------
    train_df : pd.DataFrame
        Training split DataFrame.
    numeric_cols : list[str]
        List of numeric feature column names.

    Returns
    -------
    dict[str, float]
        Mapping from column name to fitted median value.
        If a column is all-NaN, its median defaults to 0.0.
    """
    medians: dict[str, float] = {}
    existing_cols = [col for col in numeric_cols if col in train_df.columns]

    for col in existing_cols:
        values = pd.to_numeric(train_df[col], errors="coerce").dropna()
        if len(values) == 0:
            print(f"[WARNING] Column '{col}' is all-NaN; median set to 0.0.")
            medians[col] = 0.0
        else:
            medians[col] = float(values.median())

    return medians


def apply_edge_numeric_imputer(
    df: pd.DataFrame,
    medians: dict[str, float],
) -> pd.DataFrame:
    """Apply fitted medians to fill NaN in numeric columns.

    Parameters
    ----------
    df : pd.DataFrame
        Any split DataFrame.
    medians : dict[str, float]
        Output from fit_edge_numeric_imputer().

    Returns
    -------
    pd.DataFrame
        Copy of df with NaN in numeric columns filled by corresponding medians.
    """
    result = df.copy()
    for col, value in medians.items():
        if col in result.columns:
            result[col] = result[col].fillna(value)
    return result


# =============================================================================
# Edge-IIoTset train-only categorical encoder
# =============================================================================


def fit_edge_categorical_encoder(
    train_df: pd.DataFrame,
    categorical_cols: list[str],
) -> tuple[OrdinalEncoder, list[str]]:
    """Fit OrdinalEncoder on edge training split categorical columns only.

    Before fitting, NaN values in categorical columns are filled with
    the "__MISSING__" token.

    Parameters
    ----------
    train_df : pd.DataFrame
        Training split DataFrame.
    categorical_cols : list[str]
        List of categorical feature column names.

    Returns
    -------
    tuple[OrdinalEncoder, list[str]]
        - Fitted OrdinalEncoder instance
        - List of actual categorical columns used (subset that exists in train_df)
    """
    actual_cols = [col for col in categorical_cols if col in train_df.columns]

    if not actual_cols:
        encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )
        return encoder, []

    df_copy = train_df[actual_cols].copy()
    for col in actual_cols:
        df_copy[col] = df_copy[col].astype("object")
        df_copy[col] = df_copy[col].where(
            df_copy[col].notna(), other=MISSING_CATEGORY_TOKEN
        )
        df_copy[col] = df_copy[col].astype(str)

    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1,
    )
    encoder.fit(df_copy[actual_cols])

    return encoder, actual_cols


def apply_edge_categorical_encoder(
    df: pd.DataFrame,
    encoder: OrdinalEncoder,
    categorical_cols: list[str],
) -> pd.DataFrame:
    """Apply fitted OrdinalEncoder to categorical columns.

    Before encoding, NaN values are filled with "__MISSING__" token.
    Unseen categories in val/test get encoded as -1.

    Parameters
    ----------
    df : pd.DataFrame
        Any split DataFrame.
    encoder : OrdinalEncoder
        Fitted encoder from fit_edge_categorical_encoder().
    categorical_cols : list[str]
        Categorical columns to encode, normally the fit-time actual categorical
        columns.

    Returns
    -------
    pd.DataFrame
        Copy of df with categorical columns encoded as ordinal integers.
    """
    result = df.copy()
    existing_cols = [col for col in categorical_cols if col in result.columns]

    if not existing_cols:
        return result

    for col in existing_cols:
        result[col] = result[col].astype("object")
        result[col] = result[col].where(
            result[col].notna(), other=MISSING_CATEGORY_TOKEN
        )
        result[col] = result[col].astype(str)

    result[existing_cols] = encoder.transform(result[existing_cols])

    return result


# ---------------------------------------------------------------------------
# v3.1 Semantic feature type classification for Edge-IIoTset
# ---------------------------------------------------------------------------
# Edge-IIoTset ML CSV is pre-numericized. These rules classify features by
# protocol semantics, not pd.to_numeric conversion rate. Order: semantic
# lookup first, then conversion-rate fallback.

EDGE_SEMANTIC_CATEGORICAL: set[str] = {
    # HTTP — methods, versions, status codes, referrer are categorical by nature
    "http.request.method",
    "http.referer",
    "http.request.version",
    "http.response",
    "http.tls_port",
    # DNS — query types, retransmission flags are categorical
    "dns.qry.type",
    "dns.retransmission",
    "dns.retransmit_request",
    "dns.retransmit_request_in",
    # MQTT — flags, message types, protocol names, versions, topics are categorical
    "mqtt.conack.flags",
    "mqtt.conflag.cleansess",
    "mqtt.conflags",
    "mqtt.hdrflags",
    "mqtt.msg_decoded_as",
    "mqtt.msgtype",
    "mqtt.protoname",
    "mqtt.topic",
    "mqtt.ver",
    # TCP connection flags — binary indicators
    "tcp.connection.fin",
    "tcp.connection.rst",
    "tcp.connection.syn",
    "tcp.connection.synack",
    "tcp.flags",
    "tcp.flags.ack",
    # ARP opcode — enum (1=REQUEST, 2=REPLY)
    "arp.opcode",
    # ICMP unused — near-constant field
    "icmp.unused",
    # Modbus unit ID — pre-encoded categorical
    "mbtcp.unit_id",
}

# Protocol fields that are numeric measurements (length, size, count,
# time delta, sequence/ack number, checksum, stream/transaction ID).
# These are numeric by semantic nature even if unique count is low.
_EDGE_NUMERIC_SEMANTIC_PATTERNS: tuple[str, ...] = (
    "len", "length", "size", "count", "num",
    "checksum", "seq", "ack", "stream", "trans_id",
    "time_delta", "time_relative", "window",
    "port",  # port numbers are numeric; forbidden rule removes them separately
)


def classify_edge_feature(
    col: str,
    series: "pd.Series",
    threshold: float = 0.90,
) -> tuple[str, str]:
    """Classify an Edge-IIoTset feature as numeric or categorical.

    Priority:
    1. Semantic categorical lookup (EDGE_SEMANTIC_CATEGORICAL).
    2. Semantic numeric patterns (length/size/count/checksum/seq/ack etc.).
    3. Conversion-rate fallback with category-vs-numeric threshold.

    Low unique count alone does NOT force categorical — numeric fields
    that happen to be near-constant are still numeric, with a
    near_constant flag logged separately in the registry.

    Returns
    -------
    tuple[str, str]
        ("numeric" | "categorical", reason_string)
    """
    # 1. Semantic categorical lookup
    if col in EDGE_SEMANTIC_CATEGORICAL:
        return "categorical", "semantic: protocol flag/enum/type field"

    non_miss = series.dropna()
    if len(non_miss) == 0:
        return "categorical", "all-NaN column"

    # 2. Semantic numeric patterns
    col_lower = col.lower()
    for pat in _EDGE_NUMERIC_SEMANTIC_PATTERNS:
        if pat in col_lower:
            conv = pd.to_numeric(non_miss, errors="coerce")
            conv_count = int(conv.notna().sum())
            conv_rate = conv_count / len(non_miss)
            if conv_rate >= threshold:
                uniq = int(non_miss.nunique())
                return "numeric", (
                    f"semantic: {pat} in column name, "
                    f"conversion_rate={conv_rate:.4f}, unique={uniq}"
                )

    # 3. Conversion-rate fallback
    conv = pd.to_numeric(non_miss, errors="coerce")
    conv_count = int(conv.notna().sum())
    conv_rate = conv_count / len(non_miss)
    uniq = int(non_miss.nunique())

    if conv_rate >= threshold:
        return "numeric", f"conversion_rate={conv_rate:.4f}, unique={uniq}"

    return "categorical", f"conversion_rate={conv_rate:.4f} < {threshold}"


# =============================================================================
# Edge-IIoTset composite stratification key + pipeline orchestration
# =============================================================================


def build_composite_stratification_key(
    df: pd.DataFrame,
    label_col: str,
    attack_type_col: str | None,
) -> pd.Series:
    """Build composite stratification key for four-way split.

    For label=0 (normal): key = "normal"
    For label=1 (attack): key = attack_type string value

    If attack_type_col is None, or any category has fewer than
    MIN_SAMPLES_PER_STRATUM samples, falls back to binary label stratification.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with binary label column and optional attack_type column.
    label_col : str
        Name of the binary label column (values 0 and 1).
    attack_type_col : str | None
        Name of the attack type column, or None.

    Returns
    -------
    pd.Series
        Stratification key series (same index as df).
        Contains either composite keys or binary labels (0/1).
    """
    if attack_type_col is None or attack_type_col not in df.columns:
        print("[WARNING] No attack_type column detected; "
              "falling back to binary label stratification.")
        return df[label_col].copy()

    min_samples = config.MIN_SAMPLES_PER_STRATUM

    # Build composite key
    key = pd.Series(index=df.index, dtype="object")
    key[df[label_col] == 0] = "normal"

    attack_mask = df[label_col] == 1
    attack_types = df.loc[attack_mask, attack_type_col].astype(str)
    # Replace NaN attack_type values with a stable placeholder
    attack_types = attack_types.fillna("unknown_attack")
    key[attack_mask] = attack_types

    # Check category counts
    value_counts = key.value_counts()
    small_categories = value_counts[value_counts < min_samples]
    if len(small_categories) > 0:
        small_info = {str(k): int(v) for k, v in small_categories.items()}
        print(
            f"[WARNING] Composite stratification fallback to binary label "
            f"because categories below MIN_SAMPLES_PER_STRATUM="
            f"{min_samples}: {small_info}"
        )
        return df[label_col].copy()

    return key


def build_edge_dataset_splits() -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict
]:
    """Build Edge-IIoTset model-ready four-way splits.

    Full pipeline:
    1. discover_edge_files() -> validate_edge_files() -> select_and_load_edge_csv()
    2. normalize_all_columns()
    3. detect_edge_label_column() + detect_edge_attack_type_column()
    4. drop_duplicate_rows()
    5. replace_infinite_with_nan()
    6. replace_missing_like_tokens()
    7. infer_numeric_columns()
    8. map_edge_binary_labels()
    9. identify_edge_feature_columns()
    10. build_composite_stratification_key()
    11. Four-way stratified split (60/15/10/15, random_state=42)
    12. fit_edge_numeric_imputer() on train only
    13. fit_edge_categorical_encoder() on train only
    14. apply imputer + encoder to all four splits
    15. inline validation checks
    16. Save CSVs to data/splits/edge_*.csv
    17. Build and save edge_preprocess_metadata.json

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]
        (train, val_select, val_calib, test, metadata_dict)
    """
    from download_data import (
        discover_edge_files,
        validate_edge_files,
        select_and_load_edge_csv,
        select_preferred_edge_csv,
    )
    from data_utils import normalize_all_columns

    warnings_log: list[str] = []

    # ------------------------------------------------------------------
    # 1. Load Edge raw data
    # ------------------------------------------------------------------
    raw_files = discover_edge_files()
    valid_paths = validate_edge_files(raw_files)
    preferred_paths = select_preferred_edge_csv(valid_paths)
    if not preferred_paths:
        raise FileNotFoundError(
            "No valid Edge-IIoTset CSV files found. "
            "Please ensure tabular CSV files are placed under the "
            "configured EDGE_RAW_DIR before running the pipeline."
        )
    parts = select_and_load_edge_csv(preferred_paths)
    if isinstance(parts, tuple) and len(parts) == 2:
        df_raw, raw_meta = parts
    else:
        df_raw = parts
        raw_meta = []

    rows_before_dedup = len(df_raw)

    # ------------------------------------------------------------------
    # 2. Normalize column names
    # ------------------------------------------------------------------
    df, original_to_normalized, norm_warnings = normalize_all_columns(df_raw)
    column_name_mapping = original_to_normalized
    column_name_collisions = norm_warnings.copy() if norm_warnings else []
    if norm_warnings:
        warnings_log.extend(norm_warnings)

    # ------------------------------------------------------------------
    # 3. Detect label and attack_type
    # ------------------------------------------------------------------
    normalized_cols = list(df.columns)
    label_col, label_col_original = detect_edge_label_column(
        normalized_cols, original_to_normalized
    )
    attack_type_col, attack_type_col_original = detect_edge_attack_type_column(
        normalized_cols, original_to_normalized
    )

    # ------------------------------------------------------------------
    # 4. Dedup and clean
    # ------------------------------------------------------------------
    df, duplicate_rows_removed = drop_duplicate_rows(df)
    rows_after_dedup = len(df)

    df, infinite_values_replaced = replace_infinite_with_nan(df)

    df, missing_replacement_counts = replace_missing_like_tokens(df)
    missing_value_statistics: dict = {
        "total_nan_before_imputation": int(df.isna().sum().sum()),
        "columns_with_nan": [c for c in df.columns if int(df[c].isna().sum()) > 0],
        "missing_like_tokens_replaced": int(sum(missing_replacement_counts.values())),
    }

    # ------------------------------------------------------------------
    # 5. Map labels and identify feature columns
    # ------------------------------------------------------------------
    df = map_edge_binary_labels(df, label_col, attack_type_col)
    # After mapping, the label is in config.LABEL_COL ("label")
    std_label_col = config.LABEL_COL

    feature_columns, excluded_columns = identify_edge_feature_columns(
        df, std_label_col, attack_type_col, original_to_normalized
    )

    # Separate high-cardinality exclusions from other exclusions
    high_card_excluded = [
        e for e in excluded_columns if e.get("category") == "high_cardinality"
    ]
    other_excluded = [
        e for e in excluded_columns if e.get("category") != "high_cardinality"
    ]

    # Serialize sets in excluded_columns to lists for JSON
    excluded_columns_serializable = []
    for e in excluded_columns:
        entry = dict(e)
        excluded_columns_serializable.append(entry)

    # ------------------------------------------------------------------
    # 6. Infer numeric / categorical types
    # ------------------------------------------------------------------
    # v3.1 Semantic type classification (not dtype-only inference)
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    feature_type_registry: list[dict] = []
    for col in feature_columns:
        col_dtype = str(df[col].dtype) if col in df.columns else "unknown"
        col_unique = int(df[col].nunique()) if col in df.columns else 0
        if col in df.columns:
            ftype, freason = classify_edge_feature(col, df[col])
        else:
            ftype, freason = "categorical", "column not in DataFrame"
        if ftype == "numeric":
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)
        near_const = (col_unique <= 5)
        low_var = (col_unique <= 2)
        feature_type_registry.append({
            "feature": col,
            "raw_dtype": col_dtype,
            "unique_count": col_unique,
            "final_type": ftype,
            "reason": freason,
            "near_constant": near_const,
            "low_variance": low_var,
            "near_constant_warning": (
                f"unique_count={col_unique} — near-constant numeric; "
                "may be dropped by Stage 1 MI filtering"
                if near_const and ftype == "numeric" else ""
            ),
            "human_review_required": (
                col == "mqtt.topic" and col_unique > 1000
            ),
            "semantic_hint": (
                "pre-encoded categorical" if col in EDGE_SEMANTIC_CATEGORICAL
                else ""
            ),
            "leakage_risk_note": "",
        })

    # ------------------------------------------------------------------
    # 7. Build stratification key
    # ------------------------------------------------------------------
    strat_key = build_composite_stratification_key(
        df, std_label_col, attack_type_col
    )

    # Determine stratification method
    strat_uses_composite = False
    if attack_type_col is not None and attack_type_col in df.columns:
        unique_keys = set(strat_key.astype(str).unique())
        if unique_keys - {"0", "1"}:
            strat_uses_composite = True

    stratification_method = (
        "composite_attack_type" if strat_uses_composite else "binary_label"
    )
    stratification_fallback_reason: str | None = None
    if not strat_uses_composite:
        if attack_type_col is None or attack_type_col not in df.columns:
            stratification_fallback_reason = (
                "No attack_type column detected; fallback to binary label."
            )
        else:
            stratification_fallback_reason = (
                "Some attack categories had fewer than "
                f"{config.MIN_SAMPLES_PER_STRATUM} samples."
            )

    # ------------------------------------------------------------------
    # 8. Four-way stratified split
    # ------------------------------------------------------------------
    seed = config.RANDOM_STATE
    t_ratio = config.TRAIN_RATIO
    vs_ratio = config.VAL_SELECT_RATIO
    vc_ratio = config.VAL_CALIB_RATIO
    te_ratio = config.TEST_RATIO

    # Add strat key as temporary column
    df["_strat_key"] = strat_key

    # a) Test split (15%)
    train_val_df, test_df = train_test_split(
        df,
        test_size=te_ratio,
        random_state=seed,
        stratify=df["_strat_key"],
    )

    # b) From remaining 85%, separate val (val_select + val_calib = 25% of 85%)
    remaining_ratio = t_ratio + vs_ratio + vc_ratio
    val_total_ratio = (vs_ratio + vc_ratio) / remaining_ratio
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_total_ratio,
        random_state=seed,
        stratify=train_val_df["_strat_key"],
    )

    # c) From val, split val_select and val_calib (calib = 10/25)
    val_calib_relative = vc_ratio / (vs_ratio + vc_ratio)
    val_select_df, val_calib_df = train_test_split(
        val_df,
        test_size=val_calib_relative,
        random_state=seed,
        stratify=val_df["_strat_key"],
    )

    # Remove temporary column
    for split_df in [train_df, val_select_df, val_calib_df, test_df]:
        split_df.drop(columns=["_strat_key"], inplace=True)

    train = train_df.reset_index(drop=True)
    val_select = val_select_df.reset_index(drop=True)
    val_calib = val_calib_df.reset_index(drop=True)
    test = test_df.reset_index(drop=True)

    # Print split summaries
    for name, sp in [("train", train), ("val_select", val_select),
                     ("val_calib", val_calib), ("test", test)]:
        n = len(sp)
        normal_n = int((sp[std_label_col] == config.NORMAL_LABEL_VALUE).sum())
        attack_n = int((sp[std_label_col] == config.ATTACK_LABEL_VALUE).sum())
        a_ratio = attack_n / n if n else 0.0
        print(f"edge {name}: n={n}, normal={normal_n}, attack={attack_n}, "
              f"attack_ratio={a_ratio:.4f}")

    # ------------------------------------------------------------------
    # 9. Train-only: fit imputer and encoder
    # ------------------------------------------------------------------
    numeric_medians = fit_edge_numeric_imputer(train, numeric_cols)

    encoder, used_categorical_cols = fit_edge_categorical_encoder(
        train, categorical_cols
    )

    # Apply to all splits
    train_ready = apply_edge_numeric_imputer(train, numeric_medians)
    val_select_ready = apply_edge_numeric_imputer(val_select, numeric_medians)
    val_calib_ready = apply_edge_numeric_imputer(val_calib, numeric_medians)
    test_ready = apply_edge_numeric_imputer(test, numeric_medians)

    train_ready = apply_edge_categorical_encoder(
        train_ready, encoder, used_categorical_cols
    )
    val_select_ready = apply_edge_categorical_encoder(
        val_select_ready, encoder, used_categorical_cols
    )
    val_calib_ready = apply_edge_categorical_encoder(
        val_calib_ready, encoder, used_categorical_cols
    )
    test_ready = apply_edge_categorical_encoder(
        test_ready, encoder, used_categorical_cols
    )

    # ------------------------------------------------------------------
    # 10. Select model columns and reorder (label last)
    # ------------------------------------------------------------------
    model_cols = feature_columns + [std_label_col]

    train_ready = train_ready[model_cols]
    val_select_ready = val_select_ready[model_cols]
    val_calib_ready = val_calib_ready[model_cols]
    test_ready = test_ready[model_cols]

    # ------------------------------------------------------------------
    # 11. Validation checks
    # ------------------------------------------------------------------
    validate_edge_model_ready_splits(
        train=train_ready,
        val_select=val_select_ready,
        val_calib=val_calib_ready,
        test=test_ready,
        feature_cols=feature_columns,
        rows_after_dedup=rows_after_dedup,
    )

    # ------------------------------------------------------------------
    # 12. Save CSV splits
    # ------------------------------------------------------------------
    config.SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    split_paths: dict[str, str] = {}
    split_names = ["train", "val_select", "val_calib", "test"]
    split_frames = [train_ready, val_select_ready, val_calib_ready, test_ready]

    for s_name, s_df in zip(split_names, split_frames):
        out_path = config.SPLIT_DIR / f"edge_{s_name}.csv"
        s_df.to_csv(out_path, index=False)
        split_paths[s_name] = str(out_path)

    # ------------------------------------------------------------------
    # 13. Build encoder categories for metadata
    # ------------------------------------------------------------------
    total_cat_count = 0
    categories_dict: dict = {}
    if hasattr(encoder, "categories_") and encoder.categories_ is not None:
        for col_name, cats in zip(used_categorical_cols, encoder.categories_):
            cat_list = [str(c) for c in cats]
            total_cat_count += len(cat_list)
            categories_dict[col_name] = cat_list

    encoder_meta: dict
    if total_cat_count > 500:
        truncated_cols: dict = {}
        for col_name, cats in zip(used_categorical_cols, encoder.categories_):
            cat_list = [str(c) for c in cats]
            truncated_cols[col_name] = {
                "category_count": len(cat_list),
                "top_10_categories": cat_list[:10],
            }
        encoder_meta = {
            "fitted_on": "train",
            "type": "OrdinalEncoder",
            "handle_unknown": "use_encoded_value",
            "unknown_value": -1,
            "missing_token": MISSING_CATEGORY_TOKEN,
            "categories": {
                "truncated": True,
                "note": (
                    "Encoder categories truncated in metadata because "
                    "total category count exceeded 500."
                ),
                "columns": truncated_cols,
            },
        }
        warnings_log.append(
            "Encoder categories truncated in metadata because "
            "total category count exceeded 500."
        )
    else:
        encoder_meta = {
            "fitted_on": "train",
            "type": "OrdinalEncoder",
            "handle_unknown": "use_encoded_value",
            "unknown_value": -1,
            "missing_token": MISSING_CATEGORY_TOKEN,
            "categories": categories_dict,
        }

    # Sanitize numeric medians: ensure float values for JSON
    numeric_medians_serializable = {
        key: float(value) for key, value in numeric_medians.items()
    }

    # ------------------------------------------------------------------
    # 14. Build split label distributions
    # ------------------------------------------------------------------
    split_label_distribution: dict = {}
    for s_name, s_df in zip(split_names, split_frames):
        normal_n = int((s_df[std_label_col] == config.NORMAL_LABEL_VALUE).sum())
        attack_n = int((s_df[std_label_col] == config.ATTACK_LABEL_VALUE).sum())
        split_label_distribution[s_name] = {
            "normal": normal_n,
            "attack": attack_n,
        }

    # ------------------------------------------------------------------
    # 15. Build metadata
    # ------------------------------------------------------------------
    metadata: dict = {
        "dataset_key": "edge",
        "dataset_name": "Edge-IIoTset",

        "raw_file_path": (
            str(raw_files[0]["path"]) if len(raw_files) == 1 else None
        ),
        "raw_files": raw_files,

        "rows_before_dedup": rows_before_dedup,
        "rows_after_dedup": rows_after_dedup,
        "duplicate_rows_removed": duplicate_rows_removed,

        "label_column": std_label_col,
        "label_column_original": label_col_original,
        "attack_type_column": attack_type_col,
        "attack_type_column_original": attack_type_col_original,

        "column_name_mapping": column_name_mapping,
        "column_name_collisions": column_name_collisions,

        "excluded_columns": other_excluded,
        "high_cardinality_excluded_columns": high_card_excluded,
        "high_cardinality_thresholds": {
            "unique_ratio": config.HIGH_CARDINALITY_UNIQUE_RATIO,
            "unique_count": config.HIGH_CARDINALITY_UNIQUE_COUNT,
        },

        "missing_like_tokens": config.MISSING_LIKE_TOKENS,

        "feature_type_registry_version": "v3.1",
        "feature_type_registry": feature_type_registry,

        "numeric_features": numeric_cols,
        "categorical_features": categorical_cols,
        "final_feature_count": len(feature_columns),
        "feature_columns": feature_columns,

        "split_ratio": {
            "train": t_ratio,
            "val_select": vs_ratio,
            "val_calib": vc_ratio,
            "test": te_ratio,
        },

        "random_state": seed,

        "stratification_method": stratification_method,
        "stratification_min_samples_per_stratum": (
            config.MIN_SAMPLES_PER_STRATUM
        ),
        "stratification_fallback_reason": stratification_fallback_reason,

        "split_label_distribution": split_label_distribution,

        "imputer": {
            "fitted_on": "train",
            "type": "median",
            "numeric_medians": numeric_medians_serializable,
        },

        "encoder": encoder_meta,

        "infinite_values_replaced": infinite_values_replaced,
        "missing_value_statistics": missing_value_statistics,

        "created_at": datetime.now(timezone.utc).isoformat(),

        "warnings": warnings_log,

        "saved_split_paths": split_paths,
    }

    # Save metadata JSON
    metadata_path = config.SPLIT_DIR / "edge_preprocess_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, default=str),
        encoding="utf-8",
    )

    print(f"Saved edge metadata: {metadata_path}")
    print(f"Edge dataset preprocessing complete: "
          f"{len(feature_columns)} features, "
          f"{len(numeric_cols)} numeric, {len(categorical_cols)} categorical")

    return train_ready, val_select_ready, val_calib_ready, test_ready, metadata


def validate_edge_model_ready_splits(
    train: pd.DataFrame,
    val_select: pd.DataFrame,
    val_calib: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    rows_after_dedup: int,
) -> None:
    """Validate all four Edge model-ready splits.

    Raises AssertionError if any check fails.

    Checks:
    1. No NaN in any cell of any split
    2. No inf in any cell of any split
    3. No forbidden columns in any split, except the final label column
    4. All four splits have identical column sets in identical order
    5. Label column is the last column in each split
    6. Label column contains only int 0 and 1
    7. Sum of row counts equals rows_after_dedup
    """
    splits = {
        "train": train,
        "val_select": val_select,
        "val_calib": val_calib,
        "test": test,
    }

    for name, df in splits.items():
        # --- Check 1: No NaN ---
        if df.isnull().any().any():
            nan_cols = df.columns[df.isnull().any()].tolist()
            raise AssertionError(
                f"{name} split contains NaN values: {nan_cols}"
            )

        # --- Check 2: No inf ---
        numeric_df = df.select_dtypes(include="number")
        if not numeric_df.empty:
            values = numeric_df.to_numpy(dtype=float, copy=False)
            if np.isinf(values).any():
                raise AssertionError(
                    f"{name} split contains infinite values"
                )

        # --- Check 3: No forbidden columns ---
        for col in df.columns:
            if col == config.LABEL_COL:
                continue
            is_forbidden, reason = is_forbidden_column(str(col), str(col))
            if is_forbidden:
                raise AssertionError(
                    f"{name} split contains forbidden column: "
                    f"{col} ({reason})"
                )

        # --- Check 5: Label must be last column ---
        if df.columns[-1] != config.LABEL_COL:
            raise AssertionError(
                f"{name} split: label column must be the last column, "
                f"but last column is '{df.columns[-1]}'"
            )

        # --- Check 6: Label only 0/1 ---
        label_vals = set(df[config.LABEL_COL].dropna().unique())
        # Allow int and float representations
        allowed = {0, 1, 0.0, 1.0}
        if not label_vals.issubset(allowed):
            raise AssertionError(
                f"{name} split: label column must contain only binary "
                f"values 0 and 1, got: {label_vals}"
            )

    # --- Check 4: All splits same columns in same order ---
    ref_cols = list(train.columns)
    for name in ["val_select", "val_calib", "test"]:
        split_cols = list(splits[name].columns)
        if split_cols != ref_cols:
            raise AssertionError(
                f"Split column order mismatch between train and {name}. "
                f"train={ref_cols}, {name}={split_cols}"
            )

    # --- Check feater cols ---
    if config.LABEL_COL in feature_cols:
        raise AssertionError(
            f"feature_cols must not contain label column '{config.LABEL_COL}'"
        )
    missing_features = [c for c in feature_cols if c not in train.columns]
    if missing_features:
        raise AssertionError(
            f"feature_cols not found in splits: {missing_features}"
        )

    # --- Check 7: Row count conservation ---
    total_rows = (
        len(train) + len(val_select) + len(val_calib) + len(test)
    )
    if total_rows != rows_after_dedup:
        raise AssertionError(
            f"Total split row count ({total_rows}) does not match "
            f"rows_after_dedup ({rows_after_dedup})"
        )


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LXE-IDS Day 2 preprocessing checks.")
    parser.add_argument(
        "--dataset",
        choices=["main", "aux", "edge"],
        default="main",
        help="Dataset to preprocess: main=TON-IoT, aux=UNSW-NB15, edge=Edge-IIoTset.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    config.ensure_dirs()

    if args.dataset == "main":
        build_main_dataset_splits()
    elif args.dataset == "edge":
        build_edge_dataset_splits()
    else:
        build_aux_dataset_splits()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
