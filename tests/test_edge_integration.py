"""End-to-end integration and final acceptance tests for Edge-IIoTset.

Uses a synthetic fixture CSV and monkeypatching to avoid dependency on
real Edge-IIoTset files.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import config
import download_data
import data_utils
import eda
import preprocess


FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "sample_edge_iiot.csv"

REQUIRED_METADATA_FIELDS = [
    "dataset_key",
    "raw_files",
    "rows_before_dedup",
    "rows_after_dedup",
    "duplicate_rows_removed",
    "label_column",
    "attack_type_column",
    "numeric_features",
    "categorical_features",
    "feature_columns",
    "final_feature_count",
    "split_ratio",
    "random_state",
    "stratification_method",
    "split_label_distribution",
    "imputer",
    "encoder",
    "created_at",
    "warnings",
    "saved_split_paths",
]


def _load_fixture_df() -> pd.DataFrame:
    return pd.read_csv(FIXTURE_PATH)


def _setup_edge_mocks(monkeypatch) -> pd.DataFrame:
    """Monkeypatch download_data/data_utils to feed fixture through the pipeline.

    Returns the fixture DataFrame so it can be inspected after the pipeline runs.
    """
    fixture = _load_fixture_df()

    def _mock_discover():
        return [{
            "path": str(FIXTURE_PATH),
            "size": FIXTURE_PATH.stat().st_size,
            "sha256": "fixture_sha256",
            "extension": ".csv",
        }]

    def _mock_validate(raw_files):
        return [f["path"] for f in raw_files]

    def _mock_select_and_load(paths):
        return fixture.copy(), [
            {"path": p, "size": FIXTURE_PATH.stat().st_size,
             "sha256": "fixture_sha256"} for p in paths
        ]

    monkeypatch.setattr(download_data, "discover_edge_files", _mock_discover)
    monkeypatch.setattr(download_data, "validate_edge_files", _mock_validate)
    monkeypatch.setattr(
        download_data, "select_and_load_edge_csv", _mock_select_and_load
    )

    # normalize_all_columns: apply real normalization (lowercase, trim)
    def _mock_normalize(dataframe, label_candidates=None,
                        attack_type_candidates=None):
        normalized = {c: str(c).strip().lower() for c in dataframe.columns}
        mapping = {c: normalized[c] for c in dataframe.columns}
        df_copy = dataframe.copy()
        df_copy.columns = [normalized[c] for c in dataframe.columns]
        return df_copy, mapping, []

    monkeypatch.setattr(data_utils, "normalize_all_columns", _mock_normalize)

    return fixture


# =====================================================================
# Integration test 1: EDA loads fixture
# =====================================================================

def test_end_to_end_eda_loads_fixture(monkeypatch):
    """EDA load_edge_iiot returns correct structure with fixture data."""
    fixture = _load_fixture_df()

    def _mock_discover():
        return [{
            "path": str(FIXTURE_PATH),
            "size": FIXTURE_PATH.stat().st_size,
            "sha256": "fixture_sha256",
            "extension": ".csv",
        }]

    def _mock_validate(raw_files):
        return [f["path"] for f in raw_files]

    def _mock_select_and_load(paths):
        return fixture.copy(), [
            {"path": p, "size": FIXTURE_PATH.stat().st_size,
             "sha256": "fixture_sha256"} for p in paths
        ]

    monkeypatch.setattr(eda, "discover_edge_files", _mock_discover)
    monkeypatch.setattr(eda, "validate_edge_files", _mock_validate)
    monkeypatch.setattr(eda, "select_and_load_edge_csv", _mock_select_and_load)

    # normalize_all_columns: apply real normalization (lowercase, trim)
    def _mock_normalize(dataframe, label_candidates=None,
                        attack_type_candidates=None):
        normalized = {c: str(c).strip().lower() for c in dataframe.columns}
        mapping = {c: normalized[c] for c in dataframe.columns}
        df_copy = dataframe.copy()
        df_copy.columns = [normalized[c] for c in dataframe.columns]
        return df_copy, mapping, []

    monkeypatch.setattr(eda, "normalize_all_columns", _mock_normalize)

    df, dataset_key, source, category_col = eda.load_edge_iiot()

    assert isinstance(df, pd.DataFrame), "load_edge_iiot must return DataFrame"
    assert not df.empty, "loaded DataFrame must not be empty"
    assert dataset_key == "edge_iiot", (
        f"EDA dataset_key must be edge_iiot, got {dataset_key}"
    )
    assert "secondary IoT/IIoT validation dataset" in source, (
        f"source must mention secondary IoT/IIoT validation, got: {source}"
    )
    # After normalization, Attack_type -> attack_type
    assert category_col == "attack_type", (
        f"Expected category_col='attack_type', got: {category_col}"
    )


# =====================================================================
# Integration test 2: preprocessing generates four clean splits
# =====================================================================

def test_end_to_end_preprocessing_generates_splits(tmp_path, monkeypatch):
    """build_edge_dataset_splits with fixture produces four model-ready splits."""
    fixture = _setup_edge_mocks(monkeypatch)

    # Redirect output to tmp_path
    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    monkeypatch.setattr(config, "SPLIT_DIR", split_dir)
    monkeypatch.setattr(config, "ensure_dirs", lambda: None)

    train, val_select, val_calib, test, metadata = (
        preprocess.build_edge_dataset_splits()
    )

    assert isinstance(train, pd.DataFrame)
    assert isinstance(val_select, pd.DataFrame)
    assert isinstance(val_calib, pd.DataFrame)
    assert isinstance(test, pd.DataFrame)
    assert isinstance(metadata, dict)

    assert len(train) > 0, "train split must not be empty"
    assert len(val_select) > 0, "val_select split must not be empty"
    assert len(val_calib) > 0, "val_calib split must not be empty"
    assert len(test) > 0, "test split must not be empty"

    total = len(train) + len(val_select) + len(val_calib) + len(test)
    assert total == metadata["rows_after_dedup"], (
        f"Row sum mismatch: {total} vs rows_after_dedup={metadata['rows_after_dedup']}"
    )

    splits = {
        "train": train, "val_select": val_select,
        "val_calib": val_calib, "test": test,
    }

    forbidden_candidates = {"ip.src_host", "ip_src_host", "timestamp"}

    for name, sp in splits.items():
        # Cleanliness
        assert not sp.isnull().any().any(), f"{name}: NaN values found"
        numeric = sp.select_dtypes(include="number")
        vals = numeric.to_numpy(dtype=float, copy=False)
        assert not np.isinf(vals).any(), f"{name}: inf values found"

        # Forbidden columns removed
        for fb in forbidden_candidates:
            assert fb not in sp.columns, (
                f"{name}: forbidden column '{fb}' present"
            )

        # Label last
        assert sp.columns[-1] == "label", (
            f"{name}: label not last, last is '{sp.columns[-1]}'"
        )

    # Column order invariant
    ref_cols = list(train.columns)
    for name in ["val_select", "val_calib", "test"]:
        sp = splits[name]
        assert list(sp.columns) == ref_cols, (
            f"Column order mismatch: train vs {name}"
        )

    assert metadata["dataset_key"] == "edge", (
        f"metadata dataset_key must be 'edge', got '{metadata['dataset_key']}'"
    )

    # Verify edge output files exist in tmp
    assert (split_dir / "edge_train.csv").exists()
    assert (split_dir / "edge_test.csv").exists()
    assert (split_dir / "edge_preprocess_metadata.json").exists()


# =====================================================================
# Integration test 3: metadata fields
# =====================================================================

def test_end_to_end_metadata_contains_required_fields(tmp_path, monkeypatch):
    """Edge metadata contains all required fields with correct values."""
    _setup_edge_mocks(monkeypatch)

    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    monkeypatch.setattr(config, "SPLIT_DIR", split_dir)
    monkeypatch.setattr(config, "ensure_dirs", lambda: None)

    _train, _vs, _vc, _test, metadata = preprocess.build_edge_dataset_splits()

    for field in REQUIRED_METADATA_FIELDS:
        assert field in metadata, f"Missing metadata field: {field}"

    assert metadata["dataset_key"] == "edge"
    assert metadata["imputer"]["fitted_on"] == "train", (
        "imputer must be fitted_on='train'"
    )
    assert metadata["encoder"]["fitted_on"] == "train", (
        "encoder must be fitted_on='train'"
    )
    assert metadata["encoder"]["unknown_value"] == -1, (
        "unknown_value must be -1"
    )

    # Verify metadata is valid JSON-serializable
    json.dumps(metadata, default=str)


# =====================================================================
# Task 17.1: Final acceptance test
# =====================================================================

def test_final_acceptance_all_criteria(tmp_path, monkeypatch):
    """Verify Requirements 13.1-13.10: full acceptance criteria."""
    fixture = _setup_edge_mocks(monkeypatch)

    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    monkeypatch.setattr(config, "SPLIT_DIR", split_dir)
    monkeypatch.setattr(config, "ensure_dirs", lambda: None)

    # ---- Criterion 1: EDA supports Edge dataset_key ----
    # (use load_edge_iiot with mocked dependencies on eda module)
    monkeypatch.setattr(
        eda, "discover_edge_files",
        lambda: [{"path": str(FIXTURE_PATH), "size": 100,
                  "sha256": "abc", "extension": ".csv"}],
    )
    monkeypatch.setattr(
        eda, "validate_edge_files",
        lambda raw_files: [f["path"] for f in raw_files],
    )
    monkeypatch.setattr(
        eda, "select_and_load_edge_csv",
        lambda paths: (fixture.copy(), [
            {"path": str(FIXTURE_PATH), "size": 100, "sha256": "abc"}
        ]),
    )
    def _eda_normalize(dataframe, label_candidates=None,
                       attack_type_candidates=None):
        normalized = {c: str(c).strip().lower() for c in dataframe.columns}
        mapping = {c: normalized[c] for c in dataframe.columns}
        df_copy = dataframe.copy()
        df_copy.columns = [normalized[c] for c in dataframe.columns]
        return df_copy, mapping, []

    monkeypatch.setattr(eda, "normalize_all_columns", _eda_normalize)
    df_eda, dataset_key, source, category_col = eda.load_edge_iiot()
    assert dataset_key == "edge_iiot", "CRIT 1: EDA dataset_key must be edge_iiot"
    assert category_col == "attack_type", "CRIT 1: must detect attack_type"

    # ---- Criterion 2: preprocess generates four splits ----
    train, val_select, val_calib, test, metadata = (
        preprocess.build_edge_dataset_splits()
    )
    assert all(isinstance(x, pd.DataFrame) for x in
               [train, val_select, val_calib, test]), (
        "CRIT 2: all four splits must be DataFrames"
    )
    assert metadata["dataset_key"] == "edge", (
        "CRIT 2: metadata dataset_key must be 'edge'"
    )

    # ---- Criterion 3: row count conservation ----
    split_total = (
        len(train) + len(val_select) + len(val_calib) + len(test)
    )
    assert split_total == metadata["rows_after_dedup"], (
        f"CRIT 3: row sum {split_total} != rows_after_dedup "
        f"{metadata['rows_after_dedup']}"
    )

    # ---- Criterion 4: forbidden columns removed ----
    forbidden_candidates = {"ip.src_host", "ip_src_host", "timestamp"}
    all_splits = {
        "train": train, "val_select": val_select,
        "val_calib": val_calib, "test": test,
    }
    for name, sp in all_splits.items():
        for fb in forbidden_candidates:
            assert fb not in sp.columns, (
                f"CRIT 4: {name} still contains '{fb}'"
            )

    # ---- Criterion 5: no NaN / inf ----
    for name, sp in all_splits.items():
        assert not sp.isnull().any().any(), (
            f"CRIT 5: {name} contains NaN"
        )
        num = sp.select_dtypes(include="number")
        if not num.empty:
            assert not np.isinf(num.to_numpy(dtype=float)).any(), (
                f"CRIT 5: {name} contains inf"
            )

    # ---- Criterion 6: columns order invariant, label last ----
    ref_cols = list(train.columns)
    for name, sp in all_splits.items():
        assert list(sp.columns) == ref_cols, (
            f"CRIT 6: {name} column order differs from train"
        )
        assert sp.columns[-1] == "label", (
            f"CRIT 6: {name} label not last"
        )

    # ---- Criterion 7: train-only imputer / encoder ----
    assert metadata["imputer"]["fitted_on"] == "train", (
        "CRIT 7: imputer fitted_on must be 'train'"
    )
    assert metadata["encoder"]["fitted_on"] == "train", (
        "CRIT 7: encoder fitted_on must be 'train'"
    )
    assert metadata["encoder"]["unknown_value"] == -1, (
        "CRIT 7: unknown_value must be -1"
    )

    # ---- Criterion 8: metadata required fields ----
    for field in REQUIRED_METADATA_FIELDS:
        assert field in metadata, (
            f"CRIT 8: missing metadata field '{field}'"
        )

    # ---- Criterion 9: documentation updated ----
    repo_root = Path(__file__).resolve().parent.parent
    readme = (repo_root / "README.md").read_text(encoding="utf-8")
    notes = (repo_root / "paper" / "notes.md").read_text(encoding="utf-8")

    assert "data/raw/edge/" in readme, (
        "CRIT 9: README must mention data/raw/edge/"
    )
    assert "--dataset edge" in readme, (
        "CRIT 9: README must contain --dataset edge command"
    )
    assert "Edge-IIoTset Integration" in notes, (
        "CRIT 9: notes.md must have Edge-IIoTset Integration section"
    )
    assert "secondary IoT/IIoT validation dataset" in notes, (
        "CRIT 9: notes.md must mention secondary IoT/IIoT validation dataset"
    )

    # ---- Criterion 10: non-interference edge_ prefix ----
    saved = metadata.get("saved_split_paths", {})
    for saved_path in saved.values():
        fname = Path(saved_path).name
        assert fname.startswith("edge_"), (
            f"CRIT 10: output path must use edge_ prefix, got: {fname}"
        )
        assert not fname.startswith("main_"), (
            f"CRIT 10: must not write main_ output: {fname}"
        )
        assert not fname.startswith("aux_"), (
            f"CRIT 10: must not write aux_ output: {fname}"
        )
