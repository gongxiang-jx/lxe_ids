"""Unit tests for Edge-IIoTset model-ready split validation.

Tests cover:
- valid four-way splits pass validation
- NaN detection
- infinite value detection
- forbidden column detection
- column order consistency
- label-last requirement
- total row count validation
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from preprocess import validate_edge_model_ready_splits


def _make_clean_splits():
    """Return identical clean four-way splits with 8 total rows."""
    data = {"feature_1": [1.0, 2.0], "feature_2": [0, 1], "label": [0, 1]}
    train = pd.DataFrame(data)
    val_select = pd.DataFrame(data)
    val_calib = pd.DataFrame(data)
    test = pd.DataFrame(data)
    return train, val_select, val_calib, test


def test_valid_splits_pass_all_checks():
    train, val_select, val_calib, test = _make_clean_splits()
    validate_edge_model_ready_splits(
        train, val_select, val_calib, test,
        feature_cols=["feature_1", "feature_2"],
        rows_after_dedup=8,
    )


def test_nan_in_split_raises_assertion():
    train, val_select, val_calib, test = _make_clean_splits()
    train.loc[0, "feature_1"] = np.nan
    with pytest.raises(AssertionError, match="NaN"):
        validate_edge_model_ready_splits(
            train, val_select, val_calib, test,
            feature_cols=["feature_1", "feature_2"],
            rows_after_dedup=8,
        )


def test_inf_in_split_raises_assertion():
    train, val_select, val_calib, test = _make_clean_splits()
    val_select.loc[0, "feature_1"] = np.inf
    with pytest.raises(AssertionError, match="infinite"):
        validate_edge_model_ready_splits(
            train, val_select, val_calib, test,
            feature_cols=["feature_1", "feature_2"],
            rows_after_dedup=8,
        )


def test_forbidden_column_raises_assertion():
    train, val_select, val_calib, test = _make_clean_splits()
    # ip.src_host is a forbidden column per FORBIDDEN_COL_RULES
    for split in [train, val_select, val_calib, test]:
        split.insert(0, "ip.src_host", ["1.1.1.1"] * len(split))
    with pytest.raises(AssertionError, match="forbidden"):
        validate_edge_model_ready_splits(
            train, val_select, val_calib, test,
            feature_cols=["feature_1", "feature_2"],
            rows_after_dedup=8,
        )


def test_different_column_order_raises_assertion():
    train, val_select, val_calib, test = _make_clean_splits()
    # Reorder val_select columns
    val_select = val_select[["feature_2", "feature_1", "label"]]
    with pytest.raises(AssertionError, match="column order"):
        validate_edge_model_ready_splits(
            train, val_select, val_calib, test,
            feature_cols=["feature_1", "feature_2"],
            rows_after_dedup=8,
        )


def test_label_not_last_raises_assertion():
    train, val_select, val_calib, test = _make_clean_splits()
    # Move label to first column
    train = train[["label", "feature_1", "feature_2"]]
    val_select = val_select[["label", "feature_1", "feature_2"]]
    val_calib = val_calib[["label", "feature_1", "feature_2"]]
    test = test[["label", "feature_1", "feature_2"]]
    with pytest.raises(AssertionError, match="last column"):
        validate_edge_model_ready_splits(
            train, val_select, val_calib, test,
            feature_cols=["feature_1", "feature_2"],
            rows_after_dedup=8,
        )


def test_row_count_mismatch_raises_assertion():
    train, val_select, val_calib, test = _make_clean_splits()
    with pytest.raises(AssertionError, match="row count"):
        validate_edge_model_ready_splits(
            train, val_select, val_calib, test,
            feature_cols=["feature_1", "feature_2"],
            rows_after_dedup=999,
        )
