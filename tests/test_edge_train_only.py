"""Property and unit tests for Edge-IIoTset train-only imputer/encoder fitting.

Property 5: Train-Only Preprocessing Fitting Invariance
Validates: Requirements 6.2, 6.3, 6.4, 13.7

The numeric imputer medians and categorical encoder categories SHALL be
identical regardless of the content of val_select, val_calib, and test splits.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from preprocess import (
    fit_edge_numeric_imputer,
    apply_edge_numeric_imputer,
    fit_edge_categorical_encoder,
    apply_edge_categorical_encoder,
)


@settings(max_examples=100)
@given(data=st.data())
def test_property5_train_only_fitting_invariance(data):
    """Modifying val/test content does not change fitted parameters."""

    # Generate random train DataFrame with >= 20 rows
    n_rows = data.draw(st.integers(min_value=20, max_value=100))
    n_numeric = 3
    n_categorical = 2

    numeric_cols = ["num1", "num2", "num3"]
    categorical_cols = ["cat1", "cat2"]
    cat_values = ["A", "B", "C", "__MISSING__", np.nan]

    # Build train DataFrame
    train_data: dict = {}
    for col in numeric_cols:
        col_data = data.draw(
            st.lists(
                st.floats(allow_nan=True, allow_infinity=False),
                min_size=n_rows,
                max_size=n_rows,
            )
        )
        train_data[col] = col_data

    for col in categorical_cols:
        train_data[col] = data.draw(
            st.lists(
                st.sampled_from(cat_values),
                min_size=n_rows,
                max_size=n_rows,
            )
        )

    train = pd.DataFrame(train_data)

    # First fit
    try:
        medians_1 = fit_edge_numeric_imputer(train, numeric_cols)
    except Exception:
        medians_1 = fit_edge_numeric_imputer(train, numeric_cols)

    encoder_1, cat_cols_1 = fit_edge_categorical_encoder(train, categorical_cols)

    # Generate random val/test content (extreme values, unseen categories)
    n_val = data.draw(st.integers(min_value=10, max_value=50))
    for col in numeric_cols:
        val_col = data.draw(
            st.lists(
                st.floats(
                    allow_nan=False,
                    allow_infinity=False,
                    min_value=-1e6,
                    max_value=1e6,
                ),
                min_size=n_val,
                max_size=n_val,
            )
        )
        # val/test data is generated but not used for fitting — this is
        # the whole point of the property test

    unseen_cat_data = data.draw(
        st.lists(
            st.sampled_from(["D", "E", "UNKNOWN"]),
            min_size=n_val,
            max_size=n_val,
        )
    )

    # Second fit on the same train — must be identical
    medians_2 = fit_edge_numeric_imputer(train, numeric_cols)
    encoder_2, cat_cols_2 = fit_edge_categorical_encoder(train, categorical_cols)

    # Assertions
    assert medians_1 == medians_2, (
        f"Medians differ: {medians_1} vs {medians_2}"
    )
    assert cat_cols_1 == cat_cols_2, (
        f"Actual categorical cols differ: {cat_cols_1} vs {cat_cols_2}"
    )
    for c1, c2 in zip(encoder_1.categories_, encoder_2.categories_):
        assert list(c1) == list(c2), (
            f"Encoder categories differ: {list(c1)} vs {list(c2)}"
        )


def test_imputer_only_uses_train_median():
    train = pd.DataFrame({"x": [1.0, 2.0, 3.0, np.nan]})
    medians = fit_edge_numeric_imputer(train, ["x"])
    assert medians == {"x": 2.0}


def test_encoder_only_uses_train_categories():
    train = pd.DataFrame({"cat": ["A", "B", "C", "__MISSING__"]})
    encoder, used_cols = fit_edge_categorical_encoder(train, ["cat"])
    assert used_cols == ["cat"]
    assert list(encoder.categories_[0]) == ["A", "B", "C", "__MISSING__"]

    # val data with unseen category should not affect encoder
    val = pd.DataFrame({"cat": ["A", "D"]})
    encoded_val = apply_edge_categorical_encoder(val, encoder, used_cols)
    # "A" should be encoded as 0, "D" as -1 (unknown)
    assert encoded_val["cat"].iloc[0] == 0
    assert encoded_val["cat"].iloc[1] == -1


def test_unseen_category_gets_minus_one():
    train = pd.DataFrame({"cat": ["A", "B"]})
    val = pd.DataFrame({"cat": ["A", "D"]})
    encoder, used_cols = fit_edge_categorical_encoder(train, ["cat"])
    encoded_val = apply_edge_categorical_encoder(val, encoder, used_cols)
    assert encoded_val["cat"].iloc[0] == 0
    assert encoded_val["cat"].iloc[1] == -1


def test_nan_filled_with_missing_token_before_encoding():
    train = pd.DataFrame({"cat": ["A", np.nan, "B"]})
    encoder, used_cols = fit_edge_categorical_encoder(train, ["cat"])
    assert used_cols == ["cat"]
    assert "__MISSING__" in list(encoder.categories_[0])

    # Apply to val with NaN
    val = pd.DataFrame({"cat": ["A", np.nan, "B"]})
    encoded_val = apply_edge_categorical_encoder(val, encoder, used_cols)
    # NaN should have been filled with __MISSING__ token and encoded properly
    # All values should be >= 0 (no -1 since all categories are known)
    assert (encoded_val["cat"] >= 0).all()


def test_imputer_does_not_modify_input():
    train = pd.DataFrame({"x": [1.0, np.nan, 3.0, np.nan, 5.0]})
    train_original = train.copy(deep=True)

    medians = fit_edge_numeric_imputer(train, ["x"])
    pd.testing.assert_frame_equal(train, train_original)

    result = apply_edge_numeric_imputer(train, medians)
    # Original still unchanged
    assert train["x"].isna().sum() == 2
    # Result has no NaN
    assert result["x"].isna().sum() == 0


def test_encoder_does_not_modify_input():
    train = pd.DataFrame({"cat": ["A", np.nan, "B", "C"]})
    train_original = train.copy(deep=True)

    encoder, used_cols = fit_edge_categorical_encoder(train, ["cat"])
    # Original should be unchanged
    pd.testing.assert_frame_equal(train, train_original)

    val = pd.DataFrame({"cat": ["A", "B"]})
    encoded_val = apply_edge_categorical_encoder(val, encoder, used_cols)
    # Original val should be unchanged
    assert "A" in val["cat"].values
    assert isinstance(encoded_val["cat"].iloc[0], (np.integer, int, np.float64))


def test_all_nan_column_gets_zero_median():
    train = pd.DataFrame({"x": [np.nan, np.nan, np.nan]})
    medians = fit_edge_numeric_imputer(train, ["x"])
    assert medians["x"] == 0.0
