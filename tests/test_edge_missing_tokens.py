"""Tests for Edge-IIoTset missing-like token handling and numeric type inference.

Covers:
- replace_missing_like_tokens() replaces all configured tokens with NaN
- Whitespace-padded tokens are also replaced
- Normal strings and numeric values are not affected
- Replacement metadata counts are correct
- infer_numeric_columns() correctly classifies numeric, categorical, mixed, empty columns
- Property 14: Missing-Like Token Uniformity (hypothesis-based)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from preprocess import infer_numeric_columns, replace_missing_like_tokens
import config


# =============================================================================
# Tests for replace_missing_like_tokens()
# =============================================================================


class TestReplaceMissingLikeTokens:
    """Tests for replace_missing_like_tokens()."""

    def test_all_configured_tokens_replaced(self):
        """Every token in MISSING_LIKE_TOKENS is replaced with NaN."""
        tokens = config.MISSING_LIKE_TOKENS
        df = pd.DataFrame({"col": tokens})
        result, counts = replace_missing_like_tokens(df)
        assert result["col"].isna().all(), (
            f"Not all tokens replaced: {result['col'].tolist()}"
        )
        assert counts["col"] == len(tokens)

    def test_whitespace_padded_tokens_replaced(self):
        """Tokens with leading/trailing whitespace are also replaced."""
        df = pd.DataFrame({"col": [" null ", "  -  ", " ? ", "\tNaN\t", " None "]})
        result, counts = replace_missing_like_tokens(df)
        assert result["col"].isna().all()
        assert counts["col"] == 5

    def test_normal_strings_not_replaced(self):
        """Normal strings like 'tcp', 'normal', 'attack' are not replaced."""
        df = pd.DataFrame({"col": ["tcp", "normal", "attack", "DDoS", "http"]})
        result, counts = replace_missing_like_tokens(df)
        assert result["col"].notna().all()
        assert "col" not in counts

    def test_numeric_values_not_replaced(self):
        """Numeric 0, 1, floats in numeric columns are not touched."""
        df = pd.DataFrame({"num_col": [0, 1, 2.5, 100, -3.14]})
        result, counts = replace_missing_like_tokens(df)
        assert result["num_col"].notna().all()
        assert "num_col" not in counts

    def test_string_zero_one_in_object_col_not_replaced(self):
        """String '1', '2', '100' in object columns are NOT missing-like tokens.

        Only '0' is in MISSING_LIKE_TOKENS (as it maps to normal label).
        But wait — '0' IS in MISSING_LIKE_TOKENS. This test verifies that
        numeric-looking strings that are NOT in the token list are preserved.
        """
        # '1', '2', '100' are not in MISSING_LIKE_TOKENS
        df = pd.DataFrame({"col": ["1", "2", "100", "3.14"]})
        result, counts = replace_missing_like_tokens(df)
        assert result["col"].notna().all()
        assert "col" not in counts

    def test_mixed_column_partial_replacement(self):
        """Column with mix of tokens and normal values: only tokens replaced."""
        df = pd.DataFrame({"col": ["tcp", "-", "http", "null", "dns"]})
        result, counts = replace_missing_like_tokens(df)
        expected_nan_indices = [1, 3]  # "-" and "null"
        for i in range(5):
            if i in expected_nan_indices:
                assert pd.isna(result["col"].iloc[i])
            else:
                assert pd.notna(result["col"].iloc[i])
        assert counts["col"] == 2

    def test_replacement_counts_per_column(self):
        """Replacement counts are correct per column."""
        df = pd.DataFrame({
            "col_a": ["-", "tcp", "null", "http"],
            "col_b": ["normal", "attack", "?", "None"],
            "col_c": ["a", "b", "c", "d"],
        })
        result, counts = replace_missing_like_tokens(df)
        assert counts["col_a"] == 2  # "-" and "null"
        assert counts["col_b"] == 2  # "?" and "None"
        assert "col_c" not in counts  # no replacements

    def test_empty_dataframe(self):
        """Empty DataFrame returns empty counts."""
        df = pd.DataFrame({"col": pd.Series([], dtype="object")})
        result, counts = replace_missing_like_tokens(df)
        assert len(result) == 0
        assert counts == {}

    def test_does_not_modify_original(self):
        """Original DataFrame is not modified."""
        df = pd.DataFrame({"col": ["-", "tcp"]})
        original_values = df["col"].tolist()
        result, counts = replace_missing_like_tokens(df)
        assert df["col"].tolist() == original_values


# =============================================================================
# Tests for infer_numeric_columns()
# =============================================================================


class TestInferNumericColumns:
    """Tests for infer_numeric_columns()."""

    def test_pure_numeric_column(self):
        """Column with all numeric values is classified as numeric."""
        df = pd.DataFrame({"col": [1.0, 2.5, 3.7, 4.0, 5.1]})
        numeric, categorical, meta = infer_numeric_columns(df, ["col"])
        assert "col" in numeric
        assert "col" not in categorical
        assert meta[0]["inferred_type"] == "numeric"

    def test_numeric_string_column(self):
        """Column with numeric strings is classified as numeric."""
        df = pd.DataFrame({"col": ["1.5", "2.0", "3.14", "100", "0.5"]})
        numeric, categorical, meta = infer_numeric_columns(df, ["col"])
        assert "col" in numeric
        assert meta[0]["conversion_ratio"] == 1.0

    def test_mostly_numeric_mixed_column(self):
        """Column with >90% numeric values is classified as numeric."""
        # 95 numeric + 5 non-numeric = 95% conversion
        values = [str(i) for i in range(95)] + ["abc", "def", "ghi", "jkl", "mno"]
        df = pd.DataFrame({"col": values})
        numeric, categorical, meta = infer_numeric_columns(df, ["col"])
        assert "col" in numeric
        assert meta[0]["conversion_ratio"] >= 0.90

    def test_mostly_categorical_column(self):
        """Column with <90% numeric values is classified as categorical."""
        # 50 numeric + 50 non-numeric = 50% conversion
        values = [str(i) for i in range(50)] + [f"cat_{i}" for i in range(50)]
        df = pd.DataFrame({"col": values})
        numeric, categorical, meta = infer_numeric_columns(df, ["col"])
        assert "col" in categorical
        assert "col" not in numeric
        assert meta[0]["conversion_ratio"] < 0.90

    def test_pure_categorical_column(self):
        """Column with all non-numeric strings is classified as categorical."""
        df = pd.DataFrame({"col": ["tcp", "udp", "icmp", "http", "dns"]})
        numeric, categorical, meta = infer_numeric_columns(df, ["col"])
        assert "col" in categorical
        assert meta[0]["inferred_type"] == "categorical"

    def test_all_nan_column(self):
        """Column with all NaN values defaults to categorical."""
        df = pd.DataFrame({"col": [np.nan, np.nan, np.nan]})
        numeric, categorical, meta = infer_numeric_columns(df, ["col"])
        assert "col" in categorical
        assert meta[0]["reason"] == "all values are NaN or column is empty"

    def test_empty_column(self):
        """Empty column defaults to categorical."""
        df = pd.DataFrame({"col": pd.Series([], dtype="object")})
        numeric, categorical, meta = infer_numeric_columns(df, ["col"])
        assert "col" in categorical

    def test_multiple_columns(self):
        """Multiple columns are classified independently."""
        df = pd.DataFrame({
            "num_col": [1, 2, 3, 4, 5],
            "cat_col": ["a", "b", "c", "d", "e"],
            "mixed_col": ["1", "2", "x", "4", "5"],  # 80% numeric < 90%
        })
        numeric, categorical, meta = infer_numeric_columns(
            df, ["num_col", "cat_col", "mixed_col"]
        )
        assert "num_col" in numeric
        assert "cat_col" in categorical
        assert "mixed_col" in categorical  # 80% < 90%

    def test_custom_threshold(self):
        """Custom threshold changes classification boundary."""
        # 80% numeric
        values = [str(i) for i in range(80)] + [f"cat_{i}" for i in range(20)]
        df = pd.DataFrame({"col": values})

        # With default 0.90 → categorical
        numeric, categorical, _ = infer_numeric_columns(df, ["col"], threshold=0.90)
        assert "col" in categorical

        # With 0.75 → numeric
        numeric, categorical, _ = infer_numeric_columns(df, ["col"], threshold=0.75)
        assert "col" in numeric

    def test_column_not_in_dataframe(self):
        """Column not in DataFrame defaults to categorical with reason."""
        df = pd.DataFrame({"other": [1, 2, 3]})
        numeric, categorical, meta = infer_numeric_columns(df, ["missing_col"])
        assert "missing_col" in categorical
        assert meta[0]["reason"] == "column not found in DataFrame"


# =============================================================================
# Property 14: Missing-Like Token Uniformity (hypothesis-based)
# =============================================================================


@settings(max_examples=100)
@given(
    normal_strings=st.lists(
        st.from_regex(r"[a-z]{3,8}", fullmatch=True),
        min_size=1,
        max_size=5,
    ),
    token_indices=st.lists(
        st.integers(min_value=0, max_value=4),
        min_size=0,
        max_size=3,
    ),
)
def test_property_14_missing_like_token_uniformity(
    normal_strings: list[str], token_indices: list[int]
):
    """Property 14: All configured missing-like tokens become NaN after replacement.

    Normal non-token strings are never replaced.
    """
    # Build a column with normal strings and some injected tokens
    tokens = config.MISSING_LIKE_TOKENS
    # Ensure normal_strings don't accidentally match tokens
    safe_strings = [s for s in normal_strings if s.strip() not in set(tokens)]
    if not safe_strings:
        safe_strings = ["alpha", "beta", "gamma"]

    # Build column values
    col_values = list(safe_strings)
    injected_positions = set()
    for idx in token_indices:
        pos = idx % len(col_values)
        if pos < len(col_values):
            col_values[pos] = tokens[idx % len(tokens)]
            injected_positions.add(pos)

    df = pd.DataFrame({"test_col": col_values})
    result, counts = replace_missing_like_tokens(df)

    # All injected token positions should be NaN
    for pos in injected_positions:
        assert pd.isna(result["test_col"].iloc[pos]), (
            f"Token at position {pos} was not replaced: {result['test_col'].iloc[pos]}"
        )

    # All non-injected positions should NOT be NaN
    for pos in range(len(col_values)):
        if pos not in injected_positions:
            assert pd.notna(result["test_col"].iloc[pos]), (
                f"Non-token at position {pos} was incorrectly replaced"
            )
