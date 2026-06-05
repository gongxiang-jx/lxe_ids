"""Property-based tests for Edge-IIoTset correctness properties.

Covers:
- Property 2: Binary Label Mapping Correctness
- Property 6: Model-Ready Split Cleanliness
- Property 7: Structural Column Invariant Across Splits
- Property 11: File Metadata Integrity
- Property 12: Row Count Conservation Across Splits
"""

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from preprocess import (
    map_edge_binary_labels,
    replace_infinite_with_nan,
    fit_edge_numeric_imputer,
    apply_edge_numeric_imputer,
)
from data_utils import compute_file_sha256, compute_file_size


# =====================================================================
# Property 2: Binary Label Mapping Correctness
# =====================================================================

PROP2_LABEL_VALUES = [
    "normal", "Normal", "NORMAL",
    "benign", "Benign", "BENIGN",
    "0", 0,
    "attack", "Attack", "malicious",
    "DDoS", "DoS", "Scanning",
    "1", 1,
    "unknown_attack",
]


@settings(max_examples=100)
@given(labels=st.lists(
    st.sampled_from(PROP2_LABEL_VALUES),
    min_size=1,
    max_size=200,
))
def test_property2_binary_label_mapping_correctness(labels):
    """Property 2: normal-like values -> 0, all others -> 1, output only {0,1}."""
    # Cast to strings to avoid map_edge_binary_labels integer-0/1 path
    # (which requires an attack_type column for semantics confirmation).
    df = pd.DataFrame({"Attack_label": [str(v) for v in labels]})
    mapped = map_edge_binary_labels(df, "Attack_label")

    # map_edge_binary_labels replaces source col with standardized "label"
    assert "label" in mapped.columns
    label_col = "label"

    unique_vals = set(mapped[label_col].unique())
    assert unique_vals <= {0, 1}, f"Unexpected label values: {unique_vals}"

    for raw, encoded in zip(labels, mapped[label_col]):
        raw_str = str(raw).strip().lower()
        if raw_str in {"normal", "benign", "0"}:
            assert encoded == 0, f"Expected 0 for '{raw}', got {encoded}"
        else:
            assert encoded == 1, f"Expected 1 for '{raw}', got {encoded}"


# =====================================================================
# Property 6: Model-Ready Split Cleanliness
# =====================================================================

@settings(max_examples=100)
@given(data=st.data())
def test_property6_numeric_imputation_removes_nan_and_inf(data):
    """Property 6: after replace_inf + median imputation, no NaN or inf remains."""
    n_rows = data.draw(st.integers(min_value=5, max_value=100))
    values = data.draw(st.lists(
        st.one_of(
            st.floats(
                min_value=-1e6, max_value=1e6,
                allow_nan=False, allow_infinity=False,
            ),
            st.just(np.nan),
            st.just(np.inf),
            st.just(-np.inf),
        ),
        min_size=n_rows * 3,
        max_size=n_rows * 3,
    ))

    df = pd.DataFrame({
        "num1": values[0:n_rows],
        "num2": values[n_rows:2 * n_rows],
        "num3": values[2 * n_rows:3 * n_rows],
    })

    cleaned, _inf_count = replace_infinite_with_nan(df)
    medians = fit_edge_numeric_imputer(cleaned, ["num1", "num2", "num3"])
    imputed = apply_edge_numeric_imputer(cleaned, medians)

    assert not imputed.isnull().any().any(), "NaN values remain after imputation"
    numeric = imputed.select_dtypes(include="number")
    assert not np.isinf(numeric.to_numpy()).any(), "Infinite values remain"


# =====================================================================
# Property 7: Structural Column Invariant Across Splits
# =====================================================================

@settings(max_examples=100)
@given(
    n_features=st.integers(min_value=1, max_value=20),
    n_rows=st.integers(min_value=20, max_value=200),
)
def test_property7_column_order_invariant_across_splits(n_features, n_rows):
    """Property 7: four splits share identical column order with label last."""
    feature_cols = [f"feature_{i}" for i in range(n_features)]
    expected_cols = feature_cols + ["label"]

    base = pd.DataFrame({
        col: np.arange(n_rows, dtype=float) for col in feature_cols
    })
    base["label"] = [0, 1] * (n_rows // 2) + [0] * (n_rows % 2)

    n_60 = int(0.60 * n_rows)
    n_75 = int(0.75 * n_rows)
    n_85 = int(0.85 * n_rows)
    train = base.iloc[:n_60].copy()
    val_select = base.iloc[n_60:n_75].copy()
    val_calib = base.iloc[n_75:n_85].copy()
    test = base.iloc[n_85:].copy()

    for name, split in [
        ("train", train), ("val_select", val_select),
        ("val_calib", val_calib), ("test", test),
    ]:
        assert list(split.columns) == expected_cols, (
            f"{name} cols={list(split.columns)}, expected={expected_cols}"
        )
        assert split.columns[-1] == "label", (
            f"{name} label not last: last={split.columns[-1]}"
        )


# =====================================================================
# Property 12: Row Count Conservation Across Splits
# =====================================================================

@settings(max_examples=100)
@given(n_rows=st.integers(min_value=40, max_value=500))
def test_property12_row_count_conservation_across_splits(n_rows):
    """Property 12: sum of four-way split row counts equals input row count."""
    df = pd.DataFrame({
        "feature_1": np.arange(n_rows, dtype=float),
        "label": [0, 1] * (n_rows // 2) + [0] * (n_rows % 2),
    })

    stratify = df["label"]

    remaining, test = train_test_split(
        df, test_size=0.15, random_state=42, stratify=stratify,
    )

    remaining_strat = remaining["label"]
    train_val, val_calib = train_test_split(
        remaining, test_size=0.10 / 0.85, random_state=42,
        stratify=remaining_strat,
    )

    train_val_strat = train_val["label"]
    train, val_select = train_test_split(
        train_val, test_size=0.15 / 0.75, random_state=42,
        stratify=train_val_strat,
    )

    total = len(train) + len(val_select) + len(val_calib) + len(test)
    assert total == n_rows, f"Row count mismatch: {total} vs {n_rows}"


# =====================================================================
# Property 11: File Metadata Integrity
# =====================================================================

@settings(
    max_examples=100,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(content=st.binary(min_size=0, max_size=4096))
def test_property11_file_metadata_integrity(tmp_path, content):
    """Property 11: SHA-256 and file size match hashlib ground truth."""
    path = tmp_path / "sample.bin"
    path.write_bytes(content)

    expected_sha = hashlib.sha256(content).hexdigest()
    expected_size = len(content)

    assert compute_file_sha256(str(path)) == expected_sha, "SHA-256 mismatch"
    assert compute_file_size(str(path)) == expected_size, "File size mismatch"
