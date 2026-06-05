"""Unit tests for Edge-IIoTset label detection and binary mapping.

Tests cover:
- detect_edge_label_column() with various column name variants
- ValueError raised when no label candidate matches
- detect_edge_attack_type_column() detection and None fallback
- map_edge_binary_labels() with string labels
- map_edge_binary_labels() with integer 0/1 labels (cannot-confirm error)
- Output label column is always named "label" with only int 0/1
"""

import sys
from pathlib import Path

# Add src/ to path so that preprocess.py can do `import config`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd
import pytest

from src.preprocess import (
    detect_edge_attack_type_column,
    detect_edge_label_column,
    map_edge_binary_labels,
)


# =============================================================================
# Tests for detect_edge_label_column()
# =============================================================================


class TestDetectEdgeLabelColumn:
    """Tests for detect_edge_label_column()."""

    def test_detects_attack_label(self):
        """Detects 'attack_label' as label column (first candidate)."""
        columns = ["feature_1", "attack_label", "feature_2"]
        label_col, original = detect_edge_label_column(columns)
        assert label_col == "attack_label"

    def test_detects_label(self):
        """Detects 'label' when 'attack_label' is not present."""
        columns = ["feature_1", "label", "feature_2"]
        label_col, original = detect_edge_label_column(columns)
        assert label_col == "label"

    def test_detects_class(self):
        """Detects 'class' when higher-priority candidates are absent."""
        columns = ["feature_1", "class", "feature_2"]
        label_col, original = detect_edge_label_column(columns)
        assert label_col == "class"

    def test_detects_attack(self):
        """Detects 'attack' as last-resort candidate."""
        columns = ["feature_1", "attack", "feature_2"]
        label_col, original = detect_edge_label_column(columns)
        assert label_col == "attack"

    def test_priority_order_attack_label_wins(self):
        """When multiple candidates present, 'attack_label' wins (first in list)."""
        columns = ["label", "attack_label", "class", "attack"]
        label_col, original = detect_edge_label_column(columns)
        assert label_col == "attack_label"

    def test_normalized_variant_attack_label_uppercase(self):
        """After normalization, 'ATTACK_LABEL' becomes 'attack_label'."""
        # Simulating that normalization already happened
        from src.data_utils import normalize_column_name

        original_name = "ATTACK_LABEL"
        normalized = normalize_column_name(original_name)
        columns = ["feature_1", normalized, "feature_2"]
        mapping = {original_name: normalized}
        label_col, orig = detect_edge_label_column(columns, original_to_normalized=mapping)
        assert label_col == "attack_label"
        assert orig == original_name

    def test_normalized_variant_attack_label_with_space(self):
        """After normalization, 'Attack label' becomes 'attack_label'."""
        from src.data_utils import normalize_column_name

        original_name = "Attack label"
        normalized = normalize_column_name(original_name)
        columns = ["feature_1", normalized, "feature_2"]
        mapping = {original_name: normalized}
        label_col, orig = detect_edge_label_column(columns, original_to_normalized=mapping)
        assert label_col == "attack_label"
        assert orig == original_name

    def test_normalized_variant_attack_hyphen_label(self):
        """After normalization, 'attack-label' becomes 'attack_label'."""
        from src.data_utils import normalize_column_name

        original_name = "attack-label"
        normalized = normalize_column_name(original_name)
        columns = ["feature_1", normalized, "feature_2"]
        mapping = {original_name: normalized}
        label_col, orig = detect_edge_label_column(columns, original_to_normalized=mapping)
        assert label_col == "attack_label"
        assert orig == original_name

    def test_raises_valueerror_when_no_match(self):
        """ValueError raised when no label candidate matches."""
        columns = ["feature_1", "feature_2", "some_col"]
        with pytest.raises(ValueError, match="Cannot auto-detect label column"):
            detect_edge_label_column(columns)

    def test_valueerror_includes_available_columns(self):
        """ValueError message includes available column names."""
        columns = ["col_a", "col_b", "col_c"]
        with pytest.raises(ValueError, match="col_a"):
            detect_edge_label_column(columns)

    def test_valueerror_includes_expected_candidates(self):
        """ValueError message includes expected candidates."""
        columns = ["col_a", "col_b"]
        with pytest.raises(ValueError, match="attack_label"):
            detect_edge_label_column(columns)

    def test_returns_original_name_from_mapping(self):
        """Returns original column name when mapping is provided."""
        columns = ["attack_label", "feature_1"]
        mapping = {"Attack_label": "attack_label", "Feature 1": "feature_1"}
        label_col, orig = detect_edge_label_column(columns, original_to_normalized=mapping)
        assert label_col == "attack_label"
        assert orig == "Attack_label"

    def test_returns_none_original_when_no_mapping(self):
        """Returns None for original name when no mapping provided."""
        columns = ["attack_label", "feature_1"]
        label_col, orig = detect_edge_label_column(columns)
        assert label_col == "attack_label"
        assert orig is None


# =============================================================================
# Tests for detect_edge_attack_type_column()
# =============================================================================


class TestDetectEdgeAttackTypeColumn:
    """Tests for detect_edge_attack_type_column()."""

    def test_detects_attack_type(self):
        """Detects 'attack_type' as first candidate."""
        columns = ["feature_1", "attack_type", "label"]
        col, orig = detect_edge_attack_type_column(columns)
        assert col == "attack_type"

    def test_detects_category(self):
        """Detects 'category' when 'attack_type' absent."""
        columns = ["feature_1", "category", "label"]
        col, orig = detect_edge_attack_type_column(columns)
        assert col == "category"

    def test_detects_attack_cat(self):
        """Detects 'attack_cat' as last candidate."""
        columns = ["feature_1", "attack_cat", "label"]
        col, orig = detect_edge_attack_type_column(columns)
        assert col == "attack_cat"

    def test_returns_none_when_no_match(self):
        """Returns None when no attack type candidate matches (degraded mode)."""
        columns = ["feature_1", "feature_2", "label"]
        col, orig = detect_edge_attack_type_column(columns)
        assert col is None
        assert orig is None

    def test_priority_order(self):
        """'attack_type' wins over 'category' and 'attack_cat'."""
        columns = ["attack_type", "category", "attack_cat"]
        col, orig = detect_edge_attack_type_column(columns)
        assert col == "attack_type"

    def test_returns_original_name_from_mapping(self):
        """Returns original column name when mapping is provided."""
        columns = ["attack_type", "feature_1"]
        mapping = {"Attack_type": "attack_type", "Feature 1": "feature_1"}
        col, orig = detect_edge_attack_type_column(columns, original_to_normalized=mapping)
        assert col == "attack_type"
        assert orig == "Attack_type"


# =============================================================================
# Tests for map_edge_binary_labels()
# =============================================================================


class TestMapEdgeBinaryLabels:
    """Tests for map_edge_binary_labels()."""

    def test_string_normal_maps_to_zero(self):
        """String 'normal' maps to 0."""
        df = pd.DataFrame({"attack_label": ["normal", "normal"], "f1": [1, 2]})
        result = map_edge_binary_labels(df, label_col="attack_label")
        assert list(result["label"]) == [0, 0]

    def test_string_benign_maps_to_zero(self):
        """String 'benign' maps to 0."""
        df = pd.DataFrame({"attack_label": ["benign", "benign"], "f1": [1, 2]})
        result = map_edge_binary_labels(df, label_col="attack_label")
        assert list(result["label"]) == [0, 0]

    def test_string_zero_maps_to_zero(self):
        """String '0' maps to 0."""
        df = pd.DataFrame({"attack_label": ["0", "0"], "f1": [1, 2]})
        result = map_edge_binary_labels(df, label_col="attack_label")
        assert list(result["label"]) == [0, 0]

    def test_string_ddos_maps_to_one(self):
        """String 'DDoS' maps to 1."""
        df = pd.DataFrame({"attack_label": ["DDoS", "DDoS"], "f1": [1, 2]})
        result = map_edge_binary_labels(df, label_col="attack_label")
        assert list(result["label"]) == [1, 1]

    def test_string_attack_maps_to_one(self):
        """String 'attack' maps to 1."""
        df = pd.DataFrame({"attack_label": ["attack", "attack"], "f1": [1, 2]})
        result = map_edge_binary_labels(df, label_col="attack_label")
        assert list(result["label"]) == [1, 1]

    def test_string_malicious_maps_to_one(self):
        """String 'malicious' maps to 1."""
        df = pd.DataFrame({"attack_label": ["malicious", "malicious"], "f1": [1, 2]})
        result = map_edge_binary_labels(df, label_col="attack_label")
        assert list(result["label"]) == [1, 1]

    def test_mixed_string_labels(self):
        """Mixed string labels map correctly."""
        df = pd.DataFrame({
            "attack_label": ["normal", "DDoS", "benign", "attack", "malicious"],
            "f1": [1, 2, 3, 4, 5],
        })
        result = map_edge_binary_labels(df, label_col="attack_label")
        assert list(result["label"]) == [0, 1, 0, 1, 1]

    def test_case_insensitive_string_mapping(self):
        """String mapping is case-insensitive."""
        df = pd.DataFrame({
            "attack_label": ["Normal", "NORMAL", "Benign", "BENIGN"],
            "f1": [1, 2, 3, 4],
        })
        result = map_edge_binary_labels(df, label_col="attack_label")
        assert list(result["label"]) == [0, 0, 0, 0]

    def test_output_column_named_label(self):
        """Output always has a column named 'label'."""
        df = pd.DataFrame({"attack_label": ["normal", "DDoS"], "f1": [1, 2]})
        result = map_edge_binary_labels(df, label_col="attack_label")
        assert "label" in result.columns

    def test_original_label_col_removed_when_different(self):
        """Original label column is removed when it differs from 'label'."""
        df = pd.DataFrame({"attack_label": ["normal", "DDoS"], "f1": [1, 2]})
        result = map_edge_binary_labels(df, label_col="attack_label")
        assert "attack_label" not in result.columns

    def test_output_label_dtype_is_int(self):
        """Output label column has int dtype."""
        df = pd.DataFrame({"attack_label": ["normal", "DDoS"], "f1": [1, 2]})
        result = map_edge_binary_labels(df, label_col="attack_label")
        assert result["label"].dtype in (int, "int64", "int32")

    def test_output_label_only_zero_and_one(self):
        """Output label column contains only 0 and 1."""
        df = pd.DataFrame({
            "attack_label": ["normal", "DDoS", "benign", "Ransomware", "XSS"],
            "f1": [1, 2, 3, 4, 5],
        })
        result = map_edge_binary_labels(df, label_col="attack_label")
        assert set(result["label"].unique()) == {0, 1}

    def test_integer_01_with_attack_type_confirmed(self):
        """Integer 0/1 labels confirmed via attack_type cross-reference."""
        df = pd.DataFrame({
            "attack_label": [0, 1, 0, 1],
            "attack_type": ["normal", "DDoS", "benign", "XSS"],
            "f1": [1, 2, 3, 4],
        })
        result = map_edge_binary_labels(
            df, label_col="attack_label", attack_type_col="attack_type"
        )
        assert list(result["label"]) == [0, 1, 0, 1]

    def test_integer_01_without_attack_type_raises_valueerror(self):
        """Integer 0/1 labels without attack_type raises ValueError."""
        df = pd.DataFrame({"attack_label": [0, 1, 0, 1], "f1": [1, 2, 3, 4]})
        with pytest.raises(ValueError, match="semantics cannot be verified"):
            map_edge_binary_labels(df, label_col="attack_label")

    def test_integer_01_with_none_attack_type_raises_valueerror(self):
        """Integer 0/1 labels with attack_type_col=None raises ValueError."""
        df = pd.DataFrame({"attack_label": [0, 1, 0, 1], "f1": [1, 2, 3, 4]})
        with pytest.raises(ValueError, match="semantics cannot be verified"):
            map_edge_binary_labels(df, label_col="attack_label", attack_type_col=None)

    def test_integer_01_inconsistent_with_attack_type_raises(self):
        """Integer 0/1 labels inconsistent with attack_type raises ValueError."""
        # label=1 but attack_type="normal" → inconsistency
        df = pd.DataFrame({
            "attack_label": [1, 1, 0, 0],
            "attack_type": ["normal", "DDoS", "normal", "XSS"],
            "f1": [1, 2, 3, 4],
        })
        with pytest.raises(ValueError, match="inconsistent"):
            map_edge_binary_labels(
                df, label_col="attack_label", attack_type_col="attack_type"
            )

    def test_label_col_is_label_string_values(self):
        """When label_col is already 'label', it gets replaced in-place."""
        df = pd.DataFrame({"label": ["normal", "DDoS"], "f1": [1, 2]})
        result = map_edge_binary_labels(df, label_col="label")
        assert "label" in result.columns
        assert list(result["label"]) == [0, 1]

    def test_preserves_other_columns(self):
        """Other columns in the DataFrame are preserved."""
        df = pd.DataFrame({
            "attack_label": ["normal", "DDoS"],
            "f1": [10, 20],
            "f2": [30, 40],
        })
        result = map_edge_binary_labels(df, label_col="attack_label")
        assert "f1" in result.columns
        assert "f2" in result.columns
        assert list(result["f1"]) == [10, 20]
        assert list(result["f2"]) == [30, 40]

    def test_raises_keyerror_for_missing_label_col(self):
        """Raises KeyError if label_col not in DataFrame."""
        df = pd.DataFrame({"f1": [1, 2], "f2": [3, 4]})
        with pytest.raises(KeyError, match="Label column not found"):
            map_edge_binary_labels(df, label_col="attack_label")
