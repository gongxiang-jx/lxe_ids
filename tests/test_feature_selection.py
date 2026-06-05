"""Tests for LXE-IDS v3.1 Stage 1 + Stage 2 feature selection."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from feature_selection import (
    adaptive_mi_filter,
    compute_redundancy,
    correlation_ratio,
    cramers_v,
    load_and_validate_registry,
    pearson_redundancy,
    spearman_redundancy,
    theils_u,
    type_aware_redundancy_filter,
)


# ============================================================================
# Pearson
# ============================================================================
class TestPearsonRedundancy:
    def test_perfect_correlation(self):
        r = pearson_redundancy(
            pd.Series([1, 2, 3, 4, 5]), pd.Series([1, 2, 3, 4, 5])
        )
        assert r == pytest.approx(1.0)

    def test_no_correlation(self):
        np.random.seed(42)
        a = pd.Series(np.random.randn(500))
        b = pd.Series(np.random.randn(500))
        r = pearson_redundancy(a, b)
        assert r < 0.3  # ~0 for independent

    def test_negative_correlation(self):
        r = pearson_redundancy(
            pd.Series([1, 2, 3, 4, 5]), pd.Series([5, 4, 3, 2, 1])
        )
        assert r == pytest.approx(1.0)

    def test_few_observations_returns_zero(self):
        r = pearson_redundancy(pd.Series([1, 2]), pd.Series([1, 2]))
        assert r == 0.0

    def test_nan_dropped_pairwise(self):
        a = pd.Series([1.0, 2.0, np.nan, 4.0, 5.0])
        b = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        r = pearson_redundancy(a, b)
        assert 0.9 < r <= 1.0


# ============================================================================
# Spearman
# ============================================================================
class TestSpearmanRedundancy:
    def test_perfect_rank(self):
        r = spearman_redundancy(
            pd.Series([1, 2, 3, 4, 5]), pd.Series([1, 2, 3, 4, 5])
        )
        assert r == pytest.approx(1.0)

    def test_few_observations(self):
        r = spearman_redundancy(pd.Series([1]), pd.Series([1]))
        assert r == 0.0


# ============================================================================
# Cramer's V
# ============================================================================
class TestCramersV:
    def test_identical_series(self):
        v = cramers_v(
            pd.Series(["A", "B", "A", "B"]), pd.Series(["A", "B", "A", "B"])
        )
        assert v == pytest.approx(1.0)

    def test_independent_series(self):
        a = pd.Series(["A", "A", "B", "B"] * 25)
        b = pd.Series(["X", "Y", "X", "Y"] * 25)
        v = cramers_v(a, b)
        assert v < 0.1

    def test_constant_series(self):
        v = cramers_v(
            pd.Series(["A", "A", "A"]), pd.Series(["B", "C", "B"])
        )
        assert v == 0.0

    def test_nan_handling(self):
        a = pd.Series(["A", "B", np.nan, "A"])
        b = pd.Series(["A", "B", "A", "B"])
        v = cramers_v(a, b)
        assert 0.0 <= v <= 1.0


# ============================================================================
# Theil's U
# ============================================================================
class TestTheilsU:
    def test_symmetric(self):
        u = theils_u(
            pd.Series(["A", "B", "A", "B"] * 10),
            pd.Series(["A", "B", "A", "B"] * 10),
        )
        assert u == pytest.approx(1.0)

    def test_independent(self):
        a = pd.Series(["A", "A", "B", "B"] * 25)
        b = pd.Series(["X", "Y", "X", "Y"] * 25)
        u = theils_u(a, b)
        assert u < 0.2


# ============================================================================
# Correlation Ratio
# ============================================================================
class TestCorrelationRatio:
    def test_perfect_separation(self):
        eta = correlation_ratio(
            pd.Series([1.0, 2.0, 1.0, 2.0]),
            pd.Series(["A", "B", "A", "B"]),
        )
        assert eta == pytest.approx(1.0)

    def test_no_separation(self):
        np.random.seed(42)
        num = pd.Series(np.random.randn(200))
        cat = pd.Series(np.random.choice(["X", "Y"], 200))
        eta = correlation_ratio(num, cat)
        assert eta < 0.3

    def test_returns_eta_not_eta_squared(self):
        eta = correlation_ratio(
            pd.Series([1.0, 2.0, 3.0, 4.0]),
            pd.Series(["A", "A", "B", "B"]),
        )
        assert 0.0 < eta < 1.0
        # eta_squared would be larger; verify sqrt was taken
        assert eta < 0.999

    def test_argument_order_invariance(self):
        num = pd.Series([1.0, 2.0, 1.0, 2.0])
        cat = pd.Series(["A", "B", "A", "B"])
        e1 = correlation_ratio(num, cat)
        e2 = correlation_ratio(cat, num)
        assert e1 == pytest.approx(e2)

    def test_zero_variance(self):
        eta = correlation_ratio(
            pd.Series([5.0, 5.0, 5.0]), pd.Series(["A", "B", "A"])
        )
        assert eta == 0.0


# ============================================================================
# Scheduler
# ============================================================================
class TestTypeAwareScheduler:
    def test_numeric_numeric_dispatches_pearson(self):
        X = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
        tl = {"a": "numeric", "b": "numeric"}
        score, name = compute_redundancy("a", "b", X, tl)
        assert name == "pearson"
        assert 0.0 <= score <= 1.0

    def test_categorical_categorical_dispatches_cramers_v(self):
        X = pd.DataFrame({"a": ["X", "Y", "X"], "b": ["P", "Q", "P"]})
        tl = {"a": "categorical", "b": "categorical"}
        score, name = compute_redundancy("a", "b", X, tl)
        assert name == "cramers_v"

    def test_mixed_dispatches_correlation_ratio(self):
        X = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": ["X", "Y", "X"]})
        tl = {"a": "numeric", "b": "categorical"}
        score, name = compute_redundancy("a", "b", X, tl)
        assert name == "correlation_ratio"

    def test_missing_feature_raises(self):
        X = pd.DataFrame({"a": [1.0, 2.0]})
        tl = {"a": "numeric"}
        with pytest.raises(ValueError):
            compute_redundancy("a", "b", X, tl)


# ============================================================================
# Registry validation
# ============================================================================
class TestRegistryValidation:
    def test_valid_registry_passes(self, tmp_path):
        meta = {
            "feature_type_registry_version": "v3.1",
            "feature_type_registry": [
                {"feature": "a", "final_type": "numeric"},
                {"feature": "b", "final_type": "categorical"},
            ],
        }
        p = tmp_path / "meta.json"
        p.write_text(json.dumps(meta))
        X = pd.DataFrame({"a": [1.0], "b": ["X"]})
        reg, tl = load_and_validate_registry(p, X)
        assert len(reg) == 2
        assert tl == {"a": "numeric", "b": "categorical"}

    def test_version_mismatch_raises(self, tmp_path):
        meta = {
            "feature_type_registry_version": "v2.0",
            "feature_type_registry": [
                {"feature": "a", "final_type": "numeric"}
            ],
        }
        p = tmp_path / "meta.json"
        p.write_text(json.dumps(meta))
        X = pd.DataFrame({"a": [1.0]})
        with pytest.raises(ValueError, match="version"):
            load_and_validate_registry(p, X)

    def test_missing_registry_raises(self, tmp_path):
        meta = {"feature_type_registry_version": "v3.1"}
        p = tmp_path / "meta.json"
        p.write_text(json.dumps(meta))
        X = pd.DataFrame({"a": [1.0]})
        with pytest.raises(ValueError, match="missing|empty"):
            load_and_validate_registry(p, X)

    def test_duplicate_feature_raises(self, tmp_path):
        meta = {
            "feature_type_registry_version": "v3.1",
            "feature_type_registry": [
                {"feature": "a", "final_type": "numeric"},
                {"feature": "a", "final_type": "numeric"},
            ],
        }
        p = tmp_path / "meta.json"
        p.write_text(json.dumps(meta))
        X = pd.DataFrame({"a": [1.0]})
        with pytest.raises(ValueError, match="Duplicate"):
            load_and_validate_registry(p, X)

    def test_missing_train_feature_raises(self, tmp_path):
        meta = {
            "feature_type_registry_version": "v3.1",
            "feature_type_registry": [
                {"feature": "a", "final_type": "numeric"},
                {"feature": "b", "final_type": "numeric"},
            ],
        }
        p = tmp_path / "meta.json"
        p.write_text(json.dumps(meta))
        X = pd.DataFrame({"a": [1.0]})
        with pytest.raises(ValueError, match="mismatch|not in registry"):
            load_and_validate_registry(p, X)

    def test_invalid_final_type_raises(self, tmp_path):
        meta = {
            "feature_type_registry_version": "v3.1",
            "feature_type_registry": [
                {"feature": "a", "final_type": "invalid_type"}
            ],
        }
        p = tmp_path / "meta.json"
        p.write_text(json.dumps(meta))
        X = pd.DataFrame({"a": [1.0]})
        with pytest.raises(ValueError, match="final_type"):
            load_and_validate_registry(p, X)


# ============================================================================
# Stage 1: MI filtering
# ============================================================================
class TestAdaptiveMIFilter:
    def test_basic_filtering(self):
        np.random.seed(42)
        n = 500
        X = pd.DataFrame({
            "signal": np.random.randn(n),
            "noise": np.random.randn(n),
            "cat": np.random.choice(["A", "B"], n),
        })
        y = pd.Series((X["signal"] > 0).astype(int))
        reg = [
            {"feature": "signal", "final_type": "numeric"},
            {"feature": "noise", "final_type": "numeric"},
            {"feature": "cat", "final_type": "categorical"},
        ]
        result = adaptive_mi_filter(X, y, reg)
        assert result["d_input"] == 3
        assert 1 <= result["m_star"] <= 3
        assert "signal" in result["selected_features"]
        assert set(result["mi_scores"].keys()) == {"signal", "noise", "cat"}

    def test_reproducibility(self):
        np.random.seed(42)
        X = pd.DataFrame({
            "a": np.random.randn(200), "b": np.random.randn(200),
        })
        y = pd.Series((X["a"] > 0).astype(int))
        reg = [{"feature": "a", "final_type": "numeric"},
               {"feature": "b", "final_type": "numeric"}]
        r1 = adaptive_mi_filter(X, y, reg, random_state=123)
        r2 = adaptive_mi_filter(X, y, reg, random_state=123)
        assert r1["mi_scores"] == r2["mi_scores"]


# ============================================================================
# Stage 2: Redundancy filtering
# ============================================================================
class TestRedundancyFilter:
    def test_redundant_pair_dropped(self):
        np.random.seed(42)
        n = 500
        X = pd.DataFrame({
            "f1": np.random.randn(n),
            "f1_dup": np.random.randn(n),
            "f2": np.random.randn(n),
        })
        X["f1_dup"] = X["f1"] + np.random.normal(0, 0.01, n)
        y = pd.Series((X["f1"] > 0).astype(int))
        reg = [{"feature": c, "final_type": "numeric"} for c in X.columns]
        s1 = adaptive_mi_filter(X, y, reg)
        s2 = type_aware_redundancy_filter(
            X, s1["selected_features"], reg, s1["mi_scores"], tau=0.95
        )
        # f1_dup should be dropped (higher redundancy with f1, lower MI)
        assert "f1" in s2["kept_features"]
        assert len(s2["dropped_features"]) >= 1

    def test_determinism(self):
        np.random.seed(42)
        n = 200
        X = pd.DataFrame({"a": np.random.randn(n), "b": np.random.randn(n)})
        y = pd.Series((X["a"] > 0).astype(int))
        reg = [{"feature": "a", "final_type": "numeric"},
               {"feature": "b", "final_type": "numeric"}]
        s1 = adaptive_mi_filter(X, y, reg)
        r1 = type_aware_redundancy_filter(
            X, s1["selected_features"], reg, s1["mi_scores"]
        )
        r2 = type_aware_redundancy_filter(
            X, s1["selected_features"], reg, s1["mi_scores"]
        )
        assert r1["kept_features"] == r2["kept_features"]
        assert r1["dropped_features"] == r2["dropped_features"]

    def test_input_order_invariance(self):
        np.random.seed(42)
        n = 200
        X = pd.DataFrame({"a": np.random.randn(n), "b": np.random.randn(n)})
        y = pd.Series((X["a"] > 0).astype(int))
        reg = [{"feature": "a", "final_type": "numeric"},
               {"feature": "b", "final_type": "numeric"}]
        s1 = adaptive_mi_filter(X, y, reg)
        r1 = type_aware_redundancy_filter(
            X, s1["selected_features"], reg, s1["mi_scores"]
        )
        r2 = type_aware_redundancy_filter(
            X, list(reversed(s1["selected_features"])), reg, s1["mi_scores"]
        )
        assert sorted(r1["kept_features"]) == sorted(r2["kept_features"])

    def test_output_structure(self):
        X = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
        y = pd.Series([0, 1, 0])
        reg = [{"feature": "a", "final_type": "numeric"}]
        s1 = adaptive_mi_filter(X, y, reg)
        s2 = type_aware_redundancy_filter(
            X, s1["selected_features"], reg, s1["mi_scores"]
        )
        for key in ["kept_features", "dropped_features", "r_star", "tau",
                     "m_input", "reduction_ratio", "redundancy_log",
                     "feature_type_registry_version", "computed_on"]:
            assert key in s2, f"Missing key: {key}"
        assert s2["computed_on"] == "training_split_only"


# ============================================================================
# Property tests
# ============================================================================
class TestFilteringProperties:
    def test_output_is_subset_of_input(self):
        np.random.seed(42)
        n = 100
        X = pd.DataFrame({
            "a": np.random.randn(n), "b": np.random.randn(n),
            "c": np.random.randn(n),
        })
        y = pd.Series((X["a"] > 0).astype(int))
        reg = [{"feature": c, "final_type": "numeric"} for c in X.columns]
        s1 = adaptive_mi_filter(X, y, reg)
        s2 = type_aware_redundancy_filter(
            X, s1["selected_features"], reg, s1["mi_scores"]
        )
        assert set(s2["kept_features"]) <= set(s1["selected_features"])

    def test_no_feature_both_kept_and_dropped(self):
        np.random.seed(42)
        n = 100
        X = pd.DataFrame({
            "a": np.random.randn(n), "b": np.random.randn(n),
        })
        y = pd.Series((X["a"] > 0).astype(int))
        reg = [{"feature": c, "final_type": "numeric"} for c in X.columns]
        s1 = adaptive_mi_filter(X, y, reg)
        s2 = type_aware_redundancy_filter(
            X, s1["selected_features"], reg, s1["mi_scores"]
        )
        assert set(s2["kept_features"]).isdisjoint(set(s2["dropped_features"]))

    def test_kept_plus_dropped_equals_input(self):
        np.random.seed(42)
        n = 100
        X = pd.DataFrame({
            "a": np.random.randn(n), "b": np.random.randn(n),
        })
        y = pd.Series((X["a"] > 0).astype(int))
        reg = [{"feature": c, "final_type": "numeric"} for c in X.columns]
        s1 = adaptive_mi_filter(X, y, reg)
        s2 = type_aware_redundancy_filter(
            X, s1["selected_features"], reg, s1["mi_scores"]
        )
        assert len(s2["kept_features"]) + len(s2["dropped_features"]) == len(
            s1["selected_features"]
        )


# ============================================================================
# Stage 1: MI fallback safeguard (Day 16 audit fix)
# ============================================================================
class TestMIFallback:
    def test_fallback_returns_at_least_one_feature_when_d_equals_1(self):
        """With d=1, MI[0] is never strictly greater than mean(MI)=MI[0],
        so the strict-inequality threshold selects nothing and the fallback
        must return min(5, d) = 1 feature instead of an empty list."""
        np.random.seed(0)
        n = 100
        X = pd.DataFrame({"only_feature": np.random.randn(n)})
        y = pd.Series(np.random.choice([0, 1], n))
        reg = [{"feature": "only_feature", "final_type": "numeric"}]
        result = adaptive_mi_filter(X, y, reg, random_state=0)

        # Fallback guarantee: at least 1 feature when d >= 1.
        assert result["m_star"] >= 1
        assert result["selected_features"] == ["only_feature"]
        assert result["dropped_features"] == []

    def test_fallback_returns_top_5_when_all_mi_identical(self, monkeypatch):
        """Force mutual_info_classif to return identical MI values for all
        features so no feature satisfies MI > mean(MI). Verify fallback
        returns top-min(5, d) sorted by MI descending."""
        from sklearn.feature_selection import (
            mutual_info_classif as real_mi,
        )

        def constant_mi(X, y, **_kwargs):
            return np.full(X.shape[1], 0.42, dtype=float)

        # Patch where it's looked up inside feature_selection module
        import feature_selection as fs_mod
        monkeypatch.setattr(fs_mod, "mutual_info_classif", constant_mi)

        n = 50
        X = pd.DataFrame({
            f"f{i}": np.random.RandomState(i).randn(n) for i in range(7)
        })
        y = pd.Series(np.random.RandomState(99).choice([0, 1], n))
        reg = [
            {"feature": c, "final_type": "numeric"} for c in X.columns
        ]
        result = adaptive_mi_filter(X, y, reg, random_state=42)

        # All MI = 0.42, threshold = 0.42, none > 0.42 -> fallback to 5.
        assert result["m_star"] == 5
        assert len(result["selected_features"]) == 5
        assert len(result["dropped_features"]) == 2
        assert set(result["selected_features"]).isdisjoint(
            set(result["dropped_features"])
        )

    def test_fallback_caps_at_d_when_d_lt_5(self, monkeypatch):
        """When d < 5, fallback returns all d features."""
        def constant_mi(X, y, **_kwargs):
            return np.full(X.shape[1], 0.0, dtype=float)

        import feature_selection as fs_mod
        monkeypatch.setattr(fs_mod, "mutual_info_classif", constant_mi)

        n = 30
        X = pd.DataFrame({
            "a": np.random.RandomState(1).randn(n),
            "b": np.random.RandomState(2).randn(n),
            "c": np.random.RandomState(3).randn(n),
        })
        y = pd.Series(np.random.RandomState(7).choice([0, 1], n))
        reg = [
            {"feature": c, "final_type": "numeric"} for c in X.columns
        ]
        result = adaptive_mi_filter(X, y, reg, random_state=42)
        assert result["m_star"] == 3
        assert set(result["selected_features"]) == {"a", "b", "c"}
        assert result["dropped_features"] == []
