"""Tests for src/shap_ranking.py."""

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from shap_ranking import (
    load_r_star_features,
    train_preliminary_lightgbm,
    compute_shap_ranking,
    evaluate_ranking_stability,
)


class TestLoadRStarFeatures:
    def test_returns_list(self):
        r = load_r_star_features("main")
        assert isinstance(r, list)
        assert len(r) > 0

    def test_subset_of_metadata_features(self):
        meta = json.loads(
            Path("data/splits/main_preprocess_metadata.json").read_text()
        )
        feat_cols = set(meta["feature_columns"])
        r = load_r_star_features("main")
        assert set(r).issubset(feat_cols)


class TestPreliminaryLightGBM:
    @pytest.fixture
    def small_data(self):
        rng = np.random.default_rng(42)
        X = pd.DataFrame(rng.normal(size=(200, 5)), columns=list("abcde"))
        y = pd.Series((X["a"] + X["b"] > 0).astype(int))
        return X, y

    def test_trains_quickly(self, small_data):
        X, y = small_data
        model, summary = train_preliminary_lightgbm(
            X, y, n_iter=2, cv=2,
        )
        assert isinstance(model, lgb.LGBMClassifier)
        assert "best_params" in summary
        assert "best_cv_score" in summary

    def test_uses_is_unbalance(self, small_data):
        X, y = small_data
        model, _ = train_preliminary_lightgbm(X, y, n_iter=2, cv=2)
        assert model.get_params()["is_unbalance"] is True

    def test_no_class_weight_in_params(self, small_data):
        X, y = small_data
        model, summary = train_preliminary_lightgbm(
            X, y, n_iter=2, cv=2,
        )
        assert "class_weight" not in summary["best_params"]


class TestSHAPRanking:
    @pytest.fixture
    def trained_model(self):
        rng = np.random.default_rng(42)
        X = pd.DataFrame(rng.normal(size=(500, 5)), columns=list("abcde"))
        y = pd.Series((X["a"] + 0.5 * X["b"] > 0).astype(int))
        model = lgb.LGBMClassifier(n_estimators=20, n_jobs=1, verbose=-1)
        model.fit(X, y)
        return model, X

    def test_returns_required_keys(self, trained_model):
        model, X = trained_model
        result = compute_shap_ranking(model, X)
        for key in [
            "feature_columns", "mean_abs_shap", "ranked_features",
            "ranking", "n_samples_used",
        ]:
            assert key in result, f"Missing key: {key}"

    def test_ranking_has_no_duplicates(self, trained_model):
        model, X = trained_model
        result = compute_shap_ranking(model, X)
        ranks = list(result["ranking"].values())
        assert len(set(ranks)) == len(ranks)

    def test_ranking_is_1_indexed(self, trained_model):
        model, X = trained_model
        result = compute_shap_ranking(model, X)
        ranks = sorted(result["ranking"].values())
        assert ranks == list(range(1, len(ranks) + 1))


class TestRankingStability:
    @pytest.fixture
    def stability_data(self):
        rng = np.random.default_rng(42)
        X = pd.DataFrame(rng.normal(size=(500, 4)), columns=list("abcd"))
        y = pd.Series((X["a"] + 0.5 * X["b"] > 0).astype(int))
        return X, y

    def test_returns_required_keys(self, stability_data):
        X, y = stability_data
        result = evaluate_ranking_stability(
            X, y, feature_columns=list(X.columns),
            subset_ratio=0.5, n_repeats=3,
        )
        for key in [
            "rho_mean", "rho_min", "rho_max", "rho_values",
            "n_repeats", "subset_ratio", "per_repeat",
        ]:
            assert key in result, f"Missing key: {key}"

    def test_rho_in_range(self, stability_data):
        X, y = stability_data
        result = evaluate_ranking_stability(
            X, y, feature_columns=list(X.columns),
            subset_ratio=0.5, n_repeats=3,
        )
        assert -1.0 <= result["rho_min"] <= 1.0
        assert -1.0 <= result["rho_mean"] <= 1.0
        assert -1.0 <= result["rho_max"] <= 1.0

    def test_n_pairs_correct(self, stability_data):
        X, y = stability_data
        result = evaluate_ranking_stability(
            X, y, feature_columns=list(X.columns),
            subset_ratio=0.5, n_repeats=3,
        )
        assert result["n_pairs"] == 3
