"""Tests for src/final_model.py."""

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from final_model import (
    load_top_k_star_features,
    train_final_lightgbm,
)


class TestLoadTopKStar:
    def test_returns_int_and_list(self):
        k_star, features = load_top_k_star_features("main")
        assert isinstance(k_star, int)
        assert isinstance(features, list)
        assert len(features) == k_star

    def test_k_star_positive(self):
        k_star, _ = load_top_k_star_features("main")
        assert k_star > 0


class TestTrainFinalLightGBM:
    @pytest.fixture
    def small_data(self):
        rng = np.random.default_rng(42)
        X = pd.DataFrame(rng.normal(size=(200, 5)), columns=list("abcde"))
        y = pd.Series((X["a"] + X["b"] > 0).astype(int))
        return X, y

    def test_uses_is_unbalance(self, small_data):
        X, y = small_data
        model, _ = train_final_lightgbm(X, y, n_iter=2, cv=2)
        assert model.get_params()["is_unbalance"] is True

    def test_no_class_weight_in_params(self, small_data):
        X, y = small_data
        model, summary = train_final_lightgbm(X, y, n_iter=2, cv=2)
        assert "class_weight" not in summary["best_params"]

    def test_returns_summary_keys(self, small_data):
        X, y = small_data
        _, summary = train_final_lightgbm(X, y, n_iter=2, cv=2)
        for key in [
            "best_params", "best_cv_score", "training_time_sec",
            "n_iter", "cv", "scoring", "n_features", "n_samples",
        ]:
            assert key in summary


class TestIndependentRetuning:
    def test_search_actually_runs(self):
        rng = np.random.default_rng(42)
        X = pd.DataFrame(rng.normal(size=(200, 5)), columns=list("abcde"))
        y = pd.Series((X["a"] + X["b"] > 0).astype(int))
        _, summary = train_final_lightgbm(X, y, n_iter=5, cv=2)
        assert summary["n_iter"] == 5
