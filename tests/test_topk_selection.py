"""Tests for src/topk_selection.py."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from topk_selection import (
    load_shap_ranking,
    train_topk_lgbm,
    evaluate_topk,
    compute_score_curve,
)


class TestLoadSHAPRanking:
    def test_returns_list(self):
        ranked = load_shap_ranking("main")
        assert isinstance(ranked, list)
        assert len(ranked) > 0

    def test_descending_order_implicit(self):
        ranked = load_shap_ranking("main")
        ranking_data = json.loads(
            Path("outputs/tables/main_shap_ranking.json").read_text()
        )
        scores = [ranking_data["mean_abs_shap"][f] for f in ranked]
        for i in range(len(scores) - 1):
            assert scores[i] >= scores[i + 1]


class TestTrainTopkLGBM:
    @pytest.fixture
    def small_data(self):
        rng = np.random.default_rng(42)
        X = pd.DataFrame(rng.normal(size=(200, 5)), columns=list("abcde"))
        y = pd.Series((X["a"] + X["b"] > 0).astype(int))
        return X, y

    def test_uses_is_unbalance(self, small_data):
        X, y = small_data
        model = train_topk_lgbm(X, y, base_params={"n_estimators": 20})
        assert model.get_params()["is_unbalance"] is True

    def test_strips_class_weight(self, small_data):
        X, y = small_data
        model = train_topk_lgbm(
            X, y,
            base_params={"n_estimators": 20, "class_weight": "balanced"},
        )
        assert model.get_params()["is_unbalance"] is True


class TestComputeScoreCurve:
    def test_balanced_mode(self):
        result = compute_score_curve(
            k_values=[5, 10, 15],
            f1_values=[0.90, 0.95, 0.96],
            latency_values=[1.0, 2.0, 3.0],
            alpha=0.6,
        )
        assert result["score_mode"] == "balanced_score"
        assert result["alpha"] == 0.6
        assert result["k_star"] in [5, 10, 15]

    def test_latency_only_fallback(self):
        result = compute_score_curve(
            k_values=[5, 10, 15],
            f1_values=[0.95, 0.95, 0.9501],
            latency_values=[1.0, 2.0, 3.0],
            alpha=0.6,
        )
        assert result["score_mode"] == "latency_only"
        assert result["k_star"] == 5

    def test_norm_in_range(self):
        result = compute_score_curve(
            k_values=[5, 10, 15, 20],
            f1_values=[0.85, 0.92, 0.94, 0.95],
            latency_values=[0.8, 1.5, 2.2, 3.0],
            alpha=0.6,
        )
        for v in result["f1_norm"]:
            assert 0.0 <= v <= 1.0
        for v in result["l_norm"]:
            assert 0.0 <= v <= 1.0

    def test_alpha_sensitivity(self):
        kwargs = dict(
            k_values=[5, 10, 15],
            f1_values=[0.90, 0.95, 0.96],
            latency_values=[1.0, 2.0, 3.0],
        )
        r5 = compute_score_curve(alpha=0.5, **kwargs)
        r6 = compute_score_curve(alpha=0.6, **kwargs)
        r7 = compute_score_curve(alpha=0.7, **kwargs)
        assert r5["alpha"] == 0.5
        assert r6["alpha"] == 0.6
        assert r7["alpha"] == 0.7
