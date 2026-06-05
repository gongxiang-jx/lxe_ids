"""Tests for src/shap_explanation.py."""

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from shap_explanation import (
    stratified_test_subset,
    compute_shap_values,
    select_representative_samples,
)


class TestStratifiedTestSubset:
    def test_preserves_ratio(self):
        df = pd.DataFrame({
            "label": [0] * 20 + [1] * 80,
            "x": np.random.randn(100),
        })
        sub = stratified_test_subset(df, n_samples=20)
        assert len(sub) > 0
        ratio = sub["label"].mean()
        assert abs(ratio - 0.8) < 0.2

    def test_no_subsample_when_smaller(self):
        df = pd.DataFrame({
            "label": [0, 1, 0, 1],
            "x": [0.1, 0.2, 0.3, 0.4],
        })
        sub = stratified_test_subset(df, n_samples=10)
        assert len(sub) == 4


class TestComputeShapValues:
    @pytest.fixture
    def trained_model(self):
        rng = np.random.default_rng(42)
        X = pd.DataFrame(rng.normal(size=(200, 5)), columns=list("abcde"))
        y = pd.Series((X["a"] + X["b"] > 0).astype(int))
        model = lgb.LGBMClassifier(n_estimators=20, n_jobs=1, verbose=-1)
        model.fit(X, y)
        return model, X

    def test_returns_correct_shape(self, trained_model):
        model, X = trained_model
        shap_arr, _ = compute_shap_values(model, X)
        assert shap_arr.shape[0] == len(X)
        assert shap_arr.shape[1] == X.shape[1]

    def test_returns_explainer(self, trained_model):
        model, X = trained_model
        _, explainer = compute_shap_values(model, X)
        assert explainer is not None


class TestSelectRepresentativeSamples:
    @pytest.fixture
    def trained_model(self):
        rng = np.random.default_rng(42)
        X = pd.DataFrame(rng.normal(size=(200, 5)), columns=list("abcde"))
        y = pd.Series((X["a"] + X["b"] > 0).astype(int))
        model = lgb.LGBMClassifier(n_estimators=20, n_jobs=1, verbose=-1)
        model.fit(X, y)
        return model, X, y

    def test_returns_some_cases(self, trained_model):
        model, X, y = trained_model
        cases = select_representative_samples(model, X, y)
        assert "TP" in cases or "TN" in cases

    def test_proba_range(self, trained_model):
        model, X, y = trained_model
        cases = select_representative_samples(model, X, y)
        for case_data in cases.values():
            assert 0.0 <= case_data["proba"] <= 1.0
