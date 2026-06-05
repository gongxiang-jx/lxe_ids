"""Tests for src/train.py and src/evaluate.py."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from train import (
    get_baseline_estimator,
    ALL_BASELINES,
    train_baseline,
    save_baseline_model,
    measure_model_size_mb,
)
from evaluate import (
    measure_inference_latency,
    compute_detection_metrics,
    plot_confusion_matrix,
)


class _DummyEst:
    def predict(self, X):
        return np.zeros(len(X), dtype=int)


# ============================================================================
# ModelFactory
# ============================================================================


class TestModelFactory:
    @pytest.mark.parametrize("name", ALL_BASELINES)
    def test_constructible(self, name):
        est = get_baseline_estimator(name, random_state=42, scale_pos_weight=2.0)
        assert est is not None

    def test_n_jobs_one(self):
        try:
            from train import xgb as _xgb, lgb as _lgb
        except ImportError:
            _xgb, _lgb = None, None
        names = ["logistic_regression", "random_forest"]
        if _xgb is not None:
            names.append("xgboost")
        if _lgb is not None:
            names.append("lightgbm_full")
        for name in names:
            est = get_baseline_estimator(name)
            assert getattr(est, "n_jobs", 1) == 1, f"{name} n_jobs != 1"


# ============================================================================
# LatencyMeasurement
# ============================================================================


class TestLatencyMeasurement:
    def test_returns_required_keys(self):
        X = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
        out = measure_inference_latency(_DummyEst(), X)
        for key in ["mean_ms", "std_ms", "n_jobs",
                     "n_repetitions", "n_kept_after_warmup"]:
            assert key in out, f"Missing key: {key}"

    def test_warmup_dropped(self):
        X = pd.DataFrame({"a": [1.0]})
        out = measure_inference_latency(
            _DummyEst(), X, n_repetitions=10, drop_warmup=True,
        )
        assert out["n_kept_after_warmup"] == 9

    def test_no_warmup_keeps_all(self):
        X = pd.DataFrame({"a": [1.0]})
        out = measure_inference_latency(
            _DummyEst(), X, n_repetitions=10, drop_warmup=False,
        )
        assert out["n_kept_after_warmup"] == 10

    def test_single_thread(self):
        X = pd.DataFrame({"a": [1.0]})
        out = measure_inference_latency(_DummyEst(), X)
        assert out["n_jobs"] == 1


# ============================================================================
# DetectionMetrics
# ============================================================================


class TestDetectionMetrics:
    def test_perfect_predictions(self):
        y_true = pd.Series([0, 0, 1, 1])
        y_pred = np.array([0, 0, 1, 1])
        m = compute_detection_metrics(y_true, y_pred)
        assert m["accuracy"] == 1.0
        assert m["f1_attack"] == 1.0
        assert m["macro_f1"] == 1.0

    def test_required_keys(self):
        y_true = pd.Series([0, 1, 0, 1])
        y_pred = np.array([0, 1, 1, 0])
        m = compute_detection_metrics(
            y_true, y_pred, y_proba=np.array([0.1, 0.9, 0.6, 0.4]),
        )
        for k in ["accuracy", "precision_attack", "recall_attack",
                   "f1_attack", "macro_f1", "mcc", "roc_auc", "pr_auc"]:
            assert k in m, f"Missing key: {k}"


# ============================================================================
# BaselineTrainingMinimal
# ============================================================================


class TestBaselineTrainingMinimal:
    def test_train_lr(self, tmp_path):
        rng = np.random.default_rng(42)
        X = pd.DataFrame(
            rng.normal(size=(100, 4)), columns=list("abcd"),
        )
        y = pd.Series((X["a"] + X["b"] > 0).astype(int))
        est, summary = train_baseline(
            "logistic_regression", X, y, n_iter=2, cv=2,
        )
        assert est is not None
        assert "best_cv_score" in summary
        path = save_baseline_model(est, "test", "lr_min", output_dir=tmp_path)
        assert path.exists()
        assert measure_model_size_mb(path) > 0


# ============================================================================
# Confusion Matrix
# ============================================================================


class TestPlotConfusionMatrix:
    def test_creates_file(self, tmp_path):
        y_true = pd.Series([0, 1, 0, 1] * 10)
        y_pred = np.array([0, 1, 0, 0] * 10)
        out = tmp_path / "cm.png"
        cm = plot_confusion_matrix(y_true, y_pred, "test_model", out)
        assert out.exists()
        assert cm.shape == (2, 2)
