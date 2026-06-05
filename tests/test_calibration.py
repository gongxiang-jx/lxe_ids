"""Tests for src/calibration.py."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from calibration import (
    compute_ece,
    PlattCalibrator,
    IsotonicCalibrator,
    make_calibrator,
    select_calibration_method,
    fit_final_calibrator,
)


class TestComputeECE:
    def test_perfect_calibration(self):
        y = np.concatenate([np.zeros(50), np.ones(50)])
        proba = np.concatenate([np.full(50, 0.0), np.full(50, 1.0)])
        ece = compute_ece(y, proba, n_bins=10)
        assert ece == pytest.approx(0.0, abs=1e-6)

    def test_worst_calibration(self):
        y = np.concatenate([np.zeros(50), np.ones(50)])
        proba = np.concatenate([np.ones(50), np.zeros(50)])
        ece = compute_ece(y, proba, n_bins=10)
        assert ece == pytest.approx(1.0, abs=1e-6)

    def test_returns_float_in_range(self):
        rng = np.random.default_rng(42)
        y = rng.integers(0, 2, size=200)
        proba = rng.uniform(0, 1, size=200)
        ece = compute_ece(y, proba)
        assert 0.0 <= ece <= 1.0


class TestCalibrators:
    @pytest.fixture
    def synthetic_data(self):
        rng = np.random.default_rng(42)
        n = 500
        y = rng.integers(0, 2, size=n)
        proba = np.clip(
            0.5 + 0.3 * (2 * y - 1) + rng.normal(0, 0.1, size=n), 0, 1,
        )
        return proba, y

    def test_platt_fits_and_predicts(self, synthetic_data):
        proba, y = synthetic_data
        cal = PlattCalibrator().fit(proba, y)
        p = cal.predict_proba(proba)
        assert p.shape == proba.shape
        assert np.all((p >= 0) & (p <= 1))

    def test_isotonic_fits_and_predicts(self, synthetic_data):
        proba, y = synthetic_data
        cal = IsotonicCalibrator().fit(proba, y)
        p = cal.predict_proba(proba)
        assert p.shape == proba.shape
        assert np.all((p >= 0) & (p <= 1))

    def test_isotonic_monotonic(self, synthetic_data):
        proba, y = synthetic_data
        cal = IsotonicCalibrator().fit(proba, y)
        sorted_p = np.sort(proba)
        cal_p = cal.predict_proba(sorted_p)
        assert all(
            cal_p[i] <= cal_p[i + 1] + 1e-9
            for i in range(len(cal_p) - 1)
        )


class TestMethodSelection:
    @pytest.fixture
    def synthetic_data(self):
        rng = np.random.default_rng(42)
        n = 500
        y = rng.integers(0, 2, size=n).astype(int)
        proba = np.clip(
            0.5 + 0.3 * (2 * y - 1) + rng.normal(0, 0.1, size=n), 0, 1,
        )
        return proba, y

    def test_returns_required_keys(self, synthetic_data):
        proba, y = synthetic_data
        result = select_calibration_method(proba, y, n_folds=3)
        assert "selected_method" in result
        assert "oof_results" in result
        assert "n_folds" in result
        assert result["selected_method"] in {"platt", "isotonic"}

    def test_oof_ece_per_method(self, synthetic_data):
        proba, y = synthetic_data
        result = select_calibration_method(proba, y, n_folds=3)
        for m in ["platt", "isotonic"]:
            assert m in result["oof_results"]
            assert "oof_ece" in result["oof_results"][m]
            assert "oof_brier" in result["oof_results"][m]
            assert 0.0 <= result["oof_results"][m]["oof_ece"] <= 1.0

    def test_selects_lowest_ece(self, synthetic_data):
        proba, y = synthetic_data
        result = select_calibration_method(proba, y, n_folds=3)
        sel = result["selected_method"]
        sel_ece = result["oof_results"][sel]["oof_ece"]
        for m, data in result["oof_results"].items():
            assert sel_ece <= data["oof_ece"] + 1e-12


class TestMakeCalibrator:
    def test_unknown_method_raises(self):
        with pytest.raises(ValueError):
            make_calibrator("unknown")
