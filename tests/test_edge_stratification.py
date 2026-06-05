"""Unit tests for Edge-IIoTset composite stratification keys.

Tests cover:
- normal samples use the "normal" stratum
- attack samples use attack_type as stratum
- fallback to binary label when category counts are too small
- fallback to binary label when attack_type column is unavailable
- composite stratification when every category has sufficient samples
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from preprocess import build_composite_stratification_key


def _make_rows(label: int, attack_type: str, n: int) -> pd.DataFrame:
    """Create a DataFrame with n repeated rows."""
    return pd.DataFrame({
        "label": [label] * n,
        "attack_type": [attack_type] * n,
    })


def test_composite_key_normal_samples_get_normal_label(monkeypatch):
    """label=0 rows always map to 'normal' stratum."""
    df = pd.concat([
        _make_rows(0, "Normal", 10),
        _make_rows(1, "DDoS", 10),
        _make_rows(1, "PortScan", 10),
    ], ignore_index=True)
    # ensure MIN_SAMPLES_PER_STRATUM is small enough
    import config
    monkeypatch.setattr(config, "MIN_SAMPLES_PER_STRATUM", 1)

    key = build_composite_stratification_key(df, "label", "attack_type")

    assert all(key[df["label"] == 0] == "normal")


def test_composite_key_attack_samples_get_attack_type(monkeypatch):
    """label=1 rows map to their attack_type string."""
    df = pd.concat([
        _make_rows(0, "Normal", 10),
        _make_rows(1, "DDoS", 10),
        _make_rows(1, "PortScan", 10),
    ], ignore_index=True)
    import config
    monkeypatch.setattr(config, "MIN_SAMPLES_PER_STRATUM", 1)

    key = build_composite_stratification_key(df, "label", "attack_type")

    attack_keys = set(key[df["label"] == 1])
    assert "DDoS" in attack_keys
    assert "PortScan" in attack_keys


def test_fallback_to_binary_when_category_too_small(monkeypatch):
    """Fallback to binary when a category has fewer than MIN_SAMPLES_PER_STRATUM."""
    df = pd.concat([
        _make_rows(0, "Normal", 10),
        _make_rows(1, "DDoS", 10),
        _make_rows(1, "PortScan", 3),  # too small
    ], ignore_index=True)
    # MIN_SAMPLES_PER_STRATUM defaults to 10, so PortScan(3) < 10 triggers fallback
    # Normal(10) and DDoS(10) are fine individually, but PortScan(3) is not
    import config
    monkeypatch.setattr(config, "MIN_SAMPLES_PER_STRATUM", 5)

    key = build_composite_stratification_key(df, "label", "attack_type")

    # PortScan has only 3 < 5, fallback to binary
    assert set(key.unique()) <= {0, 1}
    assert "normal" not in set(key.astype(str))


def test_fallback_when_no_attack_type_col():
    """Returns binary label when attack_type_col is None."""
    df = pd.concat([
        _make_rows(0, "Normal", 10),
        _make_rows(1, "DDoS", 10),
    ], ignore_index=True)

    key = build_composite_stratification_key(df, "label", None)

    pd.testing.assert_series_equal(
        key.reset_index(drop=True),
        df["label"].reset_index(drop=True),
    )


def test_composite_key_sufficient_samples(monkeypatch):
    """Composite stratification used when every category has >= MIN_SAMPLES_PER_STRATUM."""
    df = pd.concat([
        _make_rows(0, "Normal", 10),
        _make_rows(1, "DDoS", 10),
        _make_rows(1, "PortScan", 10),
    ], ignore_index=True)
    import config
    monkeypatch.setattr(config, "MIN_SAMPLES_PER_STRATUM", 10)

    key = build_composite_stratification_key(df, "label", "attack_type")

    assert "normal" in set(key)
    assert "DDoS" in set(key)
    assert "PortScan" in set(key)
    assert set(key) != {0, 1}
