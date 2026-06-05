"""Unit tests for Edge-IIoTset EDA module.

Tests cover:
- load_edge_iiot() with valid CSV
- Degraded mode: no attack_type column -> empty category distribution, no crash
- Edge EDA uses edge_iiot dataset key
- Edge EDA does not overwrite main/aux output files
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import config
import eda


def _make_temp_edge_csv(tmp_path: Path, columns: list[str], data: list[list]) -> Path:
    """Create a temporary CSV file in tmp_path and point config.EDGE_RAW_DIR there."""
    edge_dir = tmp_path / "edge"
    edge_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(data, columns=columns)
    csv_path = edge_dir / "edge_iiotset_test.csv"
    df.to_csv(csv_path, index=False)
    return edge_dir


def test_load_edge_iiot_returns_correct_structure(tmp_path, monkeypatch):
    """load_edge_iiot() loads Edge CSV and returns expected structure."""
    edge_dir = _make_temp_edge_csv(
        tmp_path,
        columns=["label", "attack_type", "feature_1"],
        data=[[0, "Normal", 1.0], [1, "DDoS", 2.0], [0, "Normal", 3.0]],
    )
    monkeypatch.setattr(config, "EDGE_RAW_DIR", edge_dir)

    loaded_df, dataset_key, source, category_col = eda.load_edge_iiot()

    assert isinstance(loaded_df, pd.DataFrame)
    assert not loaded_df.empty
    assert dataset_key == "edge_iiot"
    assert isinstance(source, str)
    assert "Edge-IIoTset" in source
    assert category_col == "attack_type"


def test_degraded_mode_no_attack_type_no_crash(tmp_path, monkeypatch):
    """No attack_type column -> load_edge_iiot() returns category_col=None, no crash."""
    edge_dir = _make_temp_edge_csv(
        tmp_path,
        columns=["label", "feature_1"],
        data=[[0, 1.0], [1, 2.0], [0, 3.0]],
    )
    monkeypatch.setattr(config, "EDGE_RAW_DIR", edge_dir)

    loaded_df, dataset_key, source, category_col = eda.load_edge_iiot()

    assert isinstance(loaded_df, pd.DataFrame)
    assert not loaded_df.empty
    assert dataset_key == "edge_iiot"
    assert category_col is None


def test_edge_eda_dataset_key_is_edge_iiot(tmp_path, monkeypatch):
    """Edge EDA dataset_key is always 'edge_iiot'."""
    edge_dir = _make_temp_edge_csv(
        tmp_path,
        columns=["label", "attack_type", "feature_1"],
        data=[[0, "Normal", 1.0], [1, "DDoS", 2.0]],
    )
    monkeypatch.setattr(config, "EDGE_RAW_DIR", edge_dir)

    _df, dataset_key, _source, _category_col = eda.load_edge_iiot()

    assert dataset_key == "edge_iiot"


def test_edge_eda_does_not_overwrite_main_outputs(tmp_path, monkeypatch):
    """Edge EDA writes edge_iiot_ prefixed files and does not write generic files."""
    edge_dir = _make_temp_edge_csv(
        tmp_path,
        columns=["label", "attack_type", "feature_1"],
        data=[[0, "Normal", 1.0], [1, "DDoS", 2.0], [0, "Normal", 3.0]],
    )
    monkeypatch.setattr(config, "EDGE_RAW_DIR", edge_dir)

    table_dir = tmp_path / "tables"
    figure_dir = tmp_path / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(config, "OUTPUT_TABLE_DIR", table_dir)
    monkeypatch.setattr(config, "OUTPUT_FIGURE_DIR", figure_dir)

    # Monkeypatch ensure_dirs to avoid creating real project directories
    monkeypatch.setattr(config, "ensure_dirs", lambda: None)

    # Call main with --dataset edge
    eda.main(["--dataset", "edge"])

    created_tables = [p.name for p in table_dir.iterdir() if p.is_file()]
    created_figures = [p.name for p in figure_dir.iterdir() if p.is_file()]
    created_files = created_tables + created_figures

    # Must have edge_iiot_ prefixed files
    assert any(name.startswith("edge_iiot_") for name in created_files), (
        f"No edge_iiot_ prefixed files found. Created: {created_files}"
    )

    # Must NOT have main/aux prefix files
    assert not any(name.startswith("ton_iot_") for name in created_files), (
        f"Found ton_iot_ files: {created_files}"
    )
    assert not any(name.startswith("unsw_nb15_") for name in created_files), (
        f"Found unsw_nb15_ files: {created_files}"
    )

    # Must NOT have generic (unprefixed) output files
    for forbidden_name in [
        "eda_dataset_summary.csv",
        "eda_missing_values.csv",
        "eda_attack_category_distribution.csv",
        "eda_label_distribution.csv",
        "eda_numeric_summary.csv",
        "label_distribution.png",
        "attack_category_distribution.png",
    ]:
        assert forbidden_name not in created_files, (
            f"Generic output file '{forbidden_name}' found: {created_files}"
        )
