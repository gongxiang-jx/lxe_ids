"""Non-interference tests for Edge-IIoTset integration.

Edge pipeline must not overwrite main/aux outputs.

Validates:
- Requirements 12.1, 12.2, 12.3, 13.10
- Edge preprocessing uses edge_ output prefix
- Edge EDA uses edge_iiot_ output prefix
- Existing main/aux split files are not overwritten
"""

import hashlib
import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import config
import preprocess
import eda
import download_data
import data_utils


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_synthetic_edge_df() -> pd.DataFrame:
    """Create a minimal synthetic DataFrame that satisfies Edge pipeline."""
    n_normal = 40
    n_attack = 40
    return pd.DataFrame({
        "label": [0] * n_normal + [1] * n_attack,
        "attack_type": ["normal"] * n_normal + ["DDoS"] * n_attack,
        "feature_1": list(range(n_normal + n_attack)),
        "feature_2": [float(x) for x in range(n_normal + n_attack)],
    })


def test_edge_output_paths_use_edge_prefix():
    """All Edge preprocessing output paths use edge_ prefix, not main_ / aux_."""
    source = inspect.getsource(preprocess.build_edge_dataset_splits)

    # f-string patterns: "edge_{s_name}.csv" and "edge_preprocess_metadata.json"
    assert '"edge_"' in source or "'edge_'" in source or "edge_" in source
    assert "edge_preprocess_metadata.json" in source
    assert "main_train" not in source
    assert "main_test" not in source
    assert "aux_train" not in source
    assert "aux_test" not in source


def test_edge_eda_output_prefix_is_edge_iiot():
    """Edge EDA uses dataset_key='edge_iiot' and edge_iiot_ output prefix."""
    source = inspect.getsource(eda.load_edge_iiot)
    assert '"edge_iiot"' in source or "'edge_iiot'" in source

    eda_source = inspect.getsource(eda)
    assert "edge_iiot" in eda_source


def test_existing_main_aux_files_not_overwritten(tmp_path, monkeypatch):
    """Edge pipeline does not overwrite existing main/aux split files."""
    # Create fake main/aux split files in tmp_path
    split_dir = tmp_path / "splits"
    split_dir.mkdir()

    main_train = split_dir / "main_train.csv"
    aux_train = split_dir / "aux_train.csv"
    main_train.write_text("main_original_content\n", encoding="utf-8")
    aux_train.write_text("aux_original_content\n", encoding="utf-8")

    main_hash_before = _sha256(main_train)
    aux_hash_before = _sha256(aux_train)

    # Monkeypatch SPLIT_DIR
    monkeypatch.setattr(config, "SPLIT_DIR", split_dir)

    # Monkeypatch ensure_dirs to avoid creating real directories
    monkeypatch.setattr(config, "ensure_dirs", lambda: None)

    # Build synthetic data
    df = _make_synthetic_edge_df()

    # Mock download_data functions
    def _mock_discover():
        return [{"path": str(tmp_path / "edge.csv"), "size": 100,
                 "sha256": "abc", "extension": ".csv"}]
    monkeypatch.setattr(download_data, "discover_edge_files", _mock_discover)

    def _mock_validate(files):
        return [f["path"] for f in files]
    monkeypatch.setattr(download_data, "validate_edge_files", _mock_validate)

    def _mock_select_and_load(paths):
        return df.copy(), [
            {"path": p, "size": 100, "sha256": "abc"} for p in paths
        ]
    monkeypatch.setattr(
        download_data, "select_and_load_edge_csv", _mock_select_and_load
    )

    # Mock normalize_all_columns (identity since our test data is clean)
    def _mock_normalize_all(dataframe, label_candidates=None,
                            attack_type_candidates=None):
        mapping = {c: c for c in dataframe.columns}
        return dataframe.copy(), mapping, []
    monkeypatch.setattr(data_utils, "normalize_all_columns", _mock_normalize_all)

    # Run Edge pipeline
    preprocess.build_edge_dataset_splits()

    # Assert main/aux files unchanged
    assert _sha256(main_train) == main_hash_before, (
        "main_train.csv was modified by Edge pipeline"
    )
    assert _sha256(aux_train) == aux_hash_before, (
        "aux_train.csv was modified by Edge pipeline"
    )

    # Assert edge output files exist
    assert (split_dir / "edge_train.csv").exists()
    assert (split_dir / "edge_val_select.csv").exists()
    assert (split_dir / "edge_val_calib.csv").exists()
    assert (split_dir / "edge_test.csv").exists()
    assert (split_dir / "edge_preprocess_metadata.json").exists()

    # Verify edge metadata is valid JSON
    import json
    meta = json.loads(
        (split_dir / "edge_preprocess_metadata.json").read_text(encoding="utf-8")
    )
    assert meta["dataset_key"] == "edge"
    assert meta["dataset_name"] == "Edge-IIoTset"
