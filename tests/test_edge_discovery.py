"""Unit tests for Edge-IIoTset file discovery and loading.

Tests cover:
- Empty/missing directory raises FileNotFoundError with instructions
- PCAP-only directory raises ValueError
- Single valid CSV loads successfully
- Multiple compatible CSVs concatenate
- Multiple incompatible CSVs raise ValueError
- No CSV with label column raises ValueError
- Raw file metadata includes path, size, sha256
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import pytest

# Ensure src/ is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from download_data import (
    discover_edge_files,
    has_kaggle_token,
    print_edge_download_instructions,
    select_and_load_edge_csv,
    validate_edge_files,
)
from data_utils import compute_file_sha256, compute_file_size


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def edge_dir(tmp_path, monkeypatch):
    """Create a temporary edge raw directory and patch config."""
    import config

    edge_raw = tmp_path / "data" / "raw" / "edge"
    edge_raw.mkdir(parents=True)
    monkeypatch.setattr(config, "EDGE_RAW_DIR", edge_raw)
    return edge_raw


def _write_csv(path: Path, columns: list[str], rows: int = 10) -> None:
    """Helper to write a simple CSV file."""
    import numpy as np

    data = {col: np.random.randint(0, 100, rows) for col in columns}
    df = pd.DataFrame(data)
    df.to_csv(path, index=False)


# =============================================================================
# Tests for discover_edge_files()
# =============================================================================


class TestDiscoverEdgeFiles:
    """Tests for discover_edge_files()."""

    def test_empty_directory_raises_filenotfounderror(self, edge_dir):
        """Empty directory raises FileNotFoundError with download instructions."""
        with pytest.raises(FileNotFoundError, match="No files found"):
            discover_edge_files()

    def test_missing_directory_creates_and_raises(self, tmp_path, monkeypatch):
        """Missing directory is created then raises FileNotFoundError."""
        import config

        edge_raw = tmp_path / "nonexistent" / "edge"
        monkeypatch.setattr(config, "EDGE_RAW_DIR", edge_raw)

        with pytest.raises(FileNotFoundError, match="No files found"):
            discover_edge_files()
        # Directory should have been created
        assert edge_raw.exists()

    def test_pcap_only_raises_valueerror(self, edge_dir):
        """PCAP-only directory raises ValueError mentioning tabular/CSV."""
        (edge_dir / "capture.pcap").write_bytes(b"\xd4\xc3\xb2\xa1" + b"\x00" * 100)
        (edge_dir / "other.pcapng").write_bytes(b"\x0a\x0d\x0d\x0a" + b"\x00" * 100)

        with pytest.raises(ValueError, match="PCAP"):
            discover_edge_files()

    def test_valid_csv_returns_metadata(self, edge_dir):
        """Valid CSV file returns metadata with path, size, sha256."""
        csv_path = edge_dir / "data.csv"
        _write_csv(csv_path, ["Attack_label", "feature_1", "feature_2"])

        result = discover_edge_files()

        assert len(result) == 1
        meta = result[0]
        assert meta["path"] == str(csv_path)
        assert meta["size"] == compute_file_size(csv_path)
        assert meta["sha256"] == compute_file_sha256(csv_path)
        assert meta["extension"] == ".csv"

    def test_mixed_files_returns_all(self, edge_dir):
        """Mixed CSV and PCAP files returns metadata for all."""
        csv_path = edge_dir / "data.csv"
        _write_csv(csv_path, ["label", "f1"])
        pcap_path = edge_dir / "capture.pcap"
        pcap_path.write_bytes(b"\x00" * 50)

        result = discover_edge_files()
        assert len(result) == 2


# =============================================================================
# Tests for validate_edge_files()
# =============================================================================


class TestValidateEdgeFiles:
    """Tests for validate_edge_files()."""

    def test_valid_csv_passes(self, edge_dir):
        """Valid CSV file passes validation."""
        csv_path = edge_dir / "data.csv"
        _write_csv(csv_path, ["label", "f1", "f2"])

        metadata = [{"path": str(csv_path), "size": 100, "sha256": "abc", "extension": ".csv"}]
        valid = validate_edge_files(metadata)
        assert len(valid) == 1
        assert valid[0] == str(csv_path)

    def test_pcap_filtered_out(self, edge_dir):
        """PCAP files are filtered out."""
        pcap_path = edge_dir / "capture.pcap"
        pcap_path.write_bytes(b"\x00" * 50)

        metadata = [{"path": str(pcap_path), "size": 50, "sha256": "abc", "extension": ".pcap"}]
        valid = validate_edge_files(metadata)
        assert len(valid) == 0

    def test_nonexistent_csv_filtered_out(self, edge_dir):
        """CSV path that doesn't exist is filtered out."""
        fake_path = str(edge_dir / "nonexistent.csv")
        metadata = [{"path": fake_path, "size": 0, "sha256": "abc", "extension": ".csv"}]
        valid = validate_edge_files(metadata)
        assert len(valid) == 0


# =============================================================================
# Tests for select_and_load_edge_csv()
# =============================================================================


class TestSelectAndLoadEdgeCsv:
    """Tests for select_and_load_edge_csv()."""

    def test_single_valid_csv_loads(self, edge_dir):
        """Single valid CSV with label column loads successfully."""
        csv_path = edge_dir / "data.csv"
        _write_csv(csv_path, ["Attack_label", "feature_1", "feature_2"])

        df, raw_meta = select_and_load_edge_csv([str(csv_path)])

        assert isinstance(df, pd.DataFrame)
        assert len(df) == 10
        # Columns are normalized after loading
        assert "attack_label" in df.columns
        assert len(raw_meta) == 1
        assert raw_meta[0]["path"] == str(csv_path)
        assert "size" in raw_meta[0]
        assert "sha256" in raw_meta[0]

    def test_no_label_column_raises_valueerror(self, edge_dir):
        """CSV without label column raises ValueError."""
        csv_path = edge_dir / "data.csv"
        _write_csv(csv_path, ["feature_1", "feature_2", "feature_3"])

        with pytest.raises(ValueError, match="recognized label column"):
            select_and_load_edge_csv([str(csv_path)])

    def test_multiple_compatible_csvs_concatenate(self, edge_dir):
        """Multiple CSVs with same schema concatenate."""
        cols = ["Attack_label", "feature_1", "feature_2"]
        csv1 = edge_dir / "part1.csv"
        csv2 = edge_dir / "part2.csv"
        _write_csv(csv1, cols, rows=5)
        _write_csv(csv2, cols, rows=7)

        df, raw_meta = select_and_load_edge_csv([str(csv1), str(csv2)])

        assert len(df) == 12  # 5 + 7
        assert len(raw_meta) == 2

    def test_multiple_incompatible_csvs_raise_valueerror(self, edge_dir):
        """Multiple CSVs with different schemas raise ValueError."""
        csv1 = edge_dir / "file1.csv"
        csv2 = edge_dir / "file2.csv"
        _write_csv(csv1, ["Attack_label", "feature_1", "feature_2"])
        _write_csv(csv2, ["label", "col_a", "col_b", "col_c"])

        with pytest.raises(ValueError, match="incompatible schemas"):
            select_and_load_edge_csv([str(csv1), str(csv2)])

    def test_raw_metadata_includes_checksum_and_size(self, edge_dir):
        """Raw file metadata includes correct checksum and file size."""
        csv_path = edge_dir / "data.csv"
        _write_csv(csv_path, ["Attack_label", "f1"])

        df, raw_meta = select_and_load_edge_csv([str(csv_path)])

        expected_size = compute_file_size(csv_path)
        expected_sha = compute_file_sha256(csv_path)
        assert raw_meta[0]["size"] == expected_size
        assert raw_meta[0]["sha256"] == expected_sha

    def test_empty_paths_raises_valueerror(self, edge_dir):
        """Empty path list raises ValueError."""
        with pytest.raises(ValueError, match="No valid CSV"):
            select_and_load_edge_csv([])

    def test_multi_csv_different_original_names_unified_after_normalization(self, edge_dir):
        """CSVs with different original column name variants merge to unified normalized names.

        "Attack label" and "attack-label" both normalize to "attack_label".
        After loading and normalization, the merged DataFrame should have only
        one "attack_label" column, not two different original-name columns.
        """
        import numpy as np

        # File 1 uses "Attack label"
        csv1 = edge_dir / "part1.csv"
        df1 = pd.DataFrame({"Attack label": [0, 1, 0], "feature_1": [10, 20, 30]})
        df1.to_csv(csv1, index=False)

        # File 2 uses "attack-label"
        csv2 = edge_dir / "part2.csv"
        df2 = pd.DataFrame({"attack-label": [1, 0, 1], "feature_1": [40, 50, 60]})
        df2.to_csv(csv2, index=False)

        df, raw_meta = select_and_load_edge_csv([str(csv1), str(csv2)])

        # After normalization, both should have "attack_label" column
        assert "attack_label" in df.columns
        # Should NOT have original variant names
        assert "Attack label" not in df.columns
        assert "attack-label" not in df.columns
        # Should have 6 rows (3 + 3)
        assert len(df) == 6

    def test_tsv_extension_ignored(self, edge_dir):
        """Files with .tsv extension are not loaded (only .csv supported)."""
        from download_data import validate_edge_files

        tsv_path = edge_dir / "data.tsv"
        tsv_path.write_text("col1\tcol2\n1\t2\n", encoding="utf-8")

        metadata = [{"path": str(tsv_path), "size": 20, "sha256": "abc", "extension": ".tsv"}]
        valid = validate_edge_files(metadata)
        assert len(valid) == 0

    def test_multi_csv_collision_resolved_same_order_compatible(self, edge_dir):
        """CSVs with non-critical collisions that resolve to identical ordered lists are compatible.

        File 1: columns ["foo", "FOO", "Attack_label"]
          → normalize_all_columns resolves to ["foo", "foo_2", "attack_label"]
        File 2: columns ["foo", "foo_2", "Attack_label"]
          → normalize_all_columns resolves to ["foo", "foo_2", "attack_label"]
        Same resolved list in same order → compatible, should concatenate.
        """
        csv1 = edge_dir / "part1.csv"
        df1 = pd.DataFrame({"foo": [1], "FOO": [2], "Attack_label": [0]})
        df1.to_csv(csv1, index=False)

        csv2 = edge_dir / "part2.csv"
        df2 = pd.DataFrame({"foo": [3], "foo_2": [4], "Attack_label": [1]})
        df2.to_csv(csv2, index=False)

        # Verify precondition: both resolve to the same ordered list
        from data_utils import normalize_all_columns as _nac
        h1 = pd.read_csv(csv1, nrows=0)
        h2 = pd.read_csv(csv2, nrows=0)
        r1, _, _ = _nac(h1)
        r2, _, _ = _nac(h2)
        assert list(r1.columns) == list(r2.columns), (
            f"Test precondition failed: {list(r1.columns)} != {list(r2.columns)}"
        )

        # Should concatenate successfully
        df, meta = select_and_load_edge_csv([str(csv1), str(csv2)])
        assert len(df) == 2
        assert list(df.columns) == ["foo", "foo_2", "attack_label"]

    def test_multi_csv_same_columns_different_order_raises(self, edge_dir):
        """CSVs with same resolved column names but different order are incompatible.

        File 1: resolved order ["attack_label", "feature_a", "feature_b"]
        File 2: resolved order ["feature_b", "feature_a", "attack_label"]
        Same set but different order → strict incompatibility → ValueError.
        """
        csv1 = edge_dir / "part1.csv"
        df1 = pd.DataFrame({"Attack_label": [0], "feature_a": [1], "feature_b": [2]})
        df1.to_csv(csv1, index=False)

        csv2 = edge_dir / "part2.csv"
        df2 = pd.DataFrame({"feature_b": [3], "feature_a": [4], "Attack_label": [1]})
        df2.to_csv(csv2, index=False)

        with pytest.raises(ValueError, match="incompatible"):
            select_and_load_edge_csv([str(csv1), str(csv2)])


# =============================================================================
# Tests for print_edge_download_instructions()
# =============================================================================


class TestPrintEdgeDownloadInstructions:
    """Tests for print_edge_download_instructions()."""

    def test_prints_ieee_dataport_url(self, capsys):
        """Output mentions IEEE DataPort URL."""
        print_edge_download_instructions()
        captured = capsys.readouterr()
        assert "ieee-dataport.org" in captured.out

    def test_prints_kaggle_url(self, capsys):
        """Output mentions Kaggle mirror URL."""
        print_edge_download_instructions()
        captured = capsys.readouterr()
        assert "kaggle.com" in captured.out

    def test_prints_target_directory(self, capsys):
        """Output mentions target directory."""
        print_edge_download_instructions()
        captured = capsys.readouterr()
        assert "data/raw/edge/" in captured.out

    def test_mentions_pcap_not_supported(self, capsys):
        """Output mentions PCAP files are not supported."""
        print_edge_download_instructions()
        captured = capsys.readouterr()
        assert "PCAP" in captured.out


# =============================================================================
# Tests for has_kaggle_token()
# =============================================================================


class TestHasKaggleToken:
    """Tests for Kaggle API token detection."""

    def test_no_token_returns_false(self, monkeypatch, tmp_path):
        """Returns False when no token is available."""
        monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
        monkeypatch.delenv("KAGGLE_KEY", raising=False)
        # Point home to a temp dir without .kaggle/kaggle.json
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        assert has_kaggle_token() is False

    def test_env_vars_returns_true(self, monkeypatch, tmp_path):
        """Returns True when KAGGLE_USERNAME and KAGGLE_KEY are set."""
        monkeypatch.setenv("KAGGLE_USERNAME", "testuser")
        monkeypatch.setenv("KAGGLE_KEY", "abc123")
        assert has_kaggle_token() is True

    def test_kaggle_json_returns_true(self, monkeypatch, tmp_path):
        """Returns True when ~/.kaggle/kaggle.json exists."""
        monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
        monkeypatch.delenv("KAGGLE_KEY", raising=False)
        kaggle_dir = tmp_path / ".kaggle"
        kaggle_dir.mkdir()
        kaggle_json = kaggle_dir / "kaggle.json"
        kaggle_json.write_text('{"username":"u","key":"k"}', encoding="utf-8")
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        assert has_kaggle_token() is True

    def test_download_instructions_mention_kaggle_cli_when_token(self, monkeypatch, capsys):
        """When token is available, instructions mention kaggle CLI command."""
        monkeypatch.setenv("KAGGLE_USERNAME", "testuser")
        monkeypatch.setenv("KAGGLE_KEY", "abc123")
        print_edge_download_instructions()
        captured = capsys.readouterr()
        assert "kaggle datasets download" in captured.out
