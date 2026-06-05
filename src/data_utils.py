"""Shared utility functions for the LXE-IDS data pipeline.

This module holds functions needed by both ``src/download_data.py`` and
``src/preprocess.py``, avoiding circular imports between those two modules.

Functions:
    normalize_column_name  — Normalize a single column name string.
    normalize_all_columns  — Normalize all DataFrame columns with collision handling.
    compute_file_sha256    — Compute SHA-256 hex digest of a file.
    compute_file_size      — Return file size in bytes.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd


def normalize_column_name(name: str) -> str:
    """Normalize a column name: trim, lowercase, spaces/hyphens to underscore.

    This function is idempotent — applying it twice yields the same result as
    applying it once.
    """
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")


def normalize_all_columns(
    df: "pd.DataFrame",
    label_candidates: list[str] | None = None,
    attack_type_candidates: list[str] | None = None,
) -> tuple["pd.DataFrame", dict[str, str], list[str]]:
    """Normalize all DataFrame column names with collision detection.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame whose columns will be normalized.
    label_candidates : list[str] | None
        Column names considered label columns (collisions involving these
        are fatal).
    attack_type_candidates : list[str] | None
        Column names considered attack-type columns (collisions involving
        these are fatal).

    Returns
    -------
    tuple[pd.DataFrame, dict[str, str], list[str]]
        - Renamed DataFrame
        - Mapping from original column name to final normalized name
        - List of collision warning strings (empty if no collisions)
    """
    import config

    if label_candidates is None:
        label_candidates = config.EDGE_LABEL_CANDIDATES
    if attack_type_candidates is None:
        attack_type_candidates = config.EDGE_ATTACK_TYPE_CANDIDATES

    # Build set of critical column names (normalized forms of candidates)
    critical_names = set(label_candidates) | set(attack_type_candidates)

    # First pass: compute normalized name for each original column
    original_columns = list(df.columns)
    normalized_names = [normalize_column_name(col) for col in original_columns]

    # Detect collisions: group originals by their normalized name
    norm_to_originals: dict[str, list[int]] = {}
    for idx, norm_name in enumerate(normalized_names):
        norm_to_originals.setdefault(norm_name, []).append(idx)

    # Resolve collisions
    warnings: list[str] = []
    final_names: list[str] = list(normalized_names)
    # Track all names that are already "taken" to avoid suffix conflicts
    used_names: set[str] = set(normalized_names)

    for norm_name, indices in norm_to_originals.items():
        if len(indices) <= 1:
            continue

        # Collision detected — check if it involves a critical column
        if norm_name in critical_names:
            colliding_originals = [original_columns[i] for i in indices]
            raise ValueError(
                f"Column name collision on critical column '{norm_name}': "
                f"original columns {colliding_originals} all normalize to "
                f"'{norm_name}', which is a label or attack_type candidate. "
                f"Please resolve this conflict manually."
            )

        # Non-critical collision: first occurrence keeps the name,
        # subsequent occurrences get _2, _3, ... suffixes.
        # Must check that the generated suffix name doesn't already exist.
        for idx in indices[1:]:
            suffix_num = 2
            resolved_name = f"{norm_name}_{suffix_num}"
            # Keep incrementing until we find a name not already taken
            while resolved_name in used_names:
                suffix_num += 1
                resolved_name = f"{norm_name}_{suffix_num}"
            final_names[idx] = resolved_name
            used_names.add(resolved_name)
            colliding_original = original_columns[idx]
            warnings.append(
                f"Column '{colliding_original}' collides with "
                f"'{original_columns[indices[0]]}' after normalization "
                f"(both → '{norm_name}'). Resolved as '{resolved_name}'."
            )

    # Build mapping and rename DataFrame
    original_to_normalized = {
        original_columns[i]: final_names[i] for i in range(len(original_columns))
    }
    renamed_df = df.copy()
    renamed_df.columns = final_names

    return renamed_df, original_to_normalized, warnings


def compute_file_sha256(filepath: str | Path) -> str:
    """Compute and return the SHA-256 hex digest of a file.

    Reads the file in 64 KiB chunks to handle large files without
    excessive memory usage.

    Parameters
    ----------
    filepath : str | Path
        Path to the file to hash.

    Returns
    -------
    str
        Lowercase hex string of the SHA-256 digest.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        while True:
            chunk = f.read(65536)  # 64 KiB
            if not chunk:
                break
            sha256.update(chunk)
    return sha256.hexdigest()


def compute_file_size(filepath: str | Path) -> int:
    """Return the size of a file in bytes.

    Parameters
    ----------
    filepath : str | Path
        Path to the file.

    Returns
    -------
    int
        File size in bytes.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")
    return os.path.getsize(filepath)
