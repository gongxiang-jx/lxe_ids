"""Property-based tests for Edge-IIoTset column name normalization.

Tests cover:
- Property 1: Column Name Normalization is Idempotent and Deterministic
- Property 13: Column Normalization Collision Safety
"""

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.data_utils import normalize_all_columns, normalize_column_name




@settings(max_examples=100)
@given(name=st.text(min_size=1, max_size=50))
def test_normalize_column_name_idempotent(name: str):
    """Applying normalize_column_name twice yields the same result as once."""
    once = normalize_column_name(name)
    twice = normalize_column_name(once)
    assert twice == once, (
        f"Not idempotent: normalize('{name}') = '{once}', "
        f"normalize(normalize('{name}')) = '{twice}'"
    )


@settings(max_examples=100)
@given(name=st.text(min_size=1, max_size=50))
def test_normalize_column_name_properties(name: str):
    """Result is trimmed, lowercase, with spaces/hyphens replaced by underscores."""
    result = normalize_column_name(name)

    assert result == result.strip(), f"Result not trimmed: '{result}'"

    assert result == result.lower(), f"Result not lowercase: '{result}'"

    assert " " not in result, f"Spaces remain in result: '{result}'"

    assert "-" not in result, f"Hyphens remain in result: '{result}'"




@settings(max_examples=100)
@given(
    prefix=st.sampled_from(["attack_label", "label", "class", "attack"]),
    variant=st.sampled_from(["upper", "space", "hyphen"]),
)
def test_collision_on_label_candidate_raises_valueerror(prefix: str, variant: str):
    """When column names collide on a label/attack_type candidate, ValueError is raised."""
    if variant == "upper":
        col_variant = prefix.upper()
    elif variant == "space":
        col_variant = prefix.replace("_", " ")
    else:  # hyphen
        col_variant = prefix.replace("_", "-")

    if col_variant == prefix:
        return

    df = pd.DataFrame({prefix: [1, 2], col_variant: [3, 4]})

    with pytest.raises(ValueError, match="critical column"):
        normalize_all_columns(df)


@settings(max_examples=100)
@given(
    base_name=st.from_regex(r"[a-z][a-z0-9_]{0,10}", fullmatch=True),
    n_duplicates=st.integers(min_value=2, max_value=5),
)
def test_noncritical_collision_produces_unique_names(base_name: str, n_duplicates: int):
    """Non-critical collisions produce unique resolved names via numeric suffixes."""
    from src.config import EDGE_ATTACK_TYPE_CANDIDATES, EDGE_LABEL_CANDIDATES

    critical = set(EDGE_LABEL_CANDIDATES) | set(EDGE_ATTACK_TYPE_CANDIDATES)
    if base_name in critical:
        return

    columns = [base_name] + [
        base_name.upper() if i == 0 else base_name.replace("_", " ") + str(i)
        for i in range(n_duplicates - 1)
    ]

    normalized = [normalize_column_name(c) for c in columns]
    colliding_cols = [c for c, n in zip(columns, normalized) if n == base_name]

    if len(colliding_cols) < 2:
        return  # No actual collision to test

    df = pd.DataFrame({col: range(3) for col in colliding_cols})

    renamed_df, mapping, warnings = normalize_all_columns(df)

    final_names = list(renamed_df.columns)
    assert len(final_names) == len(set(final_names)), (
        f"Duplicate column names after collision resolution: {final_names}"
    )

    assert len(warnings) > 0, "Expected collision warnings but got none"


@settings(max_examples=100)
@given(
    col_names=st.lists(
        st.from_regex(r"[a-z][a-z0-9]{0,8}", fullmatch=True),
        min_size=2,
        max_size=10,
        unique=True,
    )
)
def test_no_collision_no_warnings(col_names: list[str]):
    """When all columns have unique normalized names, no warnings are produced."""
    normalized = [normalize_column_name(c) for c in col_names]
    if len(set(normalized)) != len(normalized):
        return  # Skip if there happen to be collisions

    df = pd.DataFrame({col: range(3) for col in col_names})
    renamed_df, mapping, warnings = normalize_all_columns(df)

    assert len(warnings) == 0, f"Unexpected warnings: {warnings}"
    assert list(renamed_df.columns) == normalized



def test_suffix_collision_with_existing_column():
    """When suffix _2 already exists as a column, skip to _3.

    Columns: ["foo", "FOO", "foo_2"]
    - "foo" normalizes to "foo" (kept)
    - "FOO" normalizes to "foo" (collision → try "foo_2" but it's taken → use "foo_3")
    - "foo_2" normalizes to "foo_2" (no collision, kept)

    All final names must be unique. No two columns should be "foo_2".
    """
    df = pd.DataFrame({"foo": [1, 2], "FOO": [3, 4], "foo_2": [5, 6]})
    renamed_df, mapping, warnings = normalize_all_columns(df)

    final_names = list(renamed_df.columns)

    assert len(final_names) == len(set(final_names)), (
        f"Duplicate column names after collision resolution: {final_names}"
    )

    assert final_names.count("foo_2") <= 1, (
        f"'foo_2' appears more than once: {final_names}"
    )

    assert len(warnings) > 0, "Expected collision warnings but got none"

    assert mapping["foo_2"] == "foo_2"

    assert mapping["foo"] == "foo"

    assert mapping["FOO"] != "foo_2"
    assert mapping["FOO"].startswith("foo_")
