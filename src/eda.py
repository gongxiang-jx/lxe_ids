from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

import config
from download_data import (
    discover_edge_files, validate_edge_files,
    select_and_load_edge_csv, select_preferred_edge_csv,
)
from data_utils import normalize_all_columns
from preprocess import detect_edge_label_column, detect_edge_attack_type_column

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover - handled at runtime for clearer CLI output.
    plt = None


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


MISSING_PLACEHOLDERS = {"-", "", "nan", "none", "null"}


def read_csv_safely(path: Path) -> Optional[pd.DataFrame]:
    try:
        return pd.read_csv(path, low_memory=False)
    except FileNotFoundError:
        print(f"[ERROR] CSV file not found: {path}")
    except pd.errors.EmptyDataError:
        print(f"[ERROR] CSV file is empty: {path}")
    except pd.errors.ParserError as exc:
        print(f"[ERROR] Failed to parse CSV file: {path}")
        print(f"        Details: {exc}")
    except Exception as exc:
        print(f"[ERROR] Failed to read CSV file: {path}")
        print(f"        {type(exc).__name__}: {exc}")
    return None


def print_missing_data_instructions(dataset: str) -> None:
    if dataset == "main":
        print("[ERROR] TON-IoT Network Traffic CSV was not found.")
        print(f"Expected file: {config.TON_IOT_NETWORK_FILE}")
        print("Place the TON-IoT Network Traffic CSV under data/raw/ton_iot/.")
        return

    print("[ERROR] UNSW-NB15 CSV files were not found.")
    print("Expected official train/test files:")
    print(f"- {config.UNSW_TRAIN_CSV}")
    print(f"- {config.UNSW_TEST_CSV}")
    print(f"Optional merged fallback file: {config.UNSW_MERGED_CSV}")
    print("\nFirst try:")
    print("python src/download_data.py")
    print("\nIf automatic download fails, manually download the official files from:")
    print("https://research.unsw.edu.au/projects/unsw-nb15-dataset")
    print("Then place UNSW_NB15_training-set.csv and UNSW_NB15_testing-set.csv in data/raw/.")


def load_main_ton_iot() -> tuple[Optional[pd.DataFrame], str, str, str]:
    df = read_csv_safely(config.TON_IOT_NETWORK_FILE)
    if df is None:
        print_missing_data_instructions("main")
        return None, "ton_iot", "missing", config.TYPE_COL

    df = df.copy()
    df["split_source"] = "main"
    return df, "ton_iot", "main TON-IoT Network Traffic", config.TYPE_COL


def load_aux_unsw() -> tuple[Optional[pd.DataFrame], str, str, str]:
    train_exists = config.UNSW_TRAIN_CSV.exists()
    test_exists = config.UNSW_TEST_CSV.exists()

    if train_exists and test_exists:
        train_df = read_csv_safely(config.UNSW_TRAIN_CSV)
        test_df = read_csv_safely(config.UNSW_TEST_CSV)
        if train_df is None or test_df is None:
            return None, "unsw_nb15", "auxiliary UNSW official train/test", config.ATTACK_CAT_COL

        train_df = train_df.copy()
        test_df = test_df.copy()
        train_df["split_source"] = "train"
        test_df["split_source"] = "test"
        df = pd.concat([train_df, test_df], axis=0, ignore_index=True)
        return df, "unsw_nb15", "auxiliary UNSW official train/test", config.ATTACK_CAT_COL

    if config.UNSW_MERGED_CSV.exists():
        df = read_csv_safely(config.UNSW_MERGED_CSV)
        if df is None:
            return None, "unsw_nb15", "auxiliary UNSW merged", config.ATTACK_CAT_COL
        df = df.copy()
        if "split_source" not in df.columns:
            df["split_source"] = "merged"
        return df, "unsw_nb15", "auxiliary UNSW merged", config.ATTACK_CAT_COL

    print_missing_data_instructions("aux")
    return None, "unsw_nb15", "missing", config.ATTACK_CAT_COL


def load_edge_iiot() -> tuple[pd.DataFrame, str, str, str | None]:
    """Load Edge-IIoTset data for EDA.

    Returns
    -------
    tuple[pd.DataFrame, str, str, str | None]
        - DataFrame with normalized column names
        - dataset_key string: ``"edge_iiot"``
        - source description string
        - category_col: detected attack_type column name, or None if not found
    """
    try:
        file_metadata = discover_edge_files()
        valid_paths = validate_edge_files(file_metadata)
        preferred = select_preferred_edge_csv(valid_paths)
        df, raw_meta = select_and_load_edge_csv(preferred)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            "Edge-IIoTset raw CSV not found. Please place the Edge-IIoTset CSV "
            "under the configured EDGE_RAW_DIR before running Edge EDA."
        ) from exc

    # Defensive normalization (select_and_load_edge_csv normalizes internally)
    df, original_to_normalized, warnings = normalize_all_columns(df)

    normalized_cols = list(df.columns)
    label_col, _ = detect_edge_label_column(normalized_cols)
    attack_type_col, _ = detect_edge_attack_type_column(normalized_cols)

    source_desc = "Edge-IIoTset (secondary IoT/IIoT validation dataset)"

    return df, "edge_iiot", source_desc, attack_type_col


def load_eda_data(dataset: str) -> tuple[Optional[pd.DataFrame], str, str, str]:
    if dataset == "main":
        return load_main_ton_iot()
    if dataset == "aux":
        return load_aux_unsw()
    if dataset == "edge":
        df, dataset_key, source_desc, attack_type_col = load_edge_iiot()
        return df, dataset_key, source_desc, attack_type_col or ""
    raise ValueError(f"Unsupported dataset: {dataset}")


def grouped_distribution_table(df: pd.DataFrame, column: str) -> pd.DataFrame:
    tables = []
    groups = [("all", df)]
    if "split_source" in df.columns:
        groups.extend((str(name), group) for name, group in df.groupby("split_source", sort=False))

    for split_source, group in groups:
        counts = group[column].value_counts(dropna=False)
        percentages = group[column].value_counts(dropna=False, normalize=True) * 100
        table = pd.DataFrame(
            {
                "split_source": split_source,
                column: counts.index.astype(str),
                "count": counts.to_numpy(dtype=int),
                "percentage": percentages.to_numpy(dtype=float).round(4),
            }
        )
        tables.append(table)

    if not tables:
        return pd.DataFrame(columns=["split_source", column, "count", "percentage"])
    return pd.concat(tables, ignore_index=True)


def save_bar_plot(table: pd.DataFrame, x_col: str, y_col: str, title: str, path: Path) -> None:
    if plt is None:
        print(f"[WARNING] matplotlib is not installed; skipping figure: {path}")
        return

    if table.empty:
        print(f"[WARNING] No data available for figure: {path}")
        return

    fig_width = max(6, min(12, 0.7 * len(table)))
    fig, ax = plt.subplots(figsize=(fig_width, 4), dpi=150)
    ax.bar(table[x_col].astype(str), table[y_col], color="#4C78A8")
    ax.set_title(title)
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def dataset_non_feature_cols(dataset_key: str) -> list[str]:
    """Return dataset-specific non-feature columns."""
    return list(config.DATASET_NON_FEATURE_COLS.get(dataset_key, config.NON_FEATURE_COLS))


def dataset_high_cardinality_cols(dataset_key: str) -> list[str]:
    """Return dataset-specific high-cardinality columns excluded from model input."""
    return list(config.DATASET_HIGH_CARDINALITY_COLS.get(dataset_key, []))


def model_feature_frame(
    df: pd.DataFrame,
    *,
    dataset_key: str,
    exclude_high_cardinality: bool,
) -> pd.DataFrame:
    excluded = set(dataset_non_feature_cols(dataset_key)) | {"split_source"}
    if exclude_high_cardinality:
        excluded.update(dataset_high_cardinality_cols(dataset_key))
    return df.drop(columns=[col for col in excluded if col in df.columns])


def label_category_consistency(df: pd.DataFrame, *, dataset_key: str, category_col: str) -> object:
    """Check TON-IoT type=normal and label=0 consistency for EDA reporting."""
    if dataset_key != "ton_iot":
        return ""
    if config.LABEL_COL not in df.columns or category_col not in df.columns:
        return False

    normal_labels = {str(value).strip().lower() for value in config.NORMAL_LABELS}
    type_is_normal = df[category_col].astype(str).str.strip().str.lower().isin(normal_labels)
    label_is_normal = df[config.LABEL_COL].astype(str).str.strip().str.lower().isin(normal_labels)
    return bool((type_is_normal == label_is_normal).all())


def make_dataset_summary(df: pd.DataFrame, *, dataset_key: str, category_col: str) -> pd.DataFrame:
    groups = [("all", df)]
    if "split_source" in df.columns:
        groups.extend((str(name), group) for name, group in df.groupby("split_source", sort=False))

    rows = []
    for split_source, group in groups:
        candidate_df = model_feature_frame(
            group,
            dataset_key=dataset_key,
            exclude_high_cardinality=False,
        )
        feature_df = model_feature_frame(
            group,
            dataset_key=dataset_key,
            exclude_high_cardinality=True,
        )
        numeric_input_feature_count = int(feature_df.select_dtypes(include=[np.number]).shape[1])
        categorical_input_feature_count = int(feature_df.shape[1] - numeric_input_feature_count)
        original_columns = int(group.shape[1] - (1 if "split_source" in group.columns else 0))
        rows.append(
            {
                "split_source": split_source,
                "n_rows": int(group.shape[0]),
                "n_columns": int(group.shape[1]),
                "original_columns": original_columns,
                "label_col_exists": config.LABEL_COL in group.columns,
                "category_col": category_col,
                "category_col_exists": category_col in group.columns,
                "duplicate_rows": int(group.duplicated().sum()),
                "candidate_feature_count": int(candidate_df.shape[1]),
                "model_input_feature_count": int(feature_df.shape[1]),
                "numeric_input_feature_count": numeric_input_feature_count,
                "categorical_input_feature_count": categorical_input_feature_count,
                "high_cardinality_excluded_count": int(candidate_df.shape[1] - feature_df.shape[1]),
                "label_category_consistency_verified": label_category_consistency(
                    group,
                    dataset_key=dataset_key,
                    category_col=category_col,
                ),
            }
        )

    return pd.DataFrame(rows)


def make_missing_values_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    total_rows = len(df)
    for column in df.columns:
        missing_count = int(df[column].isna().sum())
        placeholder_count = 0
        if pd.api.types.is_object_dtype(df[column]) or pd.api.types.is_string_dtype(df[column]):
            normalized = df[column].astype(str).str.strip().str.lower()
            placeholder_count = int(normalized.isin(MISSING_PLACEHOLDERS).sum())

        total_missing_like = missing_count + placeholder_count
        if total_missing_like > 0:
            rows.append(
                {
                    "column": column,
                    "missing_count": missing_count,
                    "placeholder_count": placeholder_count,
                    "missing_like_count": total_missing_like,
                    "missing_like_percentage": round(
                        (total_missing_like / total_rows * 100) if total_rows else 0.0,
                        4,
                    ),
                }
            )

    return pd.DataFrame(
        rows,
        columns=[
            "column",
            "missing_count",
            "placeholder_count",
            "missing_like_count",
            "missing_like_percentage",
        ],
    ).sort_values("missing_like_count", ascending=False, ignore_index=True)


def make_numeric_summary(df: pd.DataFrame, *, dataset_key: str) -> pd.DataFrame:
    numeric_df = model_feature_frame(
        df,
        dataset_key=dataset_key,
        exclude_high_cardinality=True,
    ).select_dtypes(include=[np.number])
    if numeric_df.empty:
        return pd.DataFrame()

    summary = numeric_df.describe().T.reset_index().rename(columns={"index": "column"})
    inf_counts = np.isinf(numeric_df.to_numpy(dtype=float, copy=False)).sum(axis=0)
    summary["infinite_count"] = inf_counts.astype(int)
    return summary


def save_tables(
    dataset_key: str,
    dataset_summary: pd.DataFrame,
    label_distribution: pd.DataFrame,
    category_distribution: pd.DataFrame,
    missing_values: pd.DataFrame,
    numeric_summary: pd.DataFrame,
    *,
    write_generic: bool,
) -> list[Path]:
    config.OUTPUT_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "eda_dataset_summary.csv": dataset_summary,
        "eda_label_distribution.csv": label_distribution,
        "eda_attack_category_distribution.csv": category_distribution,
        "eda_missing_values.csv": missing_values,
        "eda_numeric_summary.csv": numeric_summary,
    }

    paths = []
    for filename, table in outputs.items():
        dataset_path = config.OUTPUT_TABLE_DIR / f"{dataset_key}_{filename}"
        table.to_csv(dataset_path, index=False)
        paths.append(dataset_path)

        if write_generic:
            generic_path = config.OUTPUT_TABLE_DIR / filename
            table.to_csv(generic_path, index=False)
            paths.append(generic_path)

    return paths


def save_figures(
    dataset_key: str,
    label_distribution: pd.DataFrame,
    category_distribution: pd.DataFrame,
    *,
    category_col: str,
    write_generic: bool,
) -> list[Path]:
    config.OUTPUT_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    label_plot_data = label_distribution[label_distribution["split_source"] == "all"]
    category_plot_data = category_distribution[category_distribution["split_source"] == "all"]

    outputs = [
        (
            config.OUTPUT_FIGURE_DIR / f"{dataset_key}_label_distribution.png",
            label_plot_data,
            config.LABEL_COL,
            "Label Distribution",
        ),
        (
            config.OUTPUT_FIGURE_DIR / f"{dataset_key}_attack_category_distribution.png",
            category_plot_data,
            category_col,
            "Attack Category Distribution",
        ),
    ]

    paths = []
    for path, table, x_col, title in outputs:
        save_bar_plot(table, x_col, "count", title, path)
        paths.append(path)

    if write_generic:
        generic_outputs = [
            (
                config.OUTPUT_FIGURE_DIR / "label_distribution.png",
                label_plot_data,
                config.LABEL_COL,
                "Label Distribution",
            ),
            (
                config.OUTPUT_FIGURE_DIR / "attack_category_distribution.png",
                category_plot_data,
                category_col,
                "Attack Category Distribution",
            ),
        ]
        for path, table, x_col, title in generic_outputs:
            save_bar_plot(table, x_col, "count", title, path)
            paths.append(path)

    return paths


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LXE-IDS first-pass EDA.")
    parser.add_argument(
        "--dataset",
        choices=["main", "aux", "edge"],
        default="main",
        help="Dataset to analyze: main=TON-IoT, aux=UNSW-NB15, edge=Edge-IIoTset.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    config.ensure_dirs()

    df, dataset_key, source_mode, category_col = load_eda_data(args.dataset)
    if df is None:
        return 1

    split_counts = (
        df["split_source"].value_counts().to_dict()
        if "split_source" in df.columns
        else {}
    )
    print(f"Loaded data source: {source_mode}")
    print(f"Dataset key: {dataset_key}")
    print(f"Split rows: {split_counts}")
    print(f"Total rows: {df.shape[0]}")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"First 10 columns: {list(df.columns[:10])}")

    dataset_summary = make_dataset_summary(df, dataset_key=dataset_key, category_col=category_col)
    print("\nDataset summary:")
    print(dataset_summary.to_string(index=False))

    if config.LABEL_COL in df.columns:
        label_distribution = grouped_distribution_table(df, config.LABEL_COL)
    else:
        print(f"[WARNING] Missing label column: {config.LABEL_COL}")
        label_distribution = pd.DataFrame(
            columns=["split_source", config.LABEL_COL, "count", "percentage"]
        )

    if category_col in df.columns:
        category_distribution = grouped_distribution_table(df, category_col)
    else:
        if args.dataset == "edge":
            print("[WARNING] No attack_type column detected; "
                  "attack category distribution not available")
        else:
            print(f"[WARNING] Missing attack category column: {category_col}")
        category_distribution = pd.DataFrame(
            columns=["split_source", category_col, "count", "percentage"]
        )

    missing_values = make_missing_values_table(df)
    numeric_summary = make_numeric_summary(df, dataset_key=dataset_key)

    print("\nLabel distribution:")
    print(label_distribution.to_string(index=False))

    print("\nAttack category distribution:")
    print(category_distribution.to_string(index=False))
    print(f"\nNote: {category_col} is used only for EDA/category distribution analysis,")
    print("      not as an input feature for the binary classifier.")

    print("\nMissing or placeholder values:")
    if missing_values.empty:
        print("No missing or placeholder values found.")
    else:
        print(missing_values.head(20).to_string(index=False))

    print("\nNumeric summary:")
    if numeric_summary.empty:
        print("No numeric input-feature columns found.")
    else:
        print(numeric_summary.to_string(index=False))

    write_generic = args.dataset == "main"
    table_paths = save_tables(
        dataset_key,
        dataset_summary,
        label_distribution,
        category_distribution,
        missing_values,
        numeric_summary,
        write_generic=write_generic,
    )
    figure_paths = save_figures(
        dataset_key,
        label_distribution,
        category_distribution,
        category_col=category_col,
        write_generic=write_generic,
    )

    print("\nSaved tables:")
    for path in table_paths:
        print(f"- {path}")

    print("\nSaved figures:")
    for path in figure_paths:
        if path.exists():
            print(f"- {path}")
        else:
            print(f"- {path} (not created)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
