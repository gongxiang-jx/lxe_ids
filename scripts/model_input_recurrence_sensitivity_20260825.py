"""Recompute post hoc model-input recurrence sensitivity for LXE-IDS.

This audit compares exact feature vectors between the frozen training and test
splits.  Equality in a projected or discrete model-input space is described as
representation recurrence; it is not evidence that the source records are
duplicates.  The recurrent and non-recurrent rows remain subsets of the
canonical held-out test and are not independent test partitions.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


DATASETS = (
    ("main", "TON-IoT"),
    ("aux", "UNSW-NB15"),
    ("edge", "Edge-IIoTset"),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def recurrence_mask(
    train: pd.DataFrame, test: pd.DataFrame, features: list[str]
) -> np.ndarray:
    """Return a test-row mask for vectors that occur in the training split."""
    train_unique = train.loc[:, features].drop_duplicates()
    left = test.loc[:, features].reset_index(names="_test_row")
    joined = left.merge(
        train_unique.assign(_train_match=1),
        how="left",
        on=features,
        sort=False,
        validate="many_to_one",
    ).sort_values("_test_row")
    return joined["_train_match"].notna().to_numpy()


def singleton_opposite_label_count(
    train: pd.DataFrame, test: pd.DataFrame, features: list[str]
) -> int:
    """Count test rows whose training matches carry only the opposite label."""
    train_label_range = (
        train.groupby(features, dropna=False)["label"]
        .agg(["min", "max"])
        .reset_index()
    )
    joined = (
        test.loc[:, features + ["label"]]
        .reset_index(names="_test_row")
        .merge(
            train_label_range,
            how="left",
            on=features,
            sort=False,
            validate="many_to_one",
        )
        .sort_values("_test_row")
    )
    opposite = (
        joined["min"].notna()
        & (joined["min"] == joined["max"])
        & (joined["min"] != joined["label"])
    )
    return int(opposite.sum())


def classification_summary(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    count = int(len(y_true))
    f1_normal_den = 2 * tn + fp + fn
    f1_attack_den = 2 * tp + fp + fn
    f1_normal = 2 * tn / f1_normal_den if f1_normal_den else 0.0
    f1_attack = 2 * tp / f1_attack_den if f1_attack_den else 0.0
    return {
        "test_rows": count,
        "attack_rows": int(np.sum(y_true == 1)),
        "attack_prior": float(np.mean(y_true == 1)) if count else None,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "accuracy": float((tn + tp) / count) if count else None,
        "macro_f1": float((f1_normal + f1_attack) / 2) if count else None,
    }


def matched_vector_count(test: pd.DataFrame, features: list[str], mask: np.ndarray) -> int:
    return int(test.loc[mask, features].drop_duplicates().shape[0])


def build_audit(project_root: Path) -> dict[str, Any]:
    dataset_results: dict[str, Any] = {}
    source_files: dict[str, dict[str, str]] = {}

    for key, display_name in DATASETS:
        train_path = project_root / "data" / "splits" / f"{key}_train.csv"
        test_path = project_root / "data" / "splits" / f"{key}_test.csv"
        manifest_path = (
            project_root / "outputs" / "tables" / f"{key}_pipeline_manifest_v3.json"
        )
        model_path = project_root / "outputs" / "models" / f"final_lgbm_{key}_v3.joblib"

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        selected = list(manifest["selected_features"])
        train = pd.read_csv(train_path)
        test = pd.read_csv(test_path)
        admissible = [column for column in train.columns if column != "label"]

        full_mask = recurrence_mask(train, test, admissible)
        selected_mask = recurrence_mask(train, test, selected)

        model = joblib.load(model_path)
        prediction = np.asarray(model.predict(test.loc[:, selected]), dtype=int)
        truth = test["label"].to_numpy(dtype=int)

        selected_summaries = {
            "all_test": classification_summary(truth, prediction),
            "recurrent": classification_summary(
                truth[selected_mask], prediction[selected_mask]
            ),
            "non_recurrent": classification_summary(
                truth[~selected_mask], prediction[~selected_mask]
            ),
        }

        dataset_results[display_name] = {
            "dataset_key": key,
            "canonical_feature_budget": int(manifest["topk_k_star"]),
            "selected_features": selected,
            "admissible_model_input_space": {
                "feature_count": len(admissible),
                "recurrent_test_rows": int(full_mask.sum()),
                "recurrent_test_fraction": float(full_mask.mean()),
                "unique_recurrent_test_vectors": matched_vector_count(
                    test, admissible, full_mask
                ),
                "singleton_opposite_training_label_test_rows": (
                    singleton_opposite_label_count(train, test, admissible)
                ),
            },
            "selected_model_input_space": {
                "feature_count": len(selected),
                "recurrent_test_rows": int(selected_mask.sum()),
                "recurrent_test_fraction": float(selected_mask.mean()),
                "unique_recurrent_test_vectors": matched_vector_count(
                    test, selected, selected_mask
                ),
                "singleton_opposite_training_label_test_rows": (
                    singleton_opposite_label_count(train, test, selected)
                ),
                "descriptive_subsets": selected_summaries,
            },
        }

        source_files[display_name] = {
            "train_split": str(train_path.relative_to(project_root)).replace("\\", "/"),
            "train_split_sha256": sha256(train_path),
            "test_split": str(test_path.relative_to(project_root)).replace("\\", "/"),
            "test_split_sha256": sha256(test_path),
            "pipeline_manifest": str(manifest_path.relative_to(project_root)).replace(
                "\\", "/"
            ),
            "pipeline_manifest_sha256": sha256(manifest_path),
            "final_model": str(model_path.relative_to(project_root)).replace("\\", "/"),
            "final_model_sha256": sha256(model_path),
        }

    return {
        "audit_id": "model_input_recurrence_sensitivity_20260825",
        "generated_on": "2026-08-25",
        "audit_type": "post_hoc_descriptive_sensitivity",
        "comparison": "exact train-test equality in saved model-ready feature spaces",
        "interpretation_constraints": [
            "A recurrent selected-space vector need not be a duplicate source record; feature projection and discrete fields can create representation collisions.",
            "The recurrent and non-recurrent rows are post hoc subsets of the canonical held-out test, not newly sampled independent test partitions.",
            "Metric differences between the subsets are descriptive and may reflect class-prior and case-mix differences; they are not causal estimates of a recurrence effect.",
            "The canonical all-test metrics remain the primary benchmark results.",
        ],
        "source_files": source_files,
        "datasets": dataset_results,
    }


def csv_rows(audit: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for dataset, values in audit["datasets"].items():
        for space_key in ("admissible_model_input_space", "selected_model_input_space"):
            space = values[space_key]
            base = {
                "dataset": dataset,
                "dataset_key": values["dataset_key"],
                "input_space": space_key,
                "feature_count": space["feature_count"],
                "recurrent_test_rows": space["recurrent_test_rows"],
                "recurrent_test_fraction": space["recurrent_test_fraction"],
                "unique_recurrent_test_vectors": space["unique_recurrent_test_vectors"],
                "singleton_opposite_training_label_test_rows": space[
                    "singleton_opposite_training_label_test_rows"
                ],
                "post_hoc": True,
                "independent_test_partition": False,
            }
            if space_key == "admissible_model_input_space":
                rows.append({**base, "subset": "recurrence_summary"})
                continue
            for subset, summary in space["descriptive_subsets"].items():
                confusion = summary["confusion_matrix"]
                rows.append(
                    {
                        **base,
                        "subset": subset,
                        "test_rows": summary["test_rows"],
                        "attack_rows": summary["attack_rows"],
                        "attack_prior": summary["attack_prior"],
                        "tn": confusion["tn"],
                        "fp": confusion["fp"],
                        "fn": confusion["fn"],
                        "tp": confusion["tp"],
                        "accuracy": summary["accuracy"],
                        "macro_f1": summary["macro_f1"],
                    }
                )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    audit = build_audit(project_root)
    json_path = output_dir / "model_input_recurrence_sensitivity_20260825.json"
    csv_path = output_dir / "model_input_recurrence_sensitivity_20260825.csv"
    json_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    rows = csv_rows(audit)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(json_path)
    print(csv_path)


if __name__ == "__main__":
    main()
