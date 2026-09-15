"""Validation helpers for experiment artifacts consumed by later stages.

Historical JSON files do not encode a code fingerprint.  Before a new
experiment reuses a Top-k or Final artifact, recompute the train-only Stage
1/2 feature set with the current implementation and verify the complete
artifact contract.  This prevents corrected selection code from being mixed
with models or metrics produced by an older protocol.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

import config
from feature_selection import (
    adaptive_mi_filter,
    load_and_validate_registry,
    type_aware_redundancy_filter,
)


ROOT = Path(__file__).resolve().parents[1]


def _rooted(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def _require_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Top-k artifact field {field!r} must be an integer")
    return value


def _require_v2_if_named(artifact: dict[str, Any], path: Path) -> None:
    if path.stem.endswith("_v2") and artifact.get("protocol_revision") != 2:
        raise ValueError(
            f"Artifact named as v2 lacks protocol_revision=2: {path}"
        )


def validate_topk_artifact_structure(
    artifact: dict[str, Any],
    dataset_key: str | None = None,
) -> None:
    """Validate internal Top-k invariants without reading experiment data."""
    if not isinstance(artifact, dict):
        raise TypeError("Top-k artifact must be a JSON object")
    artifact_dataset = artifact.get("dataset_key")
    if dataset_key is not None and artifact_dataset not in (None, dataset_key):
        raise ValueError(
            f"Top-k artifact dataset mismatch: expected {dataset_key!r}, "
            f"found {artifact_dataset!r}"
        )

    ranked = artifact.get("ranked_features")
    if not isinstance(ranked, list) or not ranked:
        raise ValueError("Top-k artifact ranked_features must be a non-empty list")
    if any(not isinstance(feature, str) or not feature for feature in ranked):
        raise ValueError("Top-k ranked_features must contain non-empty strings")
    if len(ranked) != len(set(ranked)):
        raise ValueError("Top-k ranked_features contains duplicate features")

    r_star = _require_int(artifact.get("r_star"), "r_star")
    if r_star != len(ranked):
        raise ValueError(
            f"Top-k r_star={r_star} but ranked_features has {len(ranked)} items"
        )
    k_star = _require_int(artifact.get("k_star"), "k_star")
    if not 1 <= k_star <= r_star:
        raise ValueError(f"Top-k k_star={k_star} is outside [1, r_star={r_star}]")

    selected = artifact.get("selected_features_at_k_star")
    if selected != ranked[:k_star]:
        raise ValueError(
            "Top-k selected_features_at_k_star is not the ranked_features prefix"
        )

    score_default = artifact.get("score_default")
    if isinstance(score_default, dict) and score_default.get("k_star") != k_star:
        raise ValueError("Top-k score_default.k_star disagrees with top-level k_star")

    per_k = artifact.get("per_k_results")
    if per_k is not None:
        if not isinstance(per_k, list) or not per_k:
            raise ValueError("Top-k per_k_results must be a non-empty list when present")
        observed_k: set[int] = set()
        for row in per_k:
            if not isinstance(row, dict):
                raise ValueError("Top-k per_k_results rows must be objects")
            k = _require_int(row.get("k"), "per_k_results[].k")
            if k in observed_k:
                raise ValueError(f"Top-k per_k_results contains duplicate k={k}")
            if not 1 <= k <= r_star:
                raise ValueError(f"Top-k per_k_results k={k} is outside [1, {r_star}]")
            if row.get("features") != ranked[:k]:
                raise ValueError(
                    f"Top-k per_k_results features for k={k} are not the ranking prefix"
                )
            observed_k.add(k)
        if k_star not in observed_k:
            raise ValueError(f"Top-k per_k_results does not contain selected k={k_star}")


def recompute_current_stage12(
    dataset_key: str,
    train_df: pd.DataFrame | None = None,
    random_state: int | None = None,
) -> dict[str, Any]:
    """Recompute the current train-only Stage 1/2 result for one dataset."""
    if train_df is None:
        train_path = _rooted(config.SPLIT_DIR / f"{dataset_key}_train.csv")
        train_df = pd.read_csv(train_path, low_memory=False)
    if config.LABEL_COL not in train_df.columns:
        raise KeyError(f"Training frame lacks {config.LABEL_COL!r}")

    X_train = train_df.drop(columns=[config.LABEL_COL])
    y_train = train_df[config.LABEL_COL].astype(int)
    metadata_path = _rooted(
        config.SPLIT_DIR / f"{dataset_key}_preprocess_metadata.json"
    )
    registry, _ = load_and_validate_registry(metadata_path, X_train)
    seed = config.RANDOM_STATE if random_state is None else random_state
    stage1 = adaptive_mi_filter(
        X_train,
        y_train,
        registry,
        random_state=seed,
    )
    stage2 = type_aware_redundancy_filter(
        X_train,
        stage1["selected_features"],
        registry,
        stage1["mi_scores"],
        tau=config.REDUNDANCY_TAU,
    )
    return {"stage1": stage1, "stage2": stage2}


def validate_topk_against_current_stage12(
    dataset_key: str,
    artifact: dict[str, Any],
    train_df: pd.DataFrame | None = None,
    random_state: int | None = None,
) -> dict[str, Any]:
    """Reject Top-k artifacts produced from a different Stage-1/2 result."""
    validate_topk_artifact_structure(artifact, dataset_key)
    current = recompute_current_stage12(dataset_key, train_df, random_state)
    current_features = set(current["stage2"]["kept_features"])
    artifact_features = set(artifact["ranked_features"])
    if current_features != artifact_features:
        raise RuntimeError(
            f"Stale {dataset_key} Top-k artifact: current Stage 1/2 produces "
            f"r*={len(current_features)}, artifact contains r*={len(artifact_features)}. "
            "Regenerate the pipeline in a new output namespace before running "
            "this downstream experiment. "
            f"Only current={sorted(current_features - artifact_features)}; "
            f"only artifact={sorted(artifact_features - current_features)}"
        )
    return current


def load_validated_topk_artifact(
    dataset_key: str,
    path: Path | None = None,
    train_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Load a Top-k JSON and verify it against current Stage 1/2."""
    artifact_path = path or (
        config.OUTPUT_TABLE_DIR / f"{dataset_key}_topk_selection_full_v2.json"
    )
    artifact_path = _rooted(artifact_path)
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    _require_v2_if_named(artifact, artifact_path)
    validate_topk_against_current_stage12(dataset_key, artifact, train_df)
    return artifact


def validate_final_artifact_against_topk(
    final_artifact: dict[str, Any],
    topk_artifact: dict[str, Any],
    dataset_key: str | None = None,
) -> None:
    """Validate that a Final artifact was trained on the selected Top-k prefix."""
    validate_topk_artifact_structure(topk_artifact, dataset_key)
    if not isinstance(final_artifact, dict):
        raise TypeError("Final artifact must be a JSON object")
    final_dataset = final_artifact.get("dataset_key")
    if dataset_key is not None and final_dataset not in (None, dataset_key):
        raise ValueError(
            f"Final artifact dataset mismatch: expected {dataset_key!r}, "
            f"found {final_dataset!r}"
        )
    expected_k = topk_artifact["k_star"]
    expected_features = topk_artifact["selected_features_at_k_star"]
    if final_artifact.get("k_star") != expected_k:
        raise ValueError("Final artifact k_star disagrees with Top-k artifact")
    if final_artifact.get("selected_features") != expected_features:
        raise ValueError("Final artifact selected_features disagree with Top-k artifact")
    summary = final_artifact.get("training_summary", {})
    if "n_features" in summary and summary["n_features"] != expected_k:
        raise ValueError("Final training_summary.n_features disagrees with k_star")
    if (
        "feature_columns" in summary
        and summary["feature_columns"] != expected_features
    ):
        raise ValueError(
            "Final training_summary.feature_columns disagree with Top-k artifact"
        )


def validate_calibration_artifact_against_topk(
    calibration_artifact: dict[str, Any],
    topk_artifact: dict[str, Any],
    dataset_key: str | None = None,
) -> None:
    """Require calibration provenance to identify the exact Top-k feature set."""
    validate_topk_artifact_structure(topk_artifact, dataset_key)
    if not isinstance(calibration_artifact, dict):
        raise TypeError("Calibration artifact must be a JSON object")
    observed_dataset = calibration_artifact.get("dataset_key")
    if dataset_key is not None and observed_dataset != dataset_key:
        raise ValueError(
            f"Calibration artifact dataset mismatch: expected {dataset_key!r}, "
            f"found {observed_dataset!r}"
        )
    if calibration_artifact.get("k_star") != topk_artifact["k_star"]:
        raise ValueError(
            "Calibration artifact lacks or disagrees on Top-k k_star provenance"
        )
    if (
        calibration_artifact.get("selected_features")
        != topk_artifact["selected_features_at_k_star"]
    ):
        raise ValueError(
            "Calibration artifact lacks or disagrees on selected-feature provenance"
        )


def validate_shap_artifact_against_topk(
    shap_artifact: dict[str, Any],
    topk_artifact: dict[str, Any],
    dataset_key: str | None = None,
) -> None:
    """Require Final-model SHAP output to cover exactly the Top-k features."""
    validate_topk_artifact_structure(topk_artifact, dataset_key)
    if not isinstance(shap_artifact, dict):
        raise TypeError("SHAP artifact must be a JSON object")
    observed_dataset = shap_artifact.get("dataset_key")
    if dataset_key is not None and observed_dataset != dataset_key:
        raise ValueError(
            f"SHAP artifact dataset mismatch: expected {dataset_key!r}, "
            f"found {observed_dataset!r}"
        )
    scores = shap_artifact.get("mean_abs_shap")
    if not isinstance(scores, dict):
        raise ValueError("SHAP artifact mean_abs_shap must be an object")
    expected = topk_artifact["selected_features_at_k_star"]
    if set(scores) != set(expected):
        raise ValueError(
            "SHAP artifact feature set disagrees with the selected Top-k artifact"
        )
    ranked = shap_artifact.get("ranked_features")
    if ranked is not None:
        if not isinstance(ranked, list) or set(ranked) != set(expected):
            raise ValueError(
                "SHAP artifact ranked_features disagree with selected Top-k features"
            )


def validate_model_feature_contract(model: Any, expected_features: list[str]) -> None:
    """Check a fitted estimator's recorded feature order before prediction."""
    observed = getattr(model, "feature_name_", None)
    if observed is None and hasattr(model, "booster_"):
        observed = model.booster_.feature_name()
    if observed is None:
        observed = getattr(model, "feature_names_in_", None)
    if observed is None:
        observed_count = getattr(model, "n_features_in_", None)
        if observed_count != len(expected_features):
            raise ValueError(
                "Model does not expose feature names and its feature count does not "
                "match the selected-feature contract"
            )
        return
    if list(observed) != list(expected_features):
        raise ValueError(
            "Loaded model feature names/order disagree with the selected Top-k artifact"
        )


def validate_artifact_path_reference(
    artifact: dict[str, Any],
    field: str,
    expected_path: Path,
    artifact_name: str,
) -> None:
    """Require an artifact path field to reference one exact repository path."""
    value = artifact.get(field)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{artifact_name} lacks required {field!r} provenance")
    observed = _rooted(Path(value)).resolve()
    expected = _rooted(expected_path).resolve()
    if observed != expected:
        raise ValueError(
            f"{artifact_name} {field} does not reference expected path: "
            f"{observed} != {expected}"
        )


def load_validated_final_artifact(
    dataset_key: str,
    final_path: Path | None = None,
    topk_path: Path | None = None,
    train_df: pd.DataFrame | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load mutually consistent current Top-k and Final artifacts."""
    topk = load_validated_topk_artifact(dataset_key, topk_path, train_df)
    path = final_path or (
        config.OUTPUT_TABLE_DIR / f"{dataset_key}_final_evaluation_v2.json"
    )
    path = _rooted(path)
    final = json.loads(path.read_text(encoding="utf-8"))
    _require_v2_if_named(final, path)
    validate_final_artifact_against_topk(final, topk, dataset_key)
    return final, topk


def load_validated_calibration_artifact(
    dataset_key: str,
    calibration_path: Path,
    topk_path: Path,
    train_df: pd.DataFrame | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load mutually consistent current Top-k and Calibration artifacts."""
    topk = load_validated_topk_artifact(dataset_key, topk_path, train_df)
    path = _rooted(calibration_path)
    calibration = json.loads(path.read_text(encoding="utf-8"))
    _require_v2_if_named(calibration, path)
    validate_calibration_artifact_against_topk(calibration, topk, dataset_key)
    return calibration, topk


def load_validated_shap_artifact(
    dataset_key: str,
    shap_path: Path,
    topk_path: Path,
    train_df: pd.DataFrame | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load mutually consistent current Top-k and Final-model SHAP artifacts."""
    topk = load_validated_topk_artifact(dataset_key, topk_path, train_df)
    path = _rooted(shap_path)
    shap_artifact = json.loads(path.read_text(encoding="utf-8"))
    _require_v2_if_named(shap_artifact, path)
    validate_shap_artifact_against_topk(shap_artifact, topk, dataset_key)
    return shap_artifact, topk


def load_validated_model_artifact(
    dataset_key: str,
    model_path: Path,
    final_path: Path,
    topk_path: Path,
    train_df: pd.DataFrame | None = None,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Load one fitted model only after validating its complete artifact chain."""
    final, topk = load_validated_final_artifact(
        dataset_key,
        final_path=final_path,
        topk_path=topk_path,
        train_df=train_df,
    )
    validate_artifact_path_reference(final, "model_path", model_path, "Final artifact")
    rooted_model_path = _rooted(model_path)
    model = joblib.load(rooted_model_path)
    validate_model_feature_contract(
        model, topk["selected_features_at_k_star"],
    )
    return model, final, topk


def load_validated_v2_topk_models(
    dataset_key: str,
    ks: list[int] | tuple[int, ...],
    train_df: pd.DataFrame | None = None,
) -> tuple[dict[int, Any], dict[str, Any]]:
    """Load protocol-v2 per-k models after validating all model contracts."""
    requested = list(ks)
    if not requested:
        raise ValueError("At least one Top-k model must be requested")
    if any(isinstance(k, bool) or not isinstance(k, int) for k in requested):
        raise TypeError("Requested Top-k values must be integers")
    if len(requested) != len(set(requested)):
        raise ValueError("Requested Top-k values contain duplicates")

    topk_path = (
        config.OUTPUT_TABLE_DIR
        / f"{dataset_key}_topk_selection_full_v2.json"
    )
    topk = load_validated_topk_artifact(
        dataset_key, topk_path, train_df=train_df,
    )
    rows_by_k = {row["k"]: row for row in topk.get("per_k_results", [])}

    models: dict[int, Any] = {}
    for k in requested:
        if k not in rows_by_k:
            raise ValueError(
                f"Protocol-v2 Top-k artifact for {dataset_key!r} has no k={k} row"
            )
        row = rows_by_k[k]
        expected_path = (
            config.MODEL_DIR
            / f"topk_lgbm_{dataset_key}_k{k}_v2.joblib"
        )
        validate_artifact_path_reference(
            row, "model_path", expected_path, f"Top-k k={k} artifact row",
        )
        model = joblib.load(_rooted(expected_path))
        validate_model_feature_contract(model, row["features"])
        models[k] = model
    return models, topk


def load_validated_v2_model(
    dataset_key: str,
    train_df: pd.DataFrame | None = None,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Load the standard protocol-v2 Final model and its validated artifacts."""
    return load_validated_model_artifact(
        dataset_key,
        model_path=config.MODEL_DIR / f"final_lgbm_{dataset_key}_v2.joblib",
        final_path=(
            config.OUTPUT_TABLE_DIR / f"{dataset_key}_final_evaluation_v2.json"
        ),
        topk_path=(
            config.OUTPUT_TABLE_DIR / f"{dataset_key}_topk_selection_full_v2.json"
        ),
        train_df=train_df,
    )
