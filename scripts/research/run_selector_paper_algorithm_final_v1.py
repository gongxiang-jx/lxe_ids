"""Fit and evaluate final detectors from the verified paper-algorithm selector."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import config  # noqa: E402
from evaluate import compute_detection_metrics, measure_inference_latency  # noqa: E402
from final_model import train_final_lightgbm  # noqa: E402


SELECTOR_DIR = ROOT / "outputs" / "research" / "selector_paper_algorithm_v1_20260827"
SELECTOR = SELECTOR_DIR / "selector_paper_algorithm_v1_20260827.json"
SELECTOR_VERIFICATION = SELECTOR_DIR / "selector_paper_algorithm_v1_20260827_verification.json"
OUTPUT_DIR = ROOT / "outputs" / "research" / "selector_paper_algorithm_downstream_v1_20260827"
RESULT_PATH = OUTPUT_DIR / "final_evaluation_v1_20260827.json"
DATASETS = ("main", "aux", "edge")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")


def require_verified_selector() -> tuple[dict[str, Any], dict[str, Any]]:
    selector = json.loads(SELECTOR.read_text(encoding="utf-8"))
    verification = json.loads(SELECTOR_VERIFICATION.read_text(encoding="utf-8"))
    if verification.get("status") != "verified" or not verification.get("successor_development_verified"):
        raise ValueError("paper-algorithm selector is not independently verified")
    if verification.get("verified_result_sha256") != sha256(SELECTOR):
        raise ValueError("selector and verification hashes differ")
    return selector, verification


def run_dataset(
    dataset: str,
    selector_result: dict[str, Any],
    staging: Path,
) -> dict[str, Any]:
    selected = selector_result["datasets"][dataset]
    route = str(selected["final_development_route"])
    k_star = int(selected["final_development_k"])
    features = [str(value) for value in selected["final_development_features"]]
    if len(features) != k_star or len(set(features)) != k_star:
        raise ValueError(f"{dataset}: invalid frozen selected interface")

    train_path = ROOT / "data" / "splits" / f"{dataset}_train.csv"
    val_path = ROOT / "data" / "splits" / f"{dataset}_val_select.csv"
    test_path = ROOT / "data" / "splits" / f"{dataset}_test.csv"
    metadata_path = ROOT / "data" / "splits" / f"{dataset}_preprocess_metadata.json"
    selector_hashes = selected["input_hashes"]
    for development_path in (train_path, val_path, metadata_path):
        expected = selector_hashes.get(relative(development_path))
        if expected is None or sha256(development_path) != expected:
            raise ValueError(f"{dataset}: development input changed after selector freeze: {development_path}")

    # Test remains unopened until the final interface and the independently
    # re-tuned final detector have both been frozen.
    train = pd.read_csv(train_path, low_memory=False)
    val = pd.read_csv(val_path, low_memory=False)
    if "label" not in train or "label" not in val:
        raise ValueError(f"{dataset}: label missing from development partitions")
    if not set(features).issubset(train.columns) or not set(features).issubset(val.columns):
        raise ValueError(f"{dataset}: selected feature missing from development input")
    model, training_summary = train_final_lightgbm(
        train[features],
        train["label"],
        n_iter=20,
        cv=3,
        scoring="f1_macro",
        random_state=42,
    )
    model_dir = staging / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    staging_model = model_dir / f"final_lgbm_{dataset}_paper_algorithm_v1_20260827.joblib"
    joblib.dump(model, staging_model)

    test = pd.read_csv(test_path, low_memory=False)
    if "label" not in test or not set(features).issubset(test.columns):
        raise ValueError(f"{dataset}: invalid test contract")
    score = np.asarray(model.predict_proba(test[features])[:, 1], dtype=float)
    prediction = (score >= 0.5).astype(np.int8)
    truth = test["label"].to_numpy(dtype=np.int8)
    metrics = compute_detection_metrics(truth, prediction, score)
    latency = measure_inference_latency(
        model,
        val[features],
        n_repetitions=config.LATENCY_REPETITIONS,
        drop_warmup=config.LATENCY_DROP_WARMUP,
    )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    original_n = int(len(metadata["feature_columns"]))
    final_model_path = OUTPUT_DIR / "models" / staging_model.name
    return {
        "dataset_key": dataset,
        "selected_route": route,
        "k_star": k_star,
        "selected_features": features,
        "n_train_samples": int(len(train)),
        "n_val_select_samples": int(len(val)),
        "n_test_samples": int(len(test)),
        "training_summary": training_summary,
        "test_metrics": metrics,
        "confusion_matrix": {
            "tn": int(np.count_nonzero((truth == 0) & (prediction == 0))),
            "fp": int(np.count_nonzero((truth == 0) & (prediction == 1))),
            "fn": int(np.count_nonzero((truth == 1) & (prediction == 0))),
            "tp": int(np.count_nonzero((truth == 1) & (prediction == 1))),
        },
        "latency_val_select_quick_profile": latency,
        "model_size_mib": float(staging_model.stat().st_size / (1024 * 1024)),
        "model_bytes": int(staging_model.stat().st_size),
        "model_path": relative(final_model_path),
        "model_sha256": sha256(staging_model),
        "feature_reduction": {
            "original_features": original_n,
            "selected_features": k_star,
            "reduction_ratio": float((original_n - k_star) / original_n),
        },
        "input_hashes": {
            relative(path): sha256(path)
            for path in (train_path, val_path, test_path, metadata_path)
        },
        "execution_order": [
            "load_verified_selector",
            "open_train_and_val_select",
            "independently_retune_and_fit_final_model",
            "serialize_frozen_model",
            "open_test_once",
            "compute_final_predictions_and_metrics",
        ],
        "test_used_for_selection_or_fitting": False,
        "evidence_status": "recorded_terminal_evaluation",
    }


def run() -> None:
    selector, selector_verification = require_verified_selector()
    staging = OUTPUT_DIR.with_name(OUTPUT_DIR.name + "_staging")
    if OUTPUT_DIR.exists() or staging.exists():
        raise FileExistsError("refusing to overwrite existing downstream output")
    staging.mkdir(parents=True, exist_ok=False)
    results = {
        dataset: run_dataset(dataset, selector, staging) for dataset in DATASETS
    }
    payload = {
        "schema_version": "selector_paper_algorithm_final_evaluation_v1",
        "selector_path": relative(SELECTOR),
        "selector_sha256": sha256(SELECTOR),
        "selector_verification_path": relative(SELECTOR_VERIFICATION),
        "selector_verification_sha256": sha256(SELECTOR_VERIFICATION),
        "runner_path": relative(Path(__file__).resolve()),
        "runner_sha256": sha256(Path(__file__).resolve()),
        "datasets": results,
        "test_access_scope": (
            "Terminal test partitions are opened after the selector and final model "
            "are frozen and are not used for selection or fitting."
        ),
        "evidence_status": "recorded_terminal_evaluation",
        "status": "complete",
    }
    staging_result = staging / RESULT_PATH.name
    staging_result.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    staging.rename(OUTPUT_DIR)
    print(json.dumps({
        dataset: {
            "route": result["selected_route"],
            "k": result["k_star"],
            "macro_f1": result["test_metrics"]["macro_f1"],
            "mcc": result["test_metrics"]["mcc"],
            "model_size_mib": result["model_size_mib"],
        }
        for dataset, result in results.items()
    }, indent=2), flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if not args.execute:
        print("Refusing to run without --execute")
        return 2
    run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
