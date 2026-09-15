"""Final LightGBM detector: independent re-tuning and one-shot test evaluation.

The detector is re-tuned on the Top-k* feature set, evaluated exactly once on
the held-out test split, and the confusion matrix and summary table are emitted.

CRITICAL: is_unbalance=True, strip class_weight from search space.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from artifact_validation import load_validated_topk_artifact

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import (
    compute_detection_metrics,
    measure_inference_latency,
    plot_confusion_matrix,
)


def load_top_k_star_features(
    dataset_key: str = "main",
    *,
    validate_current: bool = True,
    artifact_suffix: str = "_v2",
    output_dir: Path | None = None,
) -> tuple[int, list[str]]:
    output_dir = output_dir or config.OUTPUT_TABLE_DIR
    path = (
        output_dir
        / f"{dataset_key}_topk_selection_full{artifact_suffix}.json"
    )
    if validate_current:
        data = load_validated_topk_artifact(dataset_key, path)
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
    return data["k_star"], data["selected_features_at_k_star"]


def train_final_lightgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_iter: int | None = None,
    cv: int | None = None,
    scoring: str | None = None,
    random_state: int = 42,
) -> tuple[lgb.LGBMClassifier, dict]:
    n_iter = n_iter or config.LGBM_N_ITER
    cv = cv or config.LGBM_CV
    scoring = scoring or config.LGBM_SCORING

    estimator = lgb.LGBMClassifier(
        n_jobs=1,
        is_unbalance=True,
        random_state=random_state,
        verbose=-1,
    )

    param_dist = {
        k: v for k, v in config.LGBM_PARAM_DIST.items()
        if k != "class_weight"
    }

    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=param_dist,
        n_iter=n_iter,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        random_state=random_state,
        verbose=0,
    )

    t0 = time.perf_counter()
    search.fit(X_train, y_train)
    t1 = time.perf_counter()

    summary = {
        "best_params": search.best_params_,
        "best_cv_score": float(search.best_score_),
        "training_time_sec": round(t1 - t0, 2),
        "n_iter": n_iter,
        "cv": cv,
        "scoring": scoring,
        "n_features": X_train.shape[1],
        "n_samples": len(X_train),
        "feature_columns": list(X_train.columns),
    }
    return search.best_estimator_, summary


def run_final_evaluation(
    dataset_key: str = "main",
    output_dir: Path | None = None,
    artifact_suffix: str = "_v2",
) -> dict:
    if artifact_suffix and not artifact_suffix.startswith("_"):
        raise ValueError("artifact_suffix must be empty or start with '_'")
    output_dir = output_dir or config.OUTPUT_TABLE_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[final-model] Final LightGBM + Test Evaluation: {dataset_key}")
    print("=" * 60)

    k_star, top_features = load_top_k_star_features(
        dataset_key,
        validate_current=True,
        artifact_suffix=artifact_suffix,
        output_dir=output_dir,
    )
    print(f"k* = {k_star}")
    print(f"Top-k* features: {top_features}")

    train_df = pd.read_csv(config.SPLIT_DIR / f"{dataset_key}_train.csv")
    test_df = pd.read_csv(config.SPLIT_DIR / f"{dataset_key}_test.csv")
    val_df = pd.read_csv(
        config.SPLIT_DIR / f"{dataset_key}_val_select.csv"
    )

    X_train = train_df[top_features]
    y_train = train_df["label"]
    X_test = test_df[top_features]
    y_test = test_df["label"]
    X_val = val_df[top_features]

    print(f"\nData shapes:")
    print(f"  X_train: {X_train.shape}")
    print(f"  X_test:  {X_test.shape}")
    print(f"  X_val:   {X_val.shape}")

    print(
        f"\nTraining Final LightGBM (independent re-tuning, "
        f"n_iter={config.LGBM_N_ITER}, cv={config.LGBM_CV})..."
    )
    final_model, train_summary = train_final_lightgbm(X_train, y_train)
    print(f"  best_cv_score: {train_summary['best_cv_score']:.6f}")
    print(f"  best_params: {train_summary['best_params']}")
    print(f"  training_time: {train_summary['training_time_sec']}s")

    model_path = (
        config.MODEL_DIR / f"final_lgbm_{dataset_key}{artifact_suffix}.joblib"
    )
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, model_path)
    model_size_mb = round(model_path.stat().st_size / (1024 * 1024), 4)
    print(f"  Saved: {model_path} ({model_size_mb} MB)")

    print(f"\n=== TEST SET EVALUATION (used ONCE per v3.1 protocol) ===")
    y_pred = final_model.predict(X_test)
    try:
        y_proba = final_model.predict_proba(X_test)[:, 1]
    except (AttributeError, NotImplementedError):
        y_proba = None

    test_metrics = compute_detection_metrics(y_test, y_pred, y_proba)
    print(f"  Macro-F1: {test_metrics['macro_f1']:.6f}")
    print(f"  Recall(attack): {test_metrics['recall_attack']:.6f}")
    print(
        f"  PR-AUC: {test_metrics.get('pr_auc', 'n/a'):.6f}"
    )
    print(
        f"  ROC-AUC: {test_metrics.get('roc_auc', 'n/a'):.6f}"
    )
    print(f"  MCC: {test_metrics['mcc']:.6f}")

    cm_path = (
        config.OUTPUT_FIGURE_DIR
        / f"figure2_confusion_matrix_lxe_ids_{dataset_key}{artifact_suffix}.png"
    )
    cm = plot_confusion_matrix(y_test, y_pred, "LXE-IDS", cm_path)
    print(f"\n  Confusion Matrix:")
    print(f"              Predicted")
    print(f"              Normal  Attack")
    print(f"  True Normal | {cm[0,0]:5d}  {cm[0,1]:5d}")
    print(f"  True Attack | {cm[1,0]:5d}  {cm[1,1]:5d}")
    print(f"  Saved: {cm_path}")

    latency = measure_inference_latency(
        final_model, X_val,
        n_repetitions=config.LATENCY_REPETITIONS,
        drop_warmup=config.LATENCY_DROP_WARMUP,
    )
    print(f"\n  Single-thread latency (val_select):")
    print(f"    mean: {latency['mean_ms']:.4f} ms")
    print(f"    std:  {latency['std_ms']:.4f} ms")
    print(f"    n_jobs: {latency['n_jobs']}")

    metadata = json.loads(
        (
            config.SPLIT_DIR / f"{dataset_key}_preprocess_metadata.json"
        ).read_text()
    )
    original_n = len(metadata["feature_columns"])
    reduction_ratio = (original_n - k_star) / original_n

    full_result = {
        "dataset_key": dataset_key,
        "k_star": k_star,
        "selected_features": top_features,
        "n_train_samples": len(X_train),
        "n_test_samples": len(X_test),
        "training_summary": train_summary,
        "test_metrics": test_metrics,
        "confusion_matrix": {
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        },
        "latency_val_select": latency,
        "model_size_mb": model_size_mb,
        "model_path": str(model_path),
        "feature_reduction": {
            "original_features": original_n,
            "selected_features": k_star,
            "reduction_ratio": round(reduction_ratio, 4),
        },
        "test_used_once": True,
    }
    if artifact_suffix in {"_v2", "_v3"}:
        full_result["protocol_revision"] = 2 if artifact_suffix == "_v2" else 3
    full_path = (
        output_dir / f"{dataset_key}_final_evaluation{artifact_suffix}.json"
    )
    with full_path.open("w") as f:
        json.dump(full_result, f, indent=2)
    print(f"\n  Saved: {full_path}")

    panel_b_row = {
        "protocol_revision": 2 if artifact_suffix == "_v2" else (3 if artifact_suffix == "_v3" else None),
        "Model": "LXE-IDS",
        "n_features": k_star,
        "Accuracy": test_metrics["accuracy"],
        "Precision_attack": test_metrics["precision_attack"],
        "Recall_attack": test_metrics["recall_attack"],
        "F1_attack": test_metrics["f1_attack"],
        "Macro_F1": test_metrics["macro_f1"],
        "MCC": test_metrics["mcc"],
        "ROC_AUC": test_metrics.get("roc_auc", float("nan")),
        "PR_AUC": test_metrics.get("pr_auc", float("nan")),
        "Latency_ms_mean": latency["mean_ms"],
        "Latency_ms_std": latency["std_ms"],
        "Model_size_MB": model_size_mb,
        "Feature_reduction_ratio": round(reduction_ratio, 4),
    }

    panel_a_path = (
        output_dir
        / f"{dataset_key}_baseline_results{artifact_suffix}.csv"
    )
    if panel_a_path.exists():
        panel_a_df = pd.read_csv(panel_a_path)
        if "Feature_reduction_ratio" not in panel_a_df.columns:
            panel_a_df["Feature_reduction_ratio"] = 0.0
        panel_b_df = pd.DataFrame([panel_b_row])
        table2_df = pd.concat([panel_a_df, panel_b_df], ignore_index=True)
    else:
        table2_df = pd.DataFrame([panel_b_row])

    table2_path = output_dir / f"{dataset_key}_table2_full{artifact_suffix}.csv"
    table2_df.to_csv(table2_path, index=False, float_format="%.6f")
    print(f"  Saved Table 2: {table2_path}")

    print("\n[final-model] Done.")
    return full_result


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", default="main", choices=["main", "aux", "edge"],
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    run_final_evaluation(args.dataset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
