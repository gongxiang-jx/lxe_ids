"""Baseline model evaluation.

Latency is measured under the single-thread CPU-only edge-oriented proxy
protocol.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from artifact_validation import validate_model_feature_contract

BASELINE_DISPLAY_NAMES = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "mlp": "MLP",
    "lightgbm_full": "LightGBM-full",
}


def measure_inference_latency(
    estimator: object,
    X_sample: pd.DataFrame,
    n_repetitions: int | None = None,
    drop_warmup: bool | None = None,
) -> dict:
    n_repetitions = n_repetitions or config.LATENCY_REPETITIONS
    drop_warmup = (
        drop_warmup
        if drop_warmup is not None
        else config.LATENCY_DROP_WARMUP
    )

    sample = X_sample.iloc[[0]]
    measurements = []
    for _ in range(n_repetitions):
        t0 = time.perf_counter()
        _ = estimator.predict(sample)
        t1 = time.perf_counter()
        measurements.append((t1 - t0) * 1000.0)

    kept = (
        measurements[1:]
        if (drop_warmup and len(measurements) > 1)
        else measurements
    )
    return {
        "mean_ms": float(np.mean(kept)),
        "std_ms": float(np.std(kept)),
        "n_repetitions": n_repetitions,
        "n_kept_after_warmup": len(kept),
        "n_jobs": 1,
        "raw_measurements_ms": measurements,
    }


def compute_detection_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
) -> dict:
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_attack": float(
            precision_score(y_true, y_pred, pos_label=1, zero_division=0)
        ),
        "recall_attack": float(
            recall_score(y_true, y_pred, pos_label=1, zero_division=0)
        ),
        "f1_attack": float(
            f1_score(y_true, y_pred, pos_label=1, zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
    }
    if y_proba is not None:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))
            metrics["pr_auc"] = float(
                average_precision_score(y_true, y_proba)
            )
        except Exception:
            metrics["roc_auc"] = float("nan")
            metrics["pr_auc"] = float("nan")
    return metrics


def plot_confusion_matrix(
    y_true: pd.Series,
    y_pred: np.ndarray,
    model_name: str,
    output_path: Path,
) -> np.ndarray:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4, 3.5))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, int(cm[i, j]), ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black",
            )
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Normal", "Attack"])
    ax.set_yticklabels(["Normal", "Attack"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix: {model_name}")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return cm


def evaluate_baseline(
    model_path: Path,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    X_val_select: pd.DataFrame,
    dataset_key: str,
    model_name: str,
    output_dir: Path | None = None,
    artifact_suffix: str = "_v2",
) -> dict:
    if artifact_suffix and not artifact_suffix.startswith("_"):
        raise ValueError("artifact_suffix must be empty or start with '_'")
    output_dir = output_dir or config.OUTPUT_TABLE_DIR
    estimator = joblib.load(model_path)
    expected_features = list(X_test.columns)
    if list(X_val_select.columns) != expected_features:
        raise ValueError("Baseline validation feature order differs from test")
    validate_model_feature_contract(estimator, expected_features)

    y_pred = estimator.predict(X_test)
    try:
        y_proba = estimator.predict_proba(X_test)[:, 1]
    except (AttributeError, NotImplementedError):
        y_proba = None

    metrics = compute_detection_metrics(y_test, y_pred, y_proba)
    latency = measure_inference_latency(estimator, X_val_select)
    size_mb = model_path.stat().st_size / (1024 * 1024)

    cm_path = (
        config.OUTPUT_FIGURE_DIR
        / f"confusion_matrix_{dataset_key}_{model_name}{artifact_suffix}.png"
    )
    cm = plot_confusion_matrix(y_test, y_pred, model_name, cm_path)

    return {
        "protocol_revision": 2 if artifact_suffix == "_v2" else None,
        "model_name": model_name,
        "dataset_key": dataset_key,
        "n_features": X_test.shape[1],
        "n_test_samples": len(X_test),
        "test_metrics": metrics,
        "latency": latency,
        "model_size_mb": round(size_mb, 4),
        "confusion_matrix": {
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        },
        "confusion_matrix_path": str(cm_path),
    }


def save_baseline_results_table(
    results: list[dict],
    output_path: Path,
) -> Path:
    rows = []
    for r in results:
        rows.append({
            "protocol_revision": r.get("protocol_revision"),
            "Model": BASELINE_DISPLAY_NAMES.get(
                r["model_name"], r["model_name"]
            ),
            "n_features": r["n_features"],
            "Accuracy": r["test_metrics"]["accuracy"],
            "Precision_attack": r["test_metrics"]["precision_attack"],
            "Recall_attack": r["test_metrics"]["recall_attack"],
            "F1_attack": r["test_metrics"]["f1_attack"],
            "Macro_F1": r["test_metrics"]["macro_f1"],
            "MCC": r["test_metrics"]["mcc"],
            "ROC_AUC": r["test_metrics"].get("roc_auc", float("nan")),
            "PR_AUC": r["test_metrics"].get("pr_auc", float("nan")),
            "Latency_ms_mean": r["latency"]["mean_ms"],
            "Latency_ms_std": r["latency"]["std_ms"],
            "Model_size_MB": r["model_size_mb"],
        })
    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, float_format="%.6f")
    return output_path


def run_evaluate(
    dataset_key: str = "main",
    models: list[str] | None = None,
    artifact_suffix: str = "_v2",
) -> list[dict]:
    if artifact_suffix and not artifact_suffix.startswith("_"):
        raise ValueError("artifact_suffix must be empty or start with '_'")
    test_df = pd.read_csv(
        config.SPLIT_DIR / f"{dataset_key}_test.csv"
    )
    val_df = pd.read_csv(
        config.SPLIT_DIR / f"{dataset_key}_val_select.csv"
    )
    X_test = test_df.drop(columns=[config.LABEL_COL])
    y_test = test_df[config.LABEL_COL]
    X_val = val_df.drop(columns=[config.LABEL_COL])

    if models is None:
        from train import BASELINE_NAMES

        models = BASELINE_NAMES

    model_paths = {
        model_name: (
            config.MODEL_DIR
            / f"baseline_{dataset_key}_{model_name}{artifact_suffix}.joblib"
        )
        for model_name in models
    }
    missing = [path for path in model_paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing baseline models: {[str(p) for p in missing]}")
    results = []
    for model_name in models:
        model_path = model_paths[model_name]
        print(
            f"[Eval] {model_name} on {dataset_key}_test "
            f"({len(test_df)} rows)..."
        )
        result = evaluate_baseline(
            model_path, X_test, y_test, X_val,
            dataset_key, model_name, artifact_suffix=artifact_suffix,
        )
        results.append(result)
        m = result["test_metrics"]
        l = result["latency"]
        print(
            f"  Macro_F1={m['macro_f1']:.4f}, "
            f"Recall(attack)={m['recall_attack']:.4f}, "
            f"Latency={l['mean_ms']:.3f}±{l['std_ms']:.3f} ms, "
            f"Size={result['model_size_mb']:.3f} MB"
        )

    table_path = (
        config.OUTPUT_TABLE_DIR
        / f"{dataset_key}_baseline_results{artifact_suffix}.csv"
    )
    save_baseline_results_table(results, table_path)
    print(f"\nSaved baseline results table: {table_path}")

    full_path = (
        config.OUTPUT_TABLE_DIR
        / f"{dataset_key}_baseline_evaluation_full{artifact_suffix}.json"
    )
    with full_path.open("w") as f:
        json.dump({
            "protocol_revision": 2 if artifact_suffix == "_v2" else None,
            "dataset_key": dataset_key,
            "results": results,
        }, f, indent=2)
    print(f"Saved full evaluation: {full_path}")
    return results


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="LXE-IDS Baseline Model Evaluation"
    )
    parser.add_argument(
        "--dataset", default="main", choices=["main", "aux", "edge"],
    )
    parser.add_argument("--models", nargs="+", default=None)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    run_evaluate(args.dataset, args.models)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
