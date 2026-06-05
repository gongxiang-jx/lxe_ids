"""Generate outputs/tables/main_baseline_results.csv from real model files.

Loads every baseline model joblib file, evaluates on the TON-IoT held-out
test split, measures single-thread CPU-only inference latency, records model
size, and writes the CSV consumed by the LaTeX table tbl:toniot-results.

Run: python scripts/gen_baseline_results_csv.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import config


MODEL_MAP = {
    "logistic_regression": "baseline_main_logistic_regression.joblib",
    "decision_tree": "baseline_main_decision_tree.joblib",
    "random_forest": "baseline_main_random_forest.joblib",
    "xgboost": "baseline_main_xgboost.joblib",
    "mlp": "baseline_main_mlp.joblib",
    "lightgbm_full": "baseline_main_lightgbm_full.joblib",
}

MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "mlp": "MLP",
    "lightgbm_full": "LightGBM-full",
}

N_REPETITIONS = 12          # >= 10 kept after warm-up drop
MODEL_DIR = config.MODEL_DIR
OUT_DIR = config.OUTPUT_TABLE_DIR


def measure_latency(estimator, X_sample: pd.DataFrame) -> dict:
    """Single-thread CPU-only latency measurement."""
    times_ms = []
    for i in range(N_REPETITIONS):
        t0 = time.perf_counter()
        estimator.predict(X_sample)
        elapsed = (time.perf_counter() - t0) * 1000.0
        times_ms.append(elapsed)
    # Drop warm-up (first run)
    kept = times_ms[1:]
    return {
        "mean_ms": float(np.mean(kept)),
        "std_ms": float(np.std(kept, ddof=1)),
    }


def model_size_mb(path: Path) -> float:
    return round(path.stat().st_size / (1024 * 1024), 4)


def main():
    test_df = pd.read_csv(config.SPLIT_DIR / "main_test.csv")
    label_col = config.LABEL_COL
    feature_cols = [c for c in test_df.columns if c != label_col]

    X_test = test_df[feature_cols]
    y_test = test_df[label_col].astype(int)

    rows = []
    for model_key, fname in MODEL_MAP.items():
        model_path = MODEL_DIR / fname
        if not model_path.exists():
            print(f"SKIP {model_key}: model file not found at {model_path}")
            continue

        model = joblib.load(model_path)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        latency = measure_latency(model, X_test.iloc[[0]])
        size_mb = model_size_mb(model_path)
        n_features = X_test.shape[1]

        row = {
            "Model": MODEL_LABELS[model_key],
            "n_features": n_features,
            "Accuracy": round(float(accuracy_score(y_test, y_pred)), 6),
            "Precision_attack": round(float(precision_score(y_test, y_pred, pos_label=1)), 6),
            "Recall_attack": round(float(recall_score(y_test, y_pred, pos_label=1)), 6),
            "F1_attack": round(float(f1_score(y_test, y_pred, pos_label=1)), 6),
            "Macro_F1": round(float(f1_score(y_test, y_pred, average="macro")), 6),
            "MCC": round(float(matthews_corrcoef(y_test, y_pred)), 6),
            "ROC_AUC": round(float(roc_auc_score(y_test, y_proba)), 6),
            "PR_AUC": round(float(average_precision_score(y_test, y_proba)), 6),
            "Latency_ms_mean": round(latency["mean_ms"], 6),
            "Latency_ms_std": round(latency["std_ms"], 6),
            "Model_size_MB": size_mb,
            "Feature_reduction_ratio": 0.0,
        }
        rows.append(row)
        print(f"[OK] {MODEL_LABELS[model_key]}: Macro-F1={row['Macro_F1']:.4f}, "
              f"Latency={row['Latency_ms_mean']:.3f}ms, Size={size_mb}MB")

    df = pd.DataFrame(rows)
    out_path = OUT_DIR / "main_baseline_results.csv"
    df.to_csv(out_path, index=False)
    print(f"\nSaved {out_path} ({len(rows)} rows)")

    # Also write a compact JSON summary
    summary = {
        "dataset": "main",
        "test_samples": len(y_test),
        "test_attack_ratio": round(float(y_test.mean()), 4),
        "n_repetitions_latency": N_REPETITIONS,
        "rows": rows,
    }
    json_path = OUT_DIR / "main_baseline_results.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {json_path}")


if __name__ == "__main__":
    main()
