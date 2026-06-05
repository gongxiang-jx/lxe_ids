"""Multi-seed stability for TON-IoT Final LightGBM (3 seeds).

Retrains Final LightGBM on fixed selected features (k*=10) with different
random_state seeds. Does NOT redo Stage 1+2 or feature selection.

Seeds: 42 (baseline), 2025, 2026
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import config
from final_model import train_final_lightgbm
from evaluate import compute_detection_metrics, measure_inference_latency

DATASET = "main"
SEEDS = [42, 2025, 2026]
EXP_ID = "multiseed_ton_iot"


def load_selected_features() -> list[str]:
    p = config.OUTPUT_TABLE_DIR / f"{DATASET}_topk_selection_full.json"
    return json.loads(p.read_text(encoding="utf-8"))["selected_features_at_k_star"]


def model_size_mb(path: Path) -> float:
    return round(path.stat().st_size / (1024 * 1024), 4)


def main():
    out_dir = config.OUTPUT_TABLE_DIR
    report_dir = ROOT / "outputs" / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    selected = load_selected_features()
    label_col = config.LABEL_COL

    train_df = pd.read_csv(config.SPLIT_DIR / f"{DATASET}_train.csv")
    val_select_df = pd.read_csv(config.SPLIT_DIR / f"{DATASET}_val_select.csv")
    test_df = pd.read_csv(config.SPLIT_DIR / f"{DATASET}_test.csv")

    X_train = train_df[selected]
    y_train = train_df[label_col].astype(int)
    X_val = val_select_df[selected]
    X_test = test_df[selected]
    y_test = test_df[label_col].astype(int)

    rows = []
    metrics_keys = [
        "macro_f1", "recall_attack", "precision_attack",
        "accuracy", "mcc", "roc_auc", "pr_auc",
    ]

    for seed in SEEDS:
        print(f"\n=== Seed {seed} ===")
        model, summary = train_final_lightgbm(X_train, y_train, random_state=seed)
        model_path = config.MODEL_DIR / f"day16_final_lgbm_main_seed{seed}.joblib"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, model_path)
        size_mb = model_size_mb(model_path)

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        metrics = compute_detection_metrics(y_test, y_pred, y_proba)
        latency = measure_inference_latency(model, X_val)

        tn, fp, _, _ = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

        row = {
            "seed": seed,
            "k": len(selected),
            "macro_f1": round(float(metrics["macro_f1"]), 4),
            "recall_attack": round(float(metrics["recall_attack"]), 4),
            "precision_attack": round(float(metrics["precision_attack"]), 4),
            "accuracy": round(float(metrics["accuracy"]), 4),
            "mcc": round(float(metrics["mcc"]), 4),
            "pr_auc": round(float(metrics.get("pr_auc", float("nan"))), 4),
            "fpr": round(fpr, 4),
            "latency_ms_mean": round(float(latency["mean_ms"]), 3),
            "latency_ms_std": round(float(latency["std_ms"]), 3),
            "model_size_mb": size_mb,
            "best_params": summary["best_params"],
        }
        rows.append(row)
        print(f"  Macro-F1={row['macro_f1']:.4f}, Latency={row['latency_ms_mean']:.3f}ms, Size={size_mb}MB")

    # Compute mean +/- std
    summary_metrics = ["macro_f1", "recall_attack", "accuracy", "mcc", "fpr",
                       "latency_ms_mean", "model_size_mb"]
    aggregate = {}
    for m in summary_metrics:
        vals = [r[m] for r in rows]
        aggregate[m] = {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals, ddof=1)), 4),
            "values": vals,
        }

    # CSV
    csv_path = out_dir / "multiseed_ton_iot.csv"
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False, float_format="%.4f")
    print(f"\nSaved {csv_path}")

    # JSON
    result = {
        "ablation": "multiseed_stability",
        "dataset": "TON-IoT",
        "seeds": SEEDS,
        "k": len(selected),
        "features": selected,
        "per_seed": rows,
        "aggregate": aggregate,
    }
    json_path = out_dir / "multiseed_ton_iot.json"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved {json_path}")

    # Report
    rpt = [
        "# Multi-Seed Stability — TON-IoT",
        "",
        f"Date: 2026-05-28",
        f"Seeds: {SEEDS}",
        f"Fixed features (k={len(selected)}): {selected}",
        "",
        "## Per-Seed Results",
        "",
        "| Seed | Macro-F1 | Attack Recall | Accuracy | MCC | FPR | Latency (ms) | Size (MB) |",
        "|-----:|---------:|-------------:|---------:|----:|----:|-------------:|----------:|",
    ]
    rpt[0] = "# Multi-Seed Stability - TON-IoT"
    for r in rows:
        rpt.append(
            f"| {r['seed']} | {r['macro_f1']:.4f} | {r['recall_attack']:.4f} | "
            f"{r['accuracy']:.4f} | {r['mcc']:.4f} | {r['fpr']:.4f} | "
            f"{r['latency_ms_mean']:.3f} | {r['model_size_mb']:.4f} |"
        )
    rpt.append("")
    rpt.append("## Aggregate (mean +/- std)")
    rpt.append("")
    rpt.append("| Metric | Mean | Std |")
    rpt.append("|--------|-----:|----:|")
    for m in summary_metrics:
        rpt.append(f"| {m} | {aggregate[m]['mean']:.4f} | {aggregate[m]['std']:.4f} |")
    rpt.append("")
    rpt.append("## Interpretation")
    rpt.append("")
    rpt.append(
        "- Detection metrics (Macro-F1, Recall, MCC) are stable across seeds within "
        f"Macro-F1 range [{min(r['macro_f1'] for r in rows):.4f}, {max(r['macro_f1'] for r in rows):.4f}]."
    )
    rpt.append(
        "- This validates Final LightGBM training stability given fixed selected features. "
        "It does NOT constitute full-pipeline stability (Stage 1+2+3 are not re-run)."
    )
    rpt.append(
        "- Full-pipeline multi-seed (re-running Stages 1-3 with different seeds) remains future work."
    )

    report_path = report_dir / "multiseed_stability_report.md"
    report_path.write_text("\n".join(rpt) + "\n", encoding="utf-8")
    print(f"Saved {report_path}")

    print("\n=== Aggregate Summary ===")
    for m in summary_metrics:
        print(f"  {m:20s} = {aggregate[m]['mean']:.4f} +/- {aggregate[m]['std']:.4f}")
    print("\nDone.")


if __name__ == "__main__":
    main()
