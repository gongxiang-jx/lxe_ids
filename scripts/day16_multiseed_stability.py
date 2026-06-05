"""Day 16 Experiment E: Multi-Seed Stability (3 datasets x 5 seeds).

For each (dataset, seed) pair, retrain the Final LightGBM (using existing
selected_features_at_k_star and the same RandomizedSearchCV protocol but
with random_state=seed) and evaluate on test once.

DOES NOT redo Stage 1+2 -- selected features are fixed from existing
{dataset}_topk_selection_full.json. Only the Final search seed varies.

Models are saved to outputs/models/day16_final_lgbm_{dataset}_seed{seed}.joblib
without overwriting the original final_lgbm_*.joblib.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import config
from day16_common import (
    model_size_mb,
    update_status,
    write_json,
)
from final_model import train_final_lightgbm
from evaluate import compute_detection_metrics, measure_inference_latency


DATASETS = ["main", "aux", "edge"]
SEEDS = [42, 123, 456, 2024, 31415]
EXP_ID = "multiseed_stability"


def load_selected_features(dataset: str) -> list[str]:
    p = config.OUTPUT_TABLE_DIR / f"{dataset}_topk_selection_full.json"
    data = json.loads(p.read_text())
    return data["selected_features_at_k_star"]


def run_one(dataset: str, seed: int) -> dict:
    selected = load_selected_features(dataset)
    train_df = pd.read_csv(config.SPLIT_DIR / f"{dataset}_train.csv")
    val_df = pd.read_csv(config.SPLIT_DIR / f"{dataset}_val_select.csv")
    test_df = pd.read_csv(config.SPLIT_DIR / f"{dataset}_test.csv")

    X_train = train_df[selected]
    y_train = train_df[config.LABEL_COL].astype(int)
    X_val = val_df[selected]
    X_test = test_df[selected]
    y_test = test_df[config.LABEL_COL].astype(int)

    print(f"[E] dataset={dataset} seed={seed} "
          f"train={len(X_train)}, test={len(X_test)} "
          f"features={len(selected)}")
    model, summary = train_final_lightgbm(X_train, y_train, random_state=seed)
    model_path = config.MODEL_DIR / f"day16_final_lgbm_{dataset}_seed{seed}.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    size_mb = model_size_mb(model_path)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    metrics = compute_detection_metrics(y_test, y_pred, y_proba)
    latency = measure_inference_latency(model, X_val)
    return {
        "seed": seed,
        "macro_f1": float(metrics["macro_f1"]),
        "recall_attack": float(metrics["recall_attack"]),
        "precision_attack": float(metrics["precision_attack"]),
        "pr_auc": float(metrics.get("pr_auc", float("nan"))),
        "mcc": float(metrics["mcc"]),
        "latency_mean_ms": float(latency["mean_ms"]),
        "latency_std_ms": float(latency["std_ms"]),
        "model_size_mb": float(size_mb),
        "training_time_sec": float(summary.get("training_time_sec", 0.0)),
        "best_params": summary["best_params"],
        "model_path": str(model_path),
    }


def aggregate(per_seed: list[dict]) -> dict:
    arr_f1 = np.array([r["macro_f1"] for r in per_seed], dtype=float)
    arr_lat = np.array([r["latency_mean_ms"] for r in per_seed], dtype=float)
    arr_size = np.array([r["model_size_mb"] for r in per_seed], dtype=float)
    arr_recall = np.array([r["recall_attack"] for r in per_seed], dtype=float)
    arr_pr = np.array([r["pr_auc"] for r in per_seed], dtype=float)
    arr_mcc = np.array([r["mcc"] for r in per_seed], dtype=float)
    return {
        "macro_f1_mean": round(float(arr_f1.mean()), 4),
        "macro_f1_std": round(float(arr_f1.std()), 4),
        "macro_f1_min": round(float(arr_f1.min()), 4),
        "macro_f1_max": round(float(arr_f1.max()), 4),
        "recall_attack_mean": round(float(arr_recall.mean()), 4),
        "recall_attack_std": round(float(arr_recall.std()), 4),
        "pr_auc_mean": round(float(arr_pr.mean()), 4),
        "pr_auc_std": round(float(arr_pr.std()), 4),
        "mcc_mean": round(float(arr_mcc.mean()), 4),
        "mcc_std": round(float(arr_mcc.std()), 4),
        "latency_mean_mean": round(float(arr_lat.mean()), 3),
        "latency_mean_std": round(float(arr_lat.std()), 3),
        "size_mb_mean": round(float(arr_size.mean()), 4),
        "size_mb_std": round(float(arr_size.std()), 4),
        "raw_per_seed": {
            str(r["seed"]): {
                "macro_f1": round(r["macro_f1"], 4),
                "recall_attack": round(r["recall_attack"], 4),
                "pr_auc": round(r["pr_auc"], 4),
                "mcc": round(r["mcc"], 4),
                "latency_mean_ms": round(r["latency_mean_ms"], 3),
                "model_size_mb": round(r["model_size_mb"], 4),
                "training_time_sec": round(r["training_time_sec"], 2),
                "best_params": r["best_params"],
            }
            for r in per_seed
        },
    }


def run(dry_run: bool = False, datasets: list[str] | None = None,
        seeds: list[int] | None = None) -> dict:
    out_dir = config.OUTPUT_TABLE_DIR
    status_path = out_dir / "day16_status.json"

    datasets = datasets or DATASETS
    seeds = seeds or SEEDS
    print(f"[E] Datasets: {datasets}, seeds: {seeds}")
    if dry_run:
        return {"plan": "multiseed", "datasets": datasets, "seeds": seeds}

    final = {
        "ablation": "multiseed_stability",
        "datasets": {},
        "seeds": seeds,
        "test_used_once_per_seed": True,
    }
    for ds in datasets:
        per_seed = []
        for seed in seeds:
            try:
                res = run_one(ds, seed)
                per_seed.append(res)
                # Persist incremental result so partial failures preserve progress.
                final["datasets"][ds] = aggregate(per_seed)
                final["datasets"][ds]["per_seed_full"] = per_seed
                write_json(out_dir / "day16_multiseed_stability.json", final)
            except Exception as exc:  # noqa: BLE001
                print(f"[E] FAILED dataset={ds} seed={seed}: {exc!r}")
                update_status(
                    status_path, EXP_ID, "failed_with_partial_data",
                    failed_at=f"{ds}/seed{seed}", error=repr(exc),
                )
                raise

    out_path = out_dir / "day16_multiseed_stability.json"
    write_json(out_path, final)

    # Flatten CSV
    rows = []
    for ds, agg in final["datasets"].items():
        for seed_str, m in agg["raw_per_seed"].items():
            rows.append({
                "dataset": ds,
                "seed": int(seed_str),
                "macro_f1": m["macro_f1"],
                "recall_attack": m["recall_attack"],
                "pr_auc": m["pr_auc"],
                "mcc": m["mcc"],
                "latency_mean_ms": m["latency_mean_ms"],
                "model_size_mb": m["model_size_mb"],
                "training_time_sec": m["training_time_sec"],
            })
    pd.DataFrame(rows).to_csv(
        out_dir / "day16_multiseed_stability.csv",
        index=False, float_format="%.4f",
    )

    update_status(status_path, EXP_ID, "success", output=str(out_path))
    print(f"[E] Saved {out_path}")
    return final


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--datasets", nargs="+", default=None,
        choices=["main", "aux", "edge"],
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=None,
    )
    args = parser.parse_args(argv)
    try:
        run(dry_run=args.dry_run, datasets=args.datasets, seeds=args.seeds)
    except Exception as exc:  # noqa: BLE001
        out_dir = config.OUTPUT_TABLE_DIR
        status_path = out_dir / "day16_status.json"
        update_status(status_path, EXP_ID, "failed_with_partial_data",
                      error=repr(exc))
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
