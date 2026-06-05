"""Day 16 Experiment B: No-Protocol-Shortcut Ablation on Edge-IIoTset.

Removes mqtt.protoname, mqtt.conack.flags, mqtt.topic from the feature pool,
re-runs the full three-stage pipeline + Final LightGBM + isotonic/Platt
calibration, and reports test metrics + delta vs baseline.

Tests whether Edge perfect Macro-F1 = 1.0 is dominated by the MQTT protocol
shortcut features (mqtt.protoname carries 88%+ of total SHAP).

Strict reuse rules: see day16_no_port_ablation.py.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import config
from day16_common import (
    filter_registry,
    model_size_mb,
    update_status,
    write_json,
)
from feature_selection import (
    adaptive_mi_filter,
    load_and_validate_registry,
    type_aware_redundancy_filter,
)
from shap_ranking import (
    compute_shap_ranking,
    train_preliminary_lightgbm,
)
from topk_selection import (
    compute_score_curve,
    evaluate_topk,
    train_topk_lgbm,
)
from final_model import train_final_lightgbm
from evaluate import (
    compute_detection_metrics,
    measure_inference_latency,
)
from calibration import (
    compute_ece,
    fit_final_calibrator,
    select_calibration_method,
)


DATASET = "edge"
REMOVED = ("mqtt.protoname", "mqtt.conack.flags", "mqtt.topic")
EXP_ID = "no_protoshortcut_ablation"
TAU = 0.90
ALPHA = 0.60


def compute_pre_removal_shap_share() -> float:
    """Compute removed features' SHAP share from edge_shap_global_explanation."""
    path = config.OUTPUT_TABLE_DIR / "edge_shap_global_explanation.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    shap_values = data["mean_abs_shap"]
    total = sum(float(v) for v in shap_values.values())
    if total == 0:
        return 0.0
    removed_sum = sum(
        float(shap_values.get(f, 0.0)) for f in REMOVED
    )
    return float(removed_sum / total)


def run(dry_run: bool = False, seed: int = 42) -> dict:
    out_dir = config.OUTPUT_TABLE_DIR
    status_path = out_dir / "day16_status.json"

    train_df = pd.read_csv(config.SPLIT_DIR / f"{DATASET}_train.csv")
    val_select_df = pd.read_csv(config.SPLIT_DIR / f"{DATASET}_val_select.csv")
    val_calib_df = pd.read_csv(config.SPLIT_DIR / f"{DATASET}_val_calib.csv")
    test_df = pd.read_csv(config.SPLIT_DIR / f"{DATASET}_test.csv")

    label_col = config.LABEL_COL
    full_features = [c for c in train_df.columns if c != label_col]
    keep_features = [f for f in full_features if f not in REMOVED]
    print(f"[B] Original features: {len(full_features)}; "
          f"after removing {REMOVED}: {len(keep_features)}")

    pre_share = compute_pre_removal_shap_share()
    print(f"[B] Pre-removal SHAP share of removed features: {pre_share:.4f}")

    if dry_run:
        return {
            "plan": "no_protoshortcut_ablation",
            "kept_features_count": len(keep_features),
            "pre_removal_shap_share": pre_share,
        }

    meta_path = config.SPLIT_DIR / f"{DATASET}_preprocess_metadata.json"
    full_registry, _ = load_and_validate_registry(
        meta_path, train_df[full_features]
    )
    registry = filter_registry(full_registry, set(REMOVED))
    assert {e["feature"] for e in registry} == set(keep_features)

    X_train = train_df[keep_features]
    y_train = train_df[label_col].astype(int)
    X_val_select = val_select_df[keep_features]
    y_val_select = val_select_df[label_col].astype(int)
    X_val_calib = val_calib_df[keep_features]
    y_val_calib = val_calib_df[label_col].astype(int).values
    X_test = test_df[keep_features]
    y_test = test_df[label_col].astype(int)

    # ---------- Stage 1 ----------
    stage1 = adaptive_mi_filter(X_train, y_train, registry, random_state=seed)
    print(f"[B] Stage 1: m*={stage1['m_star']} "
          f"(threshold={stage1['threshold']:.6f})")

    # ---------- Stage 2 ----------
    stage2 = type_aware_redundancy_filter(
        X_train,
        stage1["selected_features"],
        registry,
        stage1["mi_scores"],
        tau=TAU,
    )
    r_features = stage2["kept_features"]
    print(f"[B] Stage 2: r*={stage2['r_star']} (tau={TAU})")

    # ---------- Stage 3a: Preliminary LightGBM + SHAP ----------
    X_train_r = X_train[r_features]
    prelim_model, prelim_summary = train_preliminary_lightgbm(
        X_train_r, y_train, random_state=seed,
    )
    shap_ranking = compute_shap_ranking(prelim_model, X_train_r)
    ranked = shap_ranking["ranked_features"]
    print(f"[B] Preliminary best_params: {prelim_summary['best_params']}")
    print(f"[B] SHAP ranked: {ranked}")

    # ---------- Stage 3b: Top-k scan ----------
    k_candidates = list(config.K_CANDIDATES)
    k_eff = sorted(set([k for k in k_candidates if k <= len(ranked)] + [len(ranked)]))
    base_params = prelim_summary["best_params"]

    per_k = []
    for k in k_eff:
        topk_features = ranked[:k]
        Xtr = X_train_r[topk_features]
        Xva = X_val_select[topk_features]
        model_k = train_topk_lgbm(Xtr, y_train, base_params, random_state=seed)
        ev = evaluate_topk(model_k, Xva, y_val_select)
        per_k.append({"k": k, "features": topk_features, **ev})
        print(f"[B] k={k} val_F1={ev['val_select_macro_f1']:.4f} "
              f"latency={ev['latency_mean_ms']:.3f}ms")

    score = compute_score_curve(
        [r["k"] for r in per_k],
        [r["val_select_macro_f1"] for r in per_k],
        [r["latency_mean_ms"] for r in per_k],
        alpha=ALPHA,
    )
    k_star = score["k_star"]
    selected_features = ranked[:k_star]
    print(f"[B] k* = {k_star} (mode={score['score_mode']})")

    # ---------- Final LightGBM ----------
    Xtr_final = X_train_r[selected_features]
    final_model, final_summary = train_final_lightgbm(
        Xtr_final, y_train, random_state=seed,
    )
    model_path = config.MODEL_DIR / f"day16_no_protoshortcut_final_lgbm_{DATASET}.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, model_path)
    size_mb = model_size_mb(model_path)
    print(f"[B] Final best_params: {final_summary['best_params']} "
          f"size={size_mb} MB")

    # ---------- Test once ----------
    Xte = X_test[selected_features]
    y_pred = final_model.predict(Xte)
    y_proba = final_model.predict_proba(Xte)[:, 1]
    metrics = compute_detection_metrics(y_test, y_pred, y_proba)

    Xva_final = X_val_select[selected_features]
    latency = measure_inference_latency(final_model, Xva_final)

    # ---------- Calibration ----------
    raw_calib = final_model.predict_proba(X_val_calib[selected_features])[:, 1]
    selection = select_calibration_method(raw_calib, y_val_calib)
    method = selection["selected_method"]
    calibrator = fit_final_calibrator(method, raw_calib, y_val_calib)

    raw_test = y_proba
    calibrated_test = calibrator.predict_proba(raw_test)
    ece_before = compute_ece(y_test.values, raw_test)
    ece_after = compute_ece(y_test.values, calibrated_test)
    brier_before = float(brier_score_loss(y_test.values, raw_test))
    brier_after = float(brier_score_loss(y_test.values, calibrated_test))
    print(f"[B] Calibration: method={method}, "
          f"ECE {ece_before:.6f} -> {ece_after:.6f}")

    # Baseline
    baseline = json.loads(
        (config.OUTPUT_TABLE_DIR / "edge_final_evaluation.json").read_text()
    )
    baseline_calib = json.loads(
        (config.OUTPUT_TABLE_DIR / "edge_calibration_evaluation.json").read_text()
    )
    base_macro_f1 = float(baseline["test_metrics"]["macro_f1"])
    base_ece_after = float(baseline_calib["test_metrics"]["ece_after"])
    base_feature_count = int(baseline["k_star"])

    delta = {
        "macro_f1": round(base_macro_f1 - float(metrics["macro_f1"]), 4),
        "ece_after": round(ece_after - base_ece_after, 6),
        "feature_count_change": k_star - base_feature_count,
    }

    test_metrics_out = {
        "macro_f1": round(float(metrics["macro_f1"]), 4),
        "recall_attack": round(float(metrics["recall_attack"]), 4),
        "precision_attack": round(float(metrics["precision_attack"]), 4),
        "pr_auc": round(float(metrics.get("pr_auc", float("nan"))), 4),
        "roc_auc": round(float(metrics.get("roc_auc", float("nan"))), 4),
        "mcc": round(float(metrics["mcc"]), 4),
        "ece_before": round(ece_before, 6),
        "ece_after": round(ece_after, 6),
        "brier_after": round(brier_after, 6),
    }

    macro_f1 = float(metrics["macro_f1"])
    if macro_f1 >= 0.99:
        headline = "Edge dataset retains high separability without MQTT shortcut features"
    elif macro_f1 <= 0.90:
        headline = "MQTT shortcut features dominate Edge perfect score; removal collapses performance"
    else:
        headline = "MQTT shortcut features contribute alongside other signals; removal causes partial degradation"

    result = {
        "ablation": "no_protoshortcut",
        "dataset": DATASET,
        "removed_features": list(REMOVED),
        "pre_removal_shap_share": round(pre_share, 6),
        "tau": TAU,
        "alpha": ALPHA,
        "random_state": seed,
        "candidate_features_count": len(keep_features),
        "m_star_no_protoshortcut": stage1["m_star"],
        "r_star_no_protoshortcut": stage2["r_star"],
        "r_features_no_protoshortcut": r_features,
        "k_eff": k_eff,
        "per_k_results": [
            {
                "k": r["k"],
                "val_select_macro_f1": round(float(r["val_select_macro_f1"]), 4),
                "latency_mean_ms": round(float(r["latency_mean_ms"]), 3),
                "latency_std_ms": round(float(r["latency_std_ms"]), 3),
                "features": r["features"],
            }
            for r in per_k
        ],
        "score_default": {
            "alpha": ALPHA,
            "score_mode": score["score_mode"],
            "k_values": score["k_values"],
            "scores": [round(float(s), 6) for s in score["scores"]],
        },
        "k_star_no_protoshortcut": k_star,
        "selected_features_at_k_star": selected_features,
        "preliminary_best_params": prelim_summary["best_params"],
        "final_best_params": final_summary["best_params"],
        "training_time_sec": float(final_summary.get("training_time_sec", 0.0)),
        "calibration_method": method,
        "calibration_oof": {
            m_name: {
                "oof_ece": round(float(m_data["oof_ece"]), 6),
                "oof_brier": round(float(m_data["oof_brier"]), 6),
            }
            for m_name, m_data in selection["oof_results"].items()
        },
        "test_metrics": test_metrics_out,
        "latency_ms": {
            "mean": round(float(latency["mean_ms"]), 3),
            "std": round(float(latency["std_ms"]), 3),
            "n_repetitions": int(latency["n_repetitions"]),
            "n_kept_after_warmup": int(latency["n_kept_after_warmup"]),
        },
        "model_size_mb": size_mb,
        "model_path": str(model_path),
        "baseline": {
            "macro_f1": round(base_macro_f1, 4),
            "k_star": base_feature_count,
            "ece_after": round(base_ece_after, 6),
        },
        "delta_vs_baseline": delta,
        "headline_finding": headline,
        "test_used_once": True,
    }

    out_path = out_dir / "day16_no_protoshortcut_ablation.json"
    write_json(out_path, result)
    print(f"[B] Saved {out_path}")
    update_status(status_path, EXP_ID, "success",
                  output=str(out_path),
                  delta_macro_f1=delta["macro_f1"])
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    try:
        run(dry_run=args.dry_run, seed=args.seed)
    except Exception as exc:  # noqa: BLE001
        out_dir = config.OUTPUT_TABLE_DIR
        status_path = out_dir / "day16_status.json"
        update_status(status_path, EXP_ID, "failed_with_partial_data",
                      error=repr(exc))
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
