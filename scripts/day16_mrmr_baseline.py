"""Day 16: mRMR + LightGBM equal-budget baseline.

Implements the MID (Mutual Information Difference) variant of mRMR
(Peng et al. 2005) in a deliberately **type-agnostic** manner:
  - Relevance:  I(f; y) from Stage 1 adaptive_mi_filter mi_scores
  - Redundancy: I(f; s) via sklearn.mutual_info_regression (k-NN estimator,
    random_state=42), treating every feature as continuous.
  - Greedy forward selection: score(f) = relevance - (1/|S|)*sum redundancy

This is the "type-unaware" counterpart to LXE-IDS type-aware filtering.
All other protocols (split, Final LightGBM, latency) are identical to
day16_equal_budget_fs.py, whose functions we import directly.

Usage:
  python scripts/day16_mrmr_baseline.py --dataset main
  python scripts/day16_mrmr_baseline.py --dataset aux
  python scripts/day16_mrmr_baseline.py --dataset edge
  python scripts/day16_mrmr_baseline.py                    # all three
"""

from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import config
from day16_common import model_size_mb, update_status, write_json
from feature_selection import adaptive_mi_filter, load_and_validate_registry
from final_model import train_final_lightgbm
from evaluate import compute_detection_metrics, measure_inference_latency
from day16_equal_budget_fs import (
    load_dataset_frames,
    coerce_features_for_lightgbm,
    evaluate_variant,
    load_final_result,
)

DATASET_CHOICES = ("main", "aux", "edge")
SEED = 42


# ---------------------------------------------------------------------------
# mRMR MID selection (type-agnostic)
# ---------------------------------------------------------------------------

def mrmr_mid_select(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    mi_scores: dict[str, float],
    candidate_features: list[str],
    k: int,
    seed: int = 42,
) -> tuple[list[str], dict]:
    """Greedy MID feature selection — type-agnostic redundancy via k-NN MI.

    Parameters
    ----------
    X_train : pre-coerced training features (via coerce_features_for_lightgbm)
    y_train : binary labels
    mi_scores : relevance I(f; y) from Stage 1 adaptive_mi_filter
    candidate_features : Stage 1 survivors (sorted-list, deterministic order)
    k : number of features to select (= LXE-IDS k*)
    seed : random_state for mutual_info_regression

    Returns
    -------
    (selected_features, diagnostics_dict)
    """
    candidates = sorted(candidate_features)  # deterministic order
    if not candidates:
        raise ValueError("No candidate features")

    relevance = {f: mi_scores.get(f, 0.0) for f in candidates}

    # ---- start with top-relevance feature ----
    first = max(candidates, key=lambda f: relevance[f])
    selected = [first]
    remaining = [f for f in candidates if f != first]

    per_step = [{"step": 0, "selected": first, "relevance": relevance[first]}]

    t0 = time.perf_counter()

    while len(selected) < k and remaining:
        n_selected = len(selected)
        best_score = -float("inf")
        best_f = remaining[0]

        for f in remaining:
            # Compute redundancy as average MI to already-selected features
            total_red = 0.0
            for s in selected:
                # type-agnostic: mutual_info_regression treats both as continuous
                mi_val = float(mutual_info_regression(
                    X_train[[s]], X_train[f], random_state=seed,
                )[0])
                total_red += mi_val

            avg_red = total_red / n_selected
            score = relevance[f] - avg_red

            if score > best_score:
                best_score = score
                best_f = f

        selected.append(best_f)
        remaining.remove(best_f)
        per_step.append({
            "step": len(selected) - 1,
            "selected": best_f,
            "relevance": relevance[best_f],
            "score": float(best_score),
        })

    elapsed = time.perf_counter() - t0

    return selected, {
        "k": k,
        "n_candidates": len(candidates),
        "n_steps": len(per_step),
        "per_step": per_step,
        "selection_time_sec": round(elapsed, 2),
    }


# ---------------------------------------------------------------------------
# Main run function
# ---------------------------------------------------------------------------

def run_mrmr(dataset_key: str) -> dict:
    print(f"\n{'='*60}")
    print(f"mRMR baseline: {dataset_key}")
    print(f"{'='*60}")

    # ---- Load LXE-IDS reference ----
    lxe_result = load_final_result(dataset_key)
    k_star = int(lxe_result["k_star"])
    lxe_features = lxe_result["selected_features"]
    lxe_macro_f1 = float(lxe_result["test_metrics"]["macro_f1"])
    lxe_mcc = float(lxe_result["test_metrics"]["mcc"])
    lxe_latency = float(lxe_result["latency_val_select"]["mean_ms"])
    print(f"LXE-IDS: k*={k_star}, Macro-F1={lxe_macro_f1:.6f}")

    # ---- Load data + coerce ----
    train_df, val_select_df, test_df = load_dataset_frames(dataset_key)
    label_col = config.LABEL_COL
    full_features = [c for c in train_df.columns if c != label_col]
    X_train_full = train_df[full_features]
    y_train = train_df[label_col].astype(int)
    X_val_select_full = val_select_df[full_features]
    X_test_full = test_df[full_features]
    y_test = test_df[label_col].astype(int)

    meta_path = config.SPLIT_DIR / f"{dataset_key}_preprocess_metadata.json"
    registry, _ = load_and_validate_registry(meta_path, X_train_full)

    X_train_coerced, X_val_coerced, X_test_coerced, _ = coerce_features_for_lightgbm(
        X_train_full, X_val_select_full, X_test_full, registry,
    )

    # ---- Stage 1: MI filtering (same starting point as LXE-IDS) ----
    stage1 = adaptive_mi_filter(X_train_coerced, y_train, registry, random_state=SEED)
    mi_scores = stage1["mi_scores"]
    candidates = stage1["selected_features"]
    print(f"Stage 1: m*={len(candidates)} candidates")

    # ---- mRMR selection ----
    mrmr_features, mrmr_diag = mrmr_mid_select(
        X_train_coerced, y_train, mi_scores, candidates, k_star, seed=SEED,
    )
    print(f"mRMR selected ({len(mrmr_features)}): {mrmr_features}")

    # ---- Evaluate with same Final LightGBM protocol ----
    mrmr_eval = evaluate_variant(
        "mrmr", dataset_key, X_train_coerced, y_train,
        X_test_coerced, y_test, X_val_coerced,
        mrmr_features, seed=SEED,
    )

    # ---- Jaccard overlap ----
    lxe_set = set(lxe_features)
    mrmr_set = set(mrmr_features)
    inter = len(lxe_set & mrmr_set)
    union = len(lxe_set | mrmr_set)
    jaccard = round(inter / union, 4) if union > 0 else 0.0

    f1_gap = round(mrmr_eval["macro_f1"] - lxe_macro_f1, 4)

    result = {
        "dataset": dataset_key,
        "k": k_star,
        "seed": SEED,
        "mrmr_selected_features": mrmr_features,
        "mrmr_selection_diagnostics": mrmr_diag,
        "macro_f1": mrmr_eval["macro_f1"],
        "recall_attack": mrmr_eval["recall_attack"],
        "precision_attack": mrmr_eval["precision_attack"],
        "pr_auc": mrmr_eval["pr_auc"],
        "roc_auc": mrmr_eval["roc_auc"],
        "mcc": mrmr_eval["mcc"],
        "latency_ms_mean": mrmr_eval["latency_ms_mean"],
        "latency_ms_std": mrmr_eval["latency_ms_std"],
        "model_size_mb": mrmr_eval["model_size_mb"],
        "best_params": mrmr_eval["best_params"],
        "lxe_ids_full": {
            "macro_f1": round(lxe_macro_f1, 4),
            "mcc": round(lxe_mcc, 4),
            "latency_ms_mean": round(lxe_latency, 3),
            "k_star": k_star,
            "features": lxe_features,
        },
        "f1_gap_mrmr_vs_lxe": f1_gap,
        "jaccard_overlap_with_lxe": jaccard,
    }

    # ---- Save per-dataset JSON ----
    json_path = config.OUTPUT_TABLE_DIR / f"mrmr_baseline_{dataset_key}.json"
    write_json(json_path, result)
    print(f"Saved: {json_path}")

    return result


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def build_summary(results: list[dict]) -> None:
    csv_path = config.OUTPUT_TABLE_DIR / "mrmr_baseline_summary.csv"
    rows = []
    for r in results:
        rows.append({
            "dataset": r["dataset"],
            "k": r["k"],
            "mrmr_macro_f1": r["macro_f1"],
            "lxe_macro_f1": r["lxe_ids_full"]["macro_f1"],
            "f1_gap_mrmr_vs_lxe": r["f1_gap_mrmr_vs_lxe"],
            "mrmr_mcc": r["mcc"],
            "lxe_mcc": r["lxe_ids_full"]["mcc"],
            "mrmr_latency_ms": r["latency_ms_mean"],
            "lxe_latency_ms": r["lxe_ids_full"]["latency_ms_mean"],
            "jaccard_overlap_with_lxe": r["jaccard_overlap_with_lxe"],
        })
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False, float_format="%.4f")
    print(f"\nSaved: {csv_path}")
    print(df.to_string(index=False))

    # Report
    report_path = ROOT / "outputs" / "reports" / "mrmr_baseline_report.md"
    lines = [
        "# mRMR + LightGBM Equal-Budget Baseline Report",
        "",
        f"**Method**: mRMR MID (type-agnostic, mutual_info_regression for all pairs)",
        f"**Protocol**: same splits, coerce_features_for_lightgbm, Final LightGBM (RandomizedSearchCV)",
        f"**k**: equal to LXE-IDS k* per dataset",
        "",
        "## Per-Dataset Results",
        "",
        "| Dataset | k | mRMR Macro-F1 | LXE-IDS Macro-F1 | Gap (mRMR−LXE) | mRMR MCC | LXE MCC | Jaccard vs LXE |",
        "|---------|---|--------------:|-----------------:|:--------------:|--------:|--------:|:--------------:|",
    ]
    for r in results:
        lines.append(
            f"| {r['dataset']} | {r['k']} | {r['macro_f1']:.4f} | "
            f"{r['lxe_ids_full']['macro_f1']:.4f} | "
            f"{r['f1_gap_mrmr_vs_lxe']:+.4f} | "
            f"{r['mcc']:.4f} | {r['lxe_ids_full']['mcc']:.4f} | "
            f"{r['jaccard_overlap_with_lxe']:.4f} |"
        )

    lines += [
        "",
        "## One-Sentence Conclusions",
        "",
    ]
    for r in results:
        ds = r["dataset"]
        gap = r["f1_gap_mrmr_vs_lxe"]
        jac = r["jaccard_overlap_with_lxe"]
        if gap >= 0:
            lines.append(
                f"- **{ds}**: mRMR **matches or exceeds** LXE-IDS by {gap:+.4f} "
                f"Macro-F1 (Jaccard overlap = {jac:.2f})."
            )
        else:
            lines.append(
                f"- **{ds}**: mRMR is **below** LXE-IDS by {gap:+.4f} "
                f"Macro-F1 (Jaccard overlap = {jac:.2f})."
            )

    # Overall analysis
    main_r = next(r for r in results if r["dataset"] == "main")
    aux_r = next(r for r in results if r["dataset"] == "aux")
    edge_r = next(r for r in results if r["dataset"] == "edge")

    lines += [
        "",
        "## Overall Analysis",
        "",
        f"On **TON-IoT (main)**, a mixed-type IoT dataset (12N/23C), mRMR's type-agnostic "
        f"redundancy (MI via k-NN estimator) yields Macro-F1 = {main_r['macro_f1']:.4f} "
        f"vs LXE-IDS = {main_r['lxe_ids_full']['macro_f1']:.4f} "
        f"(gap = {main_r['f1_gap_mrmr_vs_lxe']:+.4f}, Jaccard = {main_r['jaccard_overlap_with_lxe']:.4f}).",
        "",
        f"On **UNSW-NB15 (aux)**, a numeric-dominant dataset (39N/3C), mRMR achieves "
        f"Macro-F1 = {aux_r['macro_f1']:.4f} vs LXE-IDS = {aux_r['lxe_ids_full']['macro_f1']:.4f} "
        f"(gap = {aux_r['f1_gap_mrmr_vs_lxe']:+.4f}, Jaccard = {aux_r['jaccard_overlap_with_lxe']:.4f}). "
        f"This is consistent with expectation: on numeric-dominant data, "
        f"type-agnostic MI-based redundancy approximates type-aware Pearson redundancy, "
        f"so mRMR and LXE-IDS should perform similarly.",
        "",
        f"On **Edge-IIoTset (edge)**, a mixed-type IoT/IIoT dataset (18N/27C), mRMR achieves "
        f"Macro-F1 = {edge_r['macro_f1']:.4f} vs LXE-IDS = {edge_r['lxe_ids_full']['macro_f1']:.4f} "
        f"(gap = {edge_r['f1_gap_mrmr_vs_lxe']:+.4f}, Jaccard = {edge_r['jaccard_overlap_with_lxe']:.4f}).",
    ]

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved: {report_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASET_CHOICES, default=None)
    args = parser.parse_args()

    datasets = [args.dataset] if args.dataset else list(DATASET_CHOICES)
    results = []

    for ds in datasets:
        r = run_mrmr(ds)
        results.append(r)
        update_status(
            config.OUTPUT_TABLE_DIR / "day16_status.json",
            f"mrmr_baseline_{ds}",
            "success",
            f1_gap_vs_lxe=r["f1_gap_mrmr_vs_lxe"],
        )

    if len(results) >= 3:
        build_summary(results)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
