"""Day 16: TON-IoT tau sensitivity sweep — fast path using canonical pairwise scores.

The pairwise metric values are INDEPENDENT of tau. This script:
1. Loads all pairwise redundancy scores from the canonical main_redundancy_log.json
2. Adds 8 missing pairs (dst_pkts x *, dropped early at tau=0.90)
3. For each tau, simulates the filtering logic to compute r*/kept_features
4. Runs Stage 3 Preliminary+SHAP+k* + Final+test for each tau

Usage:
  python scripts/day16_tau_sensitivity_main.py --dry-run
  python scripts/day16_tau_sensitivity_main.py --tau 0.90
  python scripts/day16_tau_sensitivity_main.py
"""

from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path
from collections import defaultdict

import joblib, numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import config
from shap_ranking import train_preliminary_lightgbm, compute_shap_ranking
from topk_selection import train_topk_lgbm, evaluate_topk, compute_score_curve
from final_model import train_final_lightgbm
from evaluate import compute_detection_metrics, measure_inference_latency

DATASET, SEED, ALPHA = "main", 42, 0.60
TAU_LIST = [0.70, 0.80, 0.90, 0.95]
CANONICAL_R_STAR, CANONICAL_M_STAR = 10, 18

OUTPUT_JSON = config.OUTPUT_TABLE_DIR / "tau_sensitivity_main.json"
OUTPUT_CSV  = config.OUTPUT_TABLE_DIR / "tau_sensitivity_main.csv"
STATUS_JSON = config.OUTPUT_TABLE_DIR / "day16_status.json"
REPORT_DIR  = Path("outputs/reports")
REPORT_PATH = REPORT_DIR / "tau_sensitivity_main_report.md"
LOG_PATH    = REPORT_DIR / "tau_sensitivity_main_log.txt"

MISSING_PAIRS = [
    ("dst_pkts", "dst_port", "pearson", 0.0008),
    ("dst_pkts", "duration", "pearson", 0.1164),
    ("dst_pkts", "proto", "correlation_ratio", 0.0283),
    ("dst_pkts", "service", "correlation_ratio", 0.0193),
    ("dst_pkts", "src_bytes", "pearson", 0.0004),
    ("dst_pkts", "src_ip_bytes", "pearson", 0.1367),
    ("dst_pkts", "src_pkts", "pearson", 0.4043),
    ("dst_pkts", "src_port", "pearson", 0.0044),
]


def log(msg: str) -> None:
    print(msg, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def load_data():
    train_df = pd.read_csv(config.SPLIT_DIR / f"{DATASET}_train.csv")
    val_sel_df = pd.read_csv(config.SPLIT_DIR / f"{DATASET}_val_select.csv")
    test_df = pd.read_csv(config.SPLIT_DIR / f"{DATASET}_test.csv")
    X_train = train_df.drop(columns=[config.LABEL_COL])
    y_train = train_df[config.LABEL_COL].astype(int)
    X_val_sel = val_sel_df.drop(columns=[config.LABEL_COL])
    y_val_sel = val_sel_df[config.LABEL_COL].astype(int)
    X_test = test_df.drop(columns=[config.LABEL_COL])
    y_test = test_df[config.LABEL_COL].astype(int)
    return X_train, y_train, X_val_sel, y_val_sel, X_test, y_test


def load_all_pairwise_scores():
    """Load canonical redundancy log + add missing pairs."""
    log_path = config.OUTPUT_TABLE_DIR / "main_redundancy_log.json"
    log_entries = json.loads(log_path.read_text(encoding="utf-8"))

    # Build dict: sorted_tuple(pair) -> (score, metric_name)
    scores = {}
    for e in log_entries:
        key = tuple(sorted(e["pair"]))
        scores[key] = (e["metric_value"], e["metric_name"])

    # Add missing
    for fi, fj, metric, val in MISSING_PAIRS:
        key = tuple(sorted([fi, fj]))
        if key not in scores:
            scores[key] = (val, metric)

    return scores


def filter_by_tau(candidate_features, mi_scores, pairwise_scores, tau):
    """Simulate type_aware_redundancy_filter logic using pre-computed scores.

    Exactly replicates the deterministic iteration order and tie-breaking of
    type_aware_redundancy_filter:
    - Sort candidates alphabetically
    - Iterate ordered pairs (i,j), i<j
    - If score > tau, drop the feature with lower MI
    - MI tie: drop feature with later alphabetical position
    """
    stable_order = sorted(candidate_features)
    order_idx = {f: i for i, f in enumerate(stable_order)}
    dropped_set = set()

    for i_idx, f_i in enumerate(stable_order):
        if f_i in dropped_set:
            continue
        for f_j in stable_order[i_idx + 1:]:
            if f_j in dropped_set:
                continue
            key = tuple(sorted([f_i, f_j]))
            if key not in pairwise_scores:
                raise KeyError(f"Missing score for pair: {f_i} x {f_j}")
            score, _ = pairwise_scores[key]

            if score > tau:
                mi_i = mi_scores.get(f_i, 0.0)
                mi_j = mi_scores.get(f_j, 0.0)
                if mi_i > mi_j:
                    drop = f_j
                elif mi_j > mi_i:
                    drop = f_i
                else:
                    # deterministic tie-break: drop later in sorted order
                    drop = f_j if order_idx[f_i] < order_idx[f_j] else f_i
                dropped_set.add(drop)

    kept = sorted(f for f in stable_order if f not in dropped_set)
    return kept


def run_one_tau(tau, X_train, y_train, X_val_sel, y_val_sel, X_test, y_test,
                candidate_features, mi_scores, pairwise_scores):
    log(f"\n{'='*60}")
    log(f"TAU = {tau}")
    log(f"{'='*60}")
    t0 = time.perf_counter()

    # Filter using pre-computed scores
    r_features = filter_by_tau(candidate_features, mi_scores, pairwise_scores, tau)
    r_star = len(r_features)
    log(f"[Filter] r* = {r_star}, kept: {r_features}")

    # Stage 3a: Preliminary LightGBM + SHAP
    X_r = X_train[r_features]
    prelim_model, prelim_summary = train_preliminary_lightgbm(
        X_r, y_train, random_state=SEED)
    log(f"[Prelim] best_cv = {prelim_summary['best_cv_score']:.6f}, "
        f"params = {prelim_summary['best_params']}")

    shap_ranking = compute_shap_ranking(prelim_model, X_r)
    ranked_features = shap_ranking["ranked_features"]

    # Stage 3b: k* selection
    k_eff = [k for k in config.K_CANDIDATES if k <= r_star]
    if r_star not in k_eff:
        k_eff = sorted(set(k_eff + [r_star]))
    log(f"  K_eff = {k_eff}")

    prelim_params = {k: v for k, v in prelim_summary["best_params"].items()
                     if k != "class_weight"}
    per_k = []
    for k in k_eff:
        topk = ranked_features[:k]
        m = train_topk_lgbm(X_train[topk], y_train, prelim_params, random_state=SEED)
        ev = evaluate_topk(m, X_val_sel[topk], y_val_sel)
        per_k.append({"k": k, "f1": ev["val_select_macro_f1"], "lat": ev["latency_mean_ms"]})
    k_vals = [r["k"] for r in per_k]
    sc = compute_score_curve(k_vals, [r["f1"] for r in per_k],
                             [r["lat"] for r in per_k], alpha=ALPHA)
    k_star, score_mode = sc["k_star"], sc["score_mode"]
    topk_features = ranked_features[:k_star]
    log(f"  k* = {k_star} ({score_mode}), topk: {topk_features}")

    # Final + test
    final_model, _ = train_final_lightgbm(
        X_train[topk_features], y_train, random_state=SEED)
    y_pred = final_model.predict(X_test[topk_features])
    try:
        y_proba = final_model.predict_proba(X_test[topk_features])[:, 1]
    except Exception:
        y_proba = None
    mets = compute_detection_metrics(y_test, y_pred, y_proba)
    lat = measure_inference_latency(final_model, X_val_sel[topk_features])

    model_dir = config.MODEL_DIR
    model_dir.mkdir(parents=True, exist_ok=True)
    mp = model_dir / f"tausens_main_tau{tau}_final.joblib"
    joblib.dump(final_model, mp)
    mb = round(mp.stat().st_size / (1024 * 1024), 4)

    elapsed = round(time.perf_counter() - t0, 1)
    log(f"  test Macro-F1 = {mets['macro_f1']:.6f}, MCC = {mets['mcc']:.6f}, "
        f"lat = {lat['mean_ms']:.3f}ms, size = {mb}MB, elapsed = {elapsed}s")

    return {
        "tau": tau, "m_star": CANONICAL_M_STAR, "r_star": r_star,
        "k_eff": k_eff, "k_star": k_star, "score_mode": score_mode,
        "test_macro_f1": round(mets["macro_f1"], 6),
        "test_mcc": round(mets["mcc"], 6),
        "test_recall_attack": round(mets["recall_attack"], 6),
        "latency_ms_mean": round(lat["mean_ms"], 6),
        "model_size_mb": mb,
        "kept_features": r_features,
        "topk_features": topk_features,
        "elapsed_sec": elapsed,
    }


# ---- Persistence ----

def load_existing():
    if not OUTPUT_JSON.exists():
        return None
    return json.loads(OUTPUT_JSON.read_text(encoding="utf-8"))


def upsert_tau(existing, record):
    if existing is None:
        existing = {"dataset": DATASET, "m_star": CANONICAL_M_STAR,
                    "alpha": ALPHA, "random_state": SEED, "per_tau": [],
                    "regression_anchor": {}}
    existing["per_tau"] = [r for r in existing["per_tau"] if r["tau"] != record["tau"]]
    existing["per_tau"].append(record)
    existing["per_tau"].sort(key=lambda x: x["tau"])
    t90 = [r for r in existing["per_tau"] if r["tau"] == 0.90]
    if t90:
        existing["regression_anchor"] = {
            "tau0.90_r_star": t90[0]["r_star"],
            "matches_canonical_r10": t90[0]["r_star"] == CANONICAL_R_STAR,
        }
    return existing


def write_results(data):
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    rows = [{"tau": r["tau"], "m_star": r["m_star"], "r_star": r["r_star"],
             "k_star": r["k_star"], "score_mode": r["score_mode"],
             "test_macro_f1": r["test_macro_f1"], "test_mcc": r["test_mcc"]}
            for r in data["per_tau"]]
    pd.DataFrame(rows).to_csv(OUTPUT_CSV, index=False, float_format="%.6f")
    log(f"Saved: {OUTPUT_JSON}, {OUTPUT_CSV}")


def write_report(data):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# tau Sensitivity Report (TON-IoT)",
        f"**tau**: {TAU_LIST}  |  **alpha**: {ALPHA}  |  **seed**: {SEED}  |  **m*** = {CANONICAL_M_STAR}",
        "",
        "## Per-tau Results",
        "| tau | m* | r* | k* | K_eff | Test Macro-F1 | Test MCC |",
        "|-----|----|----|----|-------|--------------|----------|",
    ]
    for r in data["per_tau"]:
        lines.append(f"| {r['tau']:.2f} | {r['m_star']} | {r['r_star']} | "
                     f"{r['k_star']} | {r['k_eff']} | "
                     f"{r['test_macro_f1']:.6f} | {r['test_mcc']:.6f} |")
    ra = data.get("regression_anchor", {})
    anchor_ok = ra.get("matches_canonical_r10", False)
    lines += ["", "## One-Sentence Conclusion"]
    per_tau = data["per_tau"]
    if per_tau:
        r_range = f"r* {min(r['r_star'] for r in per_tau)}-{max(r['r_star'] for r in per_tau)}"
        k_range = f"k* {min(r['k_star'] for r in per_tau)}-{max(r['k_star'] for r in per_tau)}"
        f1_range = f"test Macro-F1 {min(r['test_macro_f1'] for r in per_tau):.6f}-{max(r['test_macro_f1'] for r in per_tau):.6f}"
        lines.append(f"As tau increases from {TAU_LIST[0]} to {TAU_LIST[-1]}, "
                     f"{r_range}, {k_range}, and {f1_range}.")
        for r in per_tau:
            lines.append(f"  tau={r['tau']:.2f}: r*={r['r_star']}, k*={r['k_star']}, "
                         f"Macro-F1={r['test_macro_f1']:.6f}")
    lines += ["", "## Regression Anchor",
              f"- tau=0.90 r* = {ra.get('tau0.90_r_star', 'N/A')} (canonical = {CANONICAL_R_STAR})",
              f"- Matches canonical: **{anchor_ok}**"]
    if not anchor_ok:
        lines.append("\n**ANCHOR FAILED — STOP.**")
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    log(f"Saved: {REPORT_PATH}")


def update_status(data):
    status = {}
    if STATUS_JSON.exists():
        status = json.loads(STATUS_JSON.read_text(encoding="utf-8"))
    status["tau_sensitivity_main"] = {
        "completed_taus": [r["tau"] for r in data["per_tau"]],
        "total_taus": len(TAU_LIST),
        "regression_anchor_passed": data.get("regression_anchor", {}).get(
            "matches_canonical_r10", False),
        "method": "used canonical pairwise scores + 8 missing dst_pkts pairs",
    }
    STATUS_JSON.parent.mkdir(parents=True, exist_ok=True)
    STATUS_JSON.write_text(json.dumps(status, indent=2), encoding="utf-8")
    log(f"Updated: {STATUS_JSON}")


# ---- CLI ----

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--tau", type=float, default=None)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text("", encoding="utf-8")

    if args.dry_run:
        X_train, y_train, X_val_sel, y_val_sel, X_test, y_test = load_data()
        scores = load_all_pairwise_scores()
        log(f"tau values: {TAU_LIST}")
        log(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
        log(f"Pairwise scores loaded: {len(scores)} (153 expected)")
        log(f"alpha={ALPHA}, seed={SEED}, canonical r*={CANONICAL_R_STAR}")
        log("Dry-run OK.")
        return 0

    taus_to_run = [args.tau] if args.tau else TAU_LIST
    if args.tau and args.tau not in TAU_LIST:
        log(f"ERROR: tau={args.tau} not in {TAU_LIST}")
        return 1

    X_train, y_train, X_val_sel, y_val_sel, X_test, y_test = load_data()
    pairwise_scores = load_all_pairwise_scores()
    log(f"Loaded {len(pairwise_scores)} pairwise scores.")

    # Load MI survivors + scores from canonical
    mi_path = config.OUTPUT_TABLE_DIR / "main_mi_filtering_result.json"
    mi_data = json.loads(mi_path.read_text(encoding="utf-8"))
    candidate_features = sorted(mi_data["selected_features"])
    mi_scores = mi_data["mi_scores"]
    log(f"MI survivors: {len(candidate_features)} features (m*={CANONICAL_M_STAR})")

    existing = load_existing()
    for tau in taus_to_run:
        if existing:
            done = [r["tau"] for r in existing["per_tau"]]
            if tau in done:
                log(f"tau={tau} already completed, skipping.")
                continue

        record = run_one_tau(tau, X_train, y_train, X_val_sel, y_val_sel,
                             X_test, y_test, candidate_features, mi_scores,
                             pairwise_scores)
        existing = upsert_tau(existing, record)
        write_results(existing)
        update_status(existing)

        if tau == 0.90:
            ra = existing.get("regression_anchor", {})
            if not ra.get("matches_canonical_r10", False):
                log(f"\n!!! ANCHOR FAILED: tau=0.90 r*={ra.get('tau0.90_r_star')} != {CANONICAL_R_STAR}")
                if args.tau is None:
                    return 1
            else:
                log("\n=== ANCHOR PASSED: tau=0.90 r*=10 ===")

    final = load_existing()
    if final:
        write_report(final)

    log("\n--- Files ---")
    for p in [OUTPUT_JSON, OUTPUT_CSV, STATUS_JSON, REPORT_PATH]:
        if p.exists():
            log(f"  {p}")
    for tau in taus_to_run:
        mp = config.MODEL_DIR / f"tausens_main_tau{tau}_final.joblib"
        if mp.exists():
            log(f"  {mp}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
