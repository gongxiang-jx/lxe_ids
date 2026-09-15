r"""PHASE 4B -- E2 + E3 execution (CURRENT_PHASE4B).

Executes only after PHASE4B_EXECUTION_FREEZE.json is frozen.

E2: budget-response curves. Nested prefixes S_5 < S_10 < S_15 < S_18 of one
    frozen training-only MI ordering, plus the full admissible universe as a
    non-nested reference point. One frozen learner configuration per dataset,
    identical across every k.

E3: matched construction-path comparison at the frozen validation-owned k*.
    Five construction paths, identical learner, rows, threshold and metric
    within each dataset.

Test labels are read only for terminal measurement. No selection step anywhere
in this runner consults a held-out metric.

Provenance: every candidate binds candidate_id to feature list, feature-list
hash, fitted model hash, prediction hash and score hash. This explicitly
repairs the Phase 4A budget-provenance limitation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             matthews_corrcoef)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "research" / "phase4b_e2_e3_20260910"
FREEZE = OUT / "PHASE4B_EXECUTION_FREEZE.json"
SPLITS = ROOT / "data" / "splits"
SELECTOR = (ROOT / "outputs" / "research" / "selector_paper_algorithm_v1_20260827"
            / "selector_paper_algorithm_v1_20260827.json")

RUN_ID = "phase4b_e2_e3_20260910"
DATASETS = ("main", "aux", "edge")
THRESHOLD = 0.5
TAU = 0.90
SEED = 42


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def sha256_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def operating_metrics(y: np.ndarray, score: np.ndarray, t: float) -> dict[str, Any]:
    pred = (score >= t).astype(np.int8)
    tn = int(np.count_nonzero((y == 0) & (pred == 0)))
    fp = int(np.count_nonzero((y == 0) & (pred == 1)))
    fn = int(np.count_nonzero((y == 1) & (pred == 0)))
    tp = int(np.count_nonzero((y == 1) & (pred == 1)))
    tpr = float(tp / (tp + fn)) if (tp + fn) else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) else 0.0
    return {
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "tpr": tpr, "fpr": fpr, "fnr": float(1.0 - tpr),
        "accuracy": float(accuracy_score(y, pred)),
        "pr_auc": float(average_precision_score(y, score)) if len(np.unique(y)) > 1 else 0.0,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def build_model(params: dict):
    import lightgbm as lgb
    return lgb.LGBMClassifier(**params, is_unbalance=True, n_jobs=1,
                              random_state=SEED, verbose=-1)


def nested_prefix(ranking: list[str], k: int) -> list[str]:
    return list(ranking[:k])


def forced_pearson_survivors(X: pd.DataFrame, candidates: list[str],
                             mi: dict[str, float]) -> list[str]:
    """Frozen Phase-3 definition: Pearson on the encoded codes, tau=0.90,
    drop the lower-MI member of each redundant pair, stable alphabetical order."""
    order = sorted(candidates)
    idx = {f: i for i, f in enumerate(order)}
    dropped: set[str] = set()
    sub = X[order].astype(float).fillna(0.0)
    for fi, fj in combinations(order, 2):
        if fi in dropped or fj in dropped:
            continue
        vi, vj = sub[fi].to_numpy(), sub[fj].to_numpy()
        if vi.std() == 0 or vj.std() == 0:
            continue
        score = abs(float(np.corrcoef(vi, vj)[0, 1]))
        if score > TAU:
            mi_i, mi_j = mi.get(fi, 0.0), mi.get(fj, 0.0)
            if mi_i > mi_j:
                dropped.add(fj)
            elif mi_j > mi_i:
                dropped.add(fi)
            else:
                dropped.add(fj if idx[fi] < idx[fj] else fi)
    return sorted(f for f in order if f not in dropped)


def mrmr_mid_ranking(X: pd.DataFrame, y: np.ndarray, candidates: list[str],
                     n_select: int) -> list[str]:
    """Frozen mRMR (MID, Peng 2005) greedy selection on the labelled training rows."""
    feats = list(candidates)
    Xv = X[feats].astype(float).fillna(0.0)
    relevance = {}
    for f in feats:
        v = Xv[f].to_numpy()
        relevance[f] = 0.0 if v.std() == 0 else abs(float(np.corrcoef(v, y)[0, 1]))
    selected: list[str] = []
    remaining = set(feats)
    while remaining and len(selected) < n_select:
        if not selected:
            best = max(sorted(remaining), key=lambda f: relevance[f])
        else:
            def score(f: str) -> float:
                red = np.mean([abs(float(np.corrcoef(
                    Xv[f].to_numpy(), Xv[s].to_numpy())[0, 1]))
                    if Xv[f].std() and Xv[s].std() else 0.0 for s in selected])
                return relevance[f] - red
            best = max(sorted(remaining), key=score)
        selected.append(best)
        remaining.discard(best)
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-freeze-check", action="store_true")
    args = parser.parse_args()

    if not FREEZE.exists():
        raise SystemExit("execution freeze missing; refuse to read test data")
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    freeze_sha = sha256_file(FREEZE)

    selector = json.loads(SELECTOR.read_text(encoding="utf-8"))
    code_hash = sha256_file(Path(__file__).resolve())

    # ---- stage A: everything that does NOT touch test --------------------
    design: dict[str, Any] = {}
    frames: dict[str, dict[str, pd.DataFrame]] = {}

    for ds in DATASETS:
        fd = freeze["datasets"][ds]
        frames[ds] = {s: pd.read_csv(SPLITS / f"{ds}_{s}.csv", low_memory=False)
                      for s in ("train", "val_select", "test")}
        mi = selector["datasets"][ds]["stage1"]["mi_scores"]
        # Ordering used for E2 and for the LXE path: the MI-universe survivor set
        # ordered by preliminary-model SHAP (training-only).
        mi_rank = list(selector["datasets"][ds]["preliminary_shap"]["mi"]["ranked_features"])
        # LXE-IDS typed-route ordering (training-only).
        typed_rank = list(fd["typed_route_ranked_features"])
        # MI-only ordering: raw mutual-information score, descending.
        mi_score_rank = [f for f in sorted(mi, key=lambda f: (-mi[f], f))]
        # SHAP-only ordering: preliminary-model SHAP over the MI universe.
        shap_rank = list(selector["datasets"][ds]["preliminary_shap"]["mi"]["ranked_features"])
        universe = list(fd["admissible_universe"])
        # comparators draw from the MI survivor pool (predecessor convention)
        mi_pool = set(mi)
        kstar = int(fd["e3_kstar"])

        design[ds] = {
            "mi_rank": mi_rank,
            "typed_rank": typed_rank,
            "mi_score_rank": mi_score_rank,
            "shap_rank": shap_rank,
            "universe": universe,
            "mi_pool": [f for f in universe if f in mi_pool],
            "kstar": kstar,
            "e2_k": [k for k in freeze["e2"]["grid"] if k <= len(mi_rank)],
            "mi_scores": mi,
        }

    # ---- stage B: fit every candidate -----------------------------------
    e2_rows: list[dict] = []
    e3_rows: list[dict] = []
    scores: dict[str, np.ndarray] = {}
    labels: dict[str, np.ndarray] = {}
    feature_lists: dict[str, list[str]] = {}
    model_hashes: dict[str, str] = {}

    import joblib
    import tempfile

    def fit_and_evaluate(ds: str, candidate_id: str, features: list[str],
                         panel: str, extra: dict) -> dict:
        tr = frames[ds]["train"]
        va = frames[ds]["val_select"]
        te = frames[ds]["test"]
        params = freeze["datasets"][ds]["learner_config"]

        Xtr, ytr = tr[features], tr["label"].astype(int).to_numpy()
        Xva, yva = va[features], va["label"].astype(int).to_numpy()
        Xte, yte = te[features], te["label"].astype(int).to_numpy()

        model = build_model(params)
        model.fit(Xtr, ytr)

        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / "m.joblib"
            joblib.dump(model, mp)
            model_h = sha256_file(mp)

        sva = model.predict_proba(Xva)[:, 1]
        ste = model.predict_proba(Xte)[:, 1]
        key = f"{ds}__{candidate_id}"
        scores[f"{key}__val_score"] = sva
        scores[f"{key}__test_score"] = ste
        labels[f"{key}__val_label"] = yva
        labels[f"{key}__test_label"] = yte
        feature_lists[key] = list(features)
        model_hashes[key] = model_h

        mva = operating_metrics(yva, sva, THRESHOLD)
        mte = operating_metrics(yte, ste, THRESHOLD)

        row = {
            "run_id": RUN_ID,
            "artifact_class": "CURRENT_PHASE4B",
            "dataset": ds,
            "candidate_id": candidate_id,
            "comparison_panel": panel,
            "protocol_revision": "phase4b_matched_v1",
            "nominal_budget": extra.get("nominal_budget", len(features)),
            "realized_k": len(features),
            "feature_list_hash": sha256_json(sorted(features)),
            "feature_hash_ordered": sha256_json(list(features)),
            "ranking_prefix_hash": extra.get("ranking_prefix_hash", ""),
            "train_split_hash": freeze["datasets"][ds]["splits"]["train"]["sha256"],
            "validation_split_hash": freeze["datasets"][ds]["splits"]["val_select"]["sha256"],
            "test_split_hash": freeze["datasets"][ds]["splits"]["test"]["sha256"],
            "row_order_hash": sha256_json({
                "val": freeze["datasets"][ds]["splits"]["val_select"]["sha256"],
                "test": freeze["datasets"][ds]["splits"]["test"]["sha256"]}),
            "preprocessing_hash": freeze["datasets"][ds]["preprocessing_metadata_sha256"],
            "learner_config_hash": freeze["datasets"][ds]["learner_config_hash"],
            "model_hash": model_h,
            "prediction_hash": sha256_array((ste >= THRESHOLD).astype(np.int8)),
            "score_vector_hash": sha256_array(ste),
            "val_score_vector_hash": sha256_array(sva),
            "threshold": THRESHOLD,
            "code_hash": code_hash,
            "config_hash": freeze_sha,
            "n_train_rows": int(len(tr)),
            "n_val_rows": int(len(va)),
            "n_test_rows": int(len(te)),
            "val_macro_f1": mva["macro_f1"], "val_mcc": mva["mcc"],
            "val_tpr": mva["tpr"], "val_fpr": mva["fpr"],
            "macro_f1": mte["macro_f1"], "mcc": mte["mcc"],
            "tpr": mte["tpr"], "fpr": mte["fpr"], "fnr": mte["fnr"],
            "accuracy": mte["accuracy"], "pr_auc": mte["pr_auc"],
            "tn": mte["tn"], "fp": mte["fp"], "fn": mte["fn"], "tp": mte["tp"],
        }
        row.update(extra)
        return row

    for ds in DATASETS:
        d = design[ds]
        rank = d["mi_rank"]
        print(f"[E2] {ds}: nested prefixes {d['e2_k']} + full universe "
              f"{len(d['universe'])}", flush=True)
        # E2 nested prefixes
        for k in d["e2_k"]:
            feats = nested_prefix(rank, k)
            e2_rows.append(fit_and_evaluate(
                ds, f"e2_{ds}_miK{k}", feats, "budget_curve",
                {"nominal_budget": k, "nested": True,
                 "ranking_prefix_hash": sha256_json(list(feats)),
                 "is_full_input": False,
                 "is_selected_budget": k == d["kstar"]}))
        # E2 full-input reference (non-nested)
        e2_rows.append(fit_and_evaluate(
            ds, f"e2_{ds}_full", list(d["universe"]), "budget_curve",
            {"nominal_budget": len(d["universe"]),
             "nested": False, "ranking_prefix_hash": "",
             "is_full_input": True, "is_selected_budget": False}))

        # ---------------- E3 -------------------------------------------
        kstar = d["kstar"]
        print(f"[E3] {ds}: k*={kstar}", flush=True)
        tr = frames[ds]["train"]
        mi = d["mi_scores"]

        # Method definitions frozen to the predecessor selector semantics:
        #   lxe_ids         : typed-route ranking (typed proposals ordered by MI),
        #                     the deployed LXE-IDS path, top-k* prefix
        #   mi_only         : top-k* by MI within the MI universe
        #   shap_only       : top-k* by preliminary-model SHAP (MI universe);
        #                     training-only, never the final held-out model
        #   mrmr_mid        : greedy MID over the full admissible universe
        #   forced_pearson  : MI ranking restricted to forced-Pearson survivors
        e3_specs = {
            "lxe_ids": nested_prefix(d["typed_rank"], kstar),
            "mi_only": nested_prefix(d["mi_score_rank"], kstar),
            "shap_only": nested_prefix(d["shap_rank"], kstar),
        }

        # forced Pearson: Pearson filter over the MI pool, then MI-ranking order
        surv = forced_pearson_survivors(tr, d["mi_pool"], mi)
        surv_rank = [f for f in rank if f in set(surv)]
        e3_specs["forced_pearson"] = surv_rank[:kstar]

        # mRMR: greedy MID over the MI pool (predecessor equal-budget convention)
        mrmr_rank = mrmr_mid_ranking(tr, tr["label"].astype(int).to_numpy(),
                                     d["mi_pool"], kstar)
        e3_specs["mrmr_mid"] = mrmr_rank[:kstar]

        for method, feats in e3_specs.items():
            panel = "exact_cardinality" if len(feats) == kstar else "constrained_path"
            row = fit_and_evaluate(
                ds, f"e3_{ds}_{method}", feats, panel,
                {"nominal_budget": kstar,
                 "ranking_prefix_hash": sha256_json(list(feats)),
                 "is_full_input": False, "is_selected_budget": False,
                 "method": method,
                 "cardinality_matches_kstar": len(feats) == kstar})
            e3_rows.append(row)
            print(f"     {method:16s} realized_k={len(feats):3d} "
                  f"testF1={row['macro_f1']:.4f}  panel={panel}", flush=True)

    # ---- write -----------------------------------------------------------
    OUT.mkdir(parents=True, exist_ok=True)

    def write_csv(path: Path, rows: list[dict]) -> None:
        keys: list[str] = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)

    write_csv(OUT / "E2_budget_curve_results.csv", e2_rows)
    write_csv(OUT / "E3_construction_path_results.csv", e3_rows)

    np.savez_compressed(OUT / "phase4b_score_vectors.npz",
                        **scores, **labels)
    (OUT / "phase4b_feature_lists.json").write_text(
        json.dumps(feature_lists, indent=2), encoding="utf-8")
    (OUT / "phase4b_model_hashes.json").write_text(
        json.dumps(model_hashes, indent=2), encoding="utf-8")

    manifest = {
        "schema": "phase4b_e2_e3_manifest_v1",
        "run_id": RUN_ID,
        "artifact_class": "CURRENT_PHASE4B",
        "utc": datetime.now(timezone.utc).isoformat(),
        "execution_freeze_sha256": freeze_sha,
        "code_hash": code_hash,
        "status": "PHASE4B_E2_E3_EXECUTED",
        "e2_rows": len(e2_rows), "e3_rows": len(e3_rows),
        "files": {},
    }
    for name in ("E2_budget_curve_results.csv", "E3_construction_path_results.csv",
                 "phase4b_score_vectors.npz", "phase4b_feature_lists.json",
                 "phase4b_model_hashes.json"):
        p = OUT / name
        manifest["files"][name] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    (OUT / "phase4b_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print()
    print("wrote E2 rows:", len(e2_rows), " E3 rows:", len(e3_rows))
    print("manifest:", OUT / "phase4b_manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
