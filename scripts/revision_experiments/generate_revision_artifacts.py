#!/usr/bin/env python3
"""Generate JISA major-revision diagnostic artifacts under outputs/revision/.

Run from project root:
  python scripts/revision_experiments/generate_revision_artifacts.py

Uses existing splits, models, and JSON tables only where possible.
Does not overwrite canonical outputs/tables/* main results.
"""
from __future__ import annotations

import json
import math
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
)

warnings.filterwarnings("ignore", category=UserWarning)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from revision_paths import (  # noqa: E402
    REVISION_FIGURES,
    REVISION_JSON,
    REVISION_REPORTS,
    REVISION_TABLES,
    ensure_revision_dirs,
)

import config  # noqa: E402
from evaluate import measure_inference_latency  # noqa: E402
from topk_selection import (  # noqa: E402
    compute_score_curve,
    evaluate_topk,
    load_preliminary_best_params,
    train_topk_lgbm,
)
from revision_paper_bundle import write_paper_bundle  # noqa: E402


def _savefig_stem(path_stem: Path) -> None:
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path_stem.with_suffix(".png"), dpi=160, bbox_inches="tight")
    plt.savefig(path_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close()


def task1a_score_original_keff() -> None:
    rows = []
    for ds, label in [("main", "TON-IoT"), ("edge", "Edge-IIoTset"), ("aux", "UNSW-NB15")]:
        p = config.OUTPUT_TABLE_DIR / f"{ds}_topk_selection_full.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        for alpha_key, sc in data["score_sweep"].items():
            alpha = float(alpha_key.replace("alpha_", ""))
            f1n = dict(zip(sc["k_values"], sc["f1_norm"]))
            ln = dict(zip(sc["k_values"], sc["l_norm"]))
            sd = dict(zip(sc["k_values"], sc["scores"]))
            for r in data["per_k_results"]:
                k = r["k"]
                rows.append(
                    {
                        "dataset": label,
                        "dataset_key": ds,
                        "k": k,
                        "val_macro_f1": r["val_select_macro_f1"],
                        "latency_ms_mean": r["latency_mean_ms"],
                        "latency_ms_std": r["latency_std_ms"],
                        "f1_norm": f1n[k],
                        "latency_norm": ln[k],
                        "alpha": alpha,
                        "score": sd[k],
                        "selected": k == data["k_star"] and abs(alpha - config.ALPHA) < 1e-9,
                        "score_mode": sc["score_mode"],
                        "k_star": data["k_star"],
                        "r_star": data["r_star"],
                        "k_effective": str(data["k_effective"]),
                    }
                )
    df = pd.DataFrame(rows)
    out = REVISION_TABLES / "score_original_keff.csv"
    df.to_csv(out, index=False)
    md = REVISION_REPORTS / "score_degeneracy_analysis.md"
    md.write_text(
        """# Score($k$) degeneracy analysis (revision diagnostic)

## Empirical $K_{\\mathrm{eff}}$ in reported instantiations
From `*_topk_selection_full.json`, the effective candidate sets are small:
- **TON-IoT**: typically $K_{\\mathrm{eff}}=\\{5,10\\}$ (because $r^{*}=10$).
- **Edge-IIoTset**: $K_{\\mathrm{eff}}=\\{5,7\\}$.
- **UNSW-NB15**: $K_{\\mathrm{eff}}=\\{5,10,15\\}$ (still modest).

## Min--max normalization on two-point designs
When one budget point has both the **lowest** validation Macro-F1 and the **lowest** latency, min--max normalization maps that point to
$F1_{\\mathrm{norm}}=0$ and $L_{\\mathrm{norm}}=0$, so $\\mathrm{Score}=\\alpha\\cdot 0-(1-\\alpha)\\cdot 0=0$.

The other extreme point maps to $F1_{\\mathrm{norm}}=1$ and $L_{\\mathrm{norm}}=1$, giving
$\\mathrm{Score}=\\alpha-(1-\\alpha)=2\\alpha-1$.

For $\\alpha=0.5$, the theoretical value is **exactly 0** at the low-F1/low-latency point and **0** at the high-F1/high-latency point in the symmetric two-point case; small deviations (e.g. **-0.0002**) arise from finite numeric precision, the stabilizer $\\varepsilon$ in denominators (`SCORE_EPS`), and tiny differences in measured latencies/F1 that break perfect symmetry.

## Interpretation (reviewer-facing)
`Score(k)` is best read as a **compact validation rule** for choosing among a **small, deployment-feasible** budget set under a transparent F1--latency trade-off. It is **not** a general-purpose optimizer over a rich discrete search space.

The expanded-candidate diagnostic (Task 1B) illustrates non-degenerate `Score(k)` curves when more budgets are hypothetically available **without changing the paper's reported $k^{*}$**.


""",
        encoding="utf-8",
    )


def _mi_ranked_features(dataset_key: str) -> list[str]:
    p = config.OUTPUT_TABLE_DIR / f"{dataset_key}_mi_filtering_result.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    scores = data["mi_scores"]
    feats = data["selected_features"]
    return sorted(feats, key=lambda f: scores.get(f, 0.0), reverse=True)


def task1b_score_expanded_candidates() -> None:
    """Diagnostic: rank by MI on Stage-1 survivors; sweep k in grid (not used for k*)."""
    K_GRID = [5, 10, 15, 20, 25, 30, 35, 40]
    alpha = config.ALPHA
    rows = []
    for ds, label in [("main", "TON-IoT"), ("edge", "Edge-IIoTset"), ("aux", "UNSW-NB15")]:
        ranked = _mi_ranked_features(ds)
        topk_js = json.loads((config.OUTPUT_TABLE_DIR / f"{ds}_topk_selection_full.json").read_text(encoding="utf-8"))
        base_params = topk_js.get("base_params") or load_preliminary_best_params(ds)
        train_df = pd.read_csv(config.SPLIT_DIR / f"{ds}_train.csv")
        val_df = pd.read_csv(config.SPLIT_DIR / f"{ds}_val_select.csv")
        X_tr_full = train_df.drop(columns=[config.LABEL_COL])
        y_tr = train_df[config.LABEL_COL].astype(int)
        X_va_full = val_df.drop(columns=[config.LABEL_COL])
        y_va = val_df[config.LABEL_COL].astype(int)
        mmax = len(ranked)
        ks = [k for k in K_GRID if k <= mmax]
        f1s, lats, latstds = [], [], []
        for k in ks:
            cols = ranked[:k]
            model = train_topk_lgbm(X_tr_full[cols], y_tr, base_params)
            ev = evaluate_topk(model, X_va_full[cols], y_va)
            f1s.append(ev["val_select_macro_f1"])
            lats.append(ev["latency_mean_ms"])
            latstds.append(ev["latency_std_ms"])
        curve = compute_score_curve(ks, f1s, lats, alpha=alpha)
        f1n = dict(zip(curve["k_values"], curve["f1_norm"]))
        ln = dict(zip(curve["k_values"], curve["l_norm"]))
        scv = dict(zip(curve["k_values"], curve["scores"]))
        for k, f1, lm, ls in zip(ks, f1s, lats, latstds):
            rows.append(
                {
                    "dataset": label,
                    "dataset_key": ds,
                    "candidate_source": "mi_survivors_mi_rank",
                    "k": k,
                    "val_macro_f1": f1,
                    "latency_ms_mean": lm,
                    "latency_ms_std": ls,
                    "f1_norm": f1n[k],
                    "latency_norm": ln[k],
                    "alpha": alpha,
                    "score": scv[k],
                    "score_mode": curve["score_mode"],
                }
            )
        fig, ax = plt.subplots(figsize=(6.5, 4))
        ax.plot(ks, [scv[k] for k in ks], "o-", label=f"Score(k), alpha={alpha}")
        ax.set_xlabel("k (diagnostic budgets on MI-ranked survivors)")
        ax.set_ylabel("Score(k)")
        ax.set_title(f"{label}: expanded-budget Score(k) diagnostic")
        ax.grid(alpha=0.3)
        ax.legend()
        slug = {"main": "ton_iot", "edge": "edge_iiotset", "aux": "unsw_nb15"}[ds]
        _savefig_stem(REVISION_FIGURES / f"score_expanded_{slug}")

    pd.DataFrame(rows).to_csv(REVISION_TABLES / "score_expanded_candidates.csv", index=False)
    (REVISION_REPORTS / "score_expanded_interpretation.md").write_text(
        """# Expanded Score(k) diagnostic

This experiment **does not** change the manuscript's reported $k^{*}$.

It trains the **same** Stage-3 protocol class (LightGBM with **fixed** preliminary `best_params`) on **MI-ranked Stage-1 survivors** for multiple budgets $k$, and evaluates **only** on `val_select` to plot `Score(k)`.

Purpose: show that `Score(k)` is non-degenerate when the candidate budget grid is rich, while the paper's reported instantiations have **small** $K_{\\mathrm{eff}}$ due to pipeline geometry ($k \\le r^{*}$).

""",
        encoding="utf-8",
    )


def _lgbm_tree_stats(model) -> dict:
    bo = model.booster_
    n_trees = bo.num_trees()
    try:
        tdf = bo.trees_to_dataframe()
        if "node_type" in tdf.columns:
            n_leaves = int((tdf["node_type"] == "Leaf").sum())
            n_internal = int((tdf["node_type"] != "Leaf").sum())
            depth_col = "depth" if "depth" in tdf.columns else "node_depth"
            max_depth = int(tdf.groupby("tree_index")[depth_col].max().max())
            split_rows = tdf[tdf["split_feature"].notna() & (tdf["split_feature"].astype(str) != "")]
        else:
            leaf_mask = tdf["split_feature"].isna()
            n_leaves = int(leaf_mask.sum())
            n_internal = int((~leaf_mask).sum())
            depth_col = "node_depth" if "node_depth" in tdf.columns else "depth"
            max_depth = int(tdf.groupby("tree_index")[depth_col].max().max())
            split_rows = tdf[tdf["split_feature"].notna()]
        split_counts = split_rows["split_feature"].value_counts()
        top_splits = ";".join([f"{a}:{b}" for a, b in split_counts.head(5).items()])
        total_splits = int(split_rows.shape[0])
        n_unique_split_feats = int(split_rows["split_feature"].nunique())
    except Exception as e:  # pragma: no cover
        n_leaves = n_internal = max_depth = total_splits = n_unique_split_feats = -1
        top_splits = f"parse_error:{e}"
    return {
        "num_trees": n_trees,
        "total_leaves": n_leaves,
        "total_internal_nodes": n_internal,
        "max_depth_trees_df": max_depth,
        "total_split_count": total_splits,
        "num_features_used_by_trees": n_unique_split_feats if n_leaves >= 0 else -1,
        "top_split_features": top_splits,
    }


def task2_lightgbm_structure() -> None:
    specs = [
        ("TON-IoT", "main", "LightGBM-full", config.MODEL_DIR / "baseline_main_lightgbm_full.joblib", 35, 0.0),
        ("TON-IoT", "main", "LXE-IDS-Final", config.MODEL_DIR / "final_lgbm_main.joblib", 10, (35 - 10) / 35),
        ("Edge-IIoTset", "edge", "Top-k candidate k=5", config.MODEL_DIR / "topk_lgbm_edge_k5.joblib", 5, (45 - 5) / 45),
        ("Edge-IIoTset", "edge", "LXE-IDS-Final-k=7", config.MODEL_DIR / "final_lgbm_edge.joblib", 7, (45 - 7) / 45),
        ("UNSW-NB15", "aux", "LightGBM-full", config.MODEL_DIR / "baseline_aux_lightgbm_full.joblib", 42, 0.0),
        ("UNSW-NB15", "aux", "LXE-IDS-Final", config.MODEL_DIR / "final_lgbm_aux.joblib", 10, (42 - 10) / 42),
    ]
    rows = []
    for label, ds, role, path, n_feat, red in specs:
        if not path.exists():
            rows.append(
                {
                    "dataset": label,
                    "dataset_key": ds,
                    "role": role,
                    "model_path": "",
                    "model_file_missing": True,
                    "selected_feature_count": n_feat,
                    "feature_reduction_ratio": round(red, 4),
                    "model_size_mb": float("nan"),
                    "latency_ms_mean": float("nan"),
                    "latency_ms_std": float("nan"),
                    "lgbm_num_trees": float("nan"),
                    "lgbm_total_leaves": float("nan"),
                    "lgbm_total_internal_nodes": float("nan"),
                    "lgbm_max_depth_trees_df": float("nan"),
                    "lgbm_total_split_count": float("nan"),
                    "lgbm_top_split_features": "NA_model_file_not_in_repo",
                    "lgbm_average_leaves_per_tree": float("nan"),
                    "lgbm_total_nodes": float("nan"),
                    "lgbm_average_nodes_per_tree": float("nan"),
                    "note": f"expected_path_missing:{path.name}",
                }
            )
            continue
        m = joblib.load(path)
        st = _lgbm_tree_stats(m)
        size_mb = path.stat().st_size / (1024**2)
        val_df = pd.read_csv(config.SPLIT_DIR / f"{ds}_val_select.csv")
        Xv = val_df.drop(columns=[config.LABEL_COL])
        yv = val_df[config.LABEL_COL].astype(int)
        cols = list(m.feature_name_) if m.feature_name_ is not None else list(Xv.columns[: m.n_features_in_])
        lat = measure_inference_latency(
            m, Xv[cols], n_repetitions=config.LATENCY_REPETITIONS, drop_warmup=config.LATENCY_DROP_WARMUP
        )
        nt = st.get("num_trees") or 1
        tl = st.get("total_leaves", -1)
        ti = st.get("total_internal_nodes", -1)
        tot_nodes = tl + ti if tl >= 0 and ti >= 0 else float("nan")
        rows.append(
            {
                "dataset": label,
                "dataset_key": ds,
                "role": role,
                "model_path": str(path).replace("\\", "/"),
                "model_file_missing": False,
                "selected_feature_count": n_feat,
                "feature_reduction_ratio": round(red, 4),
                "model_size_mb": round(size_mb, 4),
                "latency_ms_mean": round(lat["mean_ms"], 4),
                "latency_ms_std": round(lat["std_ms"], 4),
                **{f"lgbm_{k}": v for k, v in st.items()},
                "lgbm_average_leaves_per_tree": round(tl / nt, 4) if isinstance(tl, (int, float)) and tl >= 0 else float("nan"),
                "lgbm_total_nodes": int(tot_nodes) if tot_nodes == tot_nodes else float("nan"),
                "lgbm_average_nodes_per_tree": round(tot_nodes / nt, 4) if tot_nodes == tot_nodes else float("nan"),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(REVISION_TABLES / "lightgbm_structure_diagnostics.csv", index=False)
    dfp = df[df["latency_ms_mean"].notna() & df["lgbm_total_leaves"].notna() & (df["lgbm_total_leaves"] >= 0)]
    if len(dfp) >= 2:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(dfp["lgbm_total_leaves"], dfp["latency_ms_mean"], s=60)
        for _, r in dfp.iterrows():
            ax.annotate(r["role"], (r["lgbm_total_leaves"], r["latency_ms_mean"]), fontsize=7)
        ax.set_xlabel("Total leaves (all trees)")
        ax.set_ylabel("Latency mean (ms, val_select)")
        ax.set_title("LightGBM structure vs latency (revision diagnostic)")
        ax.grid(alpha=0.3)
        _savefig_stem(REVISION_FIGURES / "lightgbm_latency_vs_structure")
    (REVISION_REPORTS / "lightweight_interpretation.md").write_text(
        """# Lightweight interpretation (M2): structure vs latency/size

## Why fewer input features does not imply faster inference in LightGBM
LightGBM latency is dominated by **tree ensemble complexity** (number of trees, leafiness, split depth), not only input dimensionality. Randomized final re-tuning can select **denser** trees on a smaller feature subspace, increasing leaves/splits while reducing input columns.

## TON-IoT (observed tension)
The compressed Final model can be **larger** and **slower** than LightGBM-full while using fewer input features, if it compensates with deeper/more-leafy trees.

## Edge-IIoTset (k=5 vs k=7 latency)
Latency can decrease when moving from $k=5$ to $k=7$ if the fitted ensemble uses fewer leaves/splits or cheaper split patterns on the expanded feature set (still consistent with a proxy measurement).

## How to phrase the lightweight claim (paper-facing)
- Do **not** claim end-to-end speedup vs full-feature baselines on every dataset.
- Emphasize **absolute** lightweight constraints (C1--C3) as **targets/proxies**.
- Emphasize **feature reduction** and **explanation compactness** as primary deployment-facing wins.
- Treat latency/model-size as **supporting proxy evidence**, not a universal dominance claim.

""",
        encoding="utf-8",
    )


def _global_mean_abs_shap(model, X: pd.DataFrame, nsample: int = 400) -> pd.Series:
    import shap

    if len(X) > nsample:
        X = X.sample(nsample, random_state=config.RANDOM_STATE)
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X)
    if isinstance(sv, list):
        sv = sv[1] if len(sv) > 1 else sv[0]
    ma = np.abs(np.asarray(sv)).mean(axis=0)
    return pd.Series(ma, index=X.columns)


def task3_shap_role_isolation() -> None:
    import shap

    rows = []
    local_rows = []
    for ds, label in [("main", "TON-IoT"), ("edge", "Edge-IIoTset"), ("aux", "UNSW-NB15")]:
        final = joblib.load(config.MODEL_DIR / f"final_lgbm_{ds}.joblib")
        pre = joblib.load(config.MODEL_DIR / f"preliminary_lgbm_{ds}.joblib")
        fe = json.loads((config.OUTPUT_TABLE_DIR / f"{ds}_final_evaluation.json").read_text(encoding="utf-8"))
        topk = fe["selected_features"]
        train_df = pd.read_csv(config.SPLIT_DIR / f"{ds}_train.csv")
        X = train_df.drop(columns=[config.LABEL_COL])
        y = train_df[config.LABEL_COL].astype(int)
        Xk = X[topk]
        ms_final = _global_mean_abs_shap(final, Xk, nsample=500)
        pre_cols = list(pre.feature_name_) if pre.feature_name_ is not None else topk
        common = [c for c in topk if c in pre_cols]
        if len(common) < len(topk):
            note = f"preliminary_has_{len(pre_cols)}_features"
        else:
            note = "aligned"
        ms_pre = _global_mean_abs_shap(pre, X[pre_cols], nsample=500)
        ms_pre_on_topk = ms_pre.reindex(topk).fillna(0.0)
        rho, _ = spearmanr(ms_final.values, ms_pre_on_topk.values)
        top5_f = set(ms_final.nlargest(5).index)
        top5_p = set(ms_pre_on_topk.nlargest(5).index)
        overlap5 = len(top5_f & top5_p) / 5.0
        k_top = min(5, len(topk))
        set_fk = set(ms_final.nlargest(k_top).index)
        set_pk = set(ms_pre_on_topk.nlargest(k_top).index)
        jacc_topk = len(set_fk & set_pk) / len(set_fk | set_pk) if (set_fk | set_pk) else float("nan")
        v1 = ms_final.values / (np.linalg.norm(ms_final.values) + 1e-12)
        v2 = ms_pre_on_topk.values / (np.linalg.norm(ms_pre_on_topk.values) + 1e-12)
        cos = float(np.dot(v1, v2))
        rows.append(
            {
                "dataset": label,
                "dataset_key": ds,
                "spearman_global_shap": rho,
                "top5_overlap_rate": overlap5,
                "topk_jaccard_top5_mass": jacc_topk,
                "cosine_mean_abs_shap": cos,
                "preliminary_alignment_note": note,
            }
        )
        test_df = pd.read_csv(config.SPLIT_DIR / f"{ds}_test.csv", low_memory=False)
        Xt = test_df.drop(columns=[config.LABEL_COL])
        yt = test_df[config.LABEL_COL].astype(int)
        proba = final.predict_proba(Xt[topk])[:, 1]
        pred = (proba >= 0.5).astype(int)
        cm = {"TP": None, "TN": None, "FP": None, "FN": None}
        idx = np.arange(len(yt))
        for mask, key in [
            ((yt == 1) & (pred == 1), "TP"),
            ((yt == 0) & (pred == 0), "TN"),
            ((yt == 0) & (pred == 1), "FP"),
            ((yt == 1) & (pred == 0), "FN"),
        ]:
            sel = idx[mask]
            if len(sel) == 0:
                cm[key] = None
            else:
                if key in ("TP", "FP"):
                    cm[key] = int(sel[np.argmax(proba[sel])])
                else:
                    cm[key] = int(sel[np.argmin(proba[sel])])
        for key, irow in cm.items():
            if irow is None:
                local_rows.append({"dataset": label, "role": key, "row_index": None, "cosine_local_shap": None, "note": "no_sample"})
                continue
            x1 = Xt.iloc[irow : irow + 1][topk]
            ex_f = shap.TreeExplainer(final).shap_values(x1)
            if isinstance(ex_f, list):
                ex_f = ex_f[1]
            ex_p = shap.TreeExplainer(pre).shap_values(Xt.iloc[irow : irow + 1][pre_cols])
            if isinstance(ex_p, list):
                ex_p = ex_p[1]
            vec_f = ex_f.flatten().astype(float)
            full_p = np.zeros(len(topk))
            for j, c in enumerate(topk):
                if c in pre_cols:
                    full_p[j] = float(ex_p.flatten()[pre_cols.index(c)])
            cos_l = float(np.dot(vec_f, full_p) / (np.linalg.norm(vec_f) * np.linalg.norm(full_p) + 1e-12))
            local_rows.append({"dataset": label, "role": key, "row_index": irow, "cosine_local_shap": cos_l, "note": ""})
    pd.DataFrame(rows).to_csv(REVISION_TABLES / "shap_role_isolation_ablation.csv", index=False)
    pd.DataFrame(local_rows).to_csv(REVISION_TABLES / "shap_local_similarity_ablation.csv", index=False)
    if len(rows):
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.barh([r["dataset"] for r in rows], [r["spearman_global_shap"] for r in rows])
        ax.set_xlabel("Spearman rho (Final vs Preliminary mean|SHAP| on top-k)")
        ax.set_title("SHAP two-role similarity (revision diagnostic)")
        ax.axvline(0, color="k", lw=0.5)
        _savefig_stem(REVISION_FIGURES / "shap_role_isolation_similarity")
    (REVISION_REPORTS / "shap_role_isolation_interpretation.md").write_text(
        """# SHAP two-role isolation (M3)

This diagnostic compares **global** mean(|SHAP|) vectors on the **final top-$k^{*}$ feature set** between:
- the **Final** detector (isolated explanation model), and
- the **Preliminary** detector evaluated on the same top-$k^{*}$ columns it was trained with (subset alignment when $r^{*}>k^{*}$).

## How to read small differences
If Spearman correlation is high and overlaps are large, it means the **importance ordering** is similar **under this benchmark's geometry**. That does **not** remove the methodological reason for isolation: the protocol avoids using the **same fitted estimator** simultaneously as selection evidence and final explanation (selection-bias hygiene).

## Paper-facing positioning
Frame Contribution (3) as a **procedural safeguard**, not an empirically guaranteed performance booster.

""",
        encoding="utf-8",
    )


def _threshold_metrics(y_true, y_score, thr: float) -> dict:
    y_pred = (y_score >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    prec_n = precision_score(y_true, y_pred, pos_label=0, zero_division=0)
    mf1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred)
    alert_rate = (tp + fp) / len(y_true)

    def dep_prec(pi: float) -> float:
        num = tpr * pi
        den = tpr * pi + fpr * (1 - pi)
        if den <= 0:
            return float("nan")
        return float(num / den)

    return {
        "threshold": thr,
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
        "TPR": tpr,
        "FPR": fpr,
        "precision_attack": prec,
        "precision_normal": prec_n,
        "macro_f1": mf1,
        "mcc": mcc,
        "alert_rate": alert_rate,
        "alert_precision_prior_1pct": dep_prec(0.01),
        "alert_precision_prior_5pct": dep_prec(0.05),
        "alert_precision_prior_10pct": dep_prec(0.10),
    }


def task4_threshold_sweeps() -> None:
    operating = []
    for ds, label in [("aux", "UNSW-NB15"), ("main", "TON-IoT"), ("edge", "Edge-IIoTset")]:
        fe = json.loads((config.OUTPUT_TABLE_DIR / f"{ds}_final_evaluation.json").read_text(encoding="utf-8"))
        feats = fe["selected_features"]
        test_df = pd.read_csv(config.SPLIT_DIR / f"{ds}_test.csv", low_memory=False)
        Xt = test_df.drop(columns=[config.LABEL_COL])[feats]
        yt = test_df[config.LABEL_COL].astype(int)
        model = joblib.load(config.MODEL_DIR / f"final_lgbm_{ds}.joblib")
        raw = np.asarray(model.predict_proba(Xt)[:, 1], dtype=float).ravel()
        yv = np.asarray(yt, dtype=int).ravel()
        thrs = np.unique(np.clip(np.concatenate([np.linspace(0.01, 0.99, 99), [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]]), 0, 1))
        rows = []
        for t in thrs:
            m = _threshold_metrics(yv, raw, float(t))
            m["dataset"] = label
            m["dataset_key"] = ds
            m["score_type"] = "raw"
            rows.append(m)
        cal_path = config.MODEL_DIR / f"calibrator_{ds}_isotonic.joblib"
        if cal_path.exists():
            try:
                import __main__ as _main_mod
                import calibration as calib_mod  # noqa: WPS433

                setattr(_main_mod, "IsotonicCalibrator", calib_mod.IsotonicCalibrator)
                setattr(_main_mod, "PlattCalibrator", calib_mod.PlattCalibrator)
                cal = joblib.load(cal_path)
                cal_scores = np.asarray(cal.predict_proba(raw), dtype=float).ravel()
                for t in thrs:
                    m = _threshold_metrics(yv, cal_scores, float(t))
                    m["dataset"] = label
                    m["dataset_key"] = ds
                    m["score_type"] = "calibrated_isotonic"
                    rows.append(m)
            except Exception as exc:
                rows.append(
                    {
                        "threshold": float("nan"),
                        "TP": -1,
                        "FP": -1,
                        "TN": -1,
                        "FN": -1,
                        "TPR": float("nan"),
                        "FPR": float("nan"),
                        "precision_attack": float("nan"),
                        "precision_normal": float("nan"),
                        "macro_f1": float("nan"),
                        "mcc": float("nan"),
                        "alert_rate": float("nan"),
                        "alert_precision_prior_1pct": float("nan"),
                        "alert_precision_prior_5pct": float("nan"),
                        "alert_precision_prior_10pct": float("nan"),
                        "dataset": label,
                        "dataset_key": ds,
                        "score_type": f"calibrated_skipped_load_error:{exc}",
                    }
                )
        pd.DataFrame(rows).to_csv(REVISION_TABLES / f"threshold_sweep_{ds}.csv", index=False)
        df = pd.DataFrame(rows)
        df = df[df["score_type"] == "raw"].copy()
        def row_at(th):
            return df[np.isclose(df["threshold"], th)].iloc[0].to_dict() if len(df[np.isclose(df["threshold"], th)]) else None

        def best_constrained(pred_fpr_max):
            sub = df[df["FPR"] <= pred_fpr_max + 1e-12]
            if sub.empty:
                return None
            i = sub["TPR"].idxmax()
            return df.loc[i].to_dict()

        ops = [
            ("default_0.5", row_at(0.5)),
            ("max_macro_f1", df.iloc[df["macro_f1"].idxmax()].to_dict()),
            ("max_mcc", df.iloc[df["mcc"].idxmax()].to_dict()),
            ("fpr_le_0.10_max_tpr", best_constrained(0.10)),
            ("fpr_le_0.05_max_tpr", best_constrained(0.05)),
            ("fpr_le_0.01_max_tpr", best_constrained(0.01)),
        ]
        ap5 = df[df["alert_precision_prior_1pct"] >= 0.5]
        if len(ap5):
            i = ap5["TPR"].idxmax()
            ops.append(("alert_prec_prior1pct_ge_0.5_max_tpr", df.loc[i].to_dict()))
        else:
            ops.append(("alert_prec_prior1pct_ge_0.5_max_tpr", None))
        for name, d in ops:
            if d is None:
                continue
            d["operating_point_name"] = name
            d["dataset"] = label
            operating.append(d)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(df["FPR"], df["TPR"], lw=1.2)
        ax.set_xlabel("FPR")
        ax.set_ylabel("TPR (attack recall)")
        ax.set_title(f"{label}: threshold sweep (raw scores, test)")
        ax.grid(alpha=0.3)
        _savefig_stem(REVISION_FIGURES / f"fpr_tpr_threshold_{ds}")
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(df["threshold"], df["alert_precision_prior_1pct"], label="prior 1%")
        ax.plot(df["threshold"], df["alert_precision_prior_5pct"], label="prior 5%")
        ax.plot(df["threshold"], df["alert_precision_prior_10pct"], label="prior 10%")
        ax.set_xlabel("threshold")
        ax.set_ylabel("deployment precision")
        ax.legend(fontsize=8)
        ax.set_title(f"{label}: alert precision vs threshold")
        ax.grid(alpha=0.3)
        _savefig_stem(REVISION_FIGURES / f"alert_precision_prior_{ds}")
    pd.DataFrame(operating).to_csv(REVISION_TABLES / "threshold_operating_points_all_datasets.csv", index=False)
    if (REVISION_TABLES / "threshold_sweep_aux.csv").exists():
        import shutil

        shutil.copy(REVISION_TABLES / "threshold_sweep_aux.csv", REVISION_TABLES / "unsw_threshold_sweep.csv")
        for suf in (".png", ".pdf"):
            s1 = REVISION_FIGURES / f"fpr_tpr_threshold_aux{suf}"
            s2 = REVISION_FIGURES / f"alert_precision_prior_aux{suf}"
            if s1.is_file():
                shutil.copy(s1, REVISION_FIGURES / f"unsw_fpr_tpr_threshold_curve{suf}")
            if s2.is_file():
                shutil.copy(s2, REVISION_FIGURES / f"unsw_alert_precision_prior_curve{suf}")
    pd.DataFrame(operating).query("dataset_key=='aux'").to_csv(REVISION_TABLES / "unsw_operating_points.csv", index=False)
    (REVISION_REPORTS / "unsw_alert_fatigue_analysis.md").write_text(
        """# UNSW-NB15 alert fatigue / threshold diagnostic (M5)

## What this sweep is (and is not)
- Uses **held-out test labels** only to summarize operating points **post hoc**.
- **Not** a claim that these thresholds were selected by the deployed pipeline (they were not).

## Operational reading
High FPR at 0.5 for imbalanced security telemetry is common; SOC burden scales with **alert rate** and depends strongly on **deployment prior** $\\pi$ via
$\\mathrm{Prec}(\\pi)=\\mathrm{TPR}\\pi/(\\mathrm{TPR}\\pi+\\mathrm{FPR}(1-\\pi))$.

## Paper/limitations recommendation
State explicitly that **threshold optimization / policy learning** is outside the current fixed-protocol scope and belongs to **future work** or deployment-time calibration.

""",
        encoding="utf-8",
    )


def task5_tau_sensitivity_table() -> None:
    rows = []
    mainj = json.loads((config.OUTPUT_TABLE_DIR / "tau_sensitivity_main.json").read_text(encoding="utf-8"))
    for block in mainj["per_tau"]:
        rows.append(
            {
                "dataset": "TON-IoT",
                "dataset_key": "main",
                "tau": block["tau"],
                "m_star": block["m_star"],
                "r_star": block["r_star"],
                "k_star": block["k_star"],
                "score_mode": block["score_mode"],
                "test_macro_f1": block.get("test_macro_f1"),
                "test_mcc": block.get("test_mcc"),
                "attack_recall": block.get("test_recall_attack"),
                "fpr": None,
                "ece_calibrated": None,
                "latency_ms": block.get("latency_ms_mean"),
                "model_size_mb": block.get("model_size_mb"),
                "selected_features": ";".join(block.get("topk_features") or []),
                "note": "",
            }
        )
    mb = json.loads((config.OUTPUT_TABLE_DIR / "tau_sensitivity_multibench.json").read_text(encoding="utf-8"))
    for ds_key, label in [("aux", "UNSW-NB15"), ("edge", "Edge-IIoTset")]:
        dblock = mb["datasets"][ds_key]["per_tau"]
        for tau_s, payload in sorted(dblock.items(), key=lambda x: float(x[0])):
            tau = float(tau_s)
            rows.append(
                {
                    "dataset": label,
                    "dataset_key": ds_key,
                    "tau": tau,
                    "m_star": mb["datasets"][ds_key].get("m_star"),
                    "r_star": payload.get("r_star"),
                    "k_star": payload.get("k_star"),
                    "score_mode": payload.get("score_mode"),
                    "test_macro_f1": None,
                    "test_mcc": None,
                    "attack_recall": None,
                    "fpr": None,
                    "ece_calibrated": None,
                    "latency_ms": None,
                    "model_size_mb": None,
                    "selected_features": ";".join(payload.get("selected_features_at_k_star") or []),
                    "note": "multibench_artifact_val_select_stage_only_no_test_macro_in_json_tau_grid_0.85_0.90_0.95_only",
                }
            )
    out_csv = REVISION_TABLES / "tau_sensitivity_all_datasets.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    tdf = pd.read_csv(out_csv)
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ton = tdf[tdf["dataset_key"] == "main"].sort_values("tau")
    ax.plot(ton["tau"], ton["test_macro_f1"], "o-", label="TON-IoT test Macro-F1")
    ax.set_xlabel(r"$\tau$")
    ax.set_ylabel("Test Macro-F1")
    ax.set_title(r"$\tau$ sensitivity (TON-IoT only; test metrics in artifact)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    _savefig_stem(REVISION_FIGURES / "tau_sensitivity_macro_f1")
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for key, lab, mk in [("main", "TON-IoT", "o"), ("aux", "UNSW-NB15", "s"), ("edge", "Edge-IIoTset", "^")]:
        sub = tdf[tdf["dataset_key"] == key].sort_values("tau")
        ax.plot(sub["tau"], sub["k_star"], mk + "-", label=f"{lab} $k^*$")
    ax.set_xlabel(r"$\tau$")
    ax.set_ylabel(r"$k^*$ (Stage-3 selection)")
    ax.set_title(r"$\tau$ vs selected feature budget $k^*$ (revision merge)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    _savefig_stem(REVISION_FIGURES / "tau_sensitivity_feature_count")
    (REVISION_REPORTS / "tau_sensitivity_interpretation.md").write_text(
        """# Tau sensitivity across datasets (m1)

## What is reproducible from existing artifacts
- **TON-IoT** (`tau_sensitivity_main.json`): includes **test** Macro-F1/MCC for $\\tau\\in\\{0.70,0.80,0.90,0.95\\}$.
- **UNSW-NB15 / Edge-IIoTset** (`tau_sensitivity_multibench.json`): stores Stage-2/3 diagnostics for $\\tau\\in\\{0.85,0.90,0.95\\}$ in the checked artifact; **test Macro-F1 is not present** in that JSON.

## Next step (if reviewers require full symmetry)
Re-run the full pipeline per dataset for $\\tau\\in\\{0.70,0.80,0.90,0.95\\}$ and persist `final_evaluation.json` for each run (time-consuming).

""",
        encoding="utf-8",
    )


def task6_lightweight_cnn() -> None:
    rep = REVISION_REPORTS / "lightweight_cnn_interpretation.md"
    try:
        import torch  # noqa: F401
        import torch.nn as nn  # noqa: F401
    except ImportError:
        rep.write_text(
            """# Lightweight CNN baseline (M6) — not executed

**Reason:** `torch` is not installed in the current `requirements.txt` environment.

**Recommended next step:** add an optional `requirements-revision.txt` with `torch` CPU wheel and rerun a dedicated script.

**Interim comparator:** the repository already includes an sklearn **MLP** baseline in `main_baseline_results.json`.

""",
            encoding="utf-8",
        )
        pd.DataFrame(
            [
                {
                    "dataset": "TON-IoT",
                    "feature_space": "full",
                    "num_features": float("nan"),
                    "model": "1d_cnn_stub",
                    "params": float("nan"),
                    "macro_f1": float("nan"),
                    "attack_recall": float("nan"),
                    "fpr": float("nan"),
                    "mcc": float("nan"),
                    "roc_auc": float("nan"),
                    "pr_auc": float("nan"),
                    "latency_ms_mean": float("nan"),
                    "latency_ms_std": float("nan"),
                    "model_size_mb": float("nan"),
                    "training_time_sec": float("nan"),
                    "epochs_used": float("nan"),
                    "note": "torch_import_failed_cpu_cnn_not_run",
                }
            ]
        ).to_csv(REVISION_TABLES / "lightweight_cnn_baseline.csv", index=False)
        fig, ax = plt.subplots(figsize=(5.5, 2.2))
        ax.text(0.5, 0.55, "Lightweight 1D-CNN baseline: not executed", ha="center", fontsize=11)
        ax.text(0.5, 0.35, "(PyTorch not installed in this environment)", ha="center", fontsize=9)
        ax.axis("off")
        _savefig_stem(REVISION_FIGURES / "lightweight_cnn_comparison")
        return
    rep.write_text(
        """# Lightweight CNN baseline (M6) — not executed

**Reason:** PyTorch is installed, but the 1D-CNN training/eval loop is not wired in `generate_revision_artifacts.py` yet.

**Next step:** implement `scripts/revision_experiments/train_lightweight_cnn_baseline.py` and call it from task6.

""",
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {
                "dataset": "TON-IoT",
                "feature_space": "full",
                "num_features": float("nan"),
                "model": "1d_cnn_stub",
                "params": float("nan"),
                "macro_f1": float("nan"),
                "attack_recall": float("nan"),
                "fpr": float("nan"),
                "mcc": float("nan"),
                "roc_auc": float("nan"),
                "pr_auc": float("nan"),
                "latency_ms_mean": float("nan"),
                "latency_ms_std": float("nan"),
                "model_size_mb": float("nan"),
                "training_time_sec": float("nan"),
                "epochs_used": float("nan"),
                "note": "torch_installed_cnn_training_not_wired_in_script",
            }
        ]
    ).to_csv(REVISION_TABLES / "lightweight_cnn_baseline.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.5, 2.2))
    ax.text(0.5, 0.55, "Lightweight 1D-CNN baseline: training not wired", ha="center", fontsize=11)
    ax.text(0.5, 0.35, "(PyTorch present; implement dedicated script)", ha="center", fontsize=9)
    ax.axis("off")
    _savefig_stem(REVISION_FIGURES / "lightweight_cnn_comparison")


def task7_mrmr_diagnostics() -> None:
    p = config.OUTPUT_TABLE_DIR / "day16_equal_budget_fs.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    feats = {v["variant"]: v["features"] for v in data["variants"] if v["variant"] in ("mi_only", "lxe_ids_full")}
    mrmr_js = json.loads((config.OUTPUT_TABLE_DIR / "mrmr_baseline_main.json").read_text(encoding="utf-8"))
    feats["mrmr"] = mrmr_js["mrmr_selected_features"]
    mi = set(feats["mi_only"])
    mr = set(feats["mrmr"])
    lx = set(feats["lxe_ids_full"])
    j_mi_lx = len(mi & lx) / len(mi | lx)
    j_mr_lx = len(mr & lx) / len(mr | lx)
    j_mi_mr = len(mi & mr) / len(mi | mr)
    rows = [
        {"pair": "MI-only vs LXE-IDS", "jaccard": j_mi_lx},
        {"pair": "mRMR vs LXE-IDS", "jaccard": j_mr_lx},
        {"pair": "MI-only vs mRMR", "jaccard": j_mi_mr},
    ]
    pd.DataFrame(rows).to_csv(REVISION_TABLES / "ton_iot_feature_selection_comparison.csv", index=False)
    mi_data = json.loads((config.OUTPUT_TABLE_DIR / "main_mi_filtering_result.json").read_text(encoding="utf-8"))
    mi_scores = mi_data["mi_scores"]
    shap_js = json.loads((config.OUTPUT_TABLE_DIR / "main_shap_ranking.json").read_text(encoding="utf-8"))
    mas = shap_js.get("mean_abs_shap", {})
    rnk = shap_js.get("ranking", {})
    union = sorted(mi | mr | lx)
    inv_rows = []
    for f in union:
        inv_rows.append(
            {
                "feature": f,
                "in_mi_only": f in mi,
                "in_mrmr": f in mr,
                "in_lxe": f in lx,
                "mi_score": mi_scores.get(f),
                "shap_mean_abs_preliminary_topk_space": mas.get(f),
                "shap_rank_preliminary_topk_space": rnk.get(f),
            }
        )
    pd.DataFrame(inv_rows).to_csv(REVISION_TABLES / "ton_iot_method_feature_inventory.csv", index=False)

    hdr = pd.read_csv(config.SPLIT_DIR / "main_train.csv", nrows=0).columns

    def _mean_abs_corr_submatrix(feat_list: list[str]) -> float:
        use = [c for c in feat_list if c in hdr and c != config.LABEL_COL]
        if len(use) < 2:
            return float("nan")
        train_df = pd.read_csv(config.SPLIT_DIR / "main_train.csv", usecols=use)
        c = train_df.corr(numeric_only=True).abs().values
        iu = np.triu_indices_from(c, k=1)
        if len(iu[0]) == 0:
            return float("nan")
        return float(np.nanmean(c[iu]))

    red_rows = [
        {"method": "MI-only", "mean_abs_offdiag_pearson_among_selected": _mean_abs_corr_submatrix(list(mi))},
        {"method": "mRMR", "mean_abs_offdiag_pearson_among_selected": _mean_abs_corr_submatrix(list(mr))},
        {"method": "LXE-IDS", "mean_abs_offdiag_pearson_among_selected": _mean_abs_corr_submatrix(list(lx))},
    ]
    pd.DataFrame(red_rows).to_csv(REVISION_TABLES / "ton_iot_selected_feature_redundancy_proxy.csv", index=False)
    pd.DataFrame(
        [
            {
                "note": "mRMR uses a single MI-based redundancy term; it ignores the type registry and SHAP ranking stage.",
                "ton_iot_macro_f1_mrmr": mrmr_js.get("macro_f1"),
                "ton_iot_macro_f1_mi_only": next(v["macro_f1"] for v in data["variants"] if v["variant"] == "mi_only"),
                "ton_iot_macro_f1_lxe": next(v["macro_f1"] for v in data["variants"] if v["variant"] == "lxe_ids_full"),
            }
        ]
    ).to_csv(REVISION_TABLES / "ton_iot_mrmr_diagnostics.csv", index=False)
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.bar(["MI∩LXE", "mRMR∩LXE", "MI∩mRMR"], [j_mi_lx, j_mr_lx, j_mi_mr])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Jaccard overlap (feature sets)")
    ax.set_title("TON-IoT equal-budget feature overlap")
    _savefig_stem(REVISION_FIGURES / "ton_iot_feature_selection_overlap")
    (REVISION_REPORTS / "mrmr_diagnostics.md").write_text(
        """# mRMR diagnostics (Q2)

Under the **same** leakage-aware split and Final-LightGBM protocol, mRMR (MID) can select a **different** 10-feature subset with **lower** Macro-F1 than MI-only/LXE-IDS.

## Cautious interpretation
- mRMR's redundancy signal is not guaranteed to align with **nonlinear** boosted-tree discriminative utility.
- mRMR ignores the **type registry** and the paper's **SHAP-guided** ranking stage.
- On highly separable IoT traffic, differences can be **sub-per-mille** but still systematic.

This does **not** claim mRMR is generally invalid—only that it is **not optimal under this protocol on TON-IoT**.

""",
        encoding="utf-8",
    )


def task8_local_shap_fp_tp() -> None:
    ds = "main"
    label = "TON-IoT"
    fe = json.loads((config.OUTPUT_TABLE_DIR / f"{ds}_final_evaluation.json").read_text(encoding="utf-8"))
    feats = fe["selected_features"]
    test_df = pd.read_csv(config.SPLIT_DIR / f"{ds}_test.csv", low_memory=False)
    Xt = test_df.drop(columns=[config.LABEL_COL])[feats]
    yt = test_df[config.LABEL_COL].astype(int)
    model = joblib.load(config.MODEL_DIR / f"final_lgbm_{ds}.joblib")
    proba = model.predict_proba(Xt)[:, 1]
    pred = (proba >= 0.5).astype(int)
    y_arr = np.asarray(yt).ravel()
    pred_arr = np.asarray(pred).ravel()
    proba_arr = np.asarray(proba).ravel()
    import shap

    explainer = shap.TreeExplainer(model)

    def vec_for(idx: int):
        sv = explainer.shap_values(Xt.iloc[idx : idx + 1])
        if isinstance(sv, list):
            sv = sv[1]
        return sv.flatten().astype(float)

    tp_cand = np.where((y_arr == 1) & (pred_arr == 1))[0]
    fp_cand = np.where((y_arr == 0) & (pred_arr == 1))[0]
    if len(tp_cand) == 0 or len(fp_cand) == 0:
        pd.DataFrame(
            [
                {
                    "dataset": label,
                    "tp_row": int(tp_cand[0]) if len(tp_cand) else None,
                    "fp_row": int(fp_cand[0]) if len(fp_cand) else None,
                    "cosine_local_shap_fp_tp": float("nan"),
                    "note": "missing_TP_or_FP_sample_for_default_threshold_0.5",
                }
            ]
        ).to_csv(REVISION_TABLES / "local_shap_error_case_diagnostics.csv", index=False)
        (REVISION_REPORTS / "local_shap_limitations.md").write_text(
            """# Local SHAP limitations (Q3)

No paired TP/FP available at threshold 0.5 for this snapshot (e.g., perfect separation or empty error bucket). The diagnostic is **not** a claim about SHAP globally.

""",
            encoding="utf-8",
        )
        return
    tp_idx = int(tp_cand[np.argmax(proba_arr[tp_cand])])
    fp_idx = int(fp_cand[np.argmax(proba_arr[fp_cand])])
    v_tp = vec_for(tp_idx)
    v_fp = vec_for(fp_idx)
    cos = float(np.dot(v_tp, v_fp) / (np.linalg.norm(v_tp) * np.linalg.norm(v_fp) + 1e-12))
    pd.DataFrame(
        [
            {
                "dataset": label,
                "tp_row": tp_idx,
                "fp_row": fp_idx,
                "cosine_local_shap_fp_tp": cos,
                "note": "single-pair illustration; not exhaustive case study",
            }
        ]
    ).to_csv(REVISION_TABLES / "local_shap_error_case_diagnostics.csv", index=False)
    fig, ax = plt.subplots(figsize=(4.5, 3))
    ax.bar(["cos(FP,TP)\nlocal SHAP"], [cos])
    ax.set_ylim(-1, 1)
    ax.set_title("Local SHAP similarity (one FP vs one TP)")
    _savefig_stem(REVISION_FIGURES / "local_shap_similarity_fp_tp")
    (REVISION_REPORTS / "local_shap_limitations.md").write_text(
        """# Local SHAP limitations (Q3)

SHAP explains **model evidence**, not ground truth. When FP and TP local attributions are similar, SHAP is still useful: it reveals that the model is relying on **overlapping evidence patterns** for both decisions.

This motivates **second-stage triage**, contextual rules, and/or **threshold/policy** optimization beyond the scope of the current fixed-threshold reporting protocol.

""",
        encoding="utf-8",
    )


def task9_port_protocol_protocol_md() -> None:
    (REVISION_REPORTS / "port_protocol_shortcut_decision_protocol.md").write_text(
        """# Port / protocol shortcut decision protocol (Q4)

This is a **semi-automated audit** protocol (not a fully automatic keep/remove oracle).

## Risk signals
1. **Cardinality / uniqueness**: extremely low-cardinality protocol enums can encode experiment identity.
2. **Train--test shift**: large drift in marginal or conditional distributions for a port/protocol field.
3. **Per-class concentration**: near-deterministic association with a single class in the benchmark split.
4. **SHAP dominance**: very high share of global attribution concentrated in a small protocol subset.
5. **Ablation sensitivity**: large Macro-F1 drop when removing port/protocol fields (shortcut load-bearing).
6. **Documentation**: dataset README indicates scripted traffic / controlled testbed generation.

## Recommended automated metrics (when available)
- Cramer's V / MI with label for categorical fields.
- Unique count and top-category purity.
- SHAP share on held-out validation.
- No-port / no-protocol ablation delta (already used in this project for TON-IoT / Edge-IIoTset).

## Practical policy
- Never automatically trust protocol fields as universally transferable attack evidence.
- **Keep** when semantically justified *and* ablations show substitutability (TON-IoT ports case).
- **Flag/remove** when dominance + ablation + testbed documentation jointly indicate shortcut dependence (Edge-IIoTset MQTT case).

""",
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {
                "field_class": "port",
                "ton_iot_policy": "kept_with_no_port_ablation_evidence",
                "edge_policy": "removed_tcp_udp_ports",
                "notes": "See forbidden-column table + shortcut sections in manuscript.",
            }
        ]
    ).to_csv(REVISION_TABLES / "protocol_field_shortcut_audit.csv", index=False)


def write_meta_reports() -> None:
    (REVISION_REPORTS / "revision_experiment_summary.md").write_text(
        """# Revision experiment summary

Artifacts are under `outputs/revision/{tables,figures,json,reports}/`.

## Completed in generator run
- Task 1A/1B: Score(k) original + expanded diagnostics
- Task 2: LightGBM structural diagnostics CSV + plot
- Task 3: SHAP role isolation global + limited local similarity
- Task 4: Threshold / alert-fatigue sweeps for all three datasets (`threshold_sweep_*.csv` includes **raw** plus **calibrated_isotonic** when calibrator exists); operating points from **raw** only; `unsw_*` copies for UNSW figure names
- Task 5: Tau sensitivity consolidated table (notes limitations of existing multibench JSON for aux/edge test metrics)
- Task 6: PyTorch presence check (CNN training optional; not executed unless torch installed)
- Task 7: mRMR overlap + narrative diagnostics from existing equal-budget JSON
- Task 8: TON-IoT local SHAP FP vs TP illustration
- Task 9: Port/protocol decision protocol markdown + minimal audit CSV

- Task 10: `paper_insertion_plan.md`, `response_to_reviewer_draft.md`, `final_revision_experiment_report.md` (paper bundle)

## Not claimed
- No replacement of manuscript $k^{*}$ values.
- No SOTA claims.

""",
        encoding="utf-8",
    )


def main() -> int:
    ensure_revision_dirs()
    print("Task 1A...")
    task1a_score_original_keff()
    print("Task 1B (may take a few minutes)...")
    task1b_score_expanded_candidates()
    print("Task 2...")
    task2_lightgbm_structure()
    print("Task 3 (SHAP)...")
    task3_shap_role_isolation()
    print("Task 4...")
    task4_threshold_sweeps()
    print("Task 5...")
    task5_tau_sensitivity_table()
    print("Task 6...")
    task6_lightweight_cnn()
    print("Task 7...")
    task7_mrmr_diagnostics()
    print("Task 8...")
    task8_local_shap_fp_tp()
    print("Task 9...")
    task9_port_protocol_protocol_md()
    print("Task 10 (paper bundle)...")
    write_paper_bundle(REVISION_REPORTS)
    write_meta_reports()
    print("Done. Outputs in outputs/revision/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
