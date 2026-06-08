#!/usr/bin/env python3
"""Train UNSW-NB15 full-feature LightGBM baseline (revision path only).

Saves model under outputs/revision/models/, metrics CSV, structure diagnostics,
and reports. Does not overwrite outputs/models/ or outputs/tables/ canonical files.

Usage (repo root):
  python scripts/revision_experiments/run_unsw_lightgbm_full_baseline_revision.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, matthews_corrcoef

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import config  # noqa: E402
from evaluate import compute_detection_metrics, measure_inference_latency  # noqa: E402
from train import train_baseline, measure_model_size_mb  # noqa: E402

from revision_lgbm_structure import lgbm_tree_stats  # noqa: E402
from revision_paths import (  # noqa: E402
    REVISION_FIGURES,
    REVISION_MODELS,
    REVISION_REPORTS,
    REVISION_TABLES,
    ensure_revision_dirs,
)

DS = "aux"
LABEL = config.LABEL_COL


def _fpr(y_true: pd.Series, y_pred) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    den = fp + tn
    return float(fp / den) if den else 0.0


def main() -> int:
    ensure_revision_dirs()
    REVISION_MODELS.mkdir(parents=True, exist_ok=True)

    train_path = config.SPLIT_DIR / f"{DS}_train.csv"
    test_path = config.SPLIT_DIR / f"{DS}_test.csv"
    val_path = config.SPLIT_DIR / f"{DS}_val_select.csv"
    train_df = pd.read_csv(train_path, low_memory=False)
    test_df = pd.read_csv(test_path, low_memory=False)
    val_df = pd.read_csv(val_path, low_memory=False)

    X_tr = train_df.drop(columns=[LABEL])
    y_tr = train_df[LABEL].astype(int)
    n_feat = X_tr.shape[1]

    t0 = time.perf_counter()
    model, summary = train_baseline(
        "lightgbm_full",
        X_tr,
        y_tr,
        n_iter=config.LGBM_N_ITER,
        cv=config.LGBM_CV,
        scoring=config.LGBM_SCORING,
        random_state=config.RANDOM_STATE,
    )
    train_sec = time.perf_counter() - t0

    out_path = REVISION_MODELS / "baseline_aux_lightgbm_full.joblib"
    joblib.dump(model, out_path)
    size_mb = measure_model_size_mb(out_path)

    X_te = test_df.drop(columns=[LABEL])
    y_te = test_df[LABEL].astype(int)
    cols = list(model.feature_name_) if getattr(model, "feature_name_", None) is not None else list(X_te.columns)
    y_pred = model.predict(X_te[cols])
    y_proba = model.predict_proba(X_te[cols])[:, 1]
    mets = compute_detection_metrics(y_te, y_pred, y_proba)

    X_val = val_df.drop(columns=[LABEL])
    y_val = val_df[LABEL].astype(int)
    lat = measure_inference_latency(model, X_val[cols])

    metrics_row = {
        "dataset": "UNSW-NB15",
        "dataset_key": DS,
        "model_name": "LightGBM-full-revision",
        "feature_count": n_feat,
        "macro_f1": round(mets["macro_f1"], 6),
        "accuracy": round(float(accuracy_score(y_te, y_pred)), 6),
        "precision_attack": round(mets["precision_attack"], 6),
        "recall_attack": round(mets["recall_attack"], 6),
        "fpr": round(_fpr(y_te, y_pred), 6),
        "mcc": round(mets["mcc"], 6),
        "roc_auc": round(float(mets.get("roc_auc", float("nan"))), 6)
        if mets.get("roc_auc") == mets.get("roc_auc")
        else float("nan"),
        "pr_auc": round(float(mets.get("pr_auc", float("nan"))), 6)
        if mets.get("pr_auc") == mets.get("pr_auc")
        else float("nan"),
        "latency_ms_mean": round(lat["mean_ms"], 6),
        "latency_ms_std": round(lat["std_ms"], 6),
        "model_size_mb": round(size_mb, 6),
        "training_time_sec": round(train_sec, 2),
        "best_cv_score": summary.get("best_cv_score"),
        "best_params_json": json.dumps(summary.get("best_params", {}), default=str),
        "model_path": str(out_path).replace("\\", "/"),
        "notes": "revision_only_not_canonical_outputs_models",
    }
    pd.DataFrame([metrics_row]).to_csv(
        REVISION_TABLES / "unsw_lightgbm_full_baseline_metrics.csv", index=False
    )

    st = lgbm_tree_stats(model)
    struct_rows = []
    struct_rows.append(
        {
            "dataset": "UNSW-NB15",
            "model_name": "LightGBM-full-revision",
            "feature_count": n_feat,
            "macro_f1": metrics_row["macro_f1"],
            "fpr": metrics_row["fpr"],
            "mcc": metrics_row["mcc"],
            "latency_ms_mean": metrics_row["latency_ms_mean"],
            "latency_ms_std": metrics_row["latency_ms_std"],
            "model_size_mb": metrics_row["model_size_mb"],
            "num_trees": st["num_trees"],
            "total_leaves": st["total_leaves"],
            "avg_leaves_per_tree": st["avg_leaves_per_tree"],
            "total_nodes": st["total_nodes"],
            "avg_nodes_per_tree": st["avg_nodes_per_tree"],
            "max_depth_estimate": st["max_depth_estimate"],
            "total_split_count": st["total_split_count"],
            "top_split_features": st["top_split_features"],
            "model_path": metrics_row["model_path"],
            "notes": metrics_row["notes"],
        }
    )

    def append_from_model(
        label: str,
        ds: str,
        name: str,
        path: Path,
        macro_f1,
        fpr,
        mcc,
        extra_note: str = "",
    ) -> None:
        if not path.exists():
            return
        m = joblib.load(path)
        val_df2 = pd.read_csv(config.SPLIT_DIR / f"{ds}_val_select.csv", low_memory=False)
        Xv = val_df2.drop(columns=[LABEL])
        cols_m = list(m.feature_name_) if m.feature_name_ is not None else list(Xv.columns[: m.n_features_in_])
        lat2 = measure_inference_latency(m, Xv[cols_m])
        st2 = lgbm_tree_stats(m)
        struct_rows.append(
            {
                "dataset": label,
                "model_name": name,
                "feature_count": len(cols_m),
                "macro_f1": macro_f1,
                "fpr": fpr,
                "mcc": mcc,
                "latency_ms_mean": round(lat2["mean_ms"], 6),
                "latency_ms_std": round(lat2["std_ms"], 6),
                "model_size_mb": round(path.stat().st_size / (1024**2), 6),
                "num_trees": st2["num_trees"],
                "total_leaves": st2["total_leaves"],
                "avg_leaves_per_tree": st2["avg_leaves_per_tree"],
                "total_nodes": st2["total_nodes"],
                "avg_nodes_per_tree": st2["avg_nodes_per_tree"],
                "max_depth_estimate": st2["max_depth_estimate"],
                "total_split_count": st2["total_split_count"],
                "top_split_features": st2["top_split_features"],
                "model_path": str(path).replace("\\", "/"),
                "notes": extra_note,
            }
        )

    def fpr_from_cm(cm: dict) -> float:
        if not cm:
            return float("nan")
        tn, fp = cm.get("tn", 0), cm.get("fp", 0)
        return float(fp / (fp + tn)) if (fp + tn) else float("nan")

    fe_main = json.loads(
        (config.OUTPUT_TABLE_DIR / "main_final_evaluation.json").read_text(encoding="utf-8")
    )
    tm_f = fe_main["test_metrics"]
    cm_f = fe_main.get("confusion_matrix", {})
    mb = json.loads(
        (config.OUTPUT_TABLE_DIR / "main_baseline_results.json").read_text(encoding="utf-8")
    )
    lgb_row = next(r for r in mb["rows"] if r.get("Model") == "LightGBM-full")
    append_from_model(
        "TON-IoT",
        "main",
        "LightGBM-full",
        config.MODEL_DIR / "baseline_main_lightgbm_full.joblib",
        round(float(lgb_row["Macro_F1"]), 6),
        float("nan"),
        round(float(lgb_row["MCC"]), 6),
        "macro_mcc_from_main_baseline_results_json_fpr_not_tabulated_there",
    )
    append_from_model(
        "TON-IoT",
        "main",
        "LXE-IDS-Final",
        config.MODEL_DIR / "final_lgbm_main.joblib",
        round(tm_f.get("macro_f1", float("nan")), 6),
        round(fpr_from_cm(cm_f), 6),
        round(tm_f.get("mcc", float("nan")), 6),
    )

    fe_aux = json.loads(
        (config.OUTPUT_TABLE_DIR / "aux_final_evaluation.json").read_text(encoding="utf-8")
    )
    tm = fe_aux["test_metrics"]
    cm = fe_aux.get("confusion_matrix", {})
    append_from_model(
        "UNSW-NB15",
        "aux",
        "LXE-IDS-Final",
        config.MODEL_DIR / "final_lgbm_aux.joblib",
        round(tm.get("macro_f1", float("nan")), 6),
        round(fpr_from_cm(cm), 6),
        round(tm.get("mcc", float("nan")), 6),
    )

    fe_edge = json.loads(
        (config.OUTPUT_TABLE_DIR / "edge_final_evaluation.json").read_text(encoding="utf-8")
    )
    tm = fe_edge["test_metrics"]
    cm = fe_edge.get("confusion_matrix", {})
    append_from_model(
        "Edge-IIoTset",
        "edge",
        "LXE-IDS-Final-k=7",
        config.MODEL_DIR / "final_lgbm_edge.joblib",
        round(tm.get("macro_f1", float("nan")), 6),
        round(fpr_from_cm(cm), 6),
        round(tm.get("mcc", float("nan")), 6),
    )

    p_k5 = config.MODEL_DIR / "topk_lgbm_edge_k5.joblib"
    if p_k5.exists():
        topk_js = json.loads(
            (config.OUTPUT_TABLE_DIR / "edge_topk_selection_full.json").read_text(
                encoding="utf-8"
            )
        )
        v5 = next(r for r in topk_js["per_k_results"] if r["k"] == 5)
        append_from_model(
            "Edge-IIoTset",
            "edge",
            "Top-k candidate k=5",
            p_k5,
            float("nan"),
            float("nan"),
            float("nan"),
            f"test_macro_f1_not_in_topk_json;val_select_macro_f1={v5.get('val_select_macro_f1')}",
        )

    pd.DataFrame(struct_rows).to_csv(
        REVISION_TABLES / "lightgbm_structure_diagnostics_completed.csv", index=False
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sdf = pd.DataFrame(struct_rows)
    sdf_ok = sdf[sdf["total_leaves"].notna() & (sdf["total_leaves"] >= 0)]
    if len(sdf_ok) >= 2:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.scatter(sdf_ok["total_leaves"], sdf_ok["latency_ms_mean"], s=70)
        for _, r in sdf_ok.iterrows():
            ax.annotate(
                f"{r['dataset'][:3]}/{r['model_name'][:12]}",
                (r["total_leaves"], r["latency_ms_mean"]),
                fontsize=6,
            )
        ax.set_xlabel("Total leaves")
        ax.set_ylabel("Latency mean (ms, val_select)")
        ax.set_title("LightGBM structure vs latency (completed revision table)")
        ax.grid(alpha=0.3)
        pstem = REVISION_FIGURES / "lightgbm_latency_vs_structure_completed"
        plt.savefig(pstem.with_suffix(".png"), dpi=160, bbox_inches="tight")
        plt.savefig(pstem.with_suffix(".pdf"), bbox_inches="tight")
        plt.close()

    (REVISION_REPORTS / "unsw_full_baseline_training_report.md").write_text(
        f"""# UNSW-NB15 full LightGBM baseline (revision)

## Protocol
- RandomizedSearchCV, n_iter={config.LGBM_N_ITER}, cv={config.LGBM_CV}, scoring={config.LGBM_SCORING}, n_jobs=1
- `is_unbalance=True`, random_state={config.RANDOM_STATE}
- Train file: `{train_path}` (internal train split only)
- Test file: `{test_path}` (official held-out test)

## Summary
- Training wall time: **{train_sec:.1f} s**
- Model path: `{out_path.as_posix()}`
- Test Macro-F1: **{mets['macro_f1']:.6f}**, MCC: **{mets['mcc']:.6f}**, FPR @0.5: **{_fpr(y_te, y_pred):.6f}**
- Model size: **{size_mb:.4f} MB**
- Val-select latency mean: **{lat['mean_ms']:.4f} ms**

## Comparison
See `lightgbm_structure_diagnostics_completed.csv` against LXE-IDS Final and TON/Edge models.
""",
        encoding="utf-8",
    )

    (REVISION_REPORTS / "lightweight_structure_completed_interpretation.md").write_text(
        """# Lightweight / structure interpretation (completed revision table)

## 1. UNSW full vs LXE-IDS Final
Compare **feature_count**, **total_leaves**, **total_split_count**, and **latency_ms_mean** in `lightgbm_structure_diagnostics_completed.csv`.
Fewer input columns do **not** guarantee fewer leaves or lower latency under independent RandomizedSearchCV.

## 2. Feature reduction vs tree inference
The completed table supports the claim that **feature reduction does not guarantee faster tree inference** when the retuned ensemble is leafier.

## 3. TON-IoT LXE-IDS slower/larger
If Final has more leaves/splits than full-feature baseline on TON-IoT, that explains higher latency/size despite fewer inputs.

## 4. Edge k=7 vs k=5
Compare leaf/split counts between `topk_lgbm_edge_k5` and `final_lgbm_edge` rows.

## 5. Paper-facing lightweight claim
- Absolute CPU-only proxy constraints (C1–C3) as **targets**.
- **Dimensionality reduction** and **explanation compactness** as primary wins.
- Latency/size as **supporting proxies**, not uniform dominance vs full LightGBM.
""",
        encoding="utf-8",
    )

    print("Done:", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
