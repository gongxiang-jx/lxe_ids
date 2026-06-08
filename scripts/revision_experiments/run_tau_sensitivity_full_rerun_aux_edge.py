#!/usr/bin/env python3
"""Full LXE-IDS tau sensitivity rerun for UNSW-NB15 (aux) and Edge-IIoTset (edge).

Runs tau in {0.70, 0.80, 0.90, 0.95} with the same Stage1/2/3 protocol as day16_tau_sensitivity.py,
then Final LightGBM (independent RandomizedSearchCV), calibration (OOF method selection on val_calib),
and held-out test metrics. Writes ONLY under outputs/revision/ (no canonical outputs/tables overwrite).

Usage (from repo root):
  python scripts/revision_experiments/run_tau_sensitivity_full_rerun_aux_edge.py
  python scripts/revision_experiments/run_tau_sensitivity_full_rerun_aux_edge.py --dataset aux
  python scripts/revision_experiments/run_tau_sensitivity_full_rerun_aux_edge.py --dataset aux --taus 0.9,0.95
  python scripts/revision_experiments/run_tau_sensitivity_full_rerun_aux_edge.py --finalize-edge-tau-round
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(SCRIPTS))

import config  # noqa: E402
from calibration import (  # noqa: E402
    compute_ece,
    fit_final_calibrator,
    select_calibration_method,
)
from evaluate import compute_detection_metrics, measure_inference_latency  # noqa: E402
from feature_selection import (  # noqa: E402
    adaptive_mi_filter,
    load_and_validate_registry,
    redundancy_sensitivity_sweep,
)
from final_model import train_final_lightgbm  # noqa: E402

from day16_tau_sensitivity import (  # noqa: E402
    coerce_features_for_lightgbm,
    prepare_feature_selection_frame,
    select_k_star_for_tau,
)

from revision_paths import (  # noqa: E402
    REVISION_FIGURES,
    REVISION_JSON,
    REVISION_MODELS,
    REVISION_REPORTS,
    REVISION_TABLES,
    ensure_revision_dirs,
)

TAU_LIST = (0.70, 0.80, 0.90, 0.95)
RANDOM_STATE = 42
LABEL = config.LABEL_COL

DATASET_LABELS = {"aux": "UNSW-NB15", "edge": "Edge-IIoTset", "main": "TON-IoT"}


def parse_taus_arg(s: str | None) -> tuple[float, ...]:
    """Subset of taus to run; default full grid."""
    if not s or not str(s).strip():
        return TAU_LIST
    vals = []
    for part in str(s).split(","):
        p = part.strip()
        if p:
            vals.append(float(p))
    return tuple(vals) if vals else TAU_LIST


def _fpr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    den = fp + tn
    return float(fp / den) if den else 0.0


def _fmt_tau_file(tau: float) -> str:
    s = f"{tau:.2f}".rstrip("0").rstrip(".")
    return s.replace(".", "_")


def _snapshot_path(dataset_key: str, tau: float) -> Path:
    return REVISION_JSON / f"tausens_rerun_{dataset_key}_tau{_fmt_tau_file(tau)}.json"


SNAPSHOT_REQUIRED_KEYS = (
    "dataset",
    "dataset_key",
    "tau",
    "m_star",
    "r_star",
    "k_star",
    "selected_features",
    "macro_f1",
    "fpr",
    "mcc",
    "latency_ms_mean",
    "model_size_mb",
    "score_mode",
    "notes",
)


def validate_tau_snapshots(dataset_key: str, taus: tuple[float, ...]) -> None:
    """Ensure JSON snapshots exist and carry columns needed for merged CSV."""
    missing_files: list[str] = []
    bad: list[str] = []
    for tau in taus:
        p = _snapshot_path(dataset_key, tau)
        if not p.exists():
            missing_files.append(p.name)
            continue
        row = json.loads(p.read_text(encoding="utf-8"))
        miss_k = [k for k in SNAPSHOT_REQUIRED_KEYS if k not in row]
        if miss_k:
            bad.append(f"{p.name}: missing keys {miss_k}")
    if missing_files:
        raise SystemExit(
            "Missing snapshot JSON (cannot merge):\n  "
            + "\n  ".join(missing_files)
            + "\nRun the full tau pipeline for those taus first, or restore backups."
        )
    if bad:
        raise SystemExit("Invalid snapshots:\n  " + "\n  ".join(bad))


def clean_tau_revision_artifacts() -> list[str]:
    """Remove prior revision tau CSV/figures/report so this run is the single source of truth."""
    removed: list[str] = []
    for p in (
        REVISION_TABLES / "tau_sensitivity_full_rerun_unsw_edge.csv",
        REVISION_TABLES / "tau_sensitivity_all_datasets_completed.csv",
        REVISION_REPORTS / "tau_sensitivity_full_rerun_report.md",
    ):
        if p.exists():
            p.unlink()
            removed.append(str(p))
    stems = (
        "tau_sensitivity_full_macro_f1",
        "tau_sensitivity_full_fpr",
        "tau_sensitivity_full_feature_count",
        "tau_sensitivity_macro_f1",
        "tau_sensitivity_feature_count",
    )
    for stem in stems:
        for suf in (".png", ".pdf"):
            p = REVISION_FIGURES / f"{stem}{suf}"
            if p.exists():
                p.unlink()
                removed.append(str(p))
    return removed


def remove_edge_tau95_revision_artifacts() -> list[str]:
    """Force a fresh Edge τ=0.95 pipeline (snapshots + revision models)."""
    removed: list[str] = []
    p = _snapshot_path("edge", 0.95)
    if p.exists():
        p.unlink()
        removed.append(str(p))
    if REVISION_MODELS.exists():
        for f in REVISION_MODELS.glob("tausens_edge_tau0_95*"):
            f.unlink()
            removed.append(str(f))
    return removed


def remove_all_edge_tau_revision_artifacts() -> list[str]:
    """Force a fresh Edge pipeline for ALL taus (snapshots + revision models)."""
    removed: list[str] = []
    for tau in TAU_LIST:
        p = _snapshot_path("edge", tau)
        if p.exists():
            p.unlink()
            removed.append(str(p))
        if REVISION_MODELS.exists():
            for f in REVISION_MODELS.glob(f"tausens_edge_tau{_fmt_tau_file(tau)}*"):
                f.unlink()
                removed.append(str(f))
    return removed


def _git_commit() -> str:
    """Best-effort short git commit hash for reproducibility provenance."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=10,
        )
        return out.stdout.strip() if out.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def _run_provenance() -> dict:
    """Reproducibility metadata stored into per-tau JSON snapshots (not CSV schema)."""
    import datetime as _dt

    return {
        "run_random_state": RANDOM_STATE,
        "run_timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "run_git_commit": _git_commit(),
    }


def augment_rows_with_existing_snapshots(
    rows_df: pd.DataFrame,
    dataset_keys: tuple[str, ...],
) -> pd.DataFrame:
    """If user runs a tau subset, still pull completed rows from revision/json."""
    rows: list[dict] = rows_df.to_dict("records") if len(rows_df) else []
    have = {(str(r.get("dataset_key")), round(float(r["tau"]), 6)) for r in rows}
    for dk in dataset_keys:
        for tau in TAU_LIST:
            key = (dk, round(float(tau), 6))
            if key in have:
                continue
            p = _snapshot_path(dk, tau)
            if p.exists():
                rows.append(json.loads(p.read_text(encoding="utf-8")))
                have.add(key)
    return pd.DataFrame(rows)


def load_splits(dataset_key: str):
    train_df = pd.read_csv(config.SPLIT_DIR / f"{dataset_key}_train.csv", low_memory=False)
    val_sel = pd.read_csv(config.SPLIT_DIR / f"{dataset_key}_val_select.csv", low_memory=False)
    val_cal = pd.read_csv(config.SPLIT_DIR / f"{dataset_key}_val_calib.csv", low_memory=False)
    test_df = pd.read_csv(config.SPLIT_DIR / f"{dataset_key}_test.csv", low_memory=False)
    return train_df, val_sel, val_cal, test_df


def run_one_tau(
    dataset_key: str,
    tau: float,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val_sel: pd.DataFrame,
    y_val_sel: pd.Series,
    X_val_calib: pd.DataFrame,
    y_val_calib: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    sweep: dict,
    m_star: int,
) -> dict:
    tau_key = str(tau)
    if tau_key not in sweep:
        raise KeyError(f"tau {tau} missing in sweep keys {list(sweep.keys())}")
    kept = sweep[tau_key]["kept_features"]
    r_star = int(sweep[tau_key]["r_star"])

    t0 = time.perf_counter()
    stage3 = select_k_star_for_tau(
        dataset_key,
        tau_key,
        X_train,
        y_train,
        X_val_sel,
        y_val_sel,
        kept,
        config.ALPHA,
        RANDOM_STATE,
    )
    topk = list(stage3["selected_features_at_k_star"])
    k_star = int(stage3["k_star"])
    score_mode = stage3["score_mode"]

    final_model, _ = train_final_lightgbm(
        X_train[topk], y_train, random_state=RANDOM_STATE
    )
    y_pred = final_model.predict(X_test[topk])
    y_proba = final_model.predict_proba(X_test[topk])[:, 1]

    mets = compute_detection_metrics(y_test, y_pred, np.asarray(y_proba))
    fpr = _fpr(np.asarray(y_test), np.asarray(y_pred))
    prec_m = float(
        precision_score(y_test, y_pred, average="macro", zero_division=0)
    )
    rec_m = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    acc = float(accuracy_score(y_test, y_pred))
    roc = mets.get("roc_auc", float("nan"))
    pr = mets.get("pr_auc", float("nan"))
    if roc is None or (isinstance(roc, float) and np.isnan(roc)):
        roc = float("nan")
    else:
        roc = round(float(roc), 6)
    if pr is None or (isinstance(pr, float) and np.isnan(pr)):
        pr = float("nan")
    else:
        pr = round(float(pr), 6)

    raw_calib = final_model.predict_proba(X_val_calib[topk])[:, 1]
    y_calib = np.asarray(y_val_calib, dtype=int)
    sel = select_calibration_method(raw_calib, y_calib)
    method = sel["selected_method"]
    calibrator = fit_final_calibrator(method, raw_calib, y_calib)
    raw_test = np.asarray(y_proba, dtype=float)
    ece_before = float(compute_ece(np.asarray(y_test, dtype=int), raw_test))
    brier_before = float(brier_score_loss(y_test, raw_test))
    cal_test = np.asarray(calibrator.predict_proba(raw_test), dtype=float)
    ece_after = float(compute_ece(np.asarray(y_test, dtype=int), cal_test))
    brier_after = float(brier_score_loss(y_test, cal_test))

    lat = measure_inference_latency(final_model, X_val_sel[topk])
    model_path = REVISION_MODELS / f"tausens_{dataset_key}_tau{_fmt_tau_file(tau)}_final.joblib"
    joblib.dump(final_model, model_path)
    cal_path = REVISION_MODELS / f"tausens_{dataset_key}_tau{_fmt_tau_file(tau)}_calibrator_{method}.joblib"
    joblib.dump(calibrator, cal_path)
    size_mb = round(model_path.stat().st_size / (1024**2), 6)

    elapsed = round(time.perf_counter() - t0, 1)
    notes = []
    if abs(tau - 0.90) < 1e-9:
        notes.append("anchor_tau_compare_with_canonical_final_evaluation_json")

    return {
        "dataset": DATASET_LABELS.get(dataset_key, dataset_key),
        "dataset_key": dataset_key,
        "tau": tau,
        "m_star": m_star,
        "r_star": r_star,
        "k_star": k_star,
        "selected_features": ";".join(topk),
        "macro_f1": round(mets["macro_f1"], 6),
        "accuracy": round(acc, 6),
        "precision": round(prec_m, 6),
        "recall": round(rec_m, 6),
        "attack_recall": round(mets["recall_attack"], 6),
        "fpr": round(fpr, 6),
        "mcc": round(mets["mcc"], 6),
        "roc_auc": roc,
        "pr_auc": pr,
        "ece_before": round(ece_before, 6),
        "ece_after": round(ece_after, 6),
        "brier_before": round(brier_before, 6),
        "brier_after": round(brier_after, 6),
        "calibrator_selected": method,
        "latency_ms_mean": round(lat["mean_ms"], 6),
        "latency_ms_std": round(lat["std_ms"], 6),
        "model_size_mb": size_mb,
        "score_mode": score_mode,
        "notes": ";".join(notes) if notes else "",
        "wall_time_sec": elapsed,
        "final_model_path": str(model_path).replace("\\", "/"),
        "calibrator_path": str(cal_path).replace("\\", "/"),
    }


def run_dataset(dataset_key: str, resume: bool, tau_list: tuple[float, ...]) -> list[dict]:
    print(f"\n{'='*60}\n[revision-tau] dataset={dataset_key}\n{'='*60}")
    train_df, val_sel, val_cal, test_df = load_splits(dataset_key)
    y_train = train_df[LABEL].astype(int)
    y_val_sel = val_sel[LABEL].astype(int)
    y_val_calib = val_cal[LABEL].astype(int)
    y_test = test_df[LABEL].astype(int)
    X_train_raw = train_df.drop(columns=[LABEL])
    X_val_sel_raw = val_sel.drop(columns=[LABEL])
    X_val_calib_raw = val_cal.drop(columns=[LABEL])
    X_test_raw = test_df.drop(columns=[LABEL])

    meta_path = config.SPLIT_DIR / f"{dataset_key}_preprocess_metadata.json"
    registry, _ = load_and_validate_registry(meta_path, X_train_raw)

    X_train_fs, fs_prep = prepare_feature_selection_frame(X_train_raw.copy(), registry)
    X_train, X_val_sel, prep3 = coerce_features_for_lightgbm(
        X_train_raw.copy(), X_val_sel_raw.copy(), registry
    )
    _, X_val_calib, _ = coerce_features_for_lightgbm(
        X_train_raw.copy(), X_val_calib_raw.copy(), registry
    )
    _, X_test, _ = coerce_features_for_lightgbm(
        X_train_raw.copy(), X_test_raw.copy(), registry
    )

    stage1 = adaptive_mi_filter(X_train_fs, y_train, registry, random_state=RANDOM_STATE)
    m_star = int(stage1["m_star"])
    print(f"[revision-tau/{dataset_key}] Stage1 m*={m_star}")

    sweep = redundancy_sensitivity_sweep(
        X_train_fs,
        stage1["selected_features"],
        registry,
        stage1["mi_scores"],
        tau_list=list(tau_list),
    )

    rows = []
    for tau in tau_list:
        print(f"\n[revision-tau/{dataset_key}] --- tau={tau} ---")
        snap = _snapshot_path(dataset_key, tau)
        if resume and snap.exists():
            print(f"  [resume] loading {snap.name}")
            row = json.loads(snap.read_text(encoding="utf-8"))
            rows.append(row)
            print(
                f"  Macro-F1={row['macro_f1']}, FPR={row['fpr']}, k*={row['k_star']} "
                f"(from snapshot)"
            )
            continue
        row = run_one_tau(
            dataset_key,
            tau,
            X_train,
            y_train,
            X_val_sel,
            y_val_sel,
            X_val_calib,
            y_val_calib,
            X_test,
            y_test,
            sweep,
            m_star,
        )
        row["stage12_fs_prep"] = json.dumps(fs_prep, default=str)
        row["stage3_coerce_prep"] = json.dumps(prep3, default=str)
        row.update(_run_provenance())
        rows.append(row)
        snap.write_text(json.dumps(row, indent=2, default=str), encoding="utf-8")
        print(
            f"  Macro-F1={row['macro_f1']}, FPR={row['fpr']}, k*={row['k_star']}, "
            f"ECE after={row['ece_after']}, time={row['wall_time_sec']}s"
        )
    return rows


def load_ton_rows_from_canonical() -> list[dict]:
    """TON-IoT rows from tau_sensitivity_main.json (no ECE in JSON — left NaN)."""
    p = config.OUTPUT_TABLE_DIR / "tau_sensitivity_main.json"
    if not p.exists():
        return []
    data = json.loads(p.read_text(encoding="utf-8"))
    out = []
    for block in data.get("per_tau", []):
        topk = block.get("topk_features") or []
        out.append(
            {
                "dataset": "TON-IoT",
                "dataset_key": "main",
                "tau": float(block["tau"]),
                "m_star": block.get("m_star"),
                "r_star": block.get("r_star"),
                "k_star": block.get("k_star"),
                "selected_features": ";".join(topk),
                "macro_f1": block.get("test_macro_f1"),
                "accuracy": float("nan"),
                "precision": float("nan"),
                "recall": float("nan"),
                "attack_recall": block.get("test_recall_attack"),
                "fpr": float("nan"),
                "mcc": block.get("test_mcc"),
                "roc_auc": float("nan"),
                "pr_auc": float("nan"),
                "ece_before": float("nan"),
                "ece_after": float("nan"),
                "brier_before": float("nan"),
                "brier_after": float("nan"),
                "calibrator_selected": "not_in_tau_sensitivity_main_json",
                "latency_ms_mean": block.get("latency_ms_mean"),
                "latency_ms_std": float("nan"),
                "model_size_mb": block.get("model_size_mb"),
                "score_mode": block.get("score_mode"),
                "notes": "from_canonical_tau_sensitivity_main_json_metrics_partial",
                "wall_time_sec": block.get("elapsed_sec"),
                "final_model_path": "",
                "calibrator_path": "",
                "stage12_fs_prep": "",
                "stage3_coerce_prep": "",
            }
        )
    return out


def plot_completed(df: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    REVISION_FIGURES.mkdir(parents=True, exist_ok=True)
    order = ["TON-IoT", "UNSW-NB15", "Edge-IIoTset"]
    markers = {"TON-IoT": "o", "UNSW-NB15": "s", "Edge-IIoTset": "^"}

    def _line(metric: str, ylabel: str, stem: Path) -> None:
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for d in order:
            sub = df[df["dataset"] == d].sort_values("tau")
            if sub.empty or sub[metric].isna().all():
                continue
            ax.plot(
                sub["tau"],
                sub[metric],
                markers.get(d, "o") + "-",
                label=d,
                lw=1.4,
            )
        ax.set_xlabel(r"$\tau$")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        plt.savefig(stem.with_suffix(".png"), dpi=160, bbox_inches="tight")
        plt.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
        plt.close()

    _line(
        "macro_f1",
        "Test Macro-F1",
        REVISION_FIGURES / "tau_sensitivity_full_macro_f1",
    )
    _line(
        "fpr",
        "Test FPR @0.5 (raw score)",
        REVISION_FIGURES / "tau_sensitivity_full_fpr",
    )
    _line(
        "k_star",
        r"$k^*$",
        REVISION_FIGURES / "tau_sensitivity_full_feature_count",
    )


def write_report(
    df: pd.DataFrame,
    aux_anchor: dict | None,
    edge_anchor: dict | None,
    extra_sections: list[str] | None = None,
) -> None:
    lines = [
        "# Tau sensitivity full rerun (revision)",
        "",
        "This report summarizes **full-pipeline** reruns for **UNSW-NB15** and **Edge-IIoTset** "
        r"with $\tau \in \{0.70, 0.80, 0.90, 0.95\}$. Test labels are used **only** for final evaluation, "
        "not for model selection.",
        "",
        "## 1. Is tau=0.90 reasonable across datasets?",
        "- Compare reran tau=0.90 rows against canonical `*_final_evaluation.json` (macro drift, k* match).",
        "",
        "## 2. Effect of tau on r*, k*, Macro-F1, FPR, ECE",
        "- See `tau_sensitivity_full_rerun_unsw_edge.csv` and figures: `tau_sensitivity_full_macro_f1.{pdf,png}`, "
        "`tau_sensitivity_full_fpr.{pdf,png}`, `tau_sensitivity_full_feature_count.{pdf,png}`.",
        "",
        "## 3. UNSW-NB15 (aux) vs Edge-IIoTset consistency",
        "- Both datasets use the same protocol: Stage1 MI → Stage2 type-aware redundancy (τ) → Stage3 SHAP Score(k) → "
        "independent Final LightGBM → calibration on val_calib → held-out test metrics.",
        "- **Aux** typically shows finite FPR/Macro-F1 movement across τ; **Edge** may show saturated metrics under the "
        "current split (see **Section 7** when using `--finalize-edge-tau-round`).",
        "",
        "## 4. UNSW-NB15 sensitivity",
        "- Inspect FPR and Macro-F1 slopes vs tau.",
        "",
        "## 5. Edge-IIoTset",
        "- Inspect r* and k* vs tau; interpret saturated F1/FPR cautiously (split difficulty / separability).",
        "",
        "## 6. Paper positioning",
        "- Consider framing tau=0.90 as a **fixed conservative default** with **post-hoc sensitivity diagnostics**, "
        "not as a universally robust optimum without benchmark-specific validation.",
        "",
        "## Anchor snapshots (canonical paper artifacts)",
    ]
    if aux_anchor:
        lines.append(f"- UNSW canonical test macro_f1: {aux_anchor.get('macro_f1')}, k*: {aux_anchor.get('k_star')}")
    if edge_anchor:
        lines.append(f"- Edge canonical test macro_f1: {edge_anchor.get('macro_f1')}, k*: {edge_anchor.get('k_star')}")
    lines.append("")
    lines.append("## Rerun table (aux/edge)")
    sub = df[df["dataset_key"].isin(("aux", "edge"))]
    lines.append(sub.to_csv(index=False))
    if extra_sections:
        lines.append("")
        lines.extend(extra_sections)
    REVISION_REPORTS.mkdir(parents=True, exist_ok=True)
    (REVISION_REPORTS / "tau_sensitivity_full_rerun_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def load_anchor(dataset_key: str) -> dict | None:
    p = config.OUTPUT_TABLE_DIR / f"{dataset_key}_final_evaluation.json"
    if not p.exists():
        return None
    j = json.loads(p.read_text(encoding="utf-8"))
    tm = j.get("test_metrics", {})
    return {
        "macro_f1": tm.get("macro_f1"),
        "k_star": j.get("k_star"),
        "fpr": None,
    }


def persist_tau_revision_bundle(
    rerun_df: pd.DataFrame,
    report_extras: list[str] | None = None,
) -> tuple[Path, Path]:
    """Write aux+edge rerun CSV, TON merge CSV, figures, and markdown report."""
    out_rerun = REVISION_TABLES / "tau_sensitivity_full_rerun_unsw_edge.csv"
    df = rerun_df.copy()
    if len(df) and "dataset_key" in df.columns and "tau" in df.columns:
        df = df.drop_duplicates(subset=["dataset_key", "tau"], keep="last")
        df = df.sort_values(["dataset_key", "tau"])
    df.to_csv(out_rerun, index=False)

    ton_rows = load_ton_rows_from_canonical()
    completed = pd.concat([pd.DataFrame(ton_rows), df], ignore_index=True)
    col_order = [
        "dataset",
        "tau",
        "m_star",
        "r_star",
        "k_star",
        "selected_features",
        "macro_f1",
        "accuracy",
        "precision",
        "recall",
        "attack_recall",
        "fpr",
        "mcc",
        "roc_auc",
        "pr_auc",
        "ece_before",
        "ece_after",
        "brier_before",
        "brier_after",
        "calibrator_selected",
        "latency_ms_mean",
        "latency_ms_std",
        "model_size_mb",
        "score_mode",
        "notes",
        "dataset_key",
        "wall_time_sec",
        "final_model_path",
        "calibrator_path",
    ]
    for c in col_order:
        if c not in completed.columns:
            completed[c] = np.nan
    completed = completed[[c for c in col_order if c in completed.columns]]
    done_path = REVISION_TABLES / "tau_sensitivity_all_datasets_completed.csv"
    completed.to_csv(done_path, index=False)

    plot_completed(completed)
    write_report(
        completed,
        load_anchor("aux"),
        load_anchor("edge"),
        report_extras,
    )
    return out_rerun, done_path


def _finalize_edge_round_report_sections(
    edge_df: pd.DataFrame,
    aux_df: pd.DataFrame,
    cleaned: list[str],
    removed_edge: list[str],
    force_all_edge: bool = False,
) -> list[str]:
    e = edge_df.sort_values("tau")
    if force_all_edge:
        edge_provenance = [
            f"- **清理**：删除本轮之前的 revision τ 产物共 **{len(cleaned)}** 个路径（CSV / 合并表 / 报告 / 曲线图），"
            f"并删除 Edge **全部 τ** 的旧快照与模型共 **{len(removed_edge)}** 个文件，以便 **强制全部重新计算**。",
            "- **UNSW（aux）**：`tau_sensitivity_full_rerun_unsw_edge.csv` 中四行 τ 均从 `outputs/revision/json/tausens_rerun_aux_tau*.json` "
            "**只读合并**（未重训）；与既定 **RANDOM_STATE=42**、splits、registry、forbidden 列策略一致。",
            "- **Edge τ∈{0.70,0.80,0.90,0.95}**：本轮 **全部完整重跑** Stage1→Stage2→Stage3→Final LightGBM→校准→测试集指标，"
            "并写回新的 JSON 快照（含 `run_random_state`/`run_timestamp_utc`/`run_git_commit` 溯源字段）与 `outputs/revision/models/tausens_edge_tau*`。",
        ]
    else:
        edge_provenance = [
            f"- **清理**：删除本轮之前的 revision τ 产物共 **{len(cleaned)}** 个路径（CSV / 合并表 / 报告 / 曲线图），"
            f"并删除 Edge τ=0.95 的旧快照与模型共 **{len(removed_edge)}** 个文件，以便 **强制重新计算** τ=0.95。",
            "- **UNSW（aux）**：`tau_sensitivity_full_rerun_unsw_edge.csv` 中四行 τ 均从 `outputs/revision/json/tausens_rerun_aux_tau*.json` "
            "**只读合并**（未重训）；与既定 **RANDOM_STATE=42**、splits、registry、forbidden 列策略一致。",
            "- **Edge τ∈{0.70,0.80,0.90}**：自 `outputs/revision/json/tausens_rerun_edge_tau*.json` **只读合并**；"
            "已校验 JSON 含 `macro_f1`, `fpr`, `m_star`, `r_star`, `k_star`, `selected_features`, `latency_ms_mean`, `model_size_mb`, `score_mode`, `notes` 等字段。",
            "- **Edge τ=0.95**：本轮 **完整重跑** Stage1→Stage2→Stage3→Final LightGBM→校准→测试集指标，并写回新的 JSON 快照与 `outputs/revision/models/tausens_edge_tau0_95_*`。",
        ]
    lines = [
        "## 7. 本轮 Edge τ 敏感性补全（revision 专用）",
        "",
        "### 7.1 数据来源与可复现性",
        *edge_provenance,
        "",
        "### 7.2 Edge：τ 对 r*、k*、Macro-F1、FPR 的影响（本表数值）",
        "```text",
        e[
            [
                "tau",
                "r_star",
                "k_star",
                "macro_f1",
                "fpr",
                "m_star",
                "score_mode",
            ]
        ]
        .sort_values("tau")
        .to_csv(index=False)
        .rstrip(),
        "```",
        "",
        "### 7.3 与 aux 的一致性",
        "- 两数据集使用同一套 **三阶段 + Final + 校准 + 测试** 脚本路径；差异主要来自数据可分性与特征语义，而非实现分叉。",
        "",
        "### 7.4 关于 Macro-F1=1 或 FPR=0（Edge）",
        "- 在当前 **Edge-IIoTset** 划分与特征下，测试集可能出现 **饱和指标**。这更可能反映 **该 split 上任务较易**、"
        "**协议相关字段主导可分性**、或 **类间重叠极低**，**不应**解读为方法在一般场景下“无条件完美”。",
        "- 与 **UNSW（aux）** 上 FPR 仍随 τ 波动并不矛盾；正文/审稿回复中建议保留 **审慎表述**，并辅以混淆矩阵或误差分析（若版面允许）。",
        "",
        "### 7.5 CSV 列说明（latency 字段名）",
        "- 延迟在 CSV 中为 **`latency_ms_mean`** / `latency_ms_std`（毫秒），与管线 `measure_inference_latency` 一致；"
        "另含 `dataset`, `dataset_key`, `tau`, `m_star`, `r_star`, `k_star`, `selected_features`, `macro_f1`, `fpr`, `mcc`, "
        "`model_size_mb`, `score_mode`, `notes` 及校准、ECE 等扩展列。",
        "",
        f"- **合并行数核对**：UNSW 行数 **{len(aux_df)}**，Edge 行数 **{len(edge_df)}**（期望各 4）。",
    ]
    return lines


def _print_finalize_summary(
    aux_df: pd.DataFrame, edge_df: pd.DataFrame, force_all_edge: bool = False
) -> None:
    print("\n" + "=" * 60, flush=True)
    print("[finalize-edge-tau-round] 摘要（revision，不覆盖 outputs/tables/）", flush=True)
    print("=" * 60, flush=True)
    print("\n【UNSW aux】τ → Macro-F1, FPR, k*", flush=True)
    for _, r in aux_df.sort_values("tau").iterrows():
        print(
            f"  τ={r['tau']:.2f}  Macro-F1={r['macro_f1']}  FPR={r['fpr']}  "
            f"r*={r['r_star']}  k*={r['k_star']}",
            flush=True,
        )
    edge_src = "全部本轮新算" if force_all_edge else "0.7–0.9 来自 JSON；0.95 本轮新算"
    print(f"\n【Edge】τ → Macro-F1, FPR, k*（{edge_src}）", flush=True)
    for _, r in edge_df.sort_values("tau").iterrows():
        tag = "NEW" if force_all_edge or float(r["tau"]) >= 0.95 - 1e-9 else "JSON"
        print(
            f"  [{tag}] τ={r['tau']:.2f}  Macro-F1={r['macro_f1']}  FPR={r['fpr']}  "
            f"r*={r['r_star']}  k*={r['k_star']}",
            flush=True,
        )
    print("\n输出路径：", flush=True)
    print(f"  {REVISION_TABLES / 'tau_sensitivity_full_rerun_unsw_edge.csv'}", flush=True)
    print(f"  {REVISION_TABLES / 'tau_sensitivity_all_datasets_completed.csv'}", flush=True)
    print(f"  {REVISION_FIGURES / 'tau_sensitivity_full_macro_f1.pdf'}", flush=True)
    print(f"  {REVISION_FIGURES / 'tau_sensitivity_full_fpr.pdf'}", flush=True)
    print(f"  {REVISION_FIGURES / 'tau_sensitivity_full_feature_count.pdf'}", flush=True)
    print(f"  {REVISION_REPORTS / 'tau_sensitivity_full_rerun_report.md'}", flush=True)
    print("=" * 60 + "\n", flush=True)


def run_finalize_edge_tau_round(force_all_edge: bool = False) -> int:
    """Clean revision tau artifacts, recompute Edge τ, reload snapshots, rebuild tables/plots/report.

    If force_all_edge is True: delete ALL Edge snapshots+models and retrain τ∈{0.70,0.80,0.90,0.95}
    from scratch. Otherwise: only τ=0.95 is recomputed; τ=0.70/0.80/0.90 are read from JSON snapshots.
    UNSW (aux) rows are always read from existing JSON snapshots (not retrained).
    """
    validate_tau_snapshots("aux", TAU_LIST)
    if not force_all_edge:
        validate_tau_snapshots("edge", TAU_LIST[:3])

    cleaned = clean_tau_revision_artifacts()
    if force_all_edge:
        removed_edge = remove_all_edge_tau_revision_artifacts()
    else:
        removed_edge = remove_edge_tau95_revision_artifacts()
    ensure_revision_dirs()
    REVISION_MODELS.mkdir(parents=True, exist_ok=True)

    mode = "ALL Edge taus" if force_all_edge else "Edge τ=0.95 only"
    print(
        f"[finalize-edge-tau-round] mode={mode}; cleaned {len(cleaned)} paths; "
        f"removed Edge artifacts {len(removed_edge)} files",
        flush=True,
    )

    edge_taus = TAU_LIST if force_all_edge else (0.95,)
    edge_rows = run_dataset("edge", resume=not force_all_edge, tau_list=edge_taus)
    edge_df = augment_rows_with_existing_snapshots(pd.DataFrame(edge_rows), ("edge",))
    aux_df = augment_rows_with_existing_snapshots(pd.DataFrame(), ("aux",))

    if len(aux_df) != len(TAU_LIST):
        raise SystemExit(
            f"Expected {len(TAU_LIST)} UNSW snapshot rows after merge, got {len(aux_df)}. "
            "Check outputs/revision/json/tausens_rerun_aux_tau*.json."
        )
    if len(edge_df) != len(TAU_LIST):
        raise SystemExit(
            f"Expected {len(TAU_LIST)} Edge rows, got {len(edge_df)}."
        )

    rerun_df = pd.concat([aux_df, edge_df], ignore_index=True)
    extras = _finalize_edge_round_report_sections(
        edge_df, aux_df, cleaned, removed_edge, force_all_edge
    )
    out_rerun, done_path = persist_tau_revision_bundle(rerun_df, extras)
    _print_finalize_summary(aux_df, edge_df, force_all_edge)

    doc_script = ROOT / "scripts" / "revision_experiments" / "update_revision_docs_round2.py"
    if doc_script.is_file():
        print(f"[finalize-edge-tau-round] running {doc_script.name} …", flush=True)
        subprocess.run([sys.executable, str(doc_script)], check=False)

    print(f"\nSaved:\n  {out_rerun}\n  {done_path}", flush=True)
    print(f"  Figures under {REVISION_FIGURES}", flush=True)
    print(f"  Report: {REVISION_REPORTS / 'tau_sensitivity_full_rerun_report.md'}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset",
        choices=("aux", "edge", "all"),
        default="all",
        help="Run UNSW (aux), Edge, or both.",
    )
    ap.add_argument(
        "--no-resume",
        action="store_true",
        help="Recompute every tau even if outputs/revision/json/tausens_rerun_*.json exists.",
    )
    ap.add_argument(
        "--finalize-edge-tau-round",
        action="store_true",
        help=(
            "Clean revision tau CSV/figures/report; remove Edge τ=0.95 snapshot+models; "
            "recompute Edge τ=0.95; merge UNSW from aux JSON + Edge 0.7–0.9 from JSON; "
            "regenerate plots/report and run update_revision_docs_round2.py."
        ),
    )
    ap.add_argument(
        "--force-rerun-edge-all-taus",
        action="store_true",
        help=(
            "Implies finalize round but retrains ALL Edge τ∈{0.70,0.80,0.90,0.95} from scratch "
            "(deletes every Edge snapshot+model first). UNSW aux still read from JSON. "
            "Writes provenance (random_state/timestamp/git_commit) into each new Edge snapshot."
        ),
    )
    args = ap.parse_args()
    ensure_revision_dirs()
    REVISION_MODELS.mkdir(parents=True, exist_ok=True)
    if args.finalize_edge_tau_round or args.force_rerun_edge_all_taus:
        return run_finalize_edge_tau_round(force_all_edge=args.force_rerun_edge_all_taus)

    tau_grid = parse_taus_arg(args.taus)
    resume = not args.no_resume
    all_rows: list[dict] = []
    ds_list = ("aux", "edge") if args.dataset == "all" else (args.dataset,)
    for ds in ds_list:
        all_rows.extend(run_dataset(ds, resume=resume, tau_list=tau_grid))

    new_rows_df = pd.DataFrame(all_rows)
    new_rows_df = augment_rows_with_existing_snapshots(new_rows_df, ds_list)
    out_rerun = REVISION_TABLES / "tau_sensitivity_full_rerun_unsw_edge.csv"
    if out_rerun.exists() and args.dataset != "all":
        old = pd.read_csv(out_rerun, low_memory=False)
        if "dataset_key" in old.columns and "tau" in old.columns and len(new_rows_df):
            ran_tau = set(float(x) for x in new_rows_df["tau"].tolist())
            ran_ds = set(new_rows_df["dataset_key"].tolist())
            keep_other_ds = old[~old["dataset_key"].isin(ran_ds)]
            keep_same_ds_other_tau = old[
                (old["dataset_key"].isin(ran_ds)) & (~old["tau"].isin(ran_tau))
            ]
            rerun_df = pd.concat(
                [keep_other_ds, keep_same_ds_other_tau, new_rows_df],
                ignore_index=True,
            )
        elif "dataset_key" in old.columns:
            keep = old[~old["dataset_key"].isin(list(ds_list))]
            rerun_df = pd.concat([keep, new_rows_df], ignore_index=True)
        else:
            rerun_df = new_rows_df
    else:
        rerun_df = new_rows_df
    out_rerun, done_path = persist_tau_revision_bundle(rerun_df, None)
    print(f"\nSaved:\n  {out_rerun}\n  {done_path}")
    print(f"  Figures under {REVISION_FIGURES}")
    print(f"  Report: {REVISION_REPORTS / 'tau_sensitivity_full_rerun_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
