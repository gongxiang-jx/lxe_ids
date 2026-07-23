"""执行捷径特征诊断与完整流程压力测试。

实验包括：

* 在阶段 1 前移除 ``sttl`` 或同时移除 ``sttl``、``ct_state_ttl``，再运行
  UNSW-NB15 完整流程消融；
* 分别为 UNSW 的 ``sttl`` 与 Edge 的 ``mqtt.protoname`` 训练单特征诊断模型；
* 汇总已有的 Edge 无 MQTT 完整流程消融。

新产物写入 ``outputs/revision/``，标准 ``outputs/tables`` 文件保持只读。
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
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import config  # noqa: E402
from day16_common import filter_registry, model_size_mb, write_json  # noqa: E402
from evaluate import compute_detection_metrics, measure_inference_latency  # noqa: E402
from feature_selection import (  # noqa: E402
    adaptive_mi_filter,
    load_and_validate_registry,
    type_aware_redundancy_filter,
)
from final_model import train_final_lightgbm  # noqa: E402
from shap_ranking import compute_shap_ranking, train_preliminary_lightgbm  # noqa: E402
from topk_selection import compute_score_curve, evaluate_topk, train_topk_lgbm  # noqa: E402

from revision_paths import (  # noqa: E402
    REVISION_JSON,
    REVISION_MODELS,
    REVISION_TABLES,
    ensure_revision_dirs,
)


DATASET_NAMES = {
    "main": "TON-IoT",
    "aux": "UNSW-NB15",
    "edge": "Edge-IIoTset",
}
TAU = 0.90
ALPHA = 0.60
RANDOM_STATE = 42


def _fpr(y_true: pd.Series, y_pred: np.ndarray) -> float:
    tn, fp, _fn, _tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(fp / (fp + tn)) if (fp + tn) else 0.0


def _load_splits(dataset_key: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df = pd.read_csv(config.SPLIT_DIR / f"{dataset_key}_train.csv", low_memory=False)
    val_df = pd.read_csv(config.SPLIT_DIR / f"{dataset_key}_val_select.csv", low_memory=False)
    test_df = pd.read_csv(config.SPLIT_DIR / f"{dataset_key}_test.csv", low_memory=False)
    return train_df, val_df, test_df


def _baseline_macro_f1(dataset_key: str) -> float:
    p = config.OUTPUT_TABLE_DIR / f"{dataset_key}_final_evaluation.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    return float(data["test_metrics"]["macro_f1"])


def _eval_model(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    X_latency: pd.DataFrame,
    model_path: Path,
) -> tuple[dict, dict, float]:
    y_pred = model.predict(X_test)
    try:
        y_proba = model.predict_proba(X_test)[:, 1]
    except Exception:  # noqa: BLE001
        y_proba = None
    metrics = compute_detection_metrics(y_test, y_pred, y_proba)
    metrics["fpr"] = _fpr(y_test, y_pred)
    latency = measure_inference_latency(model, X_latency)
    size = model_size_mb(model_path)
    return metrics, latency, size


def _row_common(
    *,
    dataset_key: str,
    diagnostic: str,
    protocol: str,
    removed_features: list[str],
    selected_features: list[str],
    metrics: dict,
    latency: dict,
    model_size: float,
    baseline_macro_f1: float,
    m_star: int | None,
    r_star: int | None,
    k_star: int,
    val_macro_f1: float | None,
    notes: str,
) -> dict:
    macro_f1 = float(metrics["macro_f1"])
    return {
        "dataset_key": dataset_key,
        "dataset": DATASET_NAMES[dataset_key],
        "diagnostic": diagnostic,
        "protocol": protocol,
        "removed_features": ";".join(removed_features),
        "m_star": m_star,
        "r_star": r_star,
        "k_star": k_star,
        "selected_features": ";".join(selected_features),
        "val_select_macro_f1_at_k": val_macro_f1,
        "test_macro_f1": macro_f1,
        "delta_macro_f1_vs_baseline": baseline_macro_f1 - macro_f1,
        "test_fpr": float(metrics["fpr"]),
        "attack_recall": float(metrics["recall_attack"]),
        "mcc": float(metrics["mcc"]),
        "roc_auc": float(metrics.get("roc_auc", np.nan)),
        "pr_auc": float(metrics.get("pr_auc", np.nan)),
        "latency_ms_mean": float(latency["mean_ms"]),
        "latency_ms_std": float(latency["std_ms"]),
        "latency_reps": int(latency["n_repetitions"]),
        "model_size_mb": model_size,
        "notes": notes,
    }


def run_full_pipeline_removal(dataset_key: str, removed: list[str]) -> tuple[dict, dict]:
    """在阶段 1 前移除指定特征，并重新运行相同的三阶段流程。"""
    train_df, val_df, test_df = _load_splits(dataset_key)
    label = config.LABEL_COL
    full_features = [c for c in train_df.columns if c != label]
    missing = [f for f in removed if f not in full_features]
    if missing:
        raise KeyError(f"{dataset_key}: removed features missing: {missing}")

    keep_features = [f for f in full_features if f not in removed]
    meta_path = config.SPLIT_DIR / f"{dataset_key}_preprocess_metadata.json"
    full_registry, _ = load_and_validate_registry(meta_path, train_df[full_features])
    registry = filter_registry(full_registry, set(removed))

    X_train = train_df[keep_features]
    y_train = train_df[label].astype(int)
    X_val = val_df[keep_features]
    y_val = val_df[label].astype(int)
    X_test = test_df[keep_features]
    y_test = test_df[label].astype(int)

    t0 = time.perf_counter()
    stage1 = adaptive_mi_filter(X_train, y_train, registry, random_state=RANDOM_STATE)
    stage2 = type_aware_redundancy_filter(
        X_train,
        stage1["selected_features"],
        registry,
        stage1["mi_scores"],
        tau=TAU,
    )
    r_features = stage2["kept_features"]

    prelim_model, prelim_summary = train_preliminary_lightgbm(
        X_train[r_features], y_train, random_state=RANDOM_STATE
    )
    ranking = compute_shap_ranking(prelim_model, X_train[r_features])
    ranked = ranking["ranked_features"]
    k_eff = sorted({k for k in config.K_CANDIDATES if k <= len(ranked)} | {len(ranked)})

    per_k = []
    for k in k_eff:
        feats = ranked[:k]
        model_k = train_topk_lgbm(
            X_train[feats], y_train, prelim_summary["best_params"], random_state=RANDOM_STATE
        )
        ev = evaluate_topk(model_k, X_val[feats], y_val)
        per_k.append({"k": k, "features": feats, **ev})

    score = compute_score_curve(
        [r["k"] for r in per_k],
        [float(r["val_select_macro_f1"]) for r in per_k],
        [float(r["latency_mean_ms"]) for r in per_k],
        alpha=ALPHA,
    )
    k_star = int(score["k_star"])
    selected = ranked[:k_star]

    final_model, final_summary = train_final_lightgbm(
        X_train[selected], y_train, random_state=RANDOM_STATE
    )
    tag = "_".join(f.replace(".", "_") for f in removed)
    model_path = REVISION_MODELS / f"shortcut_{dataset_key}_remove_{tag}_final.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, model_path)

    metrics, latency, size = _eval_model(
        final_model,
        X_test[selected],
        y_test,
        X_val[selected],
        model_path,
    )
    elapsed = time.perf_counter() - t0
    baseline = _baseline_macro_f1(dataset_key)
    val_at_k = next(float(r["val_select_macro_f1"]) for r in per_k if int(r["k"]) == k_star)

    row = _row_common(
        dataset_key=dataset_key,
        diagnostic=f"remove_{'+'.join(removed)}",
        protocol="full_pipeline_feature_removed_before_stage1",
        removed_features=removed,
        selected_features=selected,
        metrics=metrics,
        latency=latency,
        model_size=size,
        baseline_macro_f1=baseline,
        m_star=int(stage1["m_star"]),
        r_star=int(stage2["r_star"]),
        k_star=k_star,
        val_macro_f1=val_at_k,
        notes="test evaluated once after feature selection and final retuning",
    )
    detail = {
        "row": row,
        "removed_features": removed,
        "kept_candidate_features": keep_features,
        "stage1": {
            "m_star": int(stage1["m_star"]),
            "threshold": float(stage1["threshold"]),
            "selected_features": stage1["selected_features"],
        },
        "stage2": {
            "r_star": int(stage2["r_star"]),
            "kept_features": r_features,
            "dropped_features": stage2["dropped_features"],
        },
        "stage3": {
            "ranked_features": ranked,
            "k_eff": k_eff,
            "per_k_results": per_k,
            "score_default": score,
        },
        "final_training_summary": final_summary,
        "model_path": str(model_path),
        "elapsed_sec": round(elapsed, 1),
    }
    return row, detail


def run_single_feature(dataset_key: str, feature: str) -> tuple[dict, dict]:
    train_df, val_df, test_df = _load_splits(dataset_key)
    label = config.LABEL_COL
    if feature not in train_df.columns:
        raise KeyError(f"{dataset_key}: feature missing: {feature}")

    X_train = train_df[[feature]]
    y_train = train_df[label].astype(int)
    X_val = val_df[[feature]]
    X_test = test_df[[feature]]
    y_test = test_df[label].astype(int)

    t0 = time.perf_counter()
    model, summary = train_final_lightgbm(X_train, y_train, random_state=RANDOM_STATE)
    model_path = REVISION_MODELS / f"shortcut_{dataset_key}_single_{feature.replace('.', '_')}.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    metrics, latency, size = _eval_model(model, X_test, y_test, X_val, model_path)
    baseline = _baseline_macro_f1(dataset_key)
    row = _row_common(
        dataset_key=dataset_key,
        diagnostic=f"single_{feature}",
        protocol="single_feature_final_lightgbm",
        removed_features=[],
        selected_features=[feature],
        metrics=metrics,
        latency=latency,
        model_size=size,
        baseline_macro_f1=baseline,
        m_star=None,
        r_star=None,
        k_star=1,
        val_macro_f1=None,
        notes="diagnostic one-feature model; not an LXE-IDS selected model",
    )
    detail = {
        "row": row,
        "feature": feature,
        "final_training_summary": summary,
        "model_path": str(model_path),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    return row, detail


def load_existing_edge_no_mqtt() -> tuple[dict, dict] | None:
    path = config.OUTPUT_TABLE_DIR / "day16_no_protoshortcut_ablation.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    metrics = dict(data["test_metrics"])
    metrics["fpr"] = np.nan
    latency = {
        "mean_ms": data["latency_ms"]["mean"],
        "std_ms": data["latency_ms"]["std"],
        "n_repetitions": data["latency_ms"]["n_repetitions"],
    }
    baseline = _baseline_macro_f1("edge")
    row = _row_common(
        dataset_key="edge",
        diagnostic="remove_mqtt_dominated_fields",
        protocol="existing_full_pipeline_feature_removed_before_stage1",
        removed_features=data["removed_features"],
        selected_features=data["selected_features_at_k_star"],
        metrics=metrics,
        latency=latency,
        model_size=float(data["model_size_mb"]),
        baseline_macro_f1=baseline,
        m_star=int(data["m_star_no_protoshortcut"]),
        r_star=int(data["r_star_no_protoshortcut"]),
        k_star=int(data["k_star_no_protoshortcut"]),
        val_macro_f1=None,
        notes="loaded from outputs/tables/day16_no_protoshortcut_ablation.json",
    )
    return row, {"row": row, "source": data}


def load_existing_ton_no_port() -> tuple[dict, dict] | None:
    path = config.OUTPUT_TABLE_DIR / "day16_no_port_ablation.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    metrics = dict(data["test_metrics"])
    metrics["fpr"] = np.nan
    latency = {
        "mean_ms": data["latency_ms"]["mean"],
        "std_ms": data["latency_ms"]["std"],
        "n_repetitions": data["latency_ms"]["n_repetitions"],
    }
    baseline = _baseline_macro_f1("main")
    row = _row_common(
        dataset_key="main",
        diagnostic="remove_ports",
        protocol="existing_full_pipeline_feature_removed_before_stage1",
        removed_features=data["removed_features"],
        selected_features=data["selected_features_at_k_star"],
        metrics=metrics,
        latency=latency,
        model_size=float(data["model_size_mb"]),
        baseline_macro_f1=baseline,
        m_star=int(data["m_star_no_port"]),
        r_star=int(data["r_star_no_port"]),
        k_star=int(data["k_star_no_port"]),
        val_macro_f1=None,
        notes="loaded from outputs/tables/day16_no_port_ablation.json",
    )
    return row, {"row": row, "source": data}


def _detail_rows(details: dict) -> list[dict]:
    rows: list[dict] = []
    for detail in details.get("diagnostics", {}).values():
        if isinstance(detail, dict) and isinstance(detail.get("row"), dict):
            rows.append(detail["row"])
    return rows


def persist(rows: list[dict], details: dict) -> None:
    """每完成一项诊断即写入中间结果。"""
    csv_path = REVISION_TABLES / "shortcut_feature_diagnostics.csv"
    json_path = REVISION_JSON / "shortcut_feature_diagnostics.json"
    df = pd.DataFrame(rows)
    if len(df):
        df = df.drop_duplicates(
            subset=["dataset_key", "diagnostic", "protocol"],
            keep="last",
        )
        df = df.sort_values(["dataset_key", "diagnostic", "protocol"])
    df.to_csv(csv_path, index=False, float_format="%.6f")
    write_json(json_path, details)


def load_existing_details() -> dict:
    path = REVISION_JSON / "shortcut_feature_diagnostics.json"
    if not path.exists():
        return {
            "random_state": RANDOM_STATE,
            "tau": TAU,
            "alpha": ALPHA,
            "diagnostics": {},
        }
    details = json.loads(path.read_text(encoding="utf-8"))
    details.setdefault("random_state", RANDOM_STATE)
    details.setdefault("tau", TAU)
    details.setdefault("alpha", ALPHA)
    details.setdefault("diagnostics", {})
    return details


def recover_full_removal_from_model(dataset_key: str, removed: list[str]) -> tuple[dict, dict]:
    """从已保存最终模型的中断运行中恢复指标。

    模型会公开入选特征名称。为避免在长任务中断后重复计算阶段 1 和阶段 2，
    恢复路径将 m*/r* 留空，仅使用该行恢复留出集指标。
    """
    tag = "_".join(f.replace(".", "_") for f in removed)
    model_path = REVISION_MODELS / f"shortcut_{dataset_key}_remove_{tag}_final.joblib"
    if not model_path.exists():
        raise FileNotFoundError(model_path)
    _train_df, val_df, test_df = _load_splits(dataset_key)
    label = config.LABEL_COL

    model = joblib.load(model_path)
    selected = list(getattr(model, "feature_name_", []))
    if not selected:
        selected = list(getattr(model, "feature_names_in_", []))
    if not selected:
        raise ValueError(f"Could not recover selected feature names from {model_path}")

    metrics, latency, size = _eval_model(
        model,
        test_df[selected],
        test_df[label].astype(int),
        val_df[selected],
        model_path,
    )
    baseline = _baseline_macro_f1(dataset_key)
    row = _row_common(
        dataset_key=dataset_key,
        diagnostic=f"remove_{'+'.join(removed)}",
        protocol="full_pipeline_feature_removed_before_stage1",
        removed_features=removed,
        selected_features=selected,
        metrics=metrics,
        latency=latency,
        model_size=size,
        baseline_macro_f1=baseline,
        m_star=None,
        r_star=None,
        k_star=len(selected),
        val_macro_f1=None,
        notes="recovered from interrupted run's saved final model; stage1/2 counts unavailable",
    )
    detail = {
        "row": row,
        "removed_features": removed,
        "model_path": str(model_path),
        "recovered_from_interrupted_model": True,
    }
    return row, detail


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-full-aux",
        action="store_true",
        help="Only run/load single-feature diagnostics and existing Edge no-MQTT row.",
    )
    parser.add_argument(
        "--recover-aux-remove-sttl",
        action="store_true",
        help="Recover the interrupted aux remove-sttl run from its saved final model.",
    )
    parser.add_argument(
        "--only",
        choices=[
            "all",
            "remove_sttl",
            "remove_sttl_ct_state_ttl",
            "single_aux_sttl",
            "single_edge_mqtt",
            "ton_no_port",
            "edge_no_mqtt",
        ],
        default="all",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip diagnostics already present in the revision JSON.",
    )
    args = parser.parse_args(argv)

    ensure_revision_dirs()
    details = load_existing_details()
    rows = _detail_rows(details)

    def should_run(name: str) -> bool:
        if args.skip_existing and name in details.get("diagnostics", {}):
            print(f"[shortcut] skip existing: {name}", flush=True)
            return False
        if args.only == "all":
            return True
        return args.only == name

    if args.recover_aux_remove_sttl and should_run("remove_sttl"):
        print("[shortcut] recovering aux remove_sttl from saved model", flush=True)
        row, detail = recover_full_removal_from_model("aux", ["sttl"])
        rows.append(row)
        details["diagnostics"][row["diagnostic"]] = detail
        persist(rows, details)
        print(
            f"  Macro-F1={row['test_macro_f1']:.4f}, "
            f"delta={row['delta_macro_f1_vs_baseline']:.4f}, "
            f"k*={row['k_star']}",
            flush=True,
        )

    if not args.skip_full_aux:
        for name, removed in (
            ("remove_sttl", ["sttl"]),
            ("remove_sttl_ct_state_ttl", ["sttl", "ct_state_ttl"]),
        ):
            if not should_run(name):
                continue
            print(f"[shortcut] aux full-pipeline removal: {removed}", flush=True)
            row, detail = run_full_pipeline_removal("aux", removed)
            rows.append(row)
            details["diagnostics"][row["diagnostic"]] = detail
            persist(rows, details)
            print(
                f"  Macro-F1={row['test_macro_f1']:.4f}, "
                f"delta={row['delta_macro_f1_vs_baseline']:.4f}, "
                f"k*={row['k_star']}",
                flush=True,
            )

    for name, dataset_key, feature in (
        ("single_aux_sttl", "aux", "sttl"),
        ("single_edge_mqtt", "edge", "mqtt.protoname"),
    ):
        if not should_run(name):
            continue
        print(f"[shortcut] {dataset_key} single feature: {feature}", flush=True)
        row, detail = run_single_feature(dataset_key, feature)
        rows.append(row)
        details["diagnostics"][row["diagnostic"]] = detail
        persist(rows, details)
        print(
            f"  Macro-F1={row['test_macro_f1']:.4f}, "
            f"delta={row['delta_macro_f1_vs_baseline']:.4f}",
            flush=True,
        )

    if should_run("ton_no_port"):
        existing = load_existing_ton_no_port()
        if existing is not None:
            row, detail = existing
            rows.append(row)
            details["diagnostics"][row["diagnostic"]] = detail
            persist(rows, details)

    if should_run("edge_no_mqtt"):
        existing = load_existing_edge_no_mqtt()
        if existing is not None:
            row, detail = existing
            rows.append(row)
            details["diagnostics"][row["diagnostic"]] = detail
            persist(rows, details)

    persist(rows, details)
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print(f"Wrote {REVISION_TABLES / 'shortcut_feature_diagnostics.csv'}")
    print(f"Wrote {REVISION_JSON / 'shortcut_feature_diagnostics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
