"""Day 16 Experiment C: Equal-Budget Feature-Selection Ablation.

Compares four feature-selection strategies under the same dataset-specific
k* budget, using the same Final LightGBM training protocol:

1. mi_only: top k* by MI score (Stage 1 only)
2. shap_only: top k* by Preliminary LightGBM SHAP (over all input features)
3. mi_pearson: MI -> forced Pearson over all pairs (categorical OrdinalEncoded
   then Pearson) -> Preliminary SHAP -> top k*
4. lxe_ids_full: read existing final_evaluation.json; do not retrain
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from itertools import combinations

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import config
from day16_common import (
    model_size_mb,
    update_status,
    write_json,
)
from feature_selection import (
    adaptive_mi_filter,
    load_and_validate_registry,
    pearson_redundancy,
)
from shap_ranking import (
    compute_shap_ranking,
    train_preliminary_lightgbm,
)
from final_model import train_final_lightgbm
from evaluate import (
    compute_detection_metrics,
    measure_inference_latency,
)


DATASET_CHOICES = ("main", "aux", "edge")


def select_mi_only(mi_scores: dict[str, float], k: int) -> list[str]:
    return [f for f, _ in sorted(mi_scores.items(), key=lambda x: x[1], reverse=True)[:k]]


def select_shap_only(
    X_train: pd.DataFrame, y_train: pd.Series, k: int, seed: int = 42,
) -> tuple[list[str], dict, float]:
    t0 = time.perf_counter()
    model, summary = train_preliminary_lightgbm(X_train, y_train, random_state=seed)
    rk = compute_shap_ranking(model, X_train)
    elapsed = time.perf_counter() - t0
    return rk["ranked_features"][:k], summary, elapsed


def pearson_only_redundancy_filter(
    X_train: pd.DataFrame,
    candidate_features: list[str],
    mi_scores: dict[str, float],
    type_lookup: dict[str, str],
    tau: float = 0.90,
) -> list[str]:
    """Force Pearson on every pair, ignoring feature type semantics.

    Categorical features are first OrdinalEncoded so that Pearson
    can be computed on their numeric codes (the "classic" but
    semantically incorrect approach).
    """
    cat_cols = [f for f in candidate_features if type_lookup.get(f) == "categorical"]
    X_enc = X_train[candidate_features].copy()
    if cat_cols:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        X_enc[cat_cols] = enc.fit_transform(X_train[cat_cols].astype(str))
    for col in X_enc.columns:
        if X_enc[col].dtype == object:
            X_enc[col] = pd.to_numeric(X_enc[col], errors="coerce")
    X_enc = X_enc.fillna(0)

    stable_order = sorted(candidate_features)
    order_index = {f: i for i, f in enumerate(stable_order)}
    dropped: set[str] = set()
    for f_i, f_j in combinations(stable_order, 2):
        if f_i in dropped or f_j in dropped:
            continue
        score = pearson_redundancy(X_enc[f_i], X_enc[f_j])
        if score > tau:
            mi_i = mi_scores.get(f_i, 0.0)
            mi_j = mi_scores.get(f_j, 0.0)
            if mi_i > mi_j:
                dropped.add(f_j)
            elif mi_j > mi_i:
                dropped.add(f_i)
            else:
                # tie -> drop later in stable order
                if order_index[f_i] < order_index[f_j]:
                    dropped.add(f_j)
                else:
                    dropped.add(f_i)
    return sorted([f for f in stable_order if f not in dropped])


def select_mi_pearson(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    registry: list[dict],
    k: int,
    seed: int = 42,
    tau: float = 0.90,
) -> tuple[list[str], dict, float]:
    """Stage 1 MI -> forced Pearson redundancy -> Preliminary SHAP top-k."""
    t0 = time.perf_counter()
    type_lookup = {e["feature"]: e["final_type"] for e in registry}
    stage1 = adaptive_mi_filter(X_train, y_train, registry, random_state=seed)
    candidates = stage1["selected_features"]
    print(f"[C/mi_pearson] Stage 1 m*={len(candidates)}")
    survivors = pearson_only_redundancy_filter(
        X_train, candidates, stage1["mi_scores"], type_lookup, tau=tau,
    )
    print(f"[C/mi_pearson] After forced Pearson: {len(survivors)} remain")
    if len(survivors) <= k:
        # Fallback: take all survivors
        selected = survivors
        elapsed = time.perf_counter() - t0
        return selected, {"note": "post_pearson_below_k", "survivors": survivors}, elapsed
    # Train Preliminary LightGBM on survivors -> SHAP rank top k
    Xtr_surv = X_train[survivors]
    model, summary = train_preliminary_lightgbm(Xtr_surv, y_train, random_state=seed)
    rk = compute_shap_ranking(model, Xtr_surv)
    elapsed = time.perf_counter() - t0
    return rk["ranked_features"][:k], {
        "survivors": survivors,
        "preliminary_summary": summary,
        "shap_ranking": rk["ranked_features"],
    }, elapsed


def evaluate_variant(
    variant_name: str,
    dataset_key: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    X_val_select: pd.DataFrame,
    selected_features: list[str],
    seed: int = 42,
) -> dict:
    Xtr = X_train[selected_features]
    Xte = X_test[selected_features]
    Xva = X_val_select[selected_features]
    print(f"[C/{variant_name}] Training Final LightGBM on {len(selected_features)} features...")
    final_model, summary = train_final_lightgbm(Xtr, y_train, random_state=seed)
    if dataset_key == "main":
        model_path = config.MODEL_DIR / f"day16_equal_budget_{variant_name}.joblib"
    else:
        model_path = config.MODEL_DIR / f"day16_equal_budget_{dataset_key}_{variant_name}.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, model_path)
    size_mb = model_size_mb(model_path)
    y_pred = final_model.predict(Xte)
    y_proba = final_model.predict_proba(Xte)[:, 1]
    metrics = compute_detection_metrics(y_test, y_pred, y_proba)
    latency = measure_inference_latency(final_model, Xva)
    return {
        "variant": variant_name,
        "k": len(selected_features),
        "features": selected_features,
        "macro_f1": round(float(metrics["macro_f1"]), 4),
        "recall_attack": round(float(metrics["recall_attack"]), 4),
        "precision_attack": round(float(metrics["precision_attack"]), 4),
        "pr_auc": round(float(metrics.get("pr_auc", float("nan"))), 4),
        "roc_auc": round(float(metrics.get("roc_auc", float("nan"))), 4),
        "mcc": round(float(metrics["mcc"]), 4),
        "latency_ms_mean": round(float(latency["mean_ms"]), 3),
        "latency_ms_std": round(float(latency["std_ms"]), 3),
        "model_size_mb": size_mb,
        "training_time_sec": float(summary.get("training_time_sec", 0.0)),
        "best_params": summary["best_params"],
        "model_path": str(model_path),
    }


def output_paths(dataset_key: str) -> tuple[Path, Path, str]:
    if dataset_key == "main":
        return (
            config.OUTPUT_TABLE_DIR / "day16_equal_budget_fs.json",
            config.OUTPUT_TABLE_DIR / "day16_equal_budget_fs.csv",
            "equal_budget_fs",
        )
    return (
        config.OUTPUT_TABLE_DIR / f"day16_equal_budget_fs_{dataset_key}.json",
        config.OUTPUT_TABLE_DIR / f"day16_equal_budget_fs_{dataset_key}.csv",
        f"equal_budget_fs_{dataset_key}",
    )


def load_final_result(dataset_key: str) -> dict:
    return json.loads(
        (config.OUTPUT_TABLE_DIR / f"{dataset_key}_final_evaluation.json").read_text(
            encoding="utf-8"
        )
    )


def load_dataset_frames(dataset_key: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df = pd.read_csv(config.SPLIT_DIR / f"{dataset_key}_train.csv")
    val_select_df = pd.read_csv(config.SPLIT_DIR / f"{dataset_key}_val_select.csv")
    test_df = pd.read_csv(config.SPLIT_DIR / f"{dataset_key}_test.csv")
    return train_df, val_select_df, test_df


def coerce_features_for_lightgbm(
    X_train: pd.DataFrame,
    X_val_select: pd.DataFrame,
    X_test: pd.DataFrame,
    registry: list[dict],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Make split features legal LightGBM inputs using train-only transforms."""
    Xtr = X_train.copy()
    Xva = X_val_select.copy()
    Xte = X_test.copy()
    type_lookup = {e["feature"]: e["final_type"] for e in registry}
    numeric_coercions: dict[str, dict[str, int | float]] = {}
    categorical_cols: list[str] = []

    for col in Xtr.columns:
        if type_lookup.get(col) == "categorical":
            if (
                Xtr[col].dtype == object
                or Xva[col].dtype == object
                or Xte[col].dtype == object
            ):
                categorical_cols.append(col)
            continue

        before_bad = int(pd.to_numeric(Xtr[col], errors="coerce").isna().sum())
        val_bad = int(pd.to_numeric(Xva[col], errors="coerce").isna().sum())
        test_bad = int(pd.to_numeric(Xte[col], errors="coerce").isna().sum())
        train_num = pd.to_numeric(Xtr[col], errors="coerce")
        median = float(train_num.dropna().median()) if train_num.notna().any() else 0.0
        Xtr[col] = train_num.fillna(median)
        Xva[col] = pd.to_numeric(Xva[col], errors="coerce").fillna(median)
        Xte[col] = pd.to_numeric(Xte[col], errors="coerce").fillna(median)
        if before_bad or val_bad or test_bad:
            numeric_coercions[col] = {
                "train_non_numeric_or_missing": before_bad,
                "val_select_non_numeric_or_missing": val_bad,
                "test_non_numeric_or_missing": test_bad,
                "train_median_fill": median,
            }

    if categorical_cols:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        Xtr_cat = Xtr[categorical_cols].astype("object").where(
            Xtr[categorical_cols].notna(), other="__MISSING__"
        ).astype(str)
        enc.fit(Xtr_cat)
        Xtr[categorical_cols] = enc.transform(Xtr_cat)
        for frame in (Xva, Xte):
            frame_cat = frame[categorical_cols].astype("object").where(
                frame[categorical_cols].notna(), other="__MISSING__"
            ).astype(str)
            frame[categorical_cols] = enc.transform(frame_cat)

    return Xtr, Xva, Xte, {
        "numeric_coercions": numeric_coercions,
        "categorical_object_encoded": categorical_cols,
    }


def append_report(result: dict, csv_path: Path, json_path: Path) -> None:
    report_path = ROOT / "outputs" / "reports" / "feature_selection_ablation_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    dataset_key = result["dataset"]
    rows = result["variants"]
    lxe = next(r for r in rows if r["variant"] == "lxe_ids_full")
    mi_only = next(r for r in rows if r["variant"] == "mi_only")
    mi_pearson = next(r for r in rows if r["variant"] == "mi_pearson")
    winner = result["winner"]
    winner_row = next(r for r in rows if r["variant"] == winner)
    gap_vs_mi = round(lxe["macro_f1"] - mi_only["macro_f1"], 4)
    gap_vs_pearson = round(lxe["macro_f1"] - mi_pearson["macro_f1"], 4)
    pearson_note = mi_pearson.get("note") or result["aux_info"].get("mi_pearson", {}).get("note", "")
    if pearson_note == "post_pearson_below_k":
        pearson_sentence = (
            "The forced-Pearson branch pruned below the target budget and is reported "
            "with fewer than k* features rather than being padded."
        )
    else:
        pearson_sentence = (
            "The forced-Pearson branch did not prune below k*; remaining candidates "
            "were ranked by Preliminary-LightGBM SHAP."
        )

    lines = [
        "",
        f"## Equal-budget feature-selection ablation - {dataset_key}",
        "",
        f"Artifacts: `{json_path.as_posix()}`, `{csv_path.as_posix()}`",
        "",
        "| Variant | k | Macro-F1 | MCC | Latency (ms) | Size (MB) |",
        "|--------|--:|---------:|----:|-------------:|----------:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['variant']} | {r['k']} | {r['macro_f1']:.4f} | "
            f"{r['mcc']:.4f} | {r['latency_ms_mean']:.3f} | {r['model_size_mb']:.4f} |"
        )
    lines.extend([
        "",
        (
            f"Conclusion: winner = `{winner}` (Macro-F1={winner_row['macro_f1']:.4f}); "
            f"LXE-IDS full minus MI-only = {gap_vs_mi:+.4f}, and LXE-IDS full minus "
            f"MI+forced Pearson = {gap_vs_pearson:+.4f}. {pearson_sentence}"
        ),
    ])

    with report_path.open("a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"[C/{dataset_key}] Appended report: {report_path}")


def run(dataset_key: str = "main", dry_run: bool = False, seed: int = 42) -> dict:
    if dataset_key not in DATASET_CHOICES:
        raise ValueError(f"Unsupported dataset: {dataset_key}")

    out_dir = config.OUTPUT_TABLE_DIR
    status_path = out_dir / "day16_status.json"
    json_path, csv_path, exp_id = output_paths(dataset_key)

    final_result = load_final_result(dataset_key)
    k_star = int(final_result["k_star"])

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
    X_train_full, X_val_select_full, X_test_full, input_prep = coerce_features_for_lightgbm(
        X_train_full,
        X_val_select_full,
        X_test_full,
        registry,
    )
    if input_prep["numeric_coercions"] or input_prep["categorical_object_encoded"]:
        print(f"[C/{dataset_key}] Input preparation: {input_prep}")

    stage1 = adaptive_mi_filter(X_train_full, y_train, registry, random_state=seed)
    mi_scores = stage1["mi_scores"]

    # Variant 1: mi_only -> top-k* by MI
    variant1_features = select_mi_only(mi_scores, k_star)
    print(f"[C/{dataset_key}] mi_only top-{k_star}: {variant1_features}")

    if dry_run:
        type_lookup = {e["feature"]: e["final_type"] for e in registry}
        pearson_survivors = pearson_only_redundancy_filter(
            X_train_full,
            stage1["selected_features"],
            mi_scores,
            type_lookup,
            tau=0.90,
        )
        if len(pearson_survivors) <= k_star:
            mi_pearson_plan = pearson_survivors
            mi_pearson_note = "post_pearson_below_k"
        else:
            mi_pearson_plan = pearson_survivors
            mi_pearson_note = "requires_preliminary_shap_to_select_top_k"
        print(f"[C/{dataset_key}] lxe_ids_full k* features: {final_result['selected_features']}")
        print(f"[C/{dataset_key}] mi_pearson survivors after forced Pearson: {pearson_survivors}")
        return {
            "plan": "equal_budget_fs",
            "dataset": dataset_key,
            "k": k_star,
            "variants": ["mi_only", "shap_only", "mi_pearson", "lxe_ids_full"],
            "mi_only_features": variant1_features,
            "shap_only_features": "requires_preliminary_lightgbm_training",
            "mi_pearson_plan": mi_pearson_plan,
            "mi_pearson_note": mi_pearson_note,
            "lxe_ids_full_features": final_result["selected_features"],
        }

    rows = []
    aux_info = {"input_preparation": input_prep}

    # ---------- Variant 1: mi_only ----------
    res1 = evaluate_variant(
        "mi_only", dataset_key, X_train_full, y_train, X_test_full, y_test,
        X_val_select_full, variant1_features, seed=seed,
    )
    rows.append(res1)

    # ---------- Variant 2: shap_only ----------
    print(f"[C] shap_only: training Preliminary LightGBM on all {len(full_features)} features...")
    shap_features, shap_summary, shap_elapsed = select_shap_only(
        X_train_full, y_train, k_star, seed=seed,
    )
    print(f"[C] shap_only top-{k_star}: {shap_features}")
    aux_info["shap_only"] = {
        "preliminary_best_params": shap_summary["best_params"],
        "preliminary_time_sec": round(shap_elapsed, 2),
    }
    res2 = evaluate_variant(
        "shap_only", dataset_key, X_train_full, y_train, X_test_full, y_test,
        X_val_select_full, shap_features, seed=seed,
    )
    rows.append(res2)

    # ---------- Variant 3: mi_pearson ----------
    mip_features, mip_extra, mip_elapsed = select_mi_pearson(
        X_train_full, y_train, registry, k_star, seed=seed, tau=0.90,
    )
    print(f"[C] mi_pearson features: {mip_features}")
    aux_info["mi_pearson"] = {
        "selection_time_sec": round(mip_elapsed, 2),
        "post_pearson_survivors": mip_extra.get("survivors", []),
    }
    if "note" in mip_extra:
        aux_info["mi_pearson"]["note"] = mip_extra["note"]
    res3 = evaluate_variant(
        "mi_pearson", dataset_key, X_train_full, y_train, X_test_full, y_test,
        X_val_select_full, mip_features, seed=seed,
    )
    if "note" in mip_extra:
        res3["note"] = mip_extra["note"]
    rows.append(res3)

    # ---------- Variant 4: lxe_ids_full (read-only) ----------
    res4 = {
        "variant": "lxe_ids_full",
        "k": int(final_result["k_star"]),
        "features": final_result["selected_features"],
        "macro_f1": round(float(final_result["test_metrics"]["macro_f1"]), 4),
        "recall_attack": round(float(final_result["test_metrics"]["recall_attack"]), 4),
        "precision_attack": round(float(final_result["test_metrics"]["precision_attack"]), 4),
        "pr_auc": round(float(final_result["test_metrics"]["pr_auc"]), 4),
        "roc_auc": round(float(final_result["test_metrics"]["roc_auc"]), 4),
        "mcc": round(float(final_result["test_metrics"]["mcc"]), 4),
        "latency_ms_mean": round(float(final_result["latency_val_select"]["mean_ms"]), 3),
        "latency_ms_std": round(float(final_result["latency_val_select"]["std_ms"]), 3),
        "model_size_mb": float(final_result["model_size_mb"]),
        "training_time_sec": float(final_result["training_summary"]["training_time_sec"]),
        "best_params": final_result["training_summary"]["best_params"],
        "model_path": str(final_result["model_path"]),
        "source": f"outputs/tables/{dataset_key}_final_evaluation.json",
    }
    rows.append(res4)

    # ---------- Save CSV ----------
    df = pd.DataFrame([
        {
            "variant": r["variant"],
            "k": r["k"],
            "features": json.dumps(r["features"]),
            "macro_f1": r["macro_f1"],
            "recall_attack": r["recall_attack"],
            "pr_auc": r["pr_auc"],
            "mcc": r["mcc"],
            "latency_ms_mean": r["latency_ms_mean"],
            "model_size_mb": r["model_size_mb"],
            "training_time_sec": r["training_time_sec"],
        }
        for r in rows
    ])
    df.to_csv(csv_path, index=False, float_format="%.4f")
    print(f"[C] Saved CSV: {csv_path}")

    # ---------- Save JSON ----------
    sorted_rows = sorted(rows, key=lambda r: r["macro_f1"], reverse=True)
    winner = sorted_rows[0]["variant"]
    runner_up = sorted_rows[1]["variant"] if len(sorted_rows) > 1 else None
    max_f1 = sorted_rows[0]["macro_f1"]
    min_lat = min(r["latency_ms_mean"] for r in rows)

    summary_obj = {
        "ablation": "equal_budget_feature_selection",
        "dataset": dataset_key,
        "k": k_star,
        "random_state": seed,
        "variants": rows,
        "aux_info": aux_info,
        "winner": winner,
        "runner_up": runner_up,
        "max_macro_f1": max_f1,
        "min_latency_ms": min_lat,
        "f1_gap_winner_vs_lxe": round(
            max_f1 - next(r["macro_f1"] for r in rows if r["variant"] == "lxe_ids_full"), 4,
        ),
        "test_used_once": True,
    }
    write_json(json_path, summary_obj)
    print(f"[C] Saved JSON: {json_path}")
    print(f"[C] Winner: {winner} (Macro-F1={max_f1:.4f})")
    for row in rows:
        print(
            f"[C/{dataset_key}] {row['variant']:14s} Macro-F1={row['macro_f1']:.4f} "
            f"MCC={row['mcc']:.4f} Latency={row['latency_ms_mean']:.3f}ms"
        )
    expected_lxe = round(float(final_result["test_metrics"]["macro_f1"]), 4)
    actual_lxe = next(r["macro_f1"] for r in rows if r["variant"] == "lxe_ids_full")
    if actual_lxe != expected_lxe:
        raise AssertionError(
            f"lxe_ids_full Macro-F1 mismatch for {dataset_key}: "
            f"{actual_lxe} != {expected_lxe}"
        )
    print(
        f"[C/{dataset_key}] lxe_ids_full Macro-F1 verified: {actual_lxe:.4f}; "
        f"f1_gap_winner_vs_lxe={summary_obj['f1_gap_winner_vs_lxe']:+.4f}"
    )

    update_status(status_path, exp_id, "success",
                  output=str(json_path),
                  winner=winner,
                  max_macro_f1=max_f1)
    if dataset_key != "main":
        append_report(summary_obj, csv_path, json_path)
    return summary_obj


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASET_CHOICES, default="main")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    try:
        run(dataset_key=args.dataset, dry_run=args.dry_run, seed=args.seed)
    except Exception as exc:  # noqa: BLE001
        out_dir = config.OUTPUT_TABLE_DIR
        status_path = out_dir / "day16_status.json"
        _, _, exp_id = output_paths(args.dataset)
        update_status(status_path, exp_id, "failed_with_partial_data",
                      error=repr(exc))
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
