"""Tau sensitivity analysis for LXE-IDS feature redundancy filtering.

This script computes Stage 1 m*, Stage 2 r*, and validation-only Stage 3 k*
for tau in {0.85, 0.90, 0.95} on main, aux, and edge datasets.

It intentionally does not call feature_selection.run_feature_selection()
because that function writes the canonical tau=0.90 artifacts. This script
only writes tau_sensitivity_* artifacts.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import config
from day16_common import update_status, write_json
from feature_selection import (
    adaptive_mi_filter,
    load_and_validate_registry,
    redundancy_sensitivity_sweep,
)
from shap_ranking import compute_shap_ranking, train_preliminary_lightgbm
from topk_selection import (
    K_CANDIDATES,
    compute_score_curve,
    evaluate_topk,
    train_topk_lgbm,
)


DATASETS = ("main", "aux", "edge")
TAU_VALUES = (0.85, 0.90, 0.95)
ALPHA = 0.6
RANDOM_STATE = 42
OUT_JSON = config.OUTPUT_TABLE_DIR / "tau_sensitivity_multibench.json"
OUT_CSV = config.OUTPUT_TABLE_DIR / "tau_sensitivity_multibench.csv"
REPORT_PATH = ROOT / "outputs" / "reports" / "tau_sensitivity_report.md"
STATUS_PATH = config.OUTPUT_TABLE_DIR / "day16_status.json"

def load_frames(dataset_key: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df = pd.read_csv(
        config.SPLIT_DIR / f"{dataset_key}_train.csv",
        low_memory=False,
    )
    val_df = pd.read_csv(
        config.SPLIT_DIR / f"{dataset_key}_val_select.csv",
        low_memory=False,
    )
    return train_df, val_df


def coerce_features_for_lightgbm(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    registry: list[dict],
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Make split features legal LightGBM inputs using train-only transforms."""
    Xtr = X_train.copy()
    Xva = X_val.copy()
    type_lookup = {entry["feature"]: entry["final_type"] for entry in registry}
    numeric_coercions: dict[str, dict[str, int | float]] = {}
    categorical_cols: list[str] = []

    for col in Xtr.columns:
        if type_lookup.get(col) == "categorical":
            if Xtr[col].dtype == object or Xva[col].dtype == object:
                categorical_cols.append(col)
            continue

        train_num = pd.to_numeric(Xtr[col], errors="coerce")
        val_num = pd.to_numeric(Xva[col], errors="coerce")
        train_bad = int(train_num.isna().sum())
        val_bad = int(val_num.isna().sum())
        median = float(train_num.dropna().median()) if train_num.notna().any() else 0.0
        Xtr[col] = train_num.fillna(median)
        Xva[col] = val_num.fillna(median)
        if train_bad or val_bad:
            numeric_coercions[col] = {
                "train_non_numeric_or_missing": train_bad,
                "val_select_non_numeric_or_missing": val_bad,
                "train_median_fill": median,
            }

    if categorical_cols:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        train_cat = Xtr[categorical_cols].astype("object").where(
            Xtr[categorical_cols].notna(), other="__MISSING__"
        ).astype(str)
        val_cat = Xva[categorical_cols].astype("object").where(
            Xva[categorical_cols].notna(), other="__MISSING__"
        ).astype(str)
        enc.fit(train_cat)
        Xtr[categorical_cols] = enc.transform(train_cat)
        Xva[categorical_cols] = enc.transform(val_cat)

    return Xtr, Xva, {
        "numeric_coercions": numeric_coercions,
        "categorical_object_encoded": categorical_cols,
    }


def prepare_feature_selection_frame(
    X_train: pd.DataFrame,
    registry: list[dict],
) -> tuple[pd.DataFrame, dict]:
    """Prepare Stage 1/2 input so registry types are visible to metric code."""
    Xfs = X_train.copy()
    numeric_coercions: dict[str, dict[str, int | float]] = {}
    categorical_cast: list[str] = []

    for entry in registry:
        col = entry["feature"]
        if col not in Xfs.columns:
            continue
        if entry["final_type"] == "categorical":
            Xfs[col] = Xfs[col].astype("object").where(
                Xfs[col].notna(), other="__MISSING__"
            ).astype(str)
            categorical_cast.append(col)
            continue

        numeric = pd.to_numeric(Xfs[col], errors="coerce")
        bad = int(numeric.isna().sum())
        median = float(numeric.dropna().median()) if numeric.notna().any() else 0.0
        Xfs[col] = numeric.fillna(median)
        if bad:
            numeric_coercions[col] = {
                "train_non_numeric_or_missing": bad,
                "train_median_fill": median,
            }

    return Xfs, {
        "numeric_coercions": numeric_coercions,
        "categorical_cast_to_string": categorical_cast,
    }


def effective_k_values(r_star: int) -> list[int]:
    k_eff = [k for k in K_CANDIDATES if k <= r_star]
    if r_star not in k_eff:
        k_eff = sorted(set(k_eff + [r_star]))
    return k_eff


def select_k_star_for_tau(
    dataset_key: str,
    tau_str: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    kept_features: list[str],
    alpha: float,
    random_state: int,
) -> dict:
    t0 = time.perf_counter()
    X_train_r = X_train[kept_features]
    prelim_model, prelim_summary = train_preliminary_lightgbm(
        X_train_r,
        y_train,
        random_state=random_state,
    )
    ranking = compute_shap_ranking(prelim_model, X_train_r)
    ranked_features = ranking["ranked_features"]
    r_star = len(ranked_features)
    k_eff = effective_k_values(r_star)

    per_k_results: list[dict] = []
    f1_values: list[float] = []
    latency_values: list[float] = []
    for k in k_eff:
        top_features = ranked_features[:k]
        model = train_topk_lgbm(
            X_train[top_features],
            y_train,
            prelim_summary["best_params"],
            random_state=random_state,
        )
        eval_result = evaluate_topk(model, X_val[top_features], y_val)
        f1_values.append(float(eval_result["val_select_macro_f1"]))
        latency_values.append(float(eval_result["latency_mean_ms"]))
        per_k_results.append({
            "k": k,
            "features": top_features,
            "val_select_macro_f1": round(
                float(eval_result["val_select_macro_f1"]), 6
            ),
            "latency_mean_ms": round(float(eval_result["latency_mean_ms"]), 6),
            "latency_std_ms": round(float(eval_result["latency_std_ms"]), 6),
        })
        print(
            f"[tau/{dataset_key}/{tau_str}] k={k}: "
            f"val_F1={eval_result['val_select_macro_f1']:.4f}, "
            f"latency={eval_result['latency_mean_ms']:.3f} ms"
        )

    score = compute_score_curve(
        [row["k"] for row in per_k_results],
        f1_values,
        latency_values,
        alpha=alpha,
    )
    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "k_star": int(score["k_star"]),
        "k_eff": k_eff,
        "score_mode": score["score_mode"],
        "ranked_features": ranked_features,
        "selected_features_at_k_star": ranked_features[: int(score["k_star"])],
        "preliminary_best_params": prelim_summary["best_params"],
        "per_k_results": per_k_results,
        "score_default": score,
        "stage3_elapsed_sec": elapsed,
    }


def run_dataset(
    dataset_key: str,
    alpha: float,
    random_state: int,
    tau_values: tuple[float, ...] = TAU_VALUES,
) -> dict:
    print(f"\n[tau] Dataset: {dataset_key}")
    train_df, val_df = load_frames(dataset_key)
    label_col = config.LABEL_COL
    X_train = train_df.drop(columns=[label_col])
    y_train = train_df[label_col].astype(int)
    X_val = val_df.drop(columns=[label_col])
    y_val = val_df[label_col].astype(int)

    meta_path = config.SPLIT_DIR / f"{dataset_key}_preprocess_metadata.json"
    registry, _type_lookup = load_and_validate_registry(meta_path, X_train)
    X_train_fs, fs_input_prep = prepare_feature_selection_frame(X_train, registry)
    X_train, X_val, input_prep = coerce_features_for_lightgbm(
        X_train, X_val, registry
    )
    if (
        fs_input_prep["numeric_coercions"]
        or input_prep["numeric_coercions"]
        or input_prep["categorical_object_encoded"]
    ):
        print(
            f"[tau/{dataset_key}] Input preparation: "
            f"stage12={fs_input_prep}, stage3={input_prep}"
        )

    stage1 = adaptive_mi_filter(
        X_train_fs,
        y_train,
        registry,
        random_state=random_state,
    )
    m_star = int(stage1["m_star"])
    print(f"[tau/{dataset_key}] Stage 1 m*={m_star}")

    sweep = redundancy_sensitivity_sweep(
        X_train_fs,
        stage1["selected_features"],
        registry,
        stage1["mi_scores"],
        tau_list=list(tau_values),
    )

    per_tau: dict[str, dict] = {}
    for tau_str, stage2 in sweep.items():
        kept_features = stage2["kept_features"]
        print(
            f"[tau/{dataset_key}/{tau_str}] Stage 2 r*={stage2['r_star']} "
            f"features={kept_features}"
        )
        stage3 = select_k_star_for_tau(
            dataset_key,
            tau_str,
            X_train,
            y_train,
            X_val,
            y_val,
            kept_features,
            alpha,
            random_state,
        )
        per_tau[tau_str] = {
            "r_star": int(stage2["r_star"]),
            "k_star": int(stage3["k_star"]),
            "k_eff": stage3["k_eff"],
            "kept_features": kept_features,
            "score_mode": stage3["score_mode"],
            "ranked_features": stage3["ranked_features"],
            "selected_features_at_k_star": stage3["selected_features_at_k_star"],
            "preliminary_best_params": stage3["preliminary_best_params"],
            "per_k_results": stage3["per_k_results"],
            "score_default": stage3["score_default"],
            "stage2_elapsed_sec": stage2.get("elapsed_seconds"),
            "stage3_elapsed_sec": stage3["stage3_elapsed_sec"],
        }
        print(
            f"[tau/{dataset_key}/{tau_str}] r*={stage2['r_star']}, "
            f"k*={stage3['k_star']}, mode={stage3['score_mode']}"
        )

    return {
        "m_star": m_star,
        "mi_threshold": round(float(stage1["threshold"]), 6),
        "input_preparation": {
            "stage12": fs_input_prep,
            "stage3": input_prep,
        },
        "per_tau": per_tau,
    }


def regression_check(datasets: dict) -> dict:
    checks: dict[str, dict] = {}
    for dataset_key, expected_r, expected_k in [
        ("main", 10, 10),
        ("aux", 15, 10),
        ("edge", 7, 7),
    ]:
        if dataset_key not in datasets:
            continue
        observed = datasets[dataset_key]["per_tau"].get("0.9")
        if observed is None:
            continue
        try:
            red_summary = json.loads(
                (config.OUTPUT_TABLE_DIR / f"{dataset_key}_redundancy_summary.json")
                .read_text(encoding="utf-8")
            )
            topk_summary = json.loads(
                (config.OUTPUT_TABLE_DIR / f"{dataset_key}_topk_selection_full.json")
                .read_text(encoding="utf-8")
            )
            artifact_r = int(red_summary["r_star"])
            artifact_k = int(topk_summary["k_star"])
        except Exception as exc:  # noqa: BLE001
            checks[dataset_key] = {
                "tau": 0.90,
                "status": "artifact_read_failed",
                "error": repr(exc),
                "expected_r_star": expected_r,
                "expected_k_star": expected_k,
                "observed_r_star": int(observed["r_star"]),
                "observed_k_star": int(observed["k_star"]),
            }
            continue

        r_match = int(observed["r_star"]) == artifact_r == expected_r
        k_match = int(observed["k_star"]) == artifact_k == expected_k
        checks[dataset_key] = {
            "tau": 0.90,
            "status": "pass" if r_match and k_match else "mismatch",
            "expected_r_star": expected_r,
            "expected_k_star": expected_k,
            "artifact_r_star": artifact_r,
            "artifact_k_star": artifact_k,
            "observed_r_star": int(observed["r_star"]),
            "observed_k_star": int(observed["k_star"]),
            "r_star_match": r_match,
            "k_star_match": k_match,
        }
    return checks


def load_existing_output() -> dict:
    if not OUT_JSON.exists():
        return {
            "datasets": {},
            "random_state": RANDOM_STATE,
            "alpha": ALPHA,
            "tau_values": list(TAU_VALUES),
            "test_split_used": False,
        }
    data = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    data.setdefault("datasets", {})
    return data


def write_outputs(result: dict) -> None:
    result["regression_check"] = regression_check(result["datasets"])
    result["k_star_variation"] = {}
    for dataset_key, ds_result in result["datasets"].items():
        k_values = [
            int(ds_result["per_tau"][str(tau)]["k_star"])
            for tau in TAU_VALUES
            if str(tau) in ds_result["per_tau"]
        ]
        if k_values:
            result["k_star_variation"][dataset_key] = {
                "min_k_star": min(k_values),
                "max_k_star": max(k_values),
                "max_delta": max(k_values) - min(k_values),
                "claim_varies_by_at_most_one": (max(k_values) - min(k_values)) <= 1,
            }

    write_json(OUT_JSON, result)
    rows = []
    for dataset_key, ds_result in result["datasets"].items():
        for tau in TAU_VALUES:
            tau_str = str(tau)
            if tau_str not in ds_result["per_tau"]:
                continue
            row = ds_result["per_tau"][tau_str]
            rows.append({
                "dataset": dataset_key,
                "tau": tau_str,
                "m_star": ds_result["m_star"],
                "r_star": row["r_star"],
                "k_star": row["k_star"],
                "score_mode": row["score_mode"],
                "k_eff": json.dumps(row["k_eff"]),
            })
    pd.DataFrame(
        rows,
        columns=["dataset", "tau", "m_star", "r_star", "k_star", "score_mode", "k_eff"],
    ).to_csv(OUT_CSV, index=False)
    write_report(result)

    all_done = all(ds in result["datasets"] for ds in DATASETS)
    checks = result.get("regression_check", {})
    regression_pass = bool(checks) and all(
        check.get("status") == "pass" for check in checks.values()
    )
    update_status(
        STATUS_PATH,
        "tau_sensitivity",
        "success" if all_done else "partial",
        output=str(OUT_JSON),
        datasets=sorted(result["datasets"].keys()),
        regression_pass=regression_pass,
        k_star_variation=result["k_star_variation"],
    )


def write_report(result: dict) -> None:
    lines = [
        "# Tau Sensitivity Report",
        "",
        "Artifacts:",
        f"- `{OUT_JSON.as_posix()}`",
        f"- `{OUT_CSV.as_posix()}`",
        "",
        "No test split is read or used by this analysis. Stage 1/2 uses train only; k* selection uses val_select only.",
        "",
        (
            "Stage 1/2 input preparation follows the v3.1 registry: registry-categorical "
            "fields are cast to string before redundancy metrics are computed, while "
            "Stage 3 LightGBM uses numeric model-ready splits. This makes categorical "
            "semantics visible to `correlation_ratio`; it also explains any mismatch "
            "against older canonical tau=0.90 artifacts generated from already "
            "OrdinalEncoded split columns."
        ),
        "",
        "| Dataset | tau | m* | r* | k* | score_mode | K_eff |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for dataset_key in DATASETS:
        ds_result = result["datasets"].get(dataset_key)
        if not ds_result:
            continue
        for tau in TAU_VALUES:
            tau_str = str(tau)
            row = ds_result["per_tau"].get(tau_str)
            if not row:
                continue
            lines.append(
                f"| {dataset_key} | {tau_str} | {ds_result['m_star']} | "
                f"{row['r_star']} | {row['k_star']} | {row['score_mode']} | "
                f"{row['k_eff']} |"
            )

    lines.extend(["", "## k* Variation", ""])
    for dataset_key, variation in result.get("k_star_variation", {}).items():
        verdict = (
            "supports the <=1-feature claim"
            if variation["claim_varies_by_at_most_one"]
            else "does NOT support the <=1-feature claim"
        )
        lines.append(
            f"- `{dataset_key}`: k* range {variation['min_k_star']}-"
            f"{variation['max_k_star']} (delta={variation['max_delta']}), {verdict}."
        )

    lines.extend(["", "## tau=0.90 Regression Check", ""])
    for dataset_key, check in result.get("regression_check", {}).items():
        lines.append(
            f"- `{dataset_key}`: {check['status']} "
            f"(observed r*/k*={check.get('observed_r_star')}/"
            f"{check.get('observed_k_star')}, artifact r*/k*="
            f"{check.get('artifact_r_star', 'n/a')}/{check.get('artifact_k_star', 'n/a')})."
        )

    mismatches = [
        dataset_key
        for dataset_key, check in result.get("regression_check", {}).items()
        if check.get("status") != "pass"
    ]
    if mismatches:
        lines.extend([
            "",
            "## Interpretation Warning",
            "",
            (
                "The tau=0.90 regression check is not clean for "
                f"{', '.join(f'`{m}`' for m in mismatches)}. These results are real "
                "outputs of the current registry-aware sensitivity script, but they "
                "should not be silently merged into the paper as if they reproduced "
                "the older canonical artifacts. The previous statement that k* varies "
                "by at most one feature across tau is not supported by this run."
            ),
        ])

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def dry_run(dataset_arg: str, tau_arg: float | None = None) -> None:
    datasets = DATASETS if dataset_arg == "all" else (dataset_arg,)
    tau_values = (tau_arg,) if tau_arg is not None else TAU_VALUES
    print("[tau] Dry run only; no training and no files will be written.")
    print(f"[tau] Datasets: {list(datasets)}")
    print(f"[tau] Tau values: {list(tau_values)}")
    print(f"[tau] Alpha: {ALPHA}, random_state: {RANDOM_STATE}")
    print(f"[tau] Output JSON: {OUT_JSON}")
    print(f"[tau] Output CSV:  {OUT_CSV}")
    print(f"[tau] Report:      {REPORT_PATH}")
    print("[tau] Test split will not be read.")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=["all", *DATASETS],
        default="all",
        help="Dataset to run. Use 'all' for main, aux, and edge.",
    )
    parser.add_argument(
        "--tau",
        type=float,
        choices=list(TAU_VALUES),
        default=None,
        help="Optional single tau to run incrementally.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.dry_run:
        dry_run(args.dataset, args.tau)
        return 0

    datasets = DATASETS if args.dataset == "all" else (args.dataset,)
    tau_values = (args.tau,) if args.tau is not None else TAU_VALUES
    result = load_existing_output()
    result["random_state"] = RANDOM_STATE
    result["alpha"] = ALPHA
    result["tau_values"] = list(TAU_VALUES)
    result["test_split_used"] = False
    result["note"] = (
        "run_feature_selection is not called because it writes canonical "
        "feature-selection artifacts; this script reuses the same low-level "
        "Stage 1/2 functions and writes only tau_sensitivity artifacts."
    )

    try:
        for dataset_key in datasets:
            current_dataset = result["datasets"].get(dataset_key, {})
            new_dataset = run_dataset(
                dataset_key,
                alpha=ALPHA,
                random_state=RANDOM_STATE,
                tau_values=tau_values,
            )
            if current_dataset and set(tau_values) != set(TAU_VALUES):
                current_dataset["m_star"] = new_dataset["m_star"]
                current_dataset["mi_threshold"] = new_dataset["mi_threshold"]
                current_dataset["input_preparation"] = new_dataset["input_preparation"]
                current_dataset.setdefault("per_tau", {})
                current_dataset["per_tau"].update(new_dataset["per_tau"])
                result["datasets"][dataset_key] = current_dataset
            else:
                result["datasets"][dataset_key] = new_dataset
            write_outputs(result)
        print(f"\n[tau] Saved JSON: {OUT_JSON}")
        print(f"[tau] Saved CSV: {OUT_CSV}")
        print(f"[tau] Saved report: {REPORT_PATH}")
        return 0
    except Exception as exc:  # noqa: BLE001
        update_status(
            STATUS_PATH,
            "tau_sensitivity",
            "failed_with_partial_data",
            output=str(OUT_JSON),
            error=repr(exc),
        )
        raise


if __name__ == "__main__":
    raise SystemExit(main())
