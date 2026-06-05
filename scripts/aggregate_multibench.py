"""One-off aggregation script for Day 13b multibench table generation.

Reads existing JSON outputs for main/aux/edge and produces:
- Table 4: Multi-Benchmark Detection Performance Summary
- Table 6: Trustworthiness + Lightweight Analysis
- Table 8: Selected Features per Dataset (ranked by Final LGBM SHAP)
"""

import json
import sys
from pathlib import Path

import pandas as pd

OUTPUT_DIR = Path("outputs/tables")
SPLIT_DIR = Path("data/splits")

DATASETS = {
    "main": "TON-IoT",
    "aux": "UNSW-NB15",
    "edge": "Edge-IIoTset",
}
ROLES = {
    "main": "primary experimental IoT dataset",
    "aux": "auxiliary general NIDS benchmark",
    "edge": "secondary IoT/IIoT validation dataset",
}


def load_all_for(dk: str) -> dict:
    """Load all relevant JSON outputs for one dataset."""
    def _read(suffix):
        return json.loads((OUTPUT_DIR / f"{dk}_{suffix}").read_text())

    return {
        "final": _read("final_evaluation.json"),
        "calib": _read("calibration_evaluation.json"),
        "stab": _read("shap_ranking_stability.json"),
        "topk": _read("topk_selection_full.json"),
        "meta": json.loads(
            (SPLIT_DIR / f"{dk}_preprocess_metadata.json").read_text()
        ),
        "mi": _read("mi_filtering_result.json"),
        "rd": _read("redundancy_summary.json"),
        "shap_global": _read("shap_global_explanation.json"),
    }


def build_table4() -> pd.DataFrame:
    rows = []
    for dk, name in DATASETS.items():
        d = load_all_for(dk)
        original = len(d["meta"].get(
            "feature_columns",
            d["meta"].get("model_input_features", []),
        ) or [])
        r_star = d["rd"]["r_star"]
        k_star = d["topk"]["k_star"]
        tm = d["final"]["test_metrics"]
        cal = d["calib"]["test_metrics"]
        lat = d["final"]["latency_val_select"]

        rows.append({
            "Dataset": name,
            "Role": ROLES[dk],
            "Original_features": original,
            "m_star": d["mi"]["m_star"],
            "r_star": r_star,
            "k_star": k_star,
            "Test_Macro_F1": tm["macro_f1"],
            "Test_Recall_attack": tm["recall_attack"],
            "Test_PR_AUC": tm.get("pr_auc"),
            "Test_ROC_AUC": tm.get("roc_auc"),
            "Test_MCC": tm["mcc"],
            "ECE_before": cal["ece_before"],
            "ECE_after": cal["ece_after"],
            "Brier_before": cal["brier_before"],
            "Brier_after": cal["brier_after"],
            "Latency_ms_mean": lat["mean_ms"],
            "Latency_ms_std": lat["std_ms"],
            "Model_size_MB": d["final"]["model_size_mb"],
            "Feature_reduction_ratio": round(
                (original - k_star) / max(original, 1), 4
            ),
        })
    df = pd.DataFrame(rows)
    df.to_csv(
        OUTPUT_DIR / "table4_multibench_summary.csv",
        index=False, float_format="%.6f",
    )
    return df


def build_table6() -> pd.DataFrame:
    rows = []
    for dk, name in DATASETS.items():
        d = load_all_for(dk)
        cal = d["calib"]["test_metrics"]
        stab = d["stab"]
        lat = d["final"]["latency_val_select"]
        original = len(d["meta"].get(
            "feature_columns",
            d["meta"].get("model_input_features", []),
        ) or [])
        k_star = d["topk"]["k_star"]

        rows.append({
            "Dataset": name,
            "ECE_before": cal["ece_before"],
            "ECE_after": cal["ece_after"],
            "Brier_before": cal["brier_before"],
            "Brier_after": cal["brier_after"],
            "Calibration_method": d["calib"]["method"],
            "SHAP_rho_mean": stab["rho_mean"],
            "SHAP_rho_min": stab["rho_min"],
            "SHAP_rho_max": stab["rho_max"],
            "Latency_ms_mean": lat["mean_ms"],
            "Latency_ms_std": lat["std_ms"],
            "Model_size_MB": d["final"]["model_size_mb"],
            "Feature_reduction_ratio": round(
                (original - k_star) / max(original, 1), 4
            ),
        })
    df = pd.DataFrame(rows)
    df.to_csv(
        OUTPUT_DIR / "table6_trustworthiness_lightweight.csv",
        index=False, float_format="%.6f",
    )
    return df


def build_table8() -> pd.DataFrame:
    cols = {}
    for dk, name in DATASETS.items():
        d = load_all_for(dk)
        feats = d["topk"]["selected_features_at_k_star"]
        shap_scores = d["shap_global"]["mean_abs_shap"]
        ranked = sorted(feats, key=lambda f: -shap_scores.get(f, 0.0))
        cols[name] = [
            (i + 1, f, shap_scores.get(f, 0.0))
            for i, f in enumerate(ranked)
        ]

    max_k = max(len(v) for v in cols.values())
    rows = []
    for r in range(max_k):
        row = {"Rank": r + 1}
        for name, lst in cols.items():
            if r < len(lst):
                _, feat, score = lst[r]
                row[f"{name}_feature"] = feat
                row[f"{name}_mean_abs_shap"] = round(score, 6)
            else:
                row[f"{name}_feature"] = ""
                row[f"{name}_mean_abs_shap"] = None
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(
        OUTPUT_DIR / "table8_selected_features_per_dataset.csv",
        index=False, float_format="%.6f",
    )
    return df


if __name__ == "__main__":
    print("Table 4: Multi-Benchmark Detection Performance")
    print("=" * 70)
    t4 = build_table4()
    print(t4.to_string(index=False, max_colwidth=30))

    print("\n\nTable 6: Trustworthiness + Lightweight Analysis")
    print("=" * 70)
    t6 = build_table6()
    print(t6.to_string(index=False, max_colwidth=25))

    print("\n\nTable 8: Selected Features per Dataset")
    print("=" * 70)
    t8 = build_table8()
    print(t8.to_string(index=False, max_colwidth=30))
