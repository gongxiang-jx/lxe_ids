"""Paired McNemar test: LXE-IDS (top-k*) vs LightGBM-full on TON-IoT held-out test.

Re-trains both models under the standard Final-LightGBM protocol because no
serialized .joblib artifacts are retained in outputs/models/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import config
from evaluate import compute_detection_metrics
from final_model import train_final_lightgbm

RANDOM_STATE = 42
EVAL_JSON = config.OUTPUT_TABLE_DIR / "main_final_evaluation.json"
OUT_JSON = config.OUTPUT_TABLE_DIR / "mcnemar_lxe_vs_full.json"


def _macro_f1(y_true: pd.Series, y_pred: np.ndarray) -> float:
    return float(compute_detection_metrics(y_true, y_pred)["macro_f1"])


def _discordant_counts(
    y_true: np.ndarray, y_pred_lxe: np.ndarray, y_pred_full: np.ndarray
) -> dict[str, int]:
    lxe_ok = y_pred_lxe == y_true
    full_ok = y_pred_full == y_true
    b = int(np.sum(lxe_ok & ~full_ok))   # only LXE correct
    c = int(np.sum(~lxe_ok & full_ok))   # only full correct
    a = int(np.sum(lxe_ok & full_ok))    # both correct
    d = int(np.sum(~lxe_ok & ~full_ok))  # both wrong
    return {"both_correct": a, "only_lxe_correct": b, "only_full_correct": c, "both_wrong": d}


def _mcnemar_test(b: int, c: int) -> tuple[float, float, str]:
    """Return (statistic, p_value, method)."""
    n_discordant = b + c
    if n_discordant == 0:
        return 0.0, 1.0, "degenerate (no discordant pairs)"

    try:
        from statsmodels.stats.contingency_tables import mcnemar

        result = mcnemar([[0, b], [c, 0]], exact=True, correction=True)
        stat = float(result.statistic) if result.statistic is not None else float("nan")
        p = float(result.pvalue)
        return stat, p, "statsmodels.stats.contingency_tables.mcnemar (exact)"
    except ImportError:
        from scipy.stats import binomtest

        # Two-sided exact binomial on discordant pairs (McNemar equivalent).
        bt = binomtest(b, n=n_discordant, p=0.5, alternative="two-sided")
        stat = float((b - c) ** 2 / n_discordant) if n_discordant else 0.0
        return stat, float(bt.pvalue), "scipy.stats.binomtest (two-sided, exact)"


def main() -> int:
    eval_data = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
    selected_features = list(eval_data["selected_features"])
    canonical_lxe_f1 = float(eval_data["test_metrics"]["macro_f1"])

    train_df = pd.read_csv(config.SPLIT_DIR / "main_train.csv")
    test_df = pd.read_csv(config.SPLIT_DIR / "main_test.csv")

    label_col = config.LABEL_COL
    y_train = train_df[label_col].astype(int)
    y_test = test_df[label_col].astype(int)

    all_features = [c for c in train_df.columns if c != label_col]

    print("Training LXE-IDS (top-k*) ...")
    model_lxe, summary_lxe = train_final_lightgbm(
        train_df[selected_features], y_train, random_state=RANDOM_STATE
    )
    print("Training LightGBM-full ...")
    model_full, summary_full = train_final_lightgbm(
        train_df[all_features], y_train, random_state=RANDOM_STATE
    )

    y_pred_lxe = model_lxe.predict(test_df[selected_features])
    y_pred_full = model_full.predict(test_df[all_features])

    f1_lxe = round(_macro_f1(y_test, y_pred_lxe), 4)
    f1_full = round(_macro_f1(y_test, y_pred_full), 4)

    counts = _discordant_counts(
        y_test.to_numpy(), np.asarray(y_pred_lxe), np.asarray(y_pred_full)
    )
    b = counts["only_lxe_correct"]
    c = counts["only_full_correct"]
    stat, p_value, method = _mcnemar_test(b, c)

    out = {
        "dataset_key": "main",
        "comparison": "LXE-IDS (top-k*) vs LightGBM-full",
        "random_state": RANDOM_STATE,
        "n_test_samples": int(len(test_df)),
        "selected_features": selected_features,
        "n_features_lxe": len(selected_features),
        "n_features_full": len(all_features),
        "canonical_lxe_macro_f1_from_main_final_evaluation": round(canonical_lxe_f1, 4),
        "reproduced_macro_f1": {
            "lxe_ids": f1_lxe,
            "lightgbm_full": f1_full,
            "gap_lxe_minus_full": round(f1_lxe - f1_full, 4),
        },
        "mcnemar_contingency": counts,
        "mcnemar": {
            "b_only_lxe_correct": b,
            "c_only_full_correct": c,
            "statistic": round(stat, 6) if stat == stat else None,
            "p_value": round(p_value, 6),
            "method": method,
            "alpha": 0.05,
            "significant_at_0_05": bool(p_value < 0.05),
        },
        "training_summary": {
            "lxe_ids": summary_lxe,
            "lightgbm_full": summary_full,
        },
    }

    config.OUTPUT_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"LXE-IDS reproduced Macro-F1: {f1_lxe:.4f} (canonical: {canonical_lxe_f1:.4f})")
    print(f"LightGBM-full Macro-F1:      {f1_full:.4f}")
    print(f"McNemar b (only LXE correct):  {b}")
    print(f"McNemar c (only full correct): {c}")
    print(f"statistic: {stat:.6f}")
    print(f"p-value:   {p_value:.6f}")
    print(f"method:    {method}")
    print(f"Saved: {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
