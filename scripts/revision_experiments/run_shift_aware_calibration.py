"""在 UNSW-NB15 上评估先验保护与先验修正概率校准。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import config
from calibration import (
    compute_ece,
    fit_final_calibrator,
    prior_correct_binary,
    select_calibration_shift_aware,
)
from final_model import load_top_k_star_features
from revision_experiments.revision_paths import (
    REVISION_JSON,
    REVISION_TABLES,
    ensure_revision_dirs,
)

DATASET = "aux"
PRIOR_SHIFT_THRESHOLD = 0.10


def _macro_f1(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> float:
    return float(f1_score(y, (p >= thr).astype(int), average="macro", zero_division=0))


def main() -> int:
    ensure_revision_dirs()
    model = joblib.load(config.MODEL_DIR / f"final_lgbm_{DATASET}.joblib")
    _, feats = load_top_k_star_features(DATASET)
    val_calib = pd.read_csv(config.SPLIT_DIR / f"{DATASET}_val_calib.csv")
    val_select = pd.read_csv(config.SPLIT_DIR / f"{DATASET}_val_select.csv")
    test = pd.read_csv(config.SPLIT_DIR / f"{DATASET}_test.csv")
    y_cal = val_calib["label"].values.astype(int)
    y_test = test["label"].values.astype(int)
    raw_cal = model.predict_proba(val_calib[feats])[:, 1]
    raw_test = model.predict_proba(test[feats])[:, 1]

    pi_calib = float(y_cal.mean())
    pi_monitor = float(val_select["label"].mean())
    pi_test = float(y_test.mean())

    # val_select 与 val_calib 的先验相同，因此使用训练集先验作为部署代理。
    train_df = pd.read_csv(config.SPLIT_DIR / f"{DATASET}_train.csv")
    pi_train = float(train_df["label"].mean())
    shift_sel = select_calibration_shift_aware(
        raw_cal, y_cal, pi_calib, pi_monitor, PRIOR_SHIFT_THRESHOLD,
        pi_deploy_est=pi_train,
    )
    shift_sel_oracle = select_calibration_shift_aware(
        raw_cal, y_cal, pi_calib, pi_monitor, PRIOR_SHIFT_THRESHOLD,
        pi_deploy_est=pi_test,
    )
    iso = fit_final_calibrator("isotonic", raw_cal, y_cal)
    plat = fit_final_calibrator("platt", raw_cal, y_cal)
    iso_test = iso.predict_proba(raw_test)
    plat_test = plat.predict_proba(raw_test)
    raw_pc_test = prior_correct_binary(raw_test, pi_calib, pi_test)
    iso_pc_test = prior_correct_binary(iso_test, pi_calib, pi_test)

    methods = {
        "raw": raw_test,
        "platt": plat_test,
        "isotonic_protocol": iso_test,
        "oracle_prior_raw": raw_pc_test,
        "oracle_prior_isotonic": iso_pc_test,
        "shift_aware_deploy_train_prior": (
            raw_test if shift_sel["deploy_method"] == "raw" else iso_test
        ),
        "oracle_shift_aware_diagnostic": (
            raw_test if shift_sel_oracle["deploy_method"] == "raw" else iso_test
        ),
    }
    rows = []
    for name, proba in methods.items():
        rows.append({
            "method": name,
            "test_ece": compute_ece(y_test, proba),
            "test_brier": float(brier_score_loss(y_test, proba)),
            "test_macro_f1": _macro_f1(y_test, proba),
        })

    summary = {
        "pi_calib": pi_calib,
        "pi_monitor_val_select": pi_monitor,
        "pi_test": pi_test,
        "prior_shift_pp_monitor": abs(pi_monitor - pi_calib),
        "prior_shift_pp_test": abs(pi_test - pi_calib),
        "pi_train": pi_train,
        "shift_aware_selection_train_prior": shift_sel,
        "shift_aware_selection_oracle_diagnostic": shift_sel_oracle,
        "rows": rows,
        "best_test_ece_method": min(rows, key=lambda r: r["test_ece"])["method"],
    }

    df = pd.DataFrame(rows)
    csv_path = REVISION_TABLES / "shift_aware_calibration.csv"
    json_path = REVISION_JSON / "shift_aware_calibration.json"
    df.to_csv(csv_path, index=False, float_format="%.6f")
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(df.to_string(index=False))
    print(f"Shift-aware (train prior): {shift_sel['deploy_method']}")
    print(f"Shift-aware (oracle diagnostic): {shift_sel_oracle['deploy_method']}")
    print(f"Best test ECE: {summary['best_test_ece_method']}")
    print(f"Wrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
