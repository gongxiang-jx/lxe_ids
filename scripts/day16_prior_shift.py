"""Day 16 Experiment D: Prior-Shift FPR/Precision Analysis (TON-IoT, calibrated).

Loads the existing fixed Final LightGBM model + isotonic calibrator, runs
predict_proba ONCE on the test split, then re-samples test rows under five
deployment attack rates {0.01, 0.05, 0.10, 0.50, 0.78} with five seeds each
to characterize how precision and FPR change as the class prior shifts.

The model is NEVER retrained. This experiment is a deployment-prior
sensitivity analysis.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import config
from day16_common import update_status, write_json
from final_model import load_top_k_star_features
import calibration as _calibration_mod

# The calibrator joblib was saved when ``calibration.py`` was executed as
# ``__main__``; expose its custom classes on ``__main__`` so unpickling works.
_main_mod = sys.modules.get("__main__")
for _cls_name in ("IsotonicCalibrator", "PlattCalibrator"):
    if _main_mod is not None and not hasattr(_main_mod, _cls_name):
        setattr(_main_mod, _cls_name, getattr(_calibration_mod, _cls_name))


DATASET = "main"
EXP_ID = "prior_shift"
ATTACK_RATES = [0.01, 0.05, 0.10, 0.50, 0.78]
SEEDS = [42, 123, 456, 789, 2024]
N_SAMPLES = 5000
THRESHOLD = 0.5


def resample_at_rate(
    proba: np.ndarray,
    y: np.ndarray,
    attack_rate: float,
    n_samples: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample indices to produce a binary-balanced test slice at attack_rate.

    Sampling is with replacement for the minority class if its supply is
    insufficient (1% attack rate of 5000 = 50 attacks, plenty available;
    50% rate of 5000 = 2500 each, still within test set; 78% rate uses
    most of the attack pool).
    """
    rng = np.random.default_rng(seed)
    n_attack = int(round(n_samples * attack_rate))
    n_normal = n_samples - n_attack

    attack_idx = np.where(y == 1)[0]
    normal_idx = np.where(y == 0)[0]
    # Sample without replacement when supply allows; otherwise with replacement.
    replace_a = n_attack > len(attack_idx)
    replace_n = n_normal > len(normal_idx)
    sel_a = rng.choice(attack_idx, size=n_attack, replace=replace_a)
    sel_n = rng.choice(normal_idx, size=n_normal, replace=replace_n)
    sel = np.concatenate([sel_a, sel_n])
    rng.shuffle(sel)
    return proba[sel], y[sel]


def metrics_at_threshold(
    y_true: np.ndarray, proba: np.ndarray, thr: float,
) -> dict:
    y_pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else float("nan")
    precision = (
        precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    )
    recall = (
        recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    )
    ppv_normal = tn / (tn + fn) if (tn + fn) > 0 else float("nan")
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_attack": float(precision),
        "recall_attack": float(recall),
        "fpr": float(fpr),
        "ppv_normal": float(ppv_normal),
        "support_normal": int(tn + fp),
        "support_attack": int(fn + tp),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def run(dry_run: bool = False) -> dict:
    out_dir = config.OUTPUT_TABLE_DIR
    status_path = out_dir / "day16_status.json"

    # Load fixed Final LightGBM model
    final_model_path = config.MODEL_DIR / f"final_lgbm_{DATASET}.joblib"
    calibrator_path = config.MODEL_DIR / f"calibrator_{DATASET}_isotonic.joblib"
    print(f"[D] Loading final model: {final_model_path}")
    print(f"[D] Loading calibrator: {calibrator_path}")
    if dry_run:
        return {
            "plan": "prior_shift",
            "attack_rates": ATTACK_RATES,
            "seeds": SEEDS,
            "n_samples": N_SAMPLES,
            "threshold": THRESHOLD,
        }
    final_model = joblib.load(final_model_path)
    calibrator = joblib.load(calibrator_path)

    # Load top-k* features and test split
    k_star, top_features = load_top_k_star_features(DATASET)
    test_df = pd.read_csv(config.SPLIT_DIR / f"{DATASET}_test.csv")
    X_test = test_df[top_features]
    y_test = test_df[config.LABEL_COL].astype(int).values

    # Test set predict_proba ONCE
    raw = final_model.predict_proba(X_test)[:, 1]
    calibrated = calibrator.predict_proba(raw)
    print(f"[D] Test set: {len(y_test)} rows, "
          f"native attack rate={y_test.mean():.4f}")
    print(f"[D] Predict_proba called once; using calibrated probabilities.")

    # Loop attack_rates x seeds
    results = {}
    for ar in ATTACK_RATES:
        per_seed = []
        for seed in SEEDS:
            sel_proba, sel_y = resample_at_rate(
                calibrated, y_test, ar, N_SAMPLES, seed,
            )
            m = metrics_at_threshold(sel_y, sel_proba, THRESHOLD)
            per_seed.append({"seed": seed, **m})
        # Aggregate
        agg = {}
        for k in ["accuracy", "precision_attack", "recall_attack",
                  "fpr", "ppv_normal", "support_normal", "support_attack"]:
            vals = [r[k] for r in per_seed]
            arr = np.asarray(vals, dtype=float)
            agg[f"{k}_mean"] = round(float(np.nanmean(arr)), 6)
            agg[f"{k}_std"] = round(float(np.nanstd(arr)), 6)
        results[f"{ar:.2f}"] = {
            "attack_rate": ar,
            "n_samples": N_SAMPLES,
            "n_seeds": len(SEEDS),
            **agg,
            "per_seed": per_seed,
        }
        print(f"[D] attack_rate={ar:.2f}: "
              f"precision={agg['precision_attack_mean']:.4f}+/-"
              f"{agg['precision_attack_std']:.4f}, "
              f"FPR={agg['fpr_mean']:.4f}+/-{agg['fpr_std']:.4f}")

    out_obj = {
        "ablation": "prior_shift",
        "dataset": DATASET,
        "model_path": str(final_model_path),
        "calibrator_path": str(calibrator_path),
        "selected_features": top_features,
        "thresholds": [THRESHOLD],
        "attack_rates": ATTACK_RATES,
        "resample_seeds": SEEDS,
        "n_samples_per_resample": N_SAMPLES,
        "calibrated": True,
        "test_predict_proba_calls": 1,
        "results": results,
    }
    out_path = out_dir / "day16_prior_shift.json"
    write_json(out_path, out_obj)
    print(f"[D] Saved {out_path}")
    update_status(status_path, EXP_ID, "success", output=str(out_path))
    return out_obj


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        run(dry_run=args.dry_run)
    except Exception as exc:  # noqa: BLE001
        out_dir = config.OUTPUT_TABLE_DIR
        status_path = out_dir / "day16_status.json"
        update_status(status_path, EXP_ID, "failed_with_partial_data",
                      error=repr(exc))
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
