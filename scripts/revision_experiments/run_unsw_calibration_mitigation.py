"""在 UNSW-NB15 上评估概率校准与先验偏移缓解策略。

在官方测试集上比较原始概率、Platt 校准和等距回归校准。校准器只在
``val_calib`` 上拟合，并使用 ``val_select`` 作为监控代理来评估偏移感知
部署规则；``val_select`` 不参与校准器拟合。

输出：
  outputs/revision/tables/unsw_calibration_mitigation.csv
  outputs/revision/json/unsw_calibration_mitigation.json
"""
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
    select_calibration_method,
)
from final_model import load_top_k_star_features
from revision_experiments.revision_paths import (
    REVISION_JSON,
    REVISION_TABLES,
    ensure_revision_dirs,
)

DATASET = "aux"


def _macro_f1(y: np.ndarray, proba: np.ndarray, threshold: float = 0.5) -> float:
    pred = (proba >= threshold).astype(int)
    return float(f1_score(y, pred, average="macro", zero_division=0))


def _attack_ratio(y: np.ndarray) -> float:
    return float(np.mean(y))


def _eval_method(
    name: str,
    y: np.ndarray,
    proba: np.ndarray,
) -> dict:
    return {
        "method": name,
        "ece": compute_ece(y, proba),
        "brier": float(brier_score_loss(y, proba)),
        "macro_f1_at_0_5": _macro_f1(y, proba),
        "attack_ratio": _attack_ratio(y),
    }


def main() -> int:
    ensure_revision_dirs()

    model_path = config.MODEL_DIR / f"final_lgbm_{DATASET}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Missing model: {model_path}")

    model = joblib.load(model_path)
    _, features = load_top_k_star_features(DATASET)

    val_calib = pd.read_csv(config.SPLIT_DIR / f"{DATASET}_val_calib.csv")
    val_select = pd.read_csv(config.SPLIT_DIR / f"{DATASET}_val_select.csv")
    test = pd.read_csv(config.SPLIT_DIR / f"{DATASET}_test.csv")

    splits = {
        "val_calib": val_calib,
        "val_select": val_select,
        "test": test,
    }

    X = {k: df[features] for k, df in splits.items()}
    y = {k: df["label"].values.astype(int) for k, df in splits.items()}

    raw = {k: model.predict_proba(X[k])[:, 1] for k in splits}

    selection = select_calibration_method(raw["val_calib"], y["val_calib"])
    protocol_selected = selection["selected_method"]

    calibrated: dict[str, dict[str, np.ndarray]] = {}
    for method in ("platt", "isotonic"):
        cal = fit_final_calibrator(method, raw["val_calib"], y["val_calib"])
        calibrated[method] = {
            k: cal.predict_proba(raw[k]) for k in splits
        }

    rows = []
    for split in ("val_calib", "val_select", "test"):
        rows.append(_eval_method("raw", y[split], raw[split]) | {"split": split})
        for method in ("platt", "isotonic"):
            rows.append(
                _eval_method(method, y[split], calibrated[method][split])
                | {"split": split}
            )

    # 偏移感知部署规则使用 val_select 作为监控代理。
    ece_raw_vs = compute_ece(y["val_select"], raw["val_select"])
    ece_iso_vs = compute_ece(y["val_select"], calibrated["isotonic"]["val_select"])
    ece_plat_vs = compute_ece(y["val_select"], calibrated["platt"]["val_select"])

    if ece_iso_vs > ece_raw_vs and ece_plat_vs > ece_raw_vs:
        deploy_recommended = "raw"
        deploy_reason = (
            "Both calibrators raise ECE on val_select monitoring proxy "
            f"(raw {ece_raw_vs:.4f} < isotonic {ece_iso_vs:.4f}, "
            f"platt {ece_plat_vs:.4f}); revert to raw scores."
        )
    elif ece_iso_vs <= ece_raw_vs:
        deploy_recommended = "isotonic"
        deploy_reason = "Isotonic lowers ECE on val_select monitoring proxy."
    else:
        deploy_recommended = "platt"
        deploy_reason = "Platt lowers ECE on val_select monitoring proxy."

    # 部署建议在 val_select 上冻结；测试集只用于最终报告，不覆盖该建议。
    deploy_recommended_final = deploy_recommended
    deploy_note = deploy_reason

    summary = {
        "dataset_key": DATASET,
        "protocol_selected_calibrator": protocol_selected,
        "oof_ece": {
            m: selection["oof_results"][m]["oof_ece"]
            for m in selection["oof_results"]
        },
        "attack_ratio": {
            k: _attack_ratio(y[k]) for k in splits
        },
        "prior_shift_pp": round(
            (_attack_ratio(y["val_calib"]) - _attack_ratio(y["test"])) * 100, 2
        ),
        "monitoring_proxy": "val_select",
        "deploy_rule": {
            "monitoring_comparison": {
                "raw_ece": ece_raw_vs,
                "isotonic_ece": ece_iso_vs,
                "platt_ece": ece_plat_vs,
            },
            "deploy_recommended": deploy_recommended_final,
            "rationale": deploy_note,
        },
        "test_comparison": {
            "raw": _eval_method("raw", y["test"], raw["test"]),
            "platt": _eval_method("platt", y["test"], calibrated["platt"]["test"]),
            "isotonic": _eval_method(
                "isotonic", y["test"], calibrated["isotonic"]["test"]
            ),
        },
        "rows": rows,
    }

    df = pd.DataFrame(rows)
    csv_path = REVISION_TABLES / "unsw_calibration_mitigation.csv"
    json_path = REVISION_JSON / "unsw_calibration_mitigation.json"
    df.to_csv(csv_path, index=False, float_format="%.6f")
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Wrote {csv_path}")
    print(f"Wrote {json_path}")
    print(f"Protocol selected: {protocol_selected}")
    print(f"Deploy recommended: {deploy_recommended_final}")
    print(f"Test ECE raw={test_ece_raw:.4f} isotonic={test_ece_iso:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
