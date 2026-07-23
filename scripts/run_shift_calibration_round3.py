#!/usr/bin/env python3
"""可复现的标签偏移校准实验。

默认生成汇总指标与先验估计；通过 ``--save-predictions`` 可额外保存逐样本分数。

用法：
  python scripts/run_shift_calibration_round3.py --dataset unsw
  python scripts/run_shift_calibration_round3.py --dataset ton_iot
  python scripts/run_shift_calibration_round3.py --dataset edge
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config
from calibration import compute_ece, em_prior_estimation, prior_correct_binary
from final_model import load_top_k_star_features

# 将命令行名称映射到项目内部数据集键。
DATASET_MAP = {
    "unsw": "aux",
    "ton_iot": "main",
    "edge": "edge",
}
OUTPUT_KEY_MAP = {
    "aux": "unsw_auxiliary",
    "main": "ton_iot",
    "edge": "edge_iiot",
}


def run(
    dataset_cli: str,
    output_base: Path | None = None,
    save_predictions: bool = False,
) -> None:
    """运行单个数据集的标签偏移校准并保存结果。"""
    dataset_key = DATASET_MAP[dataset_cli]
    out_key = OUTPUT_KEY_MAP[dataset_key]
    out_dir = (output_base or Path("outputs/shift_calibration_round3")) / out_key
    out_dir.mkdir(parents=True, exist_ok=True)

    # 加载冻结模型与预先划分的数据。
    model = joblib.load(config.MODEL_DIR / f"final_lgbm_{dataset_key}.joblib")
    k_star, top_features = load_top_k_star_features(dataset_key)
    val_df = pd.read_csv(config.SPLIT_DIR / f"{dataset_key}_val_calib.csv")
    test_df = pd.read_csv(config.SPLIT_DIR / f"{dataset_key}_test.csv")
    X_calib, y_calib = val_df[top_features], val_df["label"].values
    X_test, y_test = test_df[top_features], test_df["label"].values

    pi_s = float(y_calib.mean())
    pi_t_true = float(y_test.mean())  # 仅供 oracle 诊断，不参与先验估计
    raw_calib = model.predict_proba(X_calib)[:, 1]
    raw_test = model.predict_proba(X_test)[:, 1]

    print(f"[{dataset_cli}] Source prior: {pi_s:.4f}, Target prior (oracle): {pi_t_true:.4f}")

    # EM 仅使用目标域预测分数，不读取测试标签。
    em = em_prior_estimation(raw_test, pi_s=pi_s)
    pi_em = em["estimated_prior"]
    print(f"[{dataset_cli}] EM estimated prior: {pi_em:.6f}")

    # 校准器只在源侧 val_calib 上拟合。
    platt = LogisticRegression().fit(raw_calib.reshape(-1, 1), y_calib)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(
        raw_calib, y_calib,
    )

    # 在冻结测试集上一次性评估全部方法。
    methods = {
        "raw": raw_test,
        "platt": platt.predict_proba(raw_test.reshape(-1, 1))[:, 1],
        "isotonic": iso.transform(raw_test),
        "em_prior_raw": prior_correct_binary(raw_test, pi_s, pi_em),
        "em_prior_platt": prior_correct_binary(
            platt.predict_proba(raw_test.reshape(-1, 1))[:, 1], pi_s, pi_em,
        ),
        "em_prior_isotonic": prior_correct_binary(
            iso.transform(raw_test), pi_s, pi_em,
        ),
        "oracle_prior_raw": prior_correct_binary(raw_test, pi_s, pi_t_true),
    }

    results = []
    predictions = {"sample_id": np.arange(len(y_test)), "y_true": y_test}
    for name, cal_scores in methods.items():
        cal_scores = np.clip(cal_scores, 0.0, 1.0)
        predictions[f"{name}_score"] = cal_scores
        y_pred = (cal_scores >= 0.5).astype(int)
        predictions[f"{name}_pred"] = y_pred
        ece = compute_ece(y_test, cal_scores)
        brier = float(brier_score_loss(y_test, cal_scores))
        f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        fpr = float(np.sum((y_test == 0) & (y_pred == 1)) / max(np.sum(y_test == 0), 1))
        results.append({
            "dataset": dataset_key, "method": name,
            "estimated_prior": pi_em if "em" in name else (pi_t_true if "oracle" in name else None),
            "source_prior": pi_s,
            "ECE": round(ece, 6), "Brier": round(brier, 6),
            "Macro_F1": round(f1, 6), "FPR": round(fpr, 6),
            "uses_test_labels_for_prior": name.startswith("oracle"),
        })

    # 默认只保存小型汇总文件，逐样本分数需显式开启。
    pd.DataFrame(results).to_csv(out_dir / "calibration_results.csv", index=False, float_format="%.6f")
    if save_predictions:
        pd.DataFrame(predictions).to_csv(
            out_dir / "prediction_scores.csv", index=False, float_format="%.6f",
        )

    with open(out_dir / "prior_estimates.json", "w") as f:
        json.dump({
            "source_prior": pi_s, "em_estimate": pi_em,
            "true_prior_oracle_diagnostic_only": pi_t_true,
            "em_converged": em["converged"], "em_iterations": em["n_iterations"],
        }, f, indent=2)

    print(f"[{dataset_cli}] Saved to {out_dir}")
    print(pd.DataFrame(results)[["method", "ECE", "Brier", "Macro_F1", "FPR"]].to_string(index=False))
    print()


def main():
    parser = argparse.ArgumentParser(description="可复现的标签偏移校准实验")
    parser.add_argument("--dataset", default="unsw",
                        choices=["unsw", "ton_iot", "edge"],
                        help="数据集：unsw、ton_iot 或 edge")
    parser.add_argument("--output-base", type=Path, default=None,
                        help="输出根目录（默认：outputs/shift_calibration_round3）")
    parser.add_argument("--save-predictions", action="store_true",
                        help="除汇总文件外，另存逐样本预测分数")
    args = parser.parse_args()
    run(args.dataset, args.output_base, args.save_predictions)


if __name__ == "__main__":
    main()
