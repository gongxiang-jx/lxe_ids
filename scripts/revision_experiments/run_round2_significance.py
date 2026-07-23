"""执行检测性能与单样本时延的显著性分析。

检测性能部分在 UNSW-NB15 官方测试集上比较 LXE-IDS 与表现最强的复现基线，
报告精确 McNemar 检验及 Macro-F1 差值的配对 bootstrap 置信区间。时延部分
重复测量 TON-IoT 的 k=5 和 k=10 模型，报告 Mann-Whitney U 检验及中位数
时延差的 bootstrap 置信区间。

输出：
  outputs/revision/json/round2_significance.json
  outputs/revision/tables/round2_significance.csv
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import binomtest, mannwhitneyu
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import config  # noqa: E402
from final_model import load_top_k_star_features  # noqa: E402
from revision_experiments.revision_paths import (  # noqa: E402
    REVISION_JSON,
    REVISION_TABLES,
    ensure_revision_dirs,
)
from revision_experiments.run_leakage_aware_baseline_kasongo import (  # noqa: E402
    _tune_decision_tree,
    _xgb_feature_ranking,
)

RNG = np.random.default_rng(config.RANDOM_STATE)


def _macro_f1(y, pred) -> float:
    return float(f1_score(y, pred, average="macro", zero_division=0))


def mcnemar_exact(y, pred_a, pred_b) -> dict:
    """对模型 A、B 的配对预测正确性执行精确 McNemar 检验。"""
    correct_a = pred_a == y
    correct_b = pred_b == y
    b = int(np.sum(correct_a & ~correct_b))   # A 正确、B 错误
    c = int(np.sum(~correct_a & correct_b))   # A 错误、B 正确
    n = b + c
    p = binomtest(min(b, c), n, 0.5).pvalue if n > 0 else 1.0
    return {"b_A_right_B_wrong": b, "c_A_wrong_B_right": c, "discordant": n,
            "p_value": float(p)}


def bootstrap_macro_f1_diff(y, pred_a, pred_b, n_boot=2000) -> dict:
    """计算 Macro-F1(A)-Macro-F1(B) 的配对 bootstrap 置信区间。"""
    y = np.asarray(y)
    idx = np.arange(len(y))
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        s = RNG.choice(idx, size=len(idx), replace=True)
        diffs[i] = _macro_f1(y[s], pred_a[s]) - _macro_f1(y[s], pred_b[s])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "macro_f1_diff_mean": float(diffs.mean()),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "p_diff_le_0": float(np.mean(diffs <= 0.0)),
    }


def detection_significance() -> dict:
    """在 UNSW 官方测试集上比较 LXE-IDS 与表现最强的复现基线。"""
    train = pd.read_csv(config.SPLIT_DIR / "aux_train.csv")
    test = pd.read_csv(config.SPLIT_DIR / "aux_test.csv")
    feat_all = [c for c in train.columns if c != config.LABEL_COL]
    y_train = train[config.LABEL_COL].values.astype(int)
    y_test = test[config.LABEL_COL].values.astype(int)

    # LXE-IDS 使用冻结的最终模型和 k* 个特征生成预测。
    _, lxe_feats = load_top_k_star_features("aux")
    lxe_model = joblib.load(config.MODEL_DIR / "final_lgbm_aux.joblib")
    pred_lxe = lxe_model.predict(test[lxe_feats]).astype(int)

    # UNSW 上表现最强的复现基线：k=10 的 Kasongo XGBoost-FS + DT。
    pos = int((y_train == 1).sum())
    neg = int((y_train == 0).sum())
    ranked = _xgb_feature_ranking(train[feat_all], y_train, neg / max(pos, 1))
    prior_feats = ranked[:10]
    dt, _ = _tune_decision_tree(train[prior_feats], y_train)
    pred_prior = dt.predict(test[prior_feats]).astype(int)

    return {
        "comparison": "LXE-IDS (k=10) vs Kasongo XGBoost-FS+DT (k=10), UNSW official test",
        "macro_f1_lxe": _macro_f1(y_test, pred_lxe),
        "macro_f1_prior": _macro_f1(y_test, pred_prior),
        "mcnemar": mcnemar_exact(y_test, pred_lxe, pred_prior),
        "bootstrap": bootstrap_macro_f1_diff(y_test, pred_lxe, pred_prior),
    }


def _measure_latency(model, X_row, n_reps=200, warmup=10) -> np.ndarray:
    times = []
    for i in range(n_reps + warmup):
        t0 = time.perf_counter()
        model.predict(X_row)
        dt = (time.perf_counter() - t0) * 1000.0
        if i >= warmup:
            times.append(dt)
    return np.asarray(times)


def latency_significance() -> dict:
    """比较 TON-IoT 的 k=5 与 k=10 单样本时延及计时噪声。"""
    val = pd.read_csv(config.SPLIT_DIR / "main_val_select.csv")
    full = json.loads(
        (config.OUTPUT_TABLE_DIR / "main_topk_selection_full.json").read_text()
    )
    feats = {r["k"]: r["features"] for r in full["per_k_results"]}
    m5 = joblib.load(config.MODEL_DIR / "topk_lgbm_main_k5.joblib")
    m10 = joblib.load(config.MODEL_DIR / "topk_lgbm_main_k10.joblib")
    row5 = val[feats[5]].iloc[[0]]
    row10 = val[feats[10]].iloc[[0]]
    t5 = _measure_latency(m5, row5)
    t10 = _measure_latency(m10, row10)
    u, p = mannwhitneyu(t10, t5, alternative="greater")
    diffs = np.empty(2000)
    for i in range(2000):
        a = RNG.choice(t10, size=len(t10), replace=True)
        b = RNG.choice(t5, size=len(t5), replace=True)
        diffs[i] = np.median(a) - np.median(b)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "k5_latency_ms": {"median": float(np.median(t5)), "mean": float(t5.mean()),
                          "std": float(t5.std()), "n": int(len(t5))},
        "k10_latency_ms": {"median": float(np.median(t10)), "mean": float(t10.mean()),
                           "std": float(t10.std()), "n": int(len(t10))},
        "mannwhitney_u_k10_gt_k5_p": float(p),
        "median_diff_ms": float(np.median(t10) - np.median(t5)),
        "median_diff_ci95": [float(lo), float(hi)],
    }


def main() -> int:
    ensure_revision_dirs()
    det = detection_significance()
    lat = latency_significance()
    summary = {"detection_significance": det, "latency_significance": lat}

    (REVISION_JSON / "round2_significance.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    rows = [
        {"diagnostic": "detection_mcnemar",
         "metric": "p_value", "value": det["mcnemar"]["p_value"]},
        {"diagnostic": "detection_bootstrap",
         "metric": "macro_f1_diff_mean", "value": det["bootstrap"]["macro_f1_diff_mean"]},
        {"diagnostic": "detection_bootstrap",
         "metric": "ci95_low", "value": det["bootstrap"]["ci95_low"]},
        {"diagnostic": "detection_bootstrap",
         "metric": "ci95_high", "value": det["bootstrap"]["ci95_high"]},
        {"diagnostic": "latency_mannwhitney",
         "metric": "p_k10_gt_k5", "value": lat["mannwhitney_u_k10_gt_k5_p"]},
        {"diagnostic": "latency_median_diff",
         "metric": "ms", "value": lat["median_diff_ms"]},
    ]
    pd.DataFrame(rows).to_csv(
        REVISION_TABLES / "round2_significance.csv", index=False
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
