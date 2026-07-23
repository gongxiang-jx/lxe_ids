"""在 LXE-IDS 防泄漏协议下复现 Kasongo 与 Sun 基线。

该脚本复现 Kasongo 与 Sun（2020）的特征选择 IDS 流程，并在本项目的
UNSW-NB15 防泄漏划分上报告官方留出测试集的 Macro-F1。

复现方法包括：

* 仅在训练分区上拟合 XGBoost，并按 gain 重要性排序特征；
* 使用原研究二分类实验中表现最佳的决策树；
* 分别评估防泄漏全特征空间、原研究报告的 19 特征子集规模，以及与
  LXE-IDS 在 UNSW-NB15 上 k* 相同的 10 特征预算。

本项目协议预先移除 ``id``、``attack_cat``、``label`` 等可能泄漏的字段，
保留官方测试文件作为留出测试集，并且编码器和填补器只在训练集上拟合。
XGBoost 选择器使用 ``scale_pos_weight = neg/pos``，决策树使用
``class_weight="balanced"``，其搜索预算与其他基线一致。

输出：
  outputs/revision/tables/leakage_aware_baseline_comparison.csv
  outputs/revision/json/leakage_aware_baseline_comparison.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    recall_score,
)
from sklearn.model_selection import RandomizedSearchCV
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import config  # noqa: E402
from revision_experiments.revision_paths import (  # noqa: E402
    REVISION_JSON,
    REVISION_TABLES,
    ensure_revision_dirs,
)

try:
    import xgboost as xgb
except ImportError as exc:  # pragma: no cover
    raise SystemExit("xgboost is required for this experiment") from exc

DATASET = "aux"
# 特征预算：42 为防泄漏全空间，19 为原研究的二分类子集规模，10 为 LXE-IDS k*。
BUDGETS = [42, 19, 10]


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "attack_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def _xgb_feature_ranking(
    X_train: pd.DataFrame, y_train: np.ndarray, spw: float,
) -> list[str]:
    """执行 Kasongo 与 Sun 的特征选择：按 XGBoost gain 重要性排序。"""
    selector = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=spw,
        importance_type="gain",
        n_jobs=1,
        random_state=config.RANDOM_STATE,
        eval_metric="logloss",
        verbosity=0,
    )
    selector.fit(X_train, y_train)
    importances = selector.feature_importances_
    order = np.argsort(importances)[::-1]
    ranked = [X_train.columns[i] for i in order]
    return ranked


def _tune_decision_tree(
    X_train: pd.DataFrame, y_train: np.ndarray,
) -> DecisionTreeClassifier:
    """使用统一的基线搜索预算调优原研究表现最佳的二分类决策树。"""
    base = DecisionTreeClassifier(
        class_weight="balanced", random_state=config.RANDOM_STATE,
    )
    param_dist = {
        "max_depth": [None, 6, 10, 20],
        "min_samples_split": [2, 10, 20],
        "min_samples_leaf": [1, 5, 10],
    }
    search = RandomizedSearchCV(
        estimator=base,
        param_distributions=param_dist,
        n_iter=config.LGBM_N_ITER,
        cv=config.LGBM_CV,
        scoring=config.LGBM_SCORING,
        n_jobs=1,
        random_state=config.RANDOM_STATE,
        verbose=0,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_


def main() -> int:
    ensure_revision_dirs()

    train = pd.read_csv(config.SPLIT_DIR / f"{DATASET}_train.csv")
    test = pd.read_csv(config.SPLIT_DIR / f"{DATASET}_test.csv")
    feature_cols = [c for c in train.columns if c != config.LABEL_COL]

    X_train = train[feature_cols]
    y_train = train[config.LABEL_COL].values.astype(int)
    X_test = test[feature_cols]
    y_test = test[config.LABEL_COL].values.astype(int)

    pos = int((y_train == 1).sum())
    neg = int((y_train == 0).sum())
    spw = neg / max(pos, 1)

    ranked = _xgb_feature_ranking(X_train, y_train, spw)

    rows = []
    detail = {}
    for k in BUDGETS:
        k_eff = min(k, len(feature_cols))
        feats = ranked[:k_eff]
        dt, best_params = _tune_decision_tree(X_train[feats], y_train)
        pred = dt.predict(X_test[feats])
        m = _metrics(y_test, pred)
        row = {
            "method": "Kasongo & Sun (XGBoost-FS + Decision Tree)",
            "n_features": k_eff,
            "macro_f1": round(m["macro_f1"], 4),
            "accuracy": round(m["accuracy"], 4),
            "attack_recall": round(m["attack_recall"], 4),
            "fpr": round(m["fpr"], 4),
            "mcc": round(m["mcc"], 4),
        }
        rows.append(row)
        detail[f"k={k_eff}"] = {
            "selected_features": feats,
            "best_params": best_params,
            "metrics": m,
        }

    # LXE-IDS 参照行来自冻结的 aux 最终评估结果。
    lxe_eval = json.loads(
        (config.OUTPUT_TABLE_DIR / f"{DATASET}_final_evaluation.json").read_text()
    )
    lxe = lxe_eval["test_metrics"]
    cm = lxe_eval["confusion_matrix"]
    lxe_fpr = cm["fp"] / (cm["fp"] + cm["tn"]) if (cm["fp"] + cm["tn"]) else 0.0
    rows.append({
        "method": "LXE-IDS (LightGBM, type-aware FS)",
        "n_features": lxe_eval["k_star"],
        "macro_f1": round(lxe["macro_f1"], 4),
        "accuracy": round(lxe["accuracy"], 4),
        "attack_recall": round(lxe["recall_attack"], 4),
        "fpr": round(lxe_fpr, 4),
        "mcc": round(lxe["mcc"], 4),
    })

    df = pd.DataFrame(rows)
    csv_path = REVISION_TABLES / "leakage_aware_baseline_comparison.csv"
    json_path = REVISION_JSON / "leakage_aware_baseline_comparison.json"
    df.to_csv(csv_path, index=False)
    json_path.write_text(
        json.dumps(
            {
                "dataset_key": DATASET,
                "protocol": "LXE-IDS leakage-aware (forbidden-column audit, "
                "official UNSW-NB15 test held out, fit-on-train-only)",
                "n_train": int(len(train)),
                "n_test": int(len(test)),
                "scale_pos_weight": spw,
                "xgboost_feature_ranking": ranked,
                "rows": rows,
                "detail": detail,
                "reference": "Kasongo & Sun (2020), J. Big Data 7:105",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(df.to_string(index=False))
    print(f"\nWrote {csv_path}")
    print(f"Wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
