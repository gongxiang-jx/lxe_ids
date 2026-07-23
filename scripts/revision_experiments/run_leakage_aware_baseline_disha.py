"""在 LXE-IDS 防泄漏协议下复现 Disha 与 Waheed 基线。

该脚本复现 Disha 与 Waheed（2022）的 GIWRF 特征选择 IDS 流程。方法使用
基于 Gini 不纯度的加权随机森林为特征排序，再训练其二分类实验中表现最佳的
决策树。原研究在 UNSW-NB15 和 Network TON_IoT 上分别报告 20 个和 10 个
入选特征。

复现实验采用本项目的防泄漏划分：排除禁用字段、保留 UNSW 官方测试集，且
所有拟合操作只使用训练数据。决策树使用与其余基线相同的
``RandomizedSearchCV`` 预算。GIWRF 选择器使用
``class_weight="balanced_subsample"``，决策树使用
``class_weight="balanced"``。

输出：
  outputs/revision/tables/leakage_aware_baseline_disha.csv
  outputs/revision/json/leakage_aware_baseline_disha.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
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

# 同时评估原研究报告的子集规模和 LXE-IDS 的 k*，保证特征预算可比。
# main（TON-IoT）：全量=35，Disha TON 子集=10，LXE-IDS k*=10。
# aux（UNSW-NB15）：全量=42，Disha UNSW 子集=20，LXE-IDS k*=10。
BUDGETS = {
    "main": [35, 10],
    "aux": [42, 20, 10],
}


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


def _giwrf_ranking(X_train: pd.DataFrame, y_train: np.ndarray) -> list[str]:
    """执行 GIWRF 特征选择：基于 Gini 不纯度的加权随机森林排序。"""
    rf = RandomForestClassifier(
        n_estimators=200,
        criterion="gini",
        class_weight="balanced_subsample",
        n_jobs=1,
        random_state=config.RANDOM_STATE,
    )
    rf.fit(X_train, y_train)
    order = np.argsort(rf.feature_importances_)[::-1]
    return [X_train.columns[i] for i in order]


def _tune_decision_tree(X_train: pd.DataFrame, y_train: np.ndarray):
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


def _lxe_reference_row(dataset_key: str) -> dict:
    ev = json.loads(
        (config.OUTPUT_TABLE_DIR / f"{dataset_key}_final_evaluation.json").read_text()
    )
    m = ev["test_metrics"]
    cm = ev["confusion_matrix"]
    fpr = cm["fp"] / (cm["fp"] + cm["tn"]) if (cm["fp"] + cm["tn"]) else 0.0
    return {
        "dataset": dataset_key,
        "method": "LXE-IDS (LightGBM, type-aware FS)",
        "n_features": ev["k_star"],
        "macro_f1": round(m["macro_f1"], 4),
        "accuracy": round(m["accuracy"], 4),
        "attack_recall": round(m["recall_attack"], 4),
        "fpr": round(fpr, 4),
        "mcc": round(m["mcc"], 4),
    }


def run_dataset(dataset_key: str) -> tuple[list[dict], dict]:
    train = pd.read_csv(config.SPLIT_DIR / f"{dataset_key}_train.csv")
    test = pd.read_csv(config.SPLIT_DIR / f"{dataset_key}_test.csv")
    feature_cols = [c for c in train.columns if c != config.LABEL_COL]
    X_train, X_test = train[feature_cols], test[feature_cols]
    y_train = train[config.LABEL_COL].values.astype(int)
    y_test = test[config.LABEL_COL].values.astype(int)

    ranked = _giwrf_ranking(X_train, y_train)
    rows, detail = [], {}
    for k in BUDGETS[dataset_key]:
        k_eff = min(k, len(feature_cols))
        feats = ranked[:k_eff]
        dt, best_params = _tune_decision_tree(X_train[feats], y_train)
        m = _metrics(y_test, dt.predict(X_test[feats]))
        rows.append({
            "dataset": dataset_key,
            "method": "Disha & Waheed (GIWRF + Decision Tree)",
            "n_features": k_eff,
            "macro_f1": round(m["macro_f1"], 4),
            "accuracy": round(m["accuracy"], 4),
            "attack_recall": round(m["attack_recall"], 4),
            "fpr": round(m["fpr"], 4),
            "mcc": round(m["mcc"], 4),
        })
        detail[f"{dataset_key}_k={k_eff}"] = {
            "selected_features": feats,
            "best_params": best_params,
            "metrics": m,
        }
    rows.append(_lxe_reference_row(dataset_key))
    detail[f"{dataset_key}_giwrf_ranking"] = ranked
    return rows, detail


def main() -> int:
    ensure_revision_dirs()
    all_rows, all_detail = [], {}
    for dataset_key in ("main", "aux"):
        rows, detail = run_dataset(dataset_key)
        all_rows.extend(rows)
        all_detail.update(detail)

    df = pd.DataFrame(all_rows)
    csv_path = REVISION_TABLES / "leakage_aware_baseline_disha.csv"
    json_path = REVISION_JSON / "leakage_aware_baseline_disha.json"
    df.to_csv(csv_path, index=False)
    json_path.write_text(
        json.dumps(
            {
                "protocol": "LXE-IDS leakage-aware (forbidden-column audit, "
                "official UNSW-NB15 test held out, fit-on-train-only)",
                "reference": "Disha & Waheed (2022), Cybersecurity 5:1 (GIWRF)",
                "rows": all_rows,
                "detail": all_detail,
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
