"""在 UNSW-NB15 上执行防泄漏的阈值运行点选择。

全部运行点均根据 ``val_select`` 的原始分数选择，不访问测试集；随后只在测试
集上报告这些固定阈值的性能，使阈值选择遵守与主流程一致的“测试集仅用于
最终评估”原则。

输出：
  outputs/revision/tables/unsw_threshold_val_selected.csv
  outputs/revision/json/unsw_threshold_val_selected.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, matthews_corrcoef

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

DEPLOY_PRIOR = 0.01  # 告警精度的参考攻击先验


def _rates(y: np.ndarray, proba: np.ndarray, thr: float) -> dict:
    pred = (proba >= thr).astype(int)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    macro_f1 = float(f1_score(y, pred, average="macro", zero_division=0))
    mcc = float(matthews_corrcoef(y, pred)) if len(np.unique(pred)) > 1 else 0.0
    denom = tpr * DEPLOY_PRIOR + fpr * (1 - DEPLOY_PRIOR)
    alert_prec = (tpr * DEPLOY_PRIOR / denom) if denom > 0 else 0.0
    return {"threshold": round(thr, 4), "tpr": round(tpr, 4),
            "fpr": round(fpr, 4), "macro_f1": round(macro_f1, 4),
            "mcc": round(mcc, 4), "alert_precision_1pct": round(alert_prec, 4)}


def main() -> int:
    ensure_revision_dirs()
    _, feats = load_top_k_star_features("aux")
    model = joblib.load(config.MODEL_DIR / "final_lgbm_aux.joblib")
    val = pd.read_csv(config.SPLIT_DIR / "aux_val_select.csv")
    test = pd.read_csv(config.SPLIT_DIR / "aux_test.csv")
    yv = val[config.LABEL_COL].values.astype(int)
    yt = test[config.LABEL_COL].values.astype(int)
    pv = model.predict_proba(val[feats])[:, 1]
    pt = model.predict_proba(test[feats])[:, 1]

    grid = np.round(np.arange(0.01, 1.00, 0.01), 2)
    val_rows = [_rates(yv, pv, t) for t in grid]

    def pick(predicate, key, maximize=True):
        cand = [r for r in val_rows if predicate(r)]
        if not cand:
            return None
        return (max if maximize else min)(cand, key=lambda r: r[key])

    selectors = {
        "Default (0.50)": next(r for r in val_rows if r["threshold"] == 0.50),
        "Max Macro-F1, val FPR<=0.05": pick(lambda r: r["fpr"] <= 0.05, "macro_f1"),
        "Max MCC (val)": pick(lambda r: True, "mcc"),
        "val FPR<=0.10, max TPR": pick(lambda r: r["fpr"] <= 0.10, "tpr"),
        "val FPR<=0.01, max TPR": pick(lambda r: r["fpr"] <= 0.01, "tpr"),
    }

    rows = []
    for name, vsel in selectors.items():
        if vsel is None:
            continue
        thr = vsel["threshold"]
        test_eval = _rates(yt, pt, thr)
        rows.append({
            "operating_point": name,
            "threshold_selected_on_val": thr,
            "val_macro_f1": vsel["macro_f1"],
            "val_fpr": vsel["fpr"],
            "test_macro_f1": test_eval["macro_f1"],
            "test_tpr": test_eval["tpr"],
            "test_fpr": test_eval["fpr"],
            "test_mcc": test_eval["mcc"],
            "test_alert_precision_1pct": test_eval["alert_precision_1pct"],
        })

    df = pd.DataFrame(rows)
    df.to_csv(REVISION_TABLES / "unsw_threshold_val_selected.csv", index=False)
    (REVISION_JSON / "unsw_threshold_val_selected.json").write_text(
        json.dumps({"deploy_prior": DEPLOY_PRIOR, "rows": rows,
                    "val_grid_rows": val_rows}, indent=2),
        encoding="utf-8",
    )
    print(df.to_string(index=False))
    print(f"\nWrote {REVISION_TABLES / 'unsw_threshold_val_selected.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
