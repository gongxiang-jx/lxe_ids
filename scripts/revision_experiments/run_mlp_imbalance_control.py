"""控制 MLP 类别不平衡处理这一混杂因素。

基线 MLP 未加权训练，而树模型基线使用了原生类别不平衡处理，因此 MLP 的
Macro-F1 差异可能同时受到不平衡处理和模型容量影响。由于 sklearn 的
``MLPClassifier`` 不支持 ``class_weight`` 或 ``sample_weight``，本实验对
训练集执行类别均衡过采样，并保持网络结构不变，只改变不平衡处理方式。

输出：
  outputs/revision/tables/mlp_imbalance_control.csv
  outputs/revision/json/mlp_imbalance_control.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, matthews_corrcoef, recall_score
from sklearn.neural_network import MLPClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import config  # noqa: E402
from revision_experiments.revision_paths import (  # noqa: E402
    REVISION_JSON,
    REVISION_TABLES,
    ensure_revision_dirs,
)

DATASET = "main"
HIDDEN = (128,)


def _balanced_oversample(X: pd.DataFrame, y: np.ndarray, seed: int):
    rng = np.random.default_rng(seed)
    idx_by_class = {c: np.where(y == c)[0] for c in np.unique(y)}
    n_max = max(len(v) for v in idx_by_class.values())
    parts = []
    for c, idx in idx_by_class.items():
        if len(idx) < n_max:
            extra = rng.choice(idx, size=n_max - len(idx), replace=True)
            idx = np.concatenate([idx, extra])
        parts.append(idx)
    sel = np.concatenate(parts)
    rng.shuffle(sel)
    return X.iloc[sel].reset_index(drop=True), y[sel]


def _metrics(y, pred) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "macro_f1": round(float(f1_score(y, pred, average="macro", zero_division=0)), 4),
        "attack_recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "fpr": round(float(fp / (fp + tn)) if (fp + tn) else 0.0, 4),
        "mcc": round(float(matthews_corrcoef(y, pred)), 4),
    }


def _train_eval(Xtr, ytr, Xte, yte) -> dict:
    clf = MLPClassifier(hidden_layer_sizes=HIDDEN, max_iter=200,
                        random_state=config.RANDOM_STATE)
    clf.fit(Xtr, ytr)
    return _metrics(yte, clf.predict(Xte))


def main() -> int:
    ensure_revision_dirs()
    train = pd.read_csv(config.SPLIT_DIR / f"{DATASET}_train.csv")
    test = pd.read_csv(config.SPLIT_DIR / f"{DATASET}_test.csv")
    feats = [c for c in train.columns if c != config.LABEL_COL]
    Xtr, ytr = train[feats], train[config.LABEL_COL].values.astype(int)
    Xte, yte = test[feats], test[config.LABEL_COL].values.astype(int)

    unweighted = _train_eval(Xtr, ytr, Xte, yte)
    Xb, yb = _balanced_oversample(Xtr, ytr, config.RANDOM_STATE)
    balanced = _train_eval(Xb, yb, Xte, yte)

    rows = [
        {"dataset": DATASET, "mlp_variant": "unweighted (fixed arch.)", **unweighted},
        {"dataset": DATASET, "mlp_variant": "class-balanced oversample (fixed arch.)",
         **balanced},
    ]
    df = pd.DataFrame(rows)
    df.to_csv(REVISION_TABLES / "mlp_imbalance_control.csv", index=False)
    (REVISION_JSON / "mlp_imbalance_control.json").write_text(
        json.dumps({"hidden_layer_sizes": HIDDEN, "rows": rows}, indent=2),
        encoding="utf-8",
    )
    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
