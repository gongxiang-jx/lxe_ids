#!/usr/bin/env python3
"""Lightweight 1D-CNN baseline on leakage-aware splits (revision outputs only).

CPU-only, fixed seed. Writes under outputs/revision/ only.

Usage:
  python scripts/revision_experiments/run_lightweight_cnn_baseline.py
  python scripts/revision_experiments/run_lightweight_cnn_baseline.py --datasets main aux --include-edge
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "revision_experiments"))

import config  # noqa: E402

from revision_paths import (  # noqa: E402
    REVISION_FIGURES,
    REVISION_MODELS_CNN,
    REVISION_REPORTS,
    REVISION_TABLES,
    ensure_revision_dirs,
)

LABEL = config.LABEL_COL
SEED = 42
MAX_EPOCHS = 30
BATCH = 512
LR = 1e-3
PATIENCE = 5


def _try_torch():
    try:
        import torch  # noqa: F401
        import torch.nn as nn  # noqa: F401

        return True, None
    except Exception as e:
        return False, str(e)


def write_unavailable(reason: str) -> None:
    ensure_revision_dirs()
    (REVISION_REPORTS / "lightweight_cnn_unavailable_report.md").write_text(
        f"""# Lightweight 1D-CNN — unavailable

## PyTorch status
- `import torch` **failed** or PyTorch not installed.

## Reason
```
{reason}
```

## Suggested install (CPU, user environment)
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Script to run after install
```bash
python scripts/revision_experiments/run_lightweight_cnn_baseline.py
```

""",
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {
                "status": "not_run",
                "reason": reason[:500],
                "dataset": "n/a",
                "feature_space": "n/a",
                "num_features": "",
                "macro_f1": "",
                "note": "no_pseudo_metrics",
            }
        ]
    ).to_csv(REVISION_TABLES / "lightweight_cnn_baseline_real.csv", index=False)


def _numeric_feature_matrix(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    X = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).astype(np.float32)
    return X.values


def train_one(
    dataset_key: str,
    feature_space: str,
    feature_cols: list[str],
    report_rows: list[dict],
) -> None:
    import torch
    import torch.nn as nn
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        confusion_matrix,
        f1_score,
        matthews_corrcoef,
        roc_auc_score,
    )

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    train_df = pd.read_csv(config.SPLIT_DIR / f"{dataset_key}_train.csv", low_memory=False)
    val_df = pd.read_csv(config.SPLIT_DIR / f"{dataset_key}_val_select.csv", low_memory=False)
    test_df = pd.read_csv(config.SPLIT_DIR / f"{dataset_key}_test.csv", low_memory=False)

    X_tr = _numeric_feature_matrix(train_df, feature_cols)
    y_tr = train_df[LABEL].values.astype(np.int64)
    X_va = _numeric_feature_matrix(val_df, feature_cols)
    y_va = val_df[LABEL].values.astype(np.int64)
    X_te = _numeric_feature_matrix(test_df, feature_cols)
    y_te = test_df[LABEL].values.astype(np.int64)

    n_f = X_tr.shape[1]

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.seq = nn.Sequential(
                nn.Conv1d(1, 16, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.BatchNorm1d(16),
                nn.Conv1d(16, 32, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
                nn.Linear(32, 1),
            )

        def forward(self, x):
            return self.seq(x.unsqueeze(1)).squeeze(-1)

    model = Net()
    pos = max(int(y_tr.sum()), 1)
    neg = max(len(y_tr) - pos, 1)
    pos_weight = torch.tensor([neg / pos], dtype=torch.float32)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32)
    X_va_t = torch.tensor(X_va, dtype=torch.float32)
    X_te_t = torch.tensor(X_te, dtype=torch.float32)

    best_state = None
    best_val = -1.0
    bad_epochs = 0
    t_train0 = time.perf_counter()
    epochs_used = 0
    early_reason = "max_epochs"

    for epoch in range(MAX_EPOCHS):
        model.train()
        idx = torch.randperm(len(X_tr_t))
        total_loss = 0.0
        n_batches = 0
        for i in range(0, len(idx), BATCH):
            j = idx[i : i + BATCH]
            xb = X_tr_t[j]
            yb = y_tr_t[j]
            opt.zero_grad()
            logits = model(xb)
            loss = crit(logits, yb)
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
            n_batches += 1
        model.eval()
        with torch.no_grad():
            lv = model(X_va_t).numpy()
        lv = np.clip(lv, -50.0, 50.0)
        pva = 1.0 / (1.0 + np.exp(-lv))
        yhat = (pva >= 0.5).astype(int)
        vf1 = float(f1_score(y_va, yhat, average="macro", zero_division=0))
        epochs_used = epoch + 1
        if vf1 > best_val + 1e-6:
            best_val = vf1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                early_reason = "early_stop_val_macro_f1"
                break

    train_sec = time.perf_counter() - t_train0
    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        te_logits = model(X_te_t).numpy()
    te_logits = np.clip(te_logits, -50.0, 50.0)
    te_prob = 1.0 / (1.0 + np.exp(-te_logits))
    y_pred = (te_prob >= 0.5).astype(int).ravel()
    macro = float(f1_score(y_te, y_pred, average="macro", zero_division=0))
    acc = float(accuracy_score(y_te, y_pred))
    mcc = float(matthews_corrcoef(y_te, y_pred))
    try:
        roc = float(roc_auc_score(y_te, te_prob.ravel()))
    except Exception:
        roc = float("nan")
    try:
        pr = float(average_precision_score(y_te, te_prob.ravel()))
    except Exception:
        pr = float("nan")
    tn, fp, fn, tp = confusion_matrix(y_te, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) else 0.0
    att_rec = float(tp / (tp + fn)) if (tp + fn) else 0.0

    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(10):
            _ = model(X_te_t[:1])
    lat_mean = (time.perf_counter() - t0) / 10 * 1000.0

    save_dir = REVISION_MODELS_CNN / f"{dataset_key}_{feature_space.replace('/', '_')}"
    save_dir.mkdir(parents=True, exist_ok=True)
    path = save_dir / "model.pt"
    torch.save({"state_dict": model.state_dict(), "feature_cols": feature_cols}, path)
    size_mb = path.stat().st_size / (1024**2)
    n_params = sum(p.numel() for p in model.parameters())

    report_rows.append(
        {
            "dataset": {"main": "TON-IoT", "aux": "UNSW-NB15", "edge": "Edge-IIoTset"}.get(
                dataset_key, dataset_key
            ),
            "dataset_key": dataset_key,
            "feature_space": feature_space,
            "num_features": n_f,
            "model": "Lightweight1DCNN",
            "params": int(n_params),
            "macro_f1": round(macro, 6),
            "attack_recall": round(att_rec, 6),
            "fpr": round(fpr, 6),
            "mcc": round(mcc, 6),
            "roc_auc": round(roc, 6) if roc == roc else float("nan"),
            "pr_auc": round(pr, 6) if pr == pr else float("nan"),
            "latency_ms_mean": round(lat_mean, 6),
            "latency_ms_std": 0.0,
            "model_size_mb": round(size_mb, 6),
            "training_time_sec": round(train_sec, 2),
            "epochs_used": epochs_used,
            "early_stop_reason": early_reason,
            "accuracy": round(acc, 6),
            "model_path": str(path).replace("\\", "/"),
            "status": "ok",
        }
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--datasets",
        nargs="*",
        default=["main", "aux"],
        help="Dataset keys: main aux edge",
    )
    ap.add_argument(
        "--include-edge",
        action="store_true",
        help="Also run Edge-IIoTset full and top-k.",
    )
    args = ap.parse_args()

    ok, err = _try_torch()
    if not ok:
        write_unavailable(err or "unknown")
        return 0

    ensure_revision_dirs()
    REVISION_MODELS_CNN.mkdir(parents=True, exist_ok=True)

    ds_list = list(args.datasets)
    if args.include_edge and "edge" not in ds_list:
        ds_list.append("edge")

    out_csv = REVISION_TABLES / "lightweight_cnn_baseline_real.csv"

    def _flush(rows: list[dict]) -> None:
        """Incremental checkpoint: merge with existing CSV (keep non-run datasets), drop stubs."""
        new_df = pd.DataFrame(rows)
        if out_csv.exists():
            try:
                old = pd.read_csv(out_csv)
            except Exception:
                old = pd.DataFrame()
            if len(old) and "dataset_key" in old.columns:
                old = old[old.get("status", "") != "not_run"]
                ran_keys = set(new_df["dataset_key"].tolist()) if len(new_df) else set()
                old = old[~old["dataset_key"].isin(ran_keys)]
                merged = pd.concat([old, new_df], ignore_index=True)
            else:
                merged = new_df
        else:
            merged = new_df
        if len(merged) and {"dataset_key", "feature_space"}.issubset(merged.columns):
            merged = merged.drop_duplicates(
                subset=["dataset_key", "feature_space"], keep="last"
            )
        merged.to_csv(out_csv, index=False)

    rows: list[dict] = []
    for ds in ds_list:
        peek = pd.read_csv(config.SPLIT_DIR / f"{ds}_train.csv", nrows=1, low_memory=False)
        full_cols = [c for c in peek.columns if c != LABEL]

        train_one(ds, "full", full_cols, rows)
        _flush(rows)

        fe_path = config.OUTPUT_TABLE_DIR / f"{ds}_final_evaluation.json"
        if fe_path.exists():
            fe = json.loads(fe_path.read_text(encoding="utf-8"))
            topk = fe.get("selected_features") or []
            if topk:
                train_one(ds, "topk_lxe", topk, rows)
                _flush(rows)
        print(f"[cnn] done dataset={ds} (checkpointed)", flush=True)

    df = pd.read_csv(out_csv)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if len(df):
        fig, ax = plt.subplots(figsize=(7, 4))
        labs = [f"{r['dataset_key']}\n{r['feature_space']}" for _, r in df.iterrows()]
        ax.barh(labs, df["macro_f1"].values)
        ax.set_xlabel("Test Macro-F1")
        ax.set_title("Lightweight 1D-CNN (revision, CPU)")
        ax.grid(axis="x", alpha=0.3)
        stem = REVISION_FIGURES / "lightweight_cnn_comparison_real"
        plt.savefig(stem.with_suffix(".png"), dpi=160, bbox_inches="tight")
        plt.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
        plt.close()

    _write_interpretation(df)
    print("Saved:", REVISION_TABLES / "lightweight_cnn_baseline_real.csv")
    return 0


def _lxe_final_reference() -> dict[str, dict]:
    """Canonical LXE-IDS Final test metrics for side-by-side context (read-only)."""
    ref: dict[str, dict] = {}
    for ds in ("main", "aux", "edge"):
        p = config.OUTPUT_TABLE_DIR / f"{ds}_final_evaluation.json"
        if not p.exists():
            continue
        j = json.loads(p.read_text(encoding="utf-8"))
        tm = j.get("test_metrics", {})
        ref[ds] = {
            "macro_f1": tm.get("macro_f1"),
            "mcc": tm.get("mcc"),
            "k_star": j.get("k_star"),
        }
    return ref


def _write_interpretation(df: pd.DataFrame) -> None:
    import datetime as _dt

    ref = _lxe_final_reference()
    lines = [
        "# Lightweight 1D-CNN baseline (real run, revision-only)",
        "",
        f"- Generated (UTC): {_dt.datetime.now(_dt.timezone.utc).isoformat()}",
        "- Architecture: `Conv1d(1→16,k=3)→ReLU→BatchNorm1d→Conv1d(16→32,k=3)→ReLU→"
        "GAP(AdaptiveAvgPool1d)→Flatten→Linear(32→1)`; loss `BCEWithLogitsLoss(pos_weight)`; "
        "sigmoid at inference.",
        f"- Reproducibility: CPU-only, SEED={SEED}, max_epochs={MAX_EPOCHS}, batch={BATCH}, "
        f"lr={LR}, early-stop patience={PATIENCE} on val_select macro-F1.",
        "- Splits/labels: same leakage-aware `*_train/_val_select/_test.csv` as the main pipeline; "
        "**no canonical table/model overwritten** (CNN models under `outputs/revision/models/cnn/`).",
        "",
        "## Results (held-out test)",
        "",
        df.to_csv(index=False),
        "",
        "## LXE-IDS Final reference (canonical, read-only)",
    ]
    for ds, m in ref.items():
        name = {"main": "TON-IoT", "aux": "UNSW-NB15", "edge": "Edge-IIoTset"}.get(ds, ds)
        lines.append(
            f"- {name}: LXE-IDS-Final macro_f1={m.get('macro_f1')}, mcc={m.get('mcc')}, "
            f"k*={m.get('k_star')}"
        )
    lines += [
        "",
        "## Interpretation (defensive framing)",
        "- This 1D-CNN is a **lightweight deep baseline for completeness**, not a tuned SOTA model; "
        "it uses the same splits and a small CPU budget.",
        "- Where the CNN is **weaker** than LXE-IDS-Final (e.g. TON-IoT), it supports the standard "
        "finding that **gradient-boosted trees are strong tabular IDS learners** under leakage-aware "
        "preprocessing; we do **not** claim CNNs are inherently inferior, only that they are not "
        "free wins on these tabular flow features at this budget.",
        "- On **Edge-IIoTset**, both families may reach near-saturated scores; as noted in the tau "
        "report, this reflects an **easy/separable split** (protocol-field dominance), not universal "
        "perfection — interpret extreme values (Macro-F1≈1, FPR≈0) with caution.",
        "- The `topk_lxe` feature space restricts the CNN to LXE-IDS-selected features; a drop there "
        "vs. `full` indicates the compact feature set is tuned for the boosted-tree pipeline, not a "
        "general-purpose representation.",
        "- Recommended manuscript position: **Baselines / Appendix** as a deep-learning reference "
        "point; emphasize LXE-IDS advantages in leakage-aware preprocessing, compression, "
        "calibration and interpretability rather than raw accuracy supremacy.",
        "",
    ]
    (REVISION_REPORTS / "lightweight_cnn_real_interpretation.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


if __name__ == "__main__":
    raise SystemExit(main())
