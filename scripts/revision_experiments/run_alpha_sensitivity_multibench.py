"""基于标准 Top-k 产物分析 alpha 敏感性。

脚本读取 ``*_topk_selection_full.json``，根据已保存的逐 k 验证集 F1/时延
曲线重新计算不同 alpha 下的选择结果。为避免亚毫秒级计时噪声改变近似并列的
k* 决策，这里不重复训练或测量时延。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import config
from topk_selection import ALPHA_SWEEP, compute_score_curve
from revision_experiments.revision_paths import (
    REVISION_JSON,
    REVISION_TABLES,
    ensure_revision_dirs,
)

DATASETS = ("main", "aux", "edge")
TON_SEEDS = [42, 2025, 2026]


def run_alpha_dataset(dataset_key: str) -> list[dict]:
    topk_path = config.OUTPUT_TABLE_DIR / f"{dataset_key}_topk_selection_full.json"
    topk = json.loads(topk_path.read_text(encoding="utf-8"))
    per_k = topk["per_k_results"]
    ks = [int(r["k"]) for r in per_k]
    f1s = [float(r["val_select_macro_f1"]) for r in per_k]
    lats = [float(r["latency_mean_ms"]) for r in per_k]
    f1_by_k = dict(zip(ks, f1s))

    rows = []
    for alpha in ALPHA_SWEEP:
        curve = compute_score_curve(ks, f1s, lats, alpha=alpha)
        k_star = int(curve["k_star"])
        rows.append({
            "dataset_key": dataset_key,
            "alpha": alpha,
            "k_star": k_star,
            "val_macro_f1_at_k": float(f1_by_k[k_star]),
            "score_mode": curve["score_mode"],
        })
    return rows


def run_ton_multiseed() -> list[dict]:
    """读取 TON-IoT 完整流程的多随机种子结果。"""
    path = config.OUTPUT_TABLE_DIR / "full_pipeline_multiseed_main.csv"
    if not path.exists():
        return []
    df = pd.read_csv(path)
    return [
        {"seed": int(r["seed"]), "k_star": int(r["k_star"])}
        for _, r in df.iterrows()
    ]


def main() -> int:
    ensure_revision_dirs()
    alpha_rows = []
    for ds in DATASETS:
        alpha_rows.extend(run_alpha_dataset(ds))
    seed_rows = run_ton_multiseed()
    k_vals = [r["k_star"] for r in seed_rows]
    ci = {
        "seeds": [r["seed"] for r in seed_rows] or TON_SEEDS,
        "k_star_values": k_vals,
        "k_star_mean": float(np.mean(k_vals)) if k_vals else float("nan"),
        "k_star_std": float(np.std(k_vals)) if k_vals else float("nan"),
        "k_star_invariant": len(set(k_vals)) == 1,
        "source": "outputs/tables/full_pipeline_multiseed_main.csv",
    }

    df = pd.DataFrame(alpha_rows)
    csv_path = REVISION_TABLES / "alpha_sensitivity_multibench.csv"
    json_path = REVISION_JSON / "alpha_sensitivity_multibench.json"
    df.to_csv(csv_path, index=False, float_format="%.6f")
    json_path.write_text(
        json.dumps({"alpha_sweep": alpha_rows, "ton_multiseed": seed_rows, "ton_ci": ci}, indent=2),
        encoding="utf-8",
    )
    print(df.to_string(index=False))
    print("TON multiseed k*:", ci)
    print(f"Wrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
