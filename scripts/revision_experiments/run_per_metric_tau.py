"""比较阶段 2 的统一 tau=0.90 与分特征对类型的等变 tau。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import config
from feature_selection import (
    calibrate_tau_per_pair_type_from_log,
    compute_redundancy,
    load_and_validate_registry,
    replay_redundancy_filter,
    _pair_label,
)
from revision_experiments.revision_paths import (
    REVISION_JSON,
    REVISION_TABLES,
    ensure_revision_dirs,
)

DATASETS = ("main", "aux", "edge")
UNIFORM_TAU = 0.90


def _complete_log(log_data, candidates, X_train, type_lookup):
    """补齐标准贪心过程因端点已删除而跳过的特征对。

    已保存的 ``redundancy_log`` 不包含端点提前删除的特征对，仅依靠该日志
    无法正确重放更宽松的分类型 tau。这里复用日志中的昂贵计算，仅在真实数据
    上重新计算缺失特征对，从而得到完整的成对分数矩阵。
    """
    logged = {tuple(e["pair"]) for e in log_data}
    stable = sorted(candidates)
    completed = list(log_data)
    n_added = 0
    for i in range(len(stable)):
        for j in range(i + 1, len(stable)):
            pair = (stable[i], stable[j])
            if pair in logged:
                continue
            score, metric_name = compute_redundancy(
                pair[0], pair[1], X_train, type_lookup,
            )
            completed.append({
                "pair": list(pair),
                "type_pair": _pair_label(
                    type_lookup[pair[0]], type_lookup[pair[1]],
                ),
                "metric_name": metric_name,
                "metric_value": round(float(score), 6),
                "decision": "kept",
            })
            n_added += 1
    return completed, n_added


def run_dataset(dataset_key: str) -> dict:
    mi_path = config.OUTPUT_TABLE_DIR / f"{dataset_key}_mi_filtering_result.json"
    log_path = config.OUTPUT_TABLE_DIR / f"{dataset_key}_redundancy_log.json"
    canon_path = config.OUTPUT_TABLE_DIR / f"{dataset_key}_redundancy_summary.json"
    meta_path = config.SPLIT_DIR / f"{dataset_key}_preprocess_metadata.json"

    mi = json.loads(mi_path.read_text(encoding="utf-8"))
    log_data = json.loads(log_path.read_text(encoding="utf-8"))
    canon = json.loads(canon_path.read_text(encoding="utf-8"))
    candidates = mi["selected_features"]
    mi_scores = {f: mi["mi_scores"][f] for f in candidates}

    train_df = pd.read_csv(config.SPLIT_DIR / f"{dataset_key}_train.csv")
    X_train = train_df.drop(columns=[config.LABEL_COL])
    registry, type_lookup = load_and_validate_registry(meta_path, X_train)

    print(f"[{dataset_key}] completing pairwise matrix...", flush=True)
    full_log, n_added = _complete_log(
        log_data, candidates, X_train, type_lookup,
    )
    print(f"[{dataset_key}] recomputed {n_added} missing pairs", flush=True)

    tau_by_pair = calibrate_tau_per_pair_type_from_log(log_data, UNIFORM_TAU)
    res_uniform = replay_redundancy_filter(
        full_log, candidates, mi_scores, tau=UNIFORM_TAU,
    )
    res_adaptive = replay_redundancy_filter(
        full_log, candidates, mi_scores,
        tau=UNIFORM_TAU, tau_by_pair=tau_by_pair,
    )
    canon_r = canon.get("r_star")
    kept_uniform = res_uniform["kept_features"]
    if res_uniform["r_star"] != canon_r:
        print(
            f"[{dataset_key}] WARNING uniform replay r*={res_uniform['r_star']} "
            f"!= canonical {canon_r}",
            flush=True,
        )

    return {
        "dataset_key": dataset_key,
        "tau_uniform": UNIFORM_TAU,
        "tau_by_pair": tau_by_pair,
        "r_star_uniform": res_uniform["r_star"],
        "r_star_adaptive": res_adaptive["r_star"],
        "jaccard_kept": len(
            set(kept_uniform) & set(res_adaptive["kept_features"])
        ) / max(
            len(set(kept_uniform) | set(res_adaptive["kept_features"])),
            1,
        ),
        "canonical_r_star": canon_r,
        "matches_canonical_uniform": res_uniform["r_star"] == canon_r,
        "matches_canonical_adaptive": res_adaptive["r_star"] == canon_r,
    }


def main() -> int:
    ensure_revision_dirs()
    rows = [run_dataset(k) for k in DATASETS]
    flat = []
    for r in rows:
        base = {k: v for k, v in r.items() if k != "tau_by_pair"}
        for pair_type, tau_val in r["tau_by_pair"].items():
            flat.append({**base, "pair_type": pair_type, "tau_adaptive": tau_val})
    df = pd.DataFrame(flat)
    csv_path = REVISION_TABLES / "per_metric_tau_comparison.csv"
    json_path = REVISION_JSON / "per_metric_tau_comparison.json"
    df.to_csv(csv_path, index=False, float_format="%.6f")
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(df.groupby("dataset_key")[
        ["r_star_uniform", "r_star_adaptive", "matches_canonical_adaptive"]
    ].first())
    print(f"Wrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
