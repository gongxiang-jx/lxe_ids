"""使用半真实类别边际分布检验假设 H 的稳健性。

受控合成实验采用均匀类别边际分布和明确的非单调双射。本实验保持估计器与
协议不变，从真实 TON-IoT 类别字段的经验分布中有放回采样，以确定每个合成
类别特征的边际分布与基数。冗余副本仍使用非单调重标记，使 Cramer's V 约为
1、Pearson 相关约为 0；只有边际分布的真实性发生变化。

脚本直接复用受控实验和主流程中的过滤器与估计器，不重复实现算法。

输出：
  outputs/revision/tables/synth_hypothesis_h_realistic.csv
  outputs/revision/json/synth_hypothesis_h_realistic.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import config  # noqa: E402
from day16_equal_budget_fs import pearson_only_redundancy_filter  # noqa: E402
from evaluate import compute_detection_metrics  # noqa: E402
from feature_selection import (  # noqa: E402
    adaptive_mi_filter,
    type_aware_redundancy_filter,
)
from final_model import train_final_lightgbm  # noqa: E402
from synth_categorical_hypothesis import (  # noqa: E402
    _nonmonotone_permutation,
    categorical_pair_fraction,
    encode_for_lgbm,
    jaccard,
    mi_top_k,
)
from revision_experiments.revision_paths import (  # noqa: E402
    REVISION_JSON,
    REVISION_TABLES,
    ensure_revision_dirs,
)

LABEL = "label"
SEEDS = [42, 123, 456, 789, 1024]
G = 8
N_SAMPLES = 9000
TAU = config.REDUNDANCY_TAU


def _load_real_categorical_pool() -> list[np.ndarray]:
    """读取真实 TON-IoT 训练集中整数编码的类别字段。"""
    meta = json.loads(
        (config.SPLIT_DIR / "main_preprocess_metadata.json").read_text()
    )
    cat_cols = meta["categorical_columns"]
    train = pd.read_csv(config.SPLIT_DIR / "main_train.csv")
    pool = []
    for c in cat_cols:
        codes = train[c].dropna().values
        uniq = np.unique(codes)
        # 保留基数可用且非退化的字段。
        if 3 <= len(uniq) <= 60:
            pool.append(codes.astype(int))
    if not pool:  # 安全回退
        pool = [train[cat_cols[0]].dropna().astype(int).values]
    return pool


def _sample_real_categorical(pool_col: np.ndarray, n: int, rng) -> tuple[np.ndarray, int]:
    """将真实类别字段重采样为 n 个值，并重新映射到 0..K-1。"""
    sampled = rng.choice(pool_col, size=n, replace=True)
    uniq = np.unique(sampled)
    remap = {v: i for i, v in enumerate(uniq)}
    codes = np.array([remap[v] for v in sampled], dtype=int)
    return codes, len(uniq)


def generate_realistic(n_cat: int, seed: int, pool: list[np.ndarray]):
    rng = np.random.default_rng(seed)
    n_num = G - n_cat
    cols, registry = {}, []
    logit = np.zeros(N_SAMPLES)
    for g in range(n_num):
        latent = rng.standard_normal(N_SAMPLES)
        beta = 1.25 + 0.1 * rng.standard_normal()
        logit += beta * latent
        cols[f"num{g}"] = latent
        cols[f"num{g}_dup"] = latent + 0.03 * rng.standard_normal(N_SAMPLES)
        registry += [{"feature": f"num{g}", "final_type": "numeric"},
                     {"feature": f"num{g}_dup", "final_type": "numeric"}]
    for g in range(n_cat):
        pool_col = pool[g % len(pool)]
        codes, K = _sample_real_categorical(pool_col, N_SAMPLES, rng)
        effect = rng.standard_normal(max(K, 2))
        effect -= effect.mean()
        effect /= (effect.std() + 1e-9)
        beta = 1.05 + 0.1 * rng.standard_normal()
        logit += beta * effect[codes]
        perm = _nonmonotone_permutation(K, rng)
        cols[f"cat{g}"] = np.array([f"c{v}" for v in codes], dtype=object)
        cols[f"cat{g}_dup"] = np.array([f"c{perm[v]}" for v in codes], dtype=object)
        registry += [{"feature": f"cat{g}", "final_type": "categorical"},
                     {"feature": f"cat{g}_dup", "final_type": "categorical"}]
    logit = (logit - logit.mean()) / (logit.std() + 1e-9)
    p = 1.0 / (1.0 + np.exp(-2.3 * logit))
    y = (rng.random(N_SAMPLES) < p).astype(int)
    df = pd.DataFrame(cols)
    df[LABEL] = y
    return df, registry


def run_setting(n_cat: int, seed: int, pool) -> dict:
    df, registry = generate_realistic(n_cat, seed, pool)
    type_lookup = {e["feature"]: e["final_type"] for e in registry}
    feat_cols = [c for c in df.columns if c != LABEL]
    train_df, test_df = train_test_split(
        df, test_size=0.3, random_state=seed, stratify=df[LABEL])
    X_train = train_df[feat_cols].reset_index(drop=True)
    y_train = train_df[LABEL].astype(int).reset_index(drop=True)
    X_test = test_df[feat_cols].reset_index(drop=True)
    y_test = test_df[LABEL].astype(int).reset_index(drop=True)

    stage1 = adaptive_mi_filter(X_train, y_train, registry, random_state=seed)
    mi_scores = stage1["mi_scores"]
    candidates = list(feat_cols)
    cat_frac = categorical_pair_fraction(candidates, type_lookup)

    ta = type_aware_redundancy_filter(X_train, candidates, registry, mi_scores, tau=TAU)
    ta_sel = mi_top_k(ta["kept_features"], mi_scores, G)
    fp_kept = pearson_only_redundancy_filter(
        X_train, candidates, mi_scores, type_lookup, tau=TAU)
    fp_sel = mi_top_k(fp_kept, mi_scores, G)
    Xtr_enc, Xte_enc = encode_for_lgbm(X_train, X_test, registry)

    def eval_set(sel):
        model, _ = train_final_lightgbm(
            Xtr_enc[sel], y_train, n_iter=12, cv=3, random_state=seed)
        m = compute_detection_metrics(
            y_test, model.predict(Xte_enc[sel]),
            model.predict_proba(Xte_enc[sel])[:, 1])
        return round(float(m["macro_f1"]), 4)

    return {
        "seed": seed, "n_cat_groups": n_cat,
        "categorical_pair_fraction": round(cat_frac, 4),
        "selection_divergence": round(1.0 - jaccard(ta_sel, fp_sel), 4),
        "macro_f1_type_aware": eval_set(ta_sel),
        "macro_f1_forced_pearson": eval_set(fp_sel),
    }


def main() -> int:
    ensure_revision_dirs()
    pool = _load_real_categorical_pool()
    rows = [run_setting(n, s, pool) for n in [0, 2, 4, 6, 8] for s in SEEDS]
    for r in rows:
        r["macro_f1_gap"] = round(
            r["macro_f1_type_aware"] - r["macro_f1_forced_pearson"], 4)

    summary = {}
    for n in sorted({r["n_cat_groups"] for r in rows}):
        grp = [r for r in rows if r["n_cat_groups"] == n]
        div = np.array([r["selection_divergence"] for r in grp])
        gap = np.array([r["macro_f1_gap"] for r in grp])
        summary[n] = {
            "categorical_pair_fraction": grp[0]["categorical_pair_fraction"],
            "selection_divergence_mean": round(float(div.mean()), 4),
            "selection_divergence_std": round(float(div.std()), 4),
            "macro_f1_gap_mean": round(float(gap.mean()), 4),
            "macro_f1_gap_std": round(float(gap.std()), 4),
        }
    summary_rows = [{"n_cat_groups": n, **v} for n, v in summary.items()]
    pd.DataFrame(summary_rows).to_csv(
        REVISION_TABLES / "synth_hypothesis_h_realistic.csv", index=False)
    (REVISION_JSON / "synth_hypothesis_h_realistic.json").write_text(
        json.dumps({"marginal_source": "TON-IoT empirical categorical columns",
                    "seeds": SEEDS, "per_seed_rows": rows,
                    "summary": summary_rows}, indent=2), encoding="utf-8")
    print(pd.DataFrame(summary_rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
