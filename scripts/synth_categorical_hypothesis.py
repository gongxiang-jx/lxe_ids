"""Controlled synthetic test of Hypothesis H (Section: Feature Selection Ablation).

Hypothesis H states that on a post-Stage-1 candidate space in which
categorical--categorical and mixed pairs dominate, type-aware redundancy
filtering will (i) select a feature subset whose Jaccard overlap with the
forced-Pearson subset falls well below 1, and (ii) be at least as discriminative
as forced-Pearson at the same budget, with the selection divergence growing
monotonically as the categorical-pair fraction increases.

Design (single swept variable = categorical-pair fraction)
----------------------------------------------------------
We fix the total feature count at ``2 * G`` (``G`` redundant pairs) and only
vary how many of the ``G`` groups are categorical vs numeric. Every group
carries an independent signal about the label plus a redundant copy:

* numeric group: copy = original + small Gaussian noise => |Pearson| ~ 1, so
  BOTH the type-aware filter (Pearson for numeric--numeric) and the forced-
  Pearson baseline drop the copy. No divergence.
* categorical group: copy = a fixed NON-MONOTONE bijection (relabeling) of the
  original. Cramer's V(original, copy) ~ 1 (a permutation contingency table is
  perfectly associated), so the type-aware filter drops the copy; but Pearson on
  the integer codes is ~0, so the forced-Pearson baseline KEEPS the redundant
  copy. Divergence appears here and grows with the number of categorical groups.

Both strategies share Stage 1 (adaptive MI) and the same equal-budget
truncation (rank survivors by Stage-1 MI, take top-k with k = G). Truncation is
MI-deterministic so the comparison isolates the redundancy criterion from SHAP-
ranking variance. All filters and the Final LightGBM protocol are the SAME
implementations used by LXE-IDS (``src/feature_selection.py``,
``src/final_model.py``); nothing is reimplemented here.
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import config
from day16_equal_budget_fs import pearson_only_redundancy_filter
from evaluate import compute_detection_metrics
from feature_selection import (
    adaptive_mi_filter,
    type_aware_redundancy_filter,
)
from final_model import train_final_lightgbm

LABEL = "label"
SEEDS = [42, 123, 456, 789, 1024]
G = 8                       # total redundant groups (=> 16 features, budget k=G)
K = 6                       # categories per categorical feature
N_SAMPLES = 9000
TAU = config.REDUNDANCY_TAU  # 0.90, same as the main pipeline


def _nonmonotone_permutation(k: int, rng: np.random.Generator) -> np.ndarray:
    """Return a permutation of 0..k-1 with near-zero Pearson vs identity."""
    base = np.arange(k)
    best, best_abs = None, 1.0
    for _ in range(400):
        perm = rng.permutation(k)
        if np.all(perm == base):
            continue
        r = abs(np.corrcoef(base, perm)[0, 1])
        if r < best_abs:
            best, best_abs = perm.copy(), r
        if best_abs < 0.05:
            break
    return best


def generate_dataset(n_cat: int, seed: int) -> tuple[pd.DataFrame, list[dict]]:
    """Build a labeled frame with n_cat categorical groups and G-n_cat numeric.

    Each group g contributes an independent term to the label logit, and ships a
    redundant copy (numeric: +noise; categorical: non-monotone relabel).
    """
    rng = np.random.default_rng(seed)
    n_num = G - n_cat
    cols: dict[str, np.ndarray] = {}
    registry: list[dict] = []
    logit = np.zeros(N_SAMPLES)

    # Numeric groups: latent ~ N(0,1); copy = latent + small noise.
    for g in range(n_num):
        latent = rng.standard_normal(N_SAMPLES)
        beta = 1.25 + 0.1 * rng.standard_normal()
        logit += beta * latent
        cols[f"num{g}"] = latent
        cols[f"num{g}_dup"] = latent + 0.03 * rng.standard_normal(N_SAMPLES)
        registry += [
            {"feature": f"num{g}", "final_type": "numeric"},
            {"feature": f"num{g}_dup", "final_type": "numeric"},
        ]

    # Categorical groups: latent category in {0..K-1} with a random per-category
    # effect on the logit; copy = non-monotone bijection of the latent category.
    for g in range(n_cat):
        cat = rng.integers(0, K, size=N_SAMPLES)
        effect = rng.standard_normal(K)
        effect -= effect.mean()
        effect /= (effect.std() + 1e-9)
        beta = 1.05 + 0.1 * rng.standard_normal()
        logit += beta * effect[cat]
        perm = _nonmonotone_permutation(K, rng)
        cols[f"cat{g}"] = np.array([f"c{v}" for v in cat], dtype=object)
        cols[f"cat{g}_dup"] = np.array([f"c{perm[v]}" for v in cat], dtype=object)
        registry += [
            {"feature": f"cat{g}", "final_type": "categorical"},
            {"feature": f"cat{g}_dup", "final_type": "categorical"},
        ]

    # Calibrate to a roughly balanced label with sub-perfect separability.
    logit = (logit - logit.mean()) / (logit.std() + 1e-9)
    p = 1.0 / (1.0 + np.exp(-2.3 * logit))
    y = (rng.random(N_SAMPLES) < p).astype(int)

    df = pd.DataFrame(cols)
    df[LABEL] = y
    return df, registry


def categorical_pair_fraction(candidates: list[str], type_lookup: dict[str, str]) -> float:
    pairs = list(combinations(candidates, 2))
    if not pairs:
        return 0.0
    cat_pairs = sum(
        1 for a, b in pairs
        if type_lookup[a] == "categorical" or type_lookup[b] == "categorical"
    )
    return cat_pairs / len(pairs)


def encode_for_lgbm(
    train: pd.DataFrame, test: pd.DataFrame, registry: list[dict]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    type_lookup = {e["feature"]: e["final_type"] for e in registry}
    cat_cols = [c for c in train.columns if type_lookup.get(c) == "categorical"]
    tr, te = train.copy(), test.copy()
    if cat_cols:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        tr[cat_cols] = enc.fit_transform(train[cat_cols].astype(str))
        te[cat_cols] = enc.transform(test[cat_cols].astype(str))
    return tr, te


def mi_top_k(features: list[str], mi_scores: dict[str, float], k: int) -> list[str]:
    return sorted(
        features, key=lambda f: mi_scores.get(f, 0.0), reverse=True
    )[:k]


def jaccard(a: list[str], b: list[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def run_setting(n_cat: int, seed: int) -> dict:
    df, registry = generate_dataset(n_cat, seed=seed)
    type_lookup = {e["feature"]: e["final_type"] for e in registry}
    feat_cols = [c for c in df.columns if c != LABEL]

    train_df, test_df = train_test_split(
        df, test_size=0.3, random_state=seed, stratify=df[LABEL]
    )
    X_train = train_df[feat_cols].reset_index(drop=True)
    y_train = train_df[LABEL].astype(int).reset_index(drop=True)
    X_test = test_df[feat_cols].reset_index(drop=True)
    y_test = test_df[LABEL].astype(int).reset_index(drop=True)

    # We compute MI scores with the same estimator, but deliberately use the
    # FULL feature set as the post-Stage-1 candidate space. Hypothesis H concerns
    # the redundancy filter's behaviour on a given candidate space; the adaptive
    # MI threshold would otherwise drop a varying number of numeric vs.
    # categorical features and confound the single swept variable.
    stage1 = adaptive_mi_filter(X_train, y_train, registry, random_state=seed)
    mi_scores = stage1["mi_scores"]
    candidates = list(feat_cols)
    cat_frac = categorical_pair_fraction(candidates, type_lookup)

    # Type-aware redundancy (the real LXE-IDS Stage 2), then MI top-k.
    ta = type_aware_redundancy_filter(
        X_train, candidates, registry, mi_scores, tau=TAU,
    )
    ta_sel = mi_top_k(ta["kept_features"], mi_scores, G)

    # Forced-Pearson redundancy (the ablation baseline), then MI top-k.
    fp_kept = pearson_only_redundancy_filter(
        X_train, candidates, mi_scores, type_lookup, tau=TAU,
    )
    fp_sel = mi_top_k(fp_kept, mi_scores, G)

    Xtr_enc, Xte_enc = encode_for_lgbm(X_train, X_test, registry)

    def eval_set(sel: list[str]) -> float:
        model, _ = train_final_lightgbm(
            Xtr_enc[sel], y_train, n_iter=12, cv=3, random_state=seed,
        )
        y_pred = model.predict(Xte_enc[sel])
        y_proba = model.predict_proba(Xte_enc[sel])[:, 1]
        m = compute_detection_metrics(y_test, y_pred, y_proba)
        return round(float(m["macro_f1"]), 4)

    f1_ta = eval_set(ta_sel)
    f1_fp = eval_set(fp_sel)

    # Count distinct groups covered by each selection (a group is a num*/cat* id).
    def groups_covered(sel: list[str]) -> int:
        return len({s.split("_dup")[0] for s in sel})

    return {
        "seed": seed,
        "n_cat_groups": n_cat,
        "categorical_pair_fraction": round(cat_frac, 4),
        "stage1_candidates": len(candidates),
        "type_aware_kept": len(ta["kept_features"]),
        "forced_pearson_kept": len(fp_kept),
        "k_budget": G,
        "selection_jaccard": round(jaccard(ta_sel, fp_sel), 4),
        "selection_divergence": round(1.0 - jaccard(ta_sel, fp_sel), 4),
        "groups_covered_type_aware": groups_covered(ta_sel),
        "groups_covered_forced_pearson": groups_covered(fp_sel),
        "macro_f1_type_aware": f1_ta,
        "macro_f1_forced_pearson": f1_fp,
        "macro_f1_gap": round(f1_ta - f1_fp, 4),
        "type_aware_selected": ta_sel,
        "forced_pearson_selected": fp_sel,
    }


def _mean_std(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    return {
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std(ddof=0)), 4),
    }


def aggregate_by_n_cat(per_seed_rows: list[dict]) -> list[dict]:
    grouped: dict[int, list[dict]] = {}
    for row in per_seed_rows:
        grouped.setdefault(row["n_cat_groups"], []).append(row)

    summary = []
    for n_cat in sorted(grouped):
        rows = grouped[n_cat]
        div = _mean_std([r["selection_divergence"] for r in rows])
        gap = _mean_std([r["macro_f1_gap"] for r in rows])
        f1_ta = _mean_std([r["macro_f1_type_aware"] for r in rows])
        f1_fp = _mean_std([r["macro_f1_forced_pearson"] for r in rows])
        cov_ta = _mean_std([r["groups_covered_type_aware"] for r in rows])
        cov_fp = _mean_std([r["groups_covered_forced_pearson"] for r in rows])
        fp_kept = _mean_std([r["forced_pearson_kept"] for r in rows])
        ta_kept = _mean_std([r["type_aware_kept"] for r in rows])
        summary.append({
            "n_cat_groups": n_cat,
            "categorical_pair_fraction": rows[0]["categorical_pair_fraction"],
            "n_seeds": len(rows),
            "forced_pearson_kept_mean": fp_kept["mean"],
            "forced_pearson_kept_std": fp_kept["std"],
            "type_aware_kept_mean": ta_kept["mean"],
            "type_aware_kept_std": ta_kept["std"],
            "groups_covered_type_aware_mean": cov_ta["mean"],
            "groups_covered_type_aware_std": cov_ta["std"],
            "groups_covered_forced_pearson_mean": cov_fp["mean"],
            "groups_covered_forced_pearson_std": cov_fp["std"],
            "selection_divergence_mean": div["mean"],
            "selection_divergence_std": div["std"],
            "macro_f1_type_aware_mean": f1_ta["mean"],
            "macro_f1_type_aware_std": f1_ta["std"],
            "macro_f1_forced_pearson_mean": f1_fp["mean"],
            "macro_f1_forced_pearson_std": f1_fp["std"],
            "macro_f1_gap_mean": gap["mean"],
            "macro_f1_gap_std": gap["std"],
        })
    return summary


def _plot_with_band(
    ax,
    xs: list[float],
    mean: list[float],
    std: list[float],
    *,
    color: str,
    marker: str,
    linestyle: str,
    label: str,
) -> None:
    arr_mean = np.asarray(mean, dtype=float)
    arr_std = np.asarray(std, dtype=float)
    ax.plot(xs, arr_mean, marker=marker, linestyle=linestyle, color=color, label=label)
    ax.fill_between(
        xs,
        arr_mean - arr_std,
        arr_mean + arr_std,
        color=color,
        alpha=0.18,
        linewidth=0,
    )


def main() -> int:
    sweep = [0, 2, 4, 6, 8]
    per_seed_rows = [
        run_setting(n_cat, seed)
        for n_cat in sweep
        for seed in SEEDS
    ]
    summary_rows = aggregate_by_n_cat(per_seed_rows)

    for row in summary_rows:
        print(
            f"n_cat={row['n_cat_groups']} catFrac={row['categorical_pair_fraction']:.2f} "
            f"div={row['selection_divergence_mean']:.4f}±{row['selection_divergence_std']:.4f} "
            f"gap={row['macro_f1_gap_mean']:+.4f}±{row['macro_f1_gap_std']:.4f} "
            f"cover TA={row['groups_covered_type_aware_mean']:.2f}/{G} "
            f"FP={row['groups_covered_forced_pearson_mean']:.2f}/{G}"
        )

    out = {
        "experiment": "synthetic_hypothesis_h",
        "seeds": SEEDS,
        "n_groups": G,
        "categories_per_categorical_feature": K,
        "n_samples": N_SAMPLES,
        "tau": TAU,
        "equal_budget_truncation": "MI-deterministic top-k (k=G)",
        "per_seed_rows": per_seed_rows,
        "summary_rows": summary_rows,
    }
    tbl_dir = config.OUTPUT_TABLE_DIR
    tbl_dir.mkdir(parents=True, exist_ok=True)
    (tbl_dir / "synth_hypothesis_h.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )

    per_seed_df = pd.DataFrame([
        {k: v for k, v in r.items() if not isinstance(v, list)} for r in per_seed_rows
    ])
    summary_df = pd.DataFrame(summary_rows)
    per_seed_df.to_csv(tbl_dir / "synth_hypothesis_h_per_seed.csv", index=False)
    summary_df.to_csv(tbl_dir / "synth_hypothesis_h.csv", index=False)

    xs = [r["categorical_pair_fraction"] for r in summary_rows]
    div_mean = [r["selection_divergence_mean"] for r in summary_rows]
    div_std = [r["selection_divergence_std"] for r in summary_rows]
    gap_mean = [r["macro_f1_gap_mean"] for r in summary_rows]
    gap_std = [r["macro_f1_gap_std"] for r in summary_rows]

    fig, ax1 = plt.subplots(figsize=(6.4, 4.0))
    c1, c2 = "#1f4e79", "#b5651d"
    _plot_with_band(
        ax1, xs, div_mean, div_std,
        color=c1, marker="o", linestyle="-",
        label="Selection divergence (1 - Jaccard)",
    )
    ax1.set_xlabel("Categorical-pair fraction of post-Stage-1 candidates")
    ax1.set_ylabel("Selection divergence (1 - Jaccard)", color=c1)
    ax1.tick_params(axis="y", labelcolor=c1)
    ax1.set_ylim(-0.03, 1.03)
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    _plot_with_band(
        ax2, xs, gap_mean, gap_std,
        color=c2, marker="s", linestyle="--",
        label="Macro-F1 gap (type-aware - forced-Pearson)",
    )
    ax2.set_ylabel("Macro-F1 gap (type-aware - forced-Pearson)", color=c2)
    ax2.tick_params(axis="y", labelcolor=c2)
    ax2.axhline(0.0, color=c2, lw=0.8, alpha=0.5)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)
    fig.tight_layout()
    fig_dir = config.OUTPUT_FIGURE_DIR
    fig_dir.mkdir(parents=True, exist_ok=True)
    paper_fig_dir = ROOT / "paper" / "figures"
    paper_fig_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out_path = fig_dir / f"figure_synth_hypothesis_h.{ext}"
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        paper_path = paper_fig_dir / f"figure_synth_hypothesis_h.{ext}"
        paper_path.write_bytes(out_path.read_bytes())
    plt.close(fig)

    print(f"\nSaved: {tbl_dir / 'synth_hypothesis_h.json'}")
    print(f"Saved: {tbl_dir / 'synth_hypothesis_h.csv'}")
    print(f"Saved: {tbl_dir / 'synth_hypothesis_h_per_seed.csv'}")
    print(f"Saved: {fig_dir / 'figure_synth_hypothesis_h.png'}")
    print(f"Copied: {paper_fig_dir / 'figure_synth_hypothesis_h.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
