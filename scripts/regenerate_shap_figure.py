"""Regenerate figure3_shap_global_main.png with clean layout.

Reads the existing Final LightGBM model and test data, computes SHAP values
via TreeExplainer, and produces a publication-quality bar + beeswarm figure
with no text overlap. All data comes from existing artifacts.

Output: outputs/figures/figure3_shap_global_main.png
        paper/figures/figure3_shap_global_main.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import config

OUT_FIG = config.OUTPUT_FIGURE_DIR
PAPER_FIG = ROOT / "paper" / "figures"
SUBSET_SIZE = 5000
RANDOM_STATE = 42


def stratified_subset(df: pd.DataFrame, n: int) -> pd.DataFrame:
    if n >= len(df):
        return df.copy()
    return (
        df.groupby("label", group_keys=False)
        .apply(lambda g: g.sample(
            n=int(round(n * len(g) / len(df))),
            random_state=RANDOM_STATE,
        ))
        .reset_index(drop=True)
    )


def main():
    # Load model and features
    model_path = config.MODEL_DIR / "final_lgbm_main.joblib"
    model = joblib.load(model_path)

    topk_path = config.OUTPUT_TABLE_DIR / "main_topk_selection_full.json"
    import json
    topk = json.loads(topk_path.read_text(encoding="utf-8"))
    features = topk["selected_features_at_k_star"]

    test_df = pd.read_csv(config.SPLIT_DIR / "main_test.csv")
    subset = stratified_subset(test_df, SUBSET_SIZE)
    X = subset[features]

    # Compute SHAP
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X)
    if isinstance(shap_vals, list):
        sv = shap_vals[1] if len(shap_vals) == 2 else shap_vals[0]
    elif isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3:
        sv = shap_vals[..., 1]
    else:
        sv = shap_vals

    # Mean |SHAP| ranking
    mean_abs = np.mean(np.abs(sv), axis=0)
    sort_idx = np.argsort(-mean_abs)
    sorted_features = [features[i] for i in sort_idx]
    sorted_mean = mean_abs[sort_idx]
    sorted_sv = sv[:, sort_idx]
    sorted_X = X.iloc[:, sort_idx]

    print("SHAP shape:", sv.shape)
    print("Top-5 features by mean|SHAP|:")
    for i in range(min(5, len(sorted_features))):
        print(f"  {sorted_features[i]}: {sorted_mean[i]:.4f}")

    rng = np.random.default_rng(RANDOM_STATE)

    # ---- Plot ----
    fig = plt.figure(figsize=(12, 5), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, wspace=0.45)

    # (a) Mean |SHAP| bar chart
    ax_bar = fig.add_subplot(gs[0, 0])
    y_pos = np.arange(len(sorted_features))
    ax_bar.barh(y_pos, sorted_mean, color="#2c7bb6", height=0.65, edgecolor="white", linewidth=0.3)
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(sorted_features, fontsize=8)
    ax_bar.invert_yaxis()
    ax_bar.set_xlabel("mean(|SHAP|)", fontsize=9)
    ax_bar.set_title("(a) Mean |SHAP|", fontsize=10, fontweight="bold")
    ax_bar.tick_params(axis="x", labelsize=8)
    ax_bar.grid(axis="x", alpha=0.3, linestyle="--")

    # (b) Beeswarm
    ax_swarm = fig.add_subplot(gs[0, 1])
    # Manual beeswarm: for each feature, scatter points with jitter
    n_samples, n_feats = sorted_sv.shape
    for j in range(n_feats):
        vals = sorted_sv[:, j]
        feature_vals = sorted_X.iloc[:, j].values
        # Normalize feature values to [0,1] for color mapping
        vmin, vmax = feature_vals.min(), feature_vals.max()
        if vmax > vmin:
            normed = (feature_vals - vmin) / (vmax - vmin)
        else:
            normed = np.zeros_like(feature_vals)
        # Vertical jitter
        y_jitter = np.full(n_samples, j) + rng.uniform(-0.25, 0.25, n_samples)
        colors = plt.cm.RdYlBu_r(0.2 + 0.6 * normed)
        ax_swarm.scatter(vals, y_jitter, c=colors, s=4, alpha=0.6, linewidths=0,
                         rasterized=True)

    ax_swarm.set_yticks(np.arange(n_feats))
    ax_swarm.set_yticklabels(sorted_features, fontsize=8)
    ax_swarm.invert_yaxis()
    ax_swarm.axvline(0, color="black", linewidth=0.5)
    ax_swarm.set_xlabel("SHAP value", fontsize=9)
    ax_swarm.set_title("(b) Beeswarm", fontsize=10, fontweight="bold")
    ax_swarm.tick_params(axis="x", labelsize=8)
    ax_swarm.grid(axis="x", alpha=0.3, linestyle="--")

    # Colorbar
    sm = plt.cm.ScalarMappable(
        cmap="RdYlBu_r",
        norm=plt.Normalize(vmin=0, vmax=1),
    )
    cbar = fig.colorbar(sm, ax=ax_swarm, shrink=0.55, aspect=20, pad=0.02)
    cbar.set_label("Feature value (low to high)", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    # Save
    for d in (OUT_FIG, PAPER_FIG):
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / "figure3_shap_global_main.png", dpi=200, bbox_inches="tight",
                    pad_inches=0.1)
        print(f"Saved {d / 'figure3_shap_global_main.png'}")
    plt.close(fig)
    print("Done.")


if __name__ == "__main__":
    main()
