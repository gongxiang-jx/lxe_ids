"""Redraw Figure 5 (topk_selection_main) at publication quality.

Parameters tuned for Elsevier:
  - 300 dpi PNG + PDF vector
  - Minimum 10pt readable font in printed double-column width
  - Clean k* annotation (dark text, no residual red micro-text)
  - Data: read-only from existing main_topk_selection_full.json

Usage:
  python scripts/redraw_figure5_main.py
"""

import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import config

DATA_PATH = config.OUTPUT_TABLE_DIR / "main_topk_selection_full.json"
OUT_PNG = config.OUTPUT_FIGURE_DIR / "figure5_topk_selection_main.png"
OUT_PDF = config.OUTPUT_FIGURE_DIR / "figure5_topk_selection_main.pdf"

# --- Publication-quality rcParams ---
plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})


def main():
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))

    per_k = data["per_k_results"]
    score_default = data["score_default"]
    score_sweep = data["score_sweep"]
    k_star = data["k_star"]

    k_vals = [r["k"] for r in per_k]
    f1_vals = [r["val_select_macro_f1"] for r in per_k]
    lat_vals = [r["latency_mean_ms"] for r in per_k]
    lat_std = [r["latency_std_ms"] for r in per_k]

    # Feature-reduction cap: Stage-2 leaves only r_star non-redundant features,
    # so candidate budgets k > r_star are infeasible (no features left to add).
    r_star = int(data["r_star"])
    k_cands_full = data.get("k_candidates_full", k_vals)
    # x-axis extends slightly past r_star to expose the infeasible region without
    # squeezing the two evaluated budgets to the far left.
    x_lo = min(k_vals) - 0.7
    x_hi = r_star + 2.2

    def _shade_infeasible(ax):
        ax.axvspan(r_star, x_hi, facecolor="0.90", edgecolor="0.65",
                   hatch="//", linewidth=0.0, alpha=0.7, zorder=0)
        ax.text(r_star + (x_hi - r_star) / 2.0, 0.5,
                "infeasible\n$k > r^{*}$",
                transform=ax.get_xaxis_transform(),
                ha="center", va="center", fontsize=8.5, color="#555555",
                rotation=0, zorder=1)

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(8, 6.5))

    # ---- Top panel: F1 + Latency ----
    color_f1 = "steelblue"
    color_lat = "darkorange"

    _shade_infeasible(ax_top)
    ax_top.plot(k_vals, f1_vals, "o-", color=color_f1, linewidth=1.8, markersize=7,
                label="val_select Macro-F1")
    ax_top.set_xlabel("Number of features  k")
    ax_top.set_ylabel("Macro-F1  (val_select)", color=color_f1, fontsize=12)
    ax_top.tick_params(axis="y", labelcolor=color_f1)
    ax_top.set_xticks(k_vals)
    ax_top.set_xlim(x_lo, x_hi)
    ax_top.set_ylim(0.993, 0.999)

    ax_top_r = ax_top.twinx()
    ax_top_r.errorbar(k_vals, lat_vals, yerr=lat_std, fmt="s--", color=color_lat,
                      linewidth=1.5, markersize=6, capsize=4,
                      label=r"Latency  (mean $\pm$ std)")
    ax_top_r.set_ylabel("Single-thread latency  (ms)", color=color_lat, fontsize=12)
    ax_top_r.tick_params(axis="y", labelcolor=color_lat)

    # k* vertical line with clean annotation. Here k* coincides with r*, i.e. the
    # selected budget already uses every non-redundant feature.
    ax_top.axvline(k_star, color="#333333", linestyle="--", linewidth=1.2, alpha=0.8)
    k_idx = k_vals.index(k_star) if k_star in k_vals else 0
    y_annot = f1_vals[k_idx]
    kstar_label = (f"$k^* = r^* = {k_star}$\n(all non-redundant\nfeatures used)"
                   if k_star == r_star else f"$k^* = {k_star}$")
    ax_top.annotate(
        kstar_label,
        xy=(k_star, y_annot),
        xytext=(k_star - 4.2, y_annot - 0.0015),
        fontsize=10, fontweight="bold", color="#222222",
        ha="center",
        arrowprops=dict(arrowstyle="->", color="#555555", lw=1.2),
    )

    ax_top.set_title(
        f"Top-$k$ budget selection (TON-IoT, $r^*$={data['r_star']})",
        fontsize=13, fontweight="bold",
    )
    ax_top.grid(alpha=0.25)

    # Merge legends
    lines1, labels1 = ax_top.get_legend_handles_labels()
    lines2, labels2 = ax_top_r.get_legend_handles_labels()
    ax_top.legend(lines1 + lines2, labels1 + labels2, loc="lower right", fontsize=10,
                  framealpha=0.9)

    # ---- Bottom panel: Score(k) curves ----
    _shade_infeasible(ax_bot)
    ax_bot.axhline(0.0, color="0.6", linewidth=0.9, linestyle=":", zorder=1)
    alpha_colors = {0.5: "#1b9e77", 0.6: "#d95f02", 0.7: "#7570b3"}
    for alpha_key, sc in score_sweep.items():
        alpha_val = float(alpha_key.replace("alpha_", ""))
        c = alpha_colors.get(alpha_val, "#333333")
        lw = 2.0 if alpha_val == 0.6 else 1.2
        ax_bot.plot(sc["k_values"], sc["scores"], "o-", color=c, linewidth=lw,
                    markersize=6, label=f"$\\alpha = {alpha_val}$")

    ax_bot.axvline(k_star, color="#333333", linestyle="--", linewidth=1.2, alpha=0.8)
    ax_bot.annotate(
        f"$k^* = {k_star}$  ($\\alpha = 0.6$)",
        xy=(k_star, score_default["best_score"]),
        xytext=(k_star - 3.0, score_default["best_score"] + 0.05),
        fontsize=10, fontweight="bold", color="#222222",
        arrowprops=dict(arrowstyle="->", color="#555555", lw=1.2),
    )
    # Clarify that Score(k=5)=0 is a min--max normalization baseline, not zero
    # detection performance.
    k_min = min(k_vals)
    ax_bot.annotate(
        "min--max baseline:\nScore $=0$ by construction\n(lowest F1 and latency)",
        xy=(k_min, 0.0),
        xytext=(k_min + 0.35, 0.20),
        fontsize=8.5, color="#444444",
        arrowprops=dict(arrowstyle="->", color="#777777", lw=1.0),
    )

    ax_bot.set_xlabel("Number of features  k", fontsize=12)
    ax_bot.set_ylabel("Score($k$)", fontsize=12)
    ax_bot.set_xticks(k_vals)
    ax_bot.set_xlim(x_lo, x_hi)
    ax_bot.set_title(
        f"Score($k$) sensitivity to $\\alpha$  (default $\\alpha = 0.6$)",
        fontsize=13, fontweight="bold",
    )
    ax_bot.legend(fontsize=10, framealpha=0.9)
    ax_bot.grid(alpha=0.25)

    fig.tight_layout()

    # Export
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300, format="png")
    print(f"Saved: {OUT_PNG}")
    fig.savefig(OUT_PDF, format="pdf")
    print(f"Saved: {OUT_PDF}")
    print(f"k* = {k_star}, {len(k_vals)} data points")
    plt.close(fig)


if __name__ == "__main__":
    main()
