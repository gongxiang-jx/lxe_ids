"""Generate paper-optimization figures from existing output artifacts.

Figures produced:
  1. fig_multibench_overview.png  -- 3-dataset performance-lightweight overview
  2. fig_ece_before_after.png     -- 3-dataset ECE before/after calibration
  3. fig_shortcut_robustness.png  -- TON-IoT no-port ablation (only completed ablation)

All numeric values are read from existing JSON/CSV files under outputs/tables/.
Annotation strings embed values read from those same files at runtime.
"""

from __future__ import annotations

import json
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TABLE_DIR = ROOT / "outputs" / "tables"
OUT_FIG_DIR = ROOT / "outputs" / "figures"
PAPER_FIG_DIR = ROOT / "paper" / "figures"

# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------

def _read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def _read_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_multibench() -> dict:
    """Return per-dataset dict from table4_multibench_summary.csv."""
    rows = _read_csv(TABLE_DIR / "table4_multibench_summary.csv")
    out = {}
    for r in rows:
        ds = r["Dataset"]
        out[ds] = {
            "macro_f1": float(r["Test_Macro_F1"]),
            "reduction_pct": float(r["Feature_reduction_ratio"]) * 100,
            "latency_ms": float(r["Latency_ms_mean"]),
            "latency_std": float(r["Latency_ms_std"]),
            "model_size_mb": float(r["Model_size_MB"]),
            "ece_after": float(r["ECE_after"]),
            "k_star": int(r["k_star"]),
            "orig_features": int(r["Original_features"]),
        }
    return out


def load_ece_data() -> dict:
    """Return per-dataset ECE before/after from calibration JSONs."""
    calib_map = {
        "TON-IoT": "main_calibration_evaluation.json",
        "UNSW-NB15": "aux_calibration_evaluation.json",
        "Edge-IIoTset": "edge_calibration_evaluation.json",
    }
    out = {}
    for ds, fname in calib_map.items():
        data = _read_json(TABLE_DIR / fname)
        tm = data["test_metrics"]
        out[ds] = {
            "ece_before": float(tm["ece_before"]),
            "ece_after": float(tm["ece_after"]),
        }
    return out


def load_no_port_ablation() -> dict:
    """Return TON-IoT no-port ablation comparison."""
    data = _read_json(TABLE_DIR / "day16_no_port_ablation.json")
    return {
        "baseline_macro_f1": float(data["baseline"]["macro_f1"]),
        "baseline_ece_after": float(data["baseline"]["ece_after"]),
        "baseline_k_star": int(data["baseline"]["k_star"]),
        "ablation_macro_f1": float(data["test_metrics"]["macro_f1"]),
        "ablation_ece_after": float(data["test_metrics"]["ece_after"]),
        "ablation_k_star": int(data["k_star_no_port"]),
        "headline": data["headline_finding"],
    }


def load_no_protoshortcut_ablation() -> dict:
    """Return Edge-IIoTset no-protocol-shortcut ablation comparison."""
    data = _read_json(TABLE_DIR / "day16_no_protoshortcut_ablation.json")
    return {
        "baseline_macro_f1": float(data["baseline"]["macro_f1"]),
        "baseline_ece_after": float(data["baseline"]["ece_after"]),
        "baseline_k_star": int(data["baseline"]["k_star"]),
        "ablation_macro_f1": float(data["test_metrics"]["macro_f1"]),
        "ablation_ece_after": float(data["test_metrics"]["ece_after"]),
        "ablation_k_star": int(data["k_star_no_protoshortcut"]),
        "headline": data["headline_finding"],
    }


# ---------------------------------------------------------------------------
# Style helpers
# ---------------------------------------------------------------------------

DATASET_LABELS = ["TON-IoT", "UNSW-NB15", "Edge-IIoTset"]
DATASET_SHORT = ["TON-IoT", "UNSW-NB15", "Edge-IIoTset"]
COLORS = ["#2c7bb6", "#d7191c", "#fdae61"]  # blue, red, orange


def _save_and_copy(fname: str):
    """Save current figure to both outputs/figures/ and paper/figures/."""
    for d in (OUT_FIG_DIR, PAPER_FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)
        plt.savefig(d / fname, dpi=200, bbox_inches="tight", pad_inches=0.15)
    print(f"  Saved {fname}")


def _fmt_val(v: float) -> str:
    """Format a value for bar annotation, avoiding unicode."""
    if abs(v) < 1e-9:
        return "~0"
    if v >= 100:
        return f"{v:.1f}"
    if v >= 1:
        return f"{v:.3f}" if v < 10 else f"{v:.2f}"
    return f"{v:.4f}"


def _ece_arrow(before: float, after: float) -> str:
    """Return ASCII arrow indicating direction of change."""
    diff = after - before
    if abs(diff) < 1e-6:
        return "->"  # no meaningful change
    if diff > 0:
        return "up"   # ECE increased (worse)
    return "down"     # ECE decreased (better)


# ---------------------------------------------------------------------------
# Figure 1: Multi-benchmark performance-lightweight overview
# ---------------------------------------------------------------------------

def make_multibench_overview():
    """Horizontal grouped bar chart: Macro-F1, Reduction%, Latency, Size, ECE."""
    mb = load_multibench()

    metrics = [
        ("Macro-F1", [mb[d]["macro_f1"] for d in DATASET_LABELS], None),
        ("Feat. Reduction (%)", [mb[d]["reduction_pct"] for d in DATASET_LABELS], None),
        ("Latency (ms)", [mb[d]["latency_ms"] for d in DATASET_LABELS],
         [mb[d]["latency_std"] for d in DATASET_LABELS]),
        ("Model Size (MB)", [mb[d]["model_size_mb"] for d in DATASET_LABELS], None),
        ("ECE (after cal.)", [mb[d]["ece_after"] for d in DATASET_LABELS], None),
    ]

    fig, axes = plt.subplots(1, 5, figsize=(16, 4.2))
    fig.suptitle("LXE-IDS Multi-Benchmark Performance and Lightweight Overview",
                 fontsize=13, fontweight="bold", y=1.02)

    for ax, (title, vals, errs) in zip(axes, metrics):
        bars = ax.bar(DATASET_SHORT, vals, color=COLORS, edgecolor="white", linewidth=0.6)
        if errs is not None:
            ax.errorbar(range(3), vals, yerr=errs, fmt="none", ecolor="#333333",
                        capsize=6, linewidth=1.0)
        for bar, v in zip(bars, vals):
            label = _fmt_val(v)
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f" {label}", ha="center", va="bottom", fontsize=8,
                    fontweight="bold")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ymax = max(vals) if max(vals) > 0 else 1
        ax.set_ylim(0, ymax * 1.22)
        ax.tick_params(axis="x", labelsize=8, rotation=20)

    fig.tight_layout()
    _save_and_copy("fig_multibench_overview.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: ECE before/after calibration (three datasets)
# ---------------------------------------------------------------------------

def make_ece_before_after():
    """Grouped bar: ECE before vs after calibration for each dataset."""
    ece = load_ece_data()

    x = np.arange(3)
    width = 0.32

    before_vals = [ece[d]["ece_before"] for d in DATASET_LABELS]
    after_vals = [ece[d]["ece_after"] for d in DATASET_LABELS]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars1 = ax.bar(x - width/2, before_vals, width, label="ECE Before Calibration",
                   color="#d7191c", edgecolor="white", linewidth=0.6)
    bars2 = ax.bar(x + width/2, after_vals, width, label="ECE After Calibration (Isotonic)",
                   color="#2c7bb6", edgecolor="white", linewidth=0.6)

    # Annotate before bars
    for bar, v in zip(bars1, before_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                f"{v:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Annotate after bars with direction vs corresponding before value
    for i, (bar, after_v) in enumerate(zip(bars2, after_vals)):
        before_v = before_vals[i]
        direction = _ece_arrow(before_v, after_v)
        if abs(after_v - before_v) > 1e-6:
            color = "#d7191c" if after_v > before_v else "#2c7bb6"
        else:
            color = "#666666"
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                f"{direction} {after_v:.4f}", ha="center", va="bottom", fontsize=8.5,
                fontweight="bold", color=color)

    ax.set_xticks(x)
    ax.set_xticklabels(DATASET_SHORT, fontsize=11)
    ax.set_ylabel("Expected Calibration Error (ECE)", fontsize=11)
    ax.set_title("ECE Before vs After Isotonic Calibration (Three Benchmarks)",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    # Annotation for UNSW worsening -- values read from data, not hardcoded
    unsw_before = ece["UNSW-NB15"]["ece_before"]
    unsw_after = ece["UNSW-NB15"]["ece_after"]
    annot_text = (
        f"UNSW-NB15: calibration worsens ECE\n"
        f"({unsw_before:.4f} -> {unsw_after:.4f}) due to\n"
        f"distribution shift between\n"
        f"val_calib and official test split"
    )
    ax.annotate(annot_text,
                xy=(1, unsw_after), xytext=(1.55, 0.10),
                fontsize=7.5, color="#d7191c",
                arrowprops=dict(arrowstyle="->", color="#d7191c", lw=1.2),
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff5f5",
                          edgecolor="#d7191c", alpha=0.85))

    fig.tight_layout()
    _save_and_copy("fig_ece_before_after.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Shortcut robustness (TON-IoT no-port ablation only)
# ---------------------------------------------------------------------------

def make_shortcut_robustness():
    """Two-row shortcut robustness figure:
    top    = TON-IoT no-port ablation (port features largely substitutable),
    bottom = Edge-IIoTset no-protocol-shortcut ablation (MQTT fields load-bearing).
    """
    no_port = load_no_port_ablation()
    no_proto = load_no_protoshortcut_ablation()

    fig, axes = plt.subplots(2, 3, figsize=(12, 8.0))
    fig.suptitle("Shortcut Robustness Stress Tests",
                 fontsize=12, fontweight="bold", y=0.99)

    baseline_color = "#2c7bb6"
    ablation_color = "#fdae61"

    def _row(axrow, data, cats, title, f1_lo):
        # Panel A: Macro-F1
        ax = axrow[0]
        vals = [data["baseline_macro_f1"], data["ablation_macro_f1"]]
        bars = ax.bar(cats, vals, color=[baseline_color, ablation_color], edgecolor="white")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f" {v:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
        ax.set_title(f"{title}: Macro-F1", fontsize=10, fontweight="bold")
        ax.set_ylim(f1_lo, 1.0 + (1.0 - f1_lo) * 0.12)
        delta = data["baseline_macro_f1"] - data["ablation_macro_f1"]
        ax.text(0.5, 0.04, f"Delta = {delta:.4f}", ha="center", fontsize=9,
                color="#666666", transform=ax.transAxes)

        # Panel B: ECE after calibration
        ax = axrow[1]
        vals_ece = [data["baseline_ece_after"], data["ablation_ece_after"]]
        bars = ax.bar(cats, vals_ece, color=[baseline_color, ablation_color], edgecolor="white")
        for bar, v in zip(bars, vals_ece):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f" {v:.6f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
        ax.set_title(f"{title}: ECE (after calibration)", fontsize=10, fontweight="bold")

        # Panel C: Feature count
        ax = axrow[2]
        vals_k = [data["baseline_k_star"], data["ablation_k_star"]]
        bars = ax.bar(cats, vals_k, color=[baseline_color, ablation_color], edgecolor="white")
        for bar, v in zip(bars, vals_k):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f"  {v} features", ha="center", va="bottom", fontsize=10, fontweight="bold")
        ax.set_title(f"{title}: Selected Features (k*)", fontsize=10, fontweight="bold")

    _row(axes[0],
         no_port,
         ["LXE-IDS\n(with ports)", "No-Port\nAblation"],
         "TON-IoT no-port",
         f1_lo=0.98)
    _row(axes[1],
         no_proto,
         ["LXE-IDS\n(with MQTT)", "No-Protocol\nAblation"],
         "Edge-IIoTset no-protocol",
         f1_lo=0.88)

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    _save_and_copy("fig_shortcut_robustness.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Generating paper-optimization figures from existing artifacts...")
    print("  [1/3] Multi-benchmark overview")
    make_multibench_overview()
    print("  [2/3] ECE before/after")
    make_ece_before_after()
    print("  [3/3] Shortcut robustness (TON no-port only)")
    make_shortcut_robustness()
    print("Done. Figures saved to outputs/figures/ and paper/figures/")


if __name__ == "__main__":
    main()
