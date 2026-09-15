"""Regenerate manuscript Figures 2-4 from the reviewer-facing JSON export."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ["MPLCONFIGDIR"] = str(ROOT / "build/matplotlib-cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

DATA = json.loads((ROOT / "results/figure_data.json").read_text(encoding="utf-8"))
BLUE, RED, GREEN, INK = "#245c85", "#a13a32", "#3f7656", "#455059"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10.3,
    "axes.labelsize": 10.5, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "path.simplify": False,
    "axes.linewidth": 0.8, "savefig.facecolor": "white",
})


def save(fig, output, name):
    output.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "eps", "png"):
        kwargs = {"dpi": 220} if ext == "png" else {}
        fig.savefig(output / f"{name}.{ext}", facecolor="white", **kwargs)
    plt.close(fig)


def figure2(output):
    data = DATA["Fig2"]
    fig = plt.figure(figsize=(6.9, 2.35))
    ax = fig.add_axes([0.085, 0.23, 0.89, 0.595])
    for part, label, color, style in (
        ("val_select", "Validation", BLUE, "-"),
        ("test", "Test", RED, "--"),
    ):
        rows = data["curves"][part]
        assert len(rows) == 999
        ax.plot([r["threshold"] for r in rows], [r["macro_f1"] for r in rows],
                color=color, ls=style, lw=1.5, label=label)
    values = data["operating_points"]
    points = [
        ("V", values["validation_owned_threshold"],
         values["validation_owned_test_macro_f1"], BLUE, "o"),
        ("P", 0.5, values["canonical_test_macro_f1"], INK, "s"),
        ("O", values["test_owned_threshold"],
         values["test_owned_test_macro_f1"], RED, "D"),
    ]
    for name, x, y, color, marker in points:
        ax.axvline(x, ls=":", color=color, lw=0.8)
        ax.plot(x, y, marker=marker, color=color, ms=5, zorder=6)
        offset = (-10, -16) if name == "V" else (2, -16) if name == "P" else (5, 7)
        ax.annotate(name, (x, y), xytext=offset, textcoords="offset points",
                    color=color, fontsize=10.7, weight="bold")
    delta_ov = points[2][2] - points[0][2]
    delta_op = points[2][2] - points[1][2]
    ax.text(0.76, 0.763, rf"$\Delta_{{OV}}={delta_ov:.4f}$", color=RED, fontsize=10.6)
    ax.text(0.76, 0.707, rf"$\Delta_{{OP}}={delta_op:.4f}$", color=INK, fontsize=10.6)
    ax.set(xlim=(0, 1), ylim=(0.65, 1), xlabel="Threshold t", ylabel="Macro-F1")
    ax.set_xticks([0, .2, .4, .6, .8, 1])
    ax.set_yticks([.7, .8, .9, 1])
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left",
               bbox_to_anchor=(0.077, 1), ncol=2, frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    save(fig, output, "Fig2")


def figure3(output):
    data = DATA["Fig3"]
    fig = plt.figure(figsize=(6.9, 3.25))
    axes = [fig.add_axes([.08, .37, .395, .43]), fig.add_axes([.57, .37, .395, .43])]
    for ax, key, title, limits, ticks in (
        (axes[0], "aux", "UNSW-NB15", (.885, .942), [.89, .90, .91, .92, .93, .94]),
        (axes[1], "main", "TON-IoT", (.9894, 1.0005), [.990, .992, .994, .996, .998, 1]),
    ):
        item = data[key]
        k = item["k"]
        ax.plot(k, item["validation"], "-o", color=BLUE, markerfacecolor="white",
                ms=4.2, lw=1.35)
        ax.plot(k, item["test"], "-s", color=RED, ms=4, lw=1.35)
        ax.axvline(item["mi_selected_k"], color=INK, lw=.95, ls=":")
        ax.axhline(item["full_test"], color=GREEN, lw=1.15, ls="--")
        ax.set(xlim=(4.3, 19.1), ylim=limits, xlabel="MI-path monitored fields, k",
               ylabel="Macro-F1", title=title)
        ax.set_xticks(k)
        ax.set_yticks(ticks)
        ax.grid(axis="y", color="#E3E7EA", lw=.55)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.text(4.6, item["full_test"] + (.0012 if key == "aux" else .00025),
                f"Full input ({item['full_k']} fields): {item['full_test']:.4f}",
                color=GREEN, fontsize=8.3, ha="left")
    axes[0].annotate(f"{data['aux']['test'][1]:.4f}",
                     (10, data["aux"]["test"][1]), xytext=(-16, -17),
                     textcoords="offset points", color=RED, fontsize=8.8)
    axes[0].annotate(f"{data['aux']['test'][-1]:.4f}",
                     (18, data["aux"]["test"][-1]), xytext=(-40, -17),
                     textcoords="offset points", color=RED, fontsize=8.8)
    handles = [
        Line2D([0], [0], color=BLUE, marker="o", markerfacecolor="white",
               lw=1.35, label="Validation Macro-F1"),
        Line2D([0], [0], color=RED, marker="s", lw=1.35,
               label="Held-out Macro-F1"),
        Line2D([0], [0], color=GREEN, lw=1.15, ls="--",
               label="Full-input held-out reference"),
        Line2D([0], [0], color=INK, lw=.95, ls=":",
               label="Validation-selected MI-path budget"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.08, .995),
               ncol=2, frameon=False, fontsize=8.65, columnspacing=1.2)
    edge = data["edge"]
    assert edge["k"] == [5, 10] and edge["validation"] == edge["test"] == [1, 1]
    fig.text(.08, .155, "Edge-IIoTset (saturation): validation = held-out = 1.0000 at k = 5, 10.",
             fontsize=8.8)
    fig.text(.08, .095, "Full input (45 fields): held-out = 1.0000; validation-selected MI-path budget: 5.",
             fontsize=8.8)
    save(fig, output, "Fig3")


def figure4(output):
    data = DATA["Fig4"]
    values = [data["selected"]["macro_f1"],
              data["single_mqtt_protoname"]["macro_f1"],
              data["remove_selected_mqtt_trio"]["macro_f1"]]
    fig = plt.figure(figsize=(5.5, 2.1))
    ax = fig.add_axes([.14, .27, .83, .69])
    bars = ax.bar([0, 1, 2], values, width=.52,
                  color=["#5B748E", "white", "#B9C6D2"],
                  edgecolor="#334C63", linewidth=.9)
    bars[1].set_hatch("///")
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, value + .025,
                f"{value:.4f}", ha="center", fontsize=10.5)
    ax.set(xlim=(-.6, 2.6), ylim=(0, 1.16), ylabel="Test Macro-F1")
    ax.set_yticks([0, .25, .5, .75, 1], ["0", "0.25", "0.50", "0.75", "1.00"])
    ax.set_xticks([0, 1, 2], ["Selected interface\n5 fields",
                             "mqtt.protoname\n1 field",
                             "MQTT trio removed\n2 fields"])
    ax.tick_params(axis="x", length=0, pad=5, labelsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    save(fig, output, "Fig4")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build/figures")
    args = parser.parse_args()
    figure2(args.output)
    figure3(args.output)
    figure4(args.output)
    print("Regenerated Fig2-Fig4 in", args.output)
