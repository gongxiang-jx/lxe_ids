"""Compute multi-dataset prior-shift precision analysis.

Uses existing confusion matrices from final evaluation JSONs.
No retraining, no model loading. Pure arithmetic from real artifacts.

Formula: Adjusted Precision = (TPR * p) / (TPR * p + FPR * (1-p))
where p = attack prior, TPR = recall_attack, FPR = false positive rate.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TABLE_DIR = ROOT / "outputs" / "tables"
OUT_DIR = TABLE_DIR
REPORT_DIR = ROOT / "outputs" / "reports"

DATASETS = {
    "TON-IoT": "main",
    "UNSW-NB15": "aux",
    "Edge-IIoTset": "edge",
}

ATTACK_RATES = [0.001, 0.01, 0.05, 0.10]
N_SEEDS = 5
SEEDS = [42, 123, 456, 789, 2024]
N_SAMPLES = 5000


def load_confusion(dataset_key: str) -> dict:
    path = TABLE_DIR / f"{dataset_key}_final_evaluation.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    cm = data["confusion_matrix"]
    tn = int(cm["tn"])
    fp = int(cm["fp"])
    fn = int(cm["fn"])
    tp = int(cm["tp"])
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 1.0  # recall_attack
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "tpr": round(tpr, 6), "fpr": round(fpr, 6),
        "total": tn + fp + fn + tp,
    }


def adjusted_precision(tpr: float, fpr: float, p: float) -> float:
    """Bayes-adjusted precision at attack prior p."""
    num = tpr * p
    denom = tpr * p + fpr * (1.0 - p)
    if denom == 0:
        return 0.0
    return num / denom


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    report_lines = [
        "# Multi-Dataset Prior-Shift / Alert-Burden Analysis",
        "",
        f"Date: 2026-05-28",
        "",
        "## Method",
        "",
        "Adjusted Precision = (TPR * p) / (TPR * p + FPR * (1 - p))",
        "",
        "where p = attack prior, TPR = attack recall (from held-out test confusion matrix),",
        "FPR = false positive rate (from held-out test confusion matrix).",
        "",
        "This is a static Bayes-rule computation using fixed TPR/FPR from the test set.",
        "It does NOT account for calibration degradation, distribution shift, or threshold",
        "sensitivity. The 1% prior TON-IoT entry echoes the empirical resampling result in",
        "`outputs/tables/day16_prior_shift.json` (attack precision ~0.658 at 1% prior).",
        "",
        "## Results",
        "",
        "| Dataset | Attack Prior | TPR | FPR | Adjusted Precision | Adjusted Precision (%) |",
        "|---------|-------------:|----:|----:|-------------------:|-----------------------:|",
    ]

    csv_lines = ["Dataset,Attack_Prior,TPR,FPR,Adjusted_Precision,Adjusted_Precision_Pct"]

    for ds_name, ds_key in DATASETS.items():
        cm = load_confusion(ds_key)
        tpr = cm["tpr"]
        fpr = cm["fpr"]
        for p in ATTACK_RATES:
            ap = adjusted_precision(tpr, fpr, p)
            ap_pct = ap * 100
            rows.append({
                "Dataset": ds_name,
                "Attack_Prior": p,
                "TPR": tpr,
                "FPR": fpr,
                "Adjusted_Precision": round(ap, 6),
                "Adjusted_Precision_Pct": round(ap_pct, 2),
            })
            report_lines.append(
                f"| {ds_name} | {p:.3f} | {tpr:.4f} | {fpr:.4f} | {ap:.6f} | {ap_pct:.2f}% |"
            )
            csv_lines.append(f"{ds_name},{p:.3f},{tpr:.4f},{fpr:.4f},{ap:.6f},{ap_pct:.2f}")

    report_lines.append("")
    report_lines.append("## Interpretation")
    report_lines.append("")
    report_lines.append(
        "- **TON-IoT**: FPR=0.0046 is low, so adjusted precision remains above 0.65 even at 1% prior. "
        "The empirical resampling result (precision=0.658 at 1% prior) is close to this static estimate."
    )
    report_lines.append(
        "- **UNSW-NB15**: FPR=0.1545 is high due to distribution shift between official train/test splits. "
        "At 1% attack prior, adjusted precision drops to ~0.058, meaning only ~6% of alerts are true attacks. "
        "At 0.1% prior, adjusted precision drops below 1%."
    )
    report_lines.append(
        "- **Edge-IIoTset**: FPR=0 in this controlled split, so adjusted precision = 1.0 at all priors. "
        "This is an artifact of zero observed false positives in the specific test set and should NOT be "
        "interpreted as deployment-level FPR=0. A no-protocol-shortcut ablation is required for stress testing."
    )
    report_lines.append(
        "- **Alert burden**: For UNSW-NB15 at real-world attack rates (0.1%-1%), the operator would face "
        "overwhelming false alarms (~94-99% of alerts are false positives at threshold 0.5). This strongly "
        "supports deployment-time threshold tuning, local recalibration, and alert prioritization."
    )
    report_lines.append("")
    report_lines.append("## Data Sources")
    report_lines.append("")
    report_lines.append(
        "- `outputs/tables/main_final_evaluation.json` (TON-IoT CM: TN=6277, FP=29, FN=27, TP=22239)"
    )
    report_lines.append(
        "- `outputs/tables/aux_final_evaluation.json` (UNSW-NB15 CM: TN=31282, FP=5718, FN=2379, TP=42953)"
    )
    report_lines.append(
        "- `outputs/tables/edge_final_evaluation.json` (Edge-IIoTset CM: TN=3645, FP=0, FN=0, TP=19903)"
    )
    report_lines.append(
        "- `outputs/tables/day16_prior_shift.json` (TON-IoT empirical resampling, 5 seeds per prior)"
    )

    # Write CSV
    csv_path = OUT_DIR / "prior_shift_multidataset.csv"
    csv_path.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
    print(f"Saved {csv_path}")

    # Write report
    report_path = REPORT_DIR / "prior_shift_analysis_report.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"Saved {report_path}")

    # Print summary
    print("\n=== Prior-Shift Summary ===")
    for r in rows:
        print(f"  {r['Dataset']:15s} p={r['Attack_Prior']:.3f}  "
              f"TPR={r['TPR']:.4f}  FPR={r['FPR']:.4f}  "
              f"AdjPrec={r['Adjusted_Precision']:.6f} ({r['Adjusted_Precision_Pct']:.2f}%)")

    print("\nDone.")


if __name__ == "__main__":
    main()
