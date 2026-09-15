"""Recompute threshold-authority candidates from frozen score and label arrays."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

DATASETS = ("main", "aux", "edge")
PARTITIONS = ("val_select", "test")
GRID = np.arange(1, 1000, dtype=float) / 1000


def metrics(label, score, threshold):
    prediction = score >= threshold
    negative = label == 0
    positive = label == 1
    tn = int(np.sum(negative & ~prediction))
    fp = int(np.sum(negative & prediction))
    fn = int(np.sum(positive & ~prediction))
    tp = int(np.sum(positive & prediction))
    f1_attack = 2 * tp / (2 * tp + fp + fn)
    f1_normal = 2 * tn / (2 * tn + fp + fn)
    return {
        "macro_f1": (f1_attack + f1_normal) / 2,
        "tpr": tp / (tp + fn),
        "fpr": fp / (fp + tn),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def select(rows):
    return min(
        rows,
        key=lambda row: (
            -row["macro_f1"], -row["tpr"], row["fpr"], row["threshold"]
        ),
    )


def main(input_path, output_path):
    archive = np.load(input_path, allow_pickle=False)
    candidates = []
    winners = {}
    for dataset in DATASETS:
        winners[dataset] = {}
        for partition in PARTITIONS:
            label = np.asarray(archive[f"{dataset}__{partition}__label"], dtype=np.int8)
            score = np.asarray(archive[f"{dataset}__{partition}__score"], dtype=float)
            if label.shape != score.shape or label.ndim != 1:
                raise ValueError(f"Invalid arrays for {dataset}/{partition}")
            rows = []
            for threshold in GRID:
                row = {
                    "dataset": dataset,
                    "partition": partition,
                    "threshold": float(threshold),
                    **metrics(label, score, threshold),
                }
                rows.append(row)
                candidates.append(row)
            winners[dataset][partition] = select(rows)
    archive.close()
    output = {
        "schema": "threshold_authority_from_frozen_scores_v1",
        "grid": GRID.tolist(),
        "tie_rule": (
            "maximize Macro-F1, then TPR, then minimize FPR, "
            "then choose the smallest threshold"
        ),
        "winners": winners,
        "candidates": candidates,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("Wrote", len(candidates), "candidate rows to", output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="NPZ with <dataset>__<partition>__label/score arrays")
    parser.add_argument("--output", type=Path, default=Path("threshold_authority.json"))
    args = parser.parse_args()
    main(args.input, args.output)
