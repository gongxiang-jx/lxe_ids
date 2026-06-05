"""Shared helpers for supplementary experiment scripts (scripts/day16_*.py).

Light-touch utilities only. No re-implementation of any src/* function.
We strictly import-and-reuse from src/ modules:
- feature_selection.adaptive_mi_filter
- feature_selection.type_aware_redundancy_filter
- shap_ranking.train_preliminary_lightgbm
- shap_ranking.compute_shap_ranking
- topk_selection.train_topk_lgbm
- topk_selection.evaluate_topk
- topk_selection.compute_score_curve
- final_model.train_final_lightgbm
- calibration.select_calibration_method, fit_final_calibrator, compute_ece
- evaluate.compute_detection_metrics, measure_inference_latency
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

# Ensure src/ is importable
_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


def round_metrics(metrics: dict) -> dict:
    """Round detection metrics to spec precision."""
    rounded = {}
    for k, v in metrics.items():
        if not isinstance(v, (int, float)):
            rounded[k] = v
            continue
        if k in {"ece_before", "ece_after", "ece", "brier_before", "brier_after", "brier",
                  "ece_improvement", "brier_improvement"}:
            rounded[k] = round(float(v), 6)
        else:
            rounded[k] = round(float(v), 4)
    return rounded


def round_latency(latency: dict) -> dict:
    return {
        "mean": round(float(latency["mean_ms"]), 3),
        "std": round(float(latency["std_ms"]), 3),
        "n_repetitions": int(latency.get("n_repetitions", 0)),
        "n_kept": int(latency.get("n_kept_after_warmup", 0)),
    }


def model_size_mb(path: Path) -> float:
    return round(path.stat().st_size / (1024 * 1024), 4)


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, sort_keys=False, default=str),
        encoding="utf-8",
    )


def update_status(status_path: Path, exp_id: str, status: str, **extra) -> None:
    status_path.parent.mkdir(parents=True, exist_ok=True)
    if status_path.exists():
        try:
            current = json.loads(status_path.read_text(encoding="utf-8"))
        except Exception:
            current = {}
    else:
        current = {}
    current[exp_id] = {"status": status, **extra}
    status_path.write_text(
        json.dumps(current, indent=2, ensure_ascii=False, sort_keys=False),
        encoding="utf-8",
    )


def load_split(split_dir: Path, dataset_key: str, split_name: str):
    import pandas as pd
    return pd.read_csv(split_dir / f"{dataset_key}_{split_name}.csv")


def filter_registry(registry: list[dict], remove_features: set[str]) -> list[dict]:
    return [entry for entry in registry if entry["feature"] not in remove_features]
