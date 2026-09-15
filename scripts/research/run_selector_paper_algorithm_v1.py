"""Execute the frozen LXE-IDS paper-algorithm selector on train/val_select.

This successor runner is isolated from the historical selector artifacts.  It
performs the paper-specified three-state Stage-2 audit, symmetric route-level
preliminary search and TreeSHAP ranking, budget selection, and selected-budget
multi-seed admission.  It never opens calibration or test partitions.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.metadata
import json
import math
import pickle
import platform
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, matthews_corrcoef
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import config  # noqa: E402
from evidence_gated_selector import (  # noqa: E402
    admit_route_budget,
    evidence_gated_redundancy_filter,
    paired_macro_f1_bootstrap,
    shared_seed_mean_macro_f1_bootstrap,
)
from feature_selection import adaptive_mi_filter, load_and_validate_registry  # noqa: E402


RUN_DATE = "20260827"
SCHEMA_VERSION = "selector_paper_algorithm_v1"
PROTOCOL = ROOT / ".kiro" / "selector_paper_algorithm_protocol_20260827.md"
OUTPUT_DIR = ROOT / "outputs" / "research" / "selector_paper_algorithm_v1_20260827"
RESULT_PATH = OUTPUT_DIR / "selector_paper_algorithm_v1_20260827.json"
CSV_PATH = OUTPUT_DIR / "selector_paper_algorithm_v1_20260827.csv"
ARRAYS_PATH = OUTPUT_DIR / "selector_paper_algorithm_v1_20260827_arrays.npz"

DATASETS = ("main", "aux", "edge")
DATASET_NAMES = {
    "main": "TON-IoT",
    "aux": "UNSW-NB15",
    "edge": "Edge-IIoTset",
}
SEEDS = (42, 2025, 2026)
STAGE1_SEED = 42
SEARCH_SEED = 42
TAU = 0.90
DELTA_F = 0.001
BOOTSTRAP_DRAWS = 5000
STAGE2_BOOTSTRAP_SEED = 2026082790
ROUTE_BOOTSTRAP_SEED = 2026082795

K_GRID = (5, 10, 15, 20, 25, 30, 35, 40)
DECISION_THRESHOLD = 0.5
ALPHA = 0.60
SCORE_EPS = 1e-6
SCORE_TIE_TOL = 1e-12

SAMPLE_SEED = 20260827
DATASET_STREAM_OFFSET = {"main": 11, "aux": 23, "edge": 37}
MAX_SAMPLE_ROWS = 128
N_SESSIONS = 5
N_MEASURED_PASSES = 8
N_WARMUP_PASSES = 1
LATENCY_ABS_MARGIN_MS = 0.05
LATENCY_REL_MARGIN = 0.05
LATENCY_BOOTSTRAP_DRAWS = 2000
LATENCY_BOOTSTRAP_SEED = 2026082720
SESSION_AGREEMENT_MIN = 4
ABS_MARGIN_GRID_MS = (0.0, 0.025, 0.05, 0.10)
REL_MARGIN_GRID = (0.0, 0.025, 0.05, 0.10)

STAGE2_MODEL_PARAMS: dict[str, dict[str, Any]] = {
    "main": {
        "n_estimators": 300,
        "num_leaves": 63,
        "max_depth": 6,
        "learning_rate": 0.2,
    },
    "aux": {
        "n_estimators": 300,
        "num_leaves": 63,
        "max_depth": 6,
        "learning_rate": 0.2,
    },
    "edge": {
        "n_estimators": 200,
        "num_leaves": 31,
        "max_depth": 4,
        "learning_rate": 0.1,
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def relative(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")


def validate_frame(frame: pd.DataFrame, dataset: str, split: str) -> np.ndarray:
    if "label" not in frame or frame.columns.duplicated().any():
        raise ValueError(f"{dataset}/{split}: invalid frame contract")
    y = frame["label"].to_numpy(dtype=np.int8)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError(f"{dataset}/{split}: binary labels with both classes are required")
    features = frame.drop(columns=["label"])
    non_numeric = list(features.select_dtypes(exclude=[np.number]).columns)
    if non_numeric:
        raise ValueError(f"{dataset}/{split}: non-numeric model-ready fields: {non_numeric}")
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError(f"{dataset}/{split}: non-finite feature values")
    return y


def effective_k_values(n_features: int) -> list[int]:
    if n_features <= 0:
        raise ValueError("route must contain at least one feature")
    values = [value for value in K_GRID if value <= n_features]
    if n_features not in values:
        values.append(n_features)
    return sorted(set(values))


def build_model(params: Mapping[str, Any], seed: int) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        **dict(params),
        is_unbalance=True,
        n_jobs=1,
        random_state=int(seed),
        verbose=-1,
    )


def preliminary_search(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    *,
    route: str,
) -> tuple[lgb.LGBMClassifier, dict[str, Any]]:
    estimator = lgb.LGBMClassifier(
        is_unbalance=True,
        n_jobs=1,
        random_state=SEARCH_SEED,
        verbose=-1,
    )
    param_dist = {
        key: value for key, value in config.LGBM_PARAM_DIST.items()
        if key != "class_weight"
    }
    splitter = StratifiedKFold(
        n_splits=3, shuffle=True, random_state=SEARCH_SEED,
    )
    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=param_dist,
        n_iter=20,
        cv=splitter,
        scoring="f1_macro",
        n_jobs=1,
        random_state=SEARCH_SEED,
        verbose=0,
        return_train_score=False,
    )
    started = time.perf_counter()
    search.fit(X_train, y_train)
    elapsed = time.perf_counter() - started
    candidates = []
    for index, params in enumerate(search.cv_results_["params"]):
        candidates.append({
            "candidate_index": int(index),
            "params": dict(params),
            "mean_test_macro_f1": float(search.cv_results_["mean_test_score"][index]),
            "std_test_macro_f1": float(search.cv_results_["std_test_score"][index]),
            "rank_test_score": int(search.cv_results_["rank_test_score"][index]),
        })
    return search.best_estimator_, {
        "route": route,
        "best_params": dict(search.best_params_),
        "best_cv_macro_f1": float(search.best_score_),
        "n_iter": 20,
        "cv": 3,
        "cv_shuffle": True,
        "cv_seed": SEARCH_SEED,
        "scoring": "f1_macro",
        "n_jobs": 1,
        "is_unbalance": True,
        "n_samples": int(len(X_train)),
        "n_features": int(X_train.shape[1]),
        "feature_columns": list(X_train.columns),
        "fit_time_seconds": float(elapsed),
        "search_candidates": candidates,
    }


def tree_shap_ranking(
    model: lgb.LGBMClassifier,
    X_train: pd.DataFrame,
    source_order: Mapping[str, int],
) -> dict[str, Any]:
    contributions = np.asarray(
        model.booster_.predict(X_train, pred_contrib=True), dtype=float,
    )
    if contributions.shape != (len(X_train), X_train.shape[1] + 1):
        raise RuntimeError("unexpected LightGBM TreeSHAP contribution shape")
    if not np.isfinite(contributions).all():
        raise RuntimeError("non-finite TreeSHAP contribution")
    values = np.mean(np.abs(contributions[:, :-1]), axis=0)
    mean_abs = {
        feature: float(value)
        for feature, value in zip(X_train.columns, values)
    }
    ranking = sorted(
        list(X_train.columns),
        key=lambda feature: (-mean_abs[feature], int(source_order[feature])),
    )
    return {
        "method": "exact_lightgbm_pred_contrib",
        "computed_on": "training_split_only",
        "n_samples": int(len(X_train)),
        "ranked_features": ranking,
        "mean_abs_tree_shap": mean_abs,
        "tie_breaker": "frozen_source_column_order",
    }


def classification_metrics(y: np.ndarray, probability: np.ndarray) -> dict[str, Any]:
    probability = np.asarray(probability, dtype=float)
    if probability.shape != y.shape or not np.isfinite(probability).all():
        raise ValueError("invalid probability vector")
    prediction = (probability >= DECISION_THRESHOLD).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {
        "macro_f1": float(f1_score(y, prediction, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y, prediction)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def deterministic_sample_indices(n_rows: int, dataset: str) -> list[int]:
    n = min(int(n_rows), MAX_SAMPLE_ROWS)
    rng = np.random.default_rng(SAMPLE_SEED + DATASET_STREAM_OFFSET[dataset])
    return sorted(int(value) for value in rng.choice(n_rows, size=n, replace=False))


def robust_summary(values_ms: Iterable[float]) -> dict[str, Any]:
    values = np.asarray(list(values_ms), dtype=float)
    if values.size == 0 or not np.isfinite(values).all() or np.any(values <= 0.0):
        raise ValueError("timings must be finite and positive")
    median = float(np.median(values))
    return {
        "n": int(values.size),
        "p50_ms": median,
        "p95_ms": float(np.percentile(values, 95)),
        "mean_ms": float(values.mean()),
        "std_ms": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "mad_ms": float(np.median(np.abs(values - median))),
        "min_ms": float(values.min()),
        "max_ms": float(values.max()),
    }


def latency_margin_ms(fastest_p50_ms: float, abs_margin: float, rel_margin: float) -> float:
    if not math.isfinite(fastest_p50_ms) or fastest_p50_ms <= 0.0:
        raise ValueError("fastest latency must be finite and positive")
    return max(float(abs_margin), float(rel_margin) * fastest_p50_ms)


def bootstrap_median_ci(values: np.ndarray, seed: int) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("paired latency differences must be finite")
    rng = np.random.default_rng(seed)
    batches = []
    for start in range(0, LATENCY_BOOTSTRAP_DRAWS, 100):
        count = min(100, LATENCY_BOOTSTRAP_DRAWS - start)
        indices = rng.integers(0, values.size, size=(count, values.size))
        batches.append(np.median(values[indices], axis=1))
    draws = np.concatenate(batches)
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(np.median(values)), float(low), float(high)


def compute_score_curve(
    k_values: list[int],
    f1_values: list[float],
    latency_values: list[float],
) -> dict[str, Any]:
    f1_array = np.asarray(f1_values, dtype=float)
    latency_array = np.asarray(latency_values, dtype=float)
    if len(k_values) == 0 or f1_array.shape != latency_array.shape or len(k_values) != len(f1_array):
        raise ValueError("score inputs must be non-empty and aligned")
    f1_norm = (f1_array - f1_array.min()) / (np.ptp(f1_array) + SCORE_EPS)
    if float(np.ptp(latency_array)) <= SCORE_EPS:
        score_mode = "f1_only"
        latency_norm = np.zeros_like(latency_array)
    else:
        score_mode = "balanced_score"
        latency_norm = (
            (latency_array - latency_array.min())
            / (np.ptp(latency_array) + SCORE_EPS)
        )
    scores = ALPHA * f1_norm - (1.0 - ALPHA) * latency_norm
    best = float(scores.max())
    ties = [
        int(k) for k, score in zip(k_values, scores)
        if abs(float(score) - best) <= SCORE_TIE_TOL
    ]
    return {
        "alpha": ALPHA,
        "score_mode": score_mode,
        "k_values": [int(value) for value in k_values],
        "f1_norm": f1_norm.tolist(),
        "latency_norm": latency_norm.tolist(),
        "scores": scores.tolist(),
        "best_score": best,
        "tie_candidates": ties,
        "k_star": min(ties),
    }


def practical_latency(
    candidate_ids: list[str],
    summaries: Mapping[str, Mapping[str, Any]],
    timings: Mapping[str, np.ndarray],
    *,
    abs_margin: float,
    rel_margin: float,
    seed_offset: int,
) -> tuple[dict[str, float], dict[str, dict[str, Any]], str, float]:
    fastest = min(
        candidate_ids,
        key=lambda candidate_id: (float(summaries[candidate_id]["p50_ms"]), candidate_id),
    )
    fastest_value = float(summaries[fastest]["p50_ms"])
    margin = latency_margin_ms(fastest_value, abs_margin, rel_margin)
    effective = {
        candidate_id: float(summaries[candidate_id]["p50_ms"])
        for candidate_id in candidate_ids
    }
    comparisons: dict[str, dict[str, Any]] = {}
    for position, candidate_id in enumerate(candidate_ids):
        if candidate_id == fastest:
            comparisons[candidate_id] = {
                "reference_candidate": fastest,
                "median_difference_ms": 0.0,
                "ci95_low_ms": 0.0,
                "ci95_high_ms": 0.0,
                "margin_ms": margin,
                "classification": "fastest",
            }
            effective[candidate_id] = fastest_value
            continue
        observed, low, high = bootstrap_median_ci(
            np.asarray(timings[candidate_id]) - np.asarray(timings[fastest]),
            LATENCY_BOOTSTRAP_SEED + seed_offset + position * 1009,
        )
        materially_slower = bool(low > margin)
        comparisons[candidate_id] = {
            "reference_candidate": fastest,
            "median_difference_ms": observed,
            "ci95_low_ms": low,
            "ci95_high_ms": high,
            "margin_ms": margin,
            "classification": "materially_slower" if materially_slower else "practically_equivalent",
        }
        if not materially_slower:
            effective[candidate_id] = fastest_value
    return effective, comparisons, fastest, margin


def evaluate_route(
    route_name: str,
    candidate_ids: list[str],
    candidate_records: Mapping[str, Mapping[str, Any]],
    timings: Mapping[str, np.ndarray],
    *,
    dataset_position: int,
    route_position: int,
    rows_per_session: int,
) -> dict[str, Any]:
    ids = sorted(candidate_ids, key=lambda candidate_id: int(candidate_records[candidate_id]["k"]))
    aggregate_summaries = {
        candidate_id: candidate_records[candidate_id]["latency"] for candidate_id in ids
    }
    effective, comparisons, fastest, margin = practical_latency(
        ids,
        aggregate_summaries,
        timings,
        abs_margin=LATENCY_ABS_MARGIN_MS,
        rel_margin=LATENCY_REL_MARGIN,
        seed_offset=dataset_position * 100000 + route_position * 5000,
    )
    k_values = [int(candidate_records[candidate_id]["k"]) for candidate_id in ids]
    f1_values = [float(candidate_records[candidate_id]["metrics"]["macro_f1"]) for candidate_id in ids]
    score = compute_score_curve(k_values, f1_values, [effective[candidate_id] for candidate_id in ids])
    selected_id = next(
        candidate_id for candidate_id in ids
        if int(candidate_records[candidate_id]["k"]) == int(score["k_star"])
    )

    session_selections: list[int] = []
    session_scores: dict[str, Any] = {}
    for session in range(N_SESSIONS):
        start = session * rows_per_session
        stop = (session + 1) * rows_per_session
        session_timings = {
            candidate_id: np.asarray(timings[candidate_id][start:stop], dtype=float)
            for candidate_id in ids
        }
        session_summaries = {
            candidate_id: robust_summary(session_timings[candidate_id])
            for candidate_id in ids
        }
        session_effective, session_comparisons, session_fastest, session_margin = practical_latency(
            ids,
            session_summaries,
            session_timings,
            abs_margin=LATENCY_ABS_MARGIN_MS,
            rel_margin=LATENCY_REL_MARGIN,
            seed_offset=dataset_position * 1000000 + route_position * 100000 + session * 10000,
        )
        session_score = compute_score_curve(
            k_values, f1_values, [session_effective[candidate_id] for candidate_id in ids],
        )
        session_selections.append(int(session_score["k_star"]))
        session_scores[str(session)] = {
            "p50_ms": {
                candidate_id: float(session_summaries[candidate_id]["p50_ms"])
                for candidate_id in ids
            },
            "fastest_candidate": session_fastest,
            "margin_ms": session_margin,
            "effective_latency_ms": session_effective,
            "pairwise_vs_fastest": session_comparisons,
            "score": session_score,
        }
    agreement = int(np.count_nonzero(np.asarray(session_selections) == int(score["k_star"])))
    return {
        "route": route_name,
        "candidates": [
            {
                **dict(candidate_records[candidate_id]),
                "effective_latency_ms": effective[candidate_id],
                "latency_classification": comparisons[candidate_id]["classification"],
            }
            for candidate_id in ids
        ],
        "pairwise_vs_fastest": comparisons,
        "fastest_candidate": fastest,
        "practical_margin_ms": margin,
        "score": score,
        "selected_k": int(score["k_star"]),
        "selected_candidate_id": selected_id,
        "selected_features": list(candidate_records[selected_id]["features"]),
        "selected_metrics": dict(candidate_records[selected_id]["metrics"]),
        "latency_penalty_active": any(
            row["classification"] == "materially_slower" for row in comparisons.values()
        ),
        "session_selections": session_selections,
        "session_scores": session_scores,
        "session_agreement": agreement,
        "session_agreement_minimum": SESSION_AGREEMENT_MIN,
        "budget_stable": bool(agreement >= SESSION_AGREEMENT_MIN),
    }


def margin_sensitivity(route_result: Mapping[str, Any]) -> dict[str, Any]:
    candidates = list(route_result["candidates"])
    ids = [str(row["candidate_id"]) for row in candidates]
    by_id = {str(row["candidate_id"]): row for row in candidates}
    fastest = str(route_result["fastest_candidate"])
    fastest_p50 = float(by_id[fastest]["latency"]["p50_ms"])
    rows = []
    for abs_margin in ABS_MARGIN_GRID_MS:
        for rel_margin in REL_MARGIN_GRID:
            margin = latency_margin_ms(fastest_p50, abs_margin, rel_margin)
            effective: list[float] = []
            classifications: dict[str, str] = {}
            for candidate_id in ids:
                if candidate_id == fastest:
                    classifications[candidate_id] = "fastest"
                    effective.append(fastest_p50)
                    continue
                low = float(route_result["pairwise_vs_fastest"][candidate_id]["ci95_low_ms"])
                slower = bool(low > margin)
                classifications[candidate_id] = "materially_slower" if slower else "practically_equivalent"
                effective.append(
                    float(by_id[candidate_id]["latency"]["p50_ms"])
                    if slower else fastest_p50
                )
            k_values = [int(by_id[candidate_id]["k"]) for candidate_id in ids]
            f1_values = [float(by_id[candidate_id]["metrics"]["macro_f1"]) for candidate_id in ids]
            score = compute_score_curve(k_values, f1_values, effective)
            rows.append({
                "absolute_margin_ms": float(abs_margin),
                "relative_margin": float(rel_margin),
                "effective_margin_ms": margin,
                "fastest_candidate": fastest,
                "fastest_p50_ms": fastest_p50,
                "selected_k": int(score["k_star"]),
                "classifications": classifications,
                "effective_latency_ms": effective,
                "score": score,
            })
    counts = Counter(int(row["selected_k"]) for row in rows)
    return {
        "scope": "post-hoc reclassification_of_current_route_timing_intervals_no_retiming",
        "absolute_margins_ms": list(ABS_MARGIN_GRID_MS),
        "relative_margins": list(REL_MARGIN_GRID),
        "selection_counts": {str(key): int(value) for key, value in sorted(counts.items())},
        "selected_k_values": sorted(int(value) for value in counts),
        "rows": rows,
    }


def run_dataset(
    dataset: str,
    dataset_position: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray], list[dict[str, Any]]]:
    train_path = ROOT / "data" / "splits" / f"{dataset}_train.csv"
    val_path = ROOT / "data" / "splits" / f"{dataset}_val_select.csv"
    metadata_path = ROOT / "data" / "splits" / f"{dataset}_preprocess_metadata.json"
    opened_paths = [train_path, val_path, metadata_path]
    for path in opened_paths:
        if not path.is_file():
            raise FileNotFoundError(path)

    print(f"[{dataset}] reading train, val_select, and train-derived metadata", flush=True)
    train = pd.read_csv(train_path, low_memory=False)
    val = pd.read_csv(val_path, low_memory=False)
    y_train = validate_frame(train, dataset, "train")
    y_val = validate_frame(val, dataset, "val_select")
    train_features = [name for name in train.columns if name != "label"]
    val_features = [name for name in val.columns if name != "label"]
    if val_features != train_features:
        raise ValueError(f"{dataset}: source feature order differs by split")
    source_order = {feature: index for index, feature in enumerate(train_features)}
    registry, _ = load_and_validate_registry(metadata_path, train[train_features])

    print(f"[{dataset}] Stage 1 adaptive MI", flush=True)
    stage1 = adaptive_mi_filter(
        train[train_features], pd.Series(y_train), registry, random_state=STAGE1_SEED,
    )
    stage1_features = list(stage1["selected_features"])
    if not stage1_features:
        raise RuntimeError(f"{dataset}: Stage 1 returned no feature")

    print(f"[{dataset}] Stage 2 three-state typed conditional audit", flush=True)
    stage2 = evidence_gated_redundancy_filter(
        train[train_features],
        y_train,
        stage1_features,
        registry,
        stage1["mi_scores"],
        tau=TAU,
        seeds=SEEDS,
        n_splits=3,
        delta_f=DELTA_F,
        bootstrap_draws=BOOTSTRAP_DRAWS,
        bootstrap_seed=STAGE2_BOOTSTRAP_SEED + dataset_position * 1000,
        dataset_key=dataset,
        model_params=STAGE2_MODEL_PARAMS[dataset],
    )
    route_universes = {
        "mi": sorted(stage1_features, key=lambda feature: source_order[feature]),
        "typed": sorted(
            stage2["gated_typed_features"], key=lambda feature: source_order[feature]
        ),
    }
    if not route_universes["typed"]:
        raise RuntimeError(f"{dataset}: typed route is empty")

    route_preliminary: dict[str, Any] = {}
    route_rankings: dict[str, Any] = {}
    route_params: dict[str, dict[str, Any]] = {}
    for route_name in ("mi", "typed"):
        features = route_universes[route_name]
        print(
            f"[{dataset}/{route_name}] 20-candidate search on {len(features)} fields",
            flush=True,
        )
        preliminary_model, search_summary = preliminary_search(
            train[features], y_train, route=route_name,
        )
        serialized = pickle.dumps(preliminary_model, protocol=5)
        search_summary["model_bytes"] = int(len(serialized))
        search_summary["model_pickle_sha256"] = sha256_bytes(serialized)
        route_preliminary[route_name] = search_summary
        route_params[route_name] = dict(search_summary["best_params"])
        route_rankings[route_name] = tree_shap_ranking(
            preliminary_model, train[features], source_order,
        )
        del preliminary_model, serialized
        gc.collect()

    candidate_records: dict[str, dict[str, Any]] = {}
    route_candidate_ids: dict[str, list[str]] = {"mi": [], "typed": []}
    fitted_models: dict[str, lgb.LGBMClassifier] = {}
    arrays: dict[str, np.ndarray] = {f"{dataset}__val_label": y_val}
    for route_name in ("mi", "typed"):
        ranking = list(route_rankings[route_name]["ranked_features"])
        for k in effective_k_values(len(ranking)):
            candidate_id = f"{route_name}_k{k}"
            features = ranking[:k]
            model = build_model(route_params[route_name], SEARCH_SEED)
            model.fit(train[features], y_train)
            probability = np.asarray(model.predict_proba(val[features])[:, 1], dtype=float)
            serialized = pickle.dumps(model, protocol=5)
            candidate_records[candidate_id] = {
                "candidate_id": candidate_id,
                "route": route_name,
                "k": int(k),
                "features": features,
                "metrics": classification_metrics(y_val, probability),
                "model_bytes": int(len(serialized)),
                "model_pickle_sha256": sha256_bytes(serialized),
                "model_params": dict(route_params[route_name]),
            }
            route_candidate_ids[route_name].append(candidate_id)
            fitted_models[candidate_id] = model
            arrays[f"{dataset}__{candidate_id}__val_probability"] = probability
            del serialized

    sample_indices = deterministic_sample_indices(len(val), dataset)
    arrays[f"{dataset}__latency_sample_indices"] = np.asarray(sample_indices, dtype=np.int64)
    sampled = val.iloc[sample_indices]
    candidate_ids = sorted(candidate_records)
    row_inputs = {
        candidate_id: [
            sampled.iloc[[position]][candidate_records[candidate_id]["features"]]
            for position in range(len(sampled))
        ]
        for candidate_id in candidate_ids
    }
    timing_values: dict[str, list[float]] = {candidate_id: [] for candidate_id in candidate_ids}
    session_values = {
        session: {candidate_id: [] for candidate_id in candidate_ids}
        for session in range(N_SESSIONS)
    }
    order_rng = np.random.default_rng(
        SAMPLE_SEED + 100000 + DATASET_STREAM_OFFSET[dataset]
    )
    print(
        f"[{dataset}] timing {len(candidate_ids)} candidates across {N_SESSIONS} sessions",
        flush=True,
    )
    previous_gc = gc.isenabled()
    try:
        with threadpool_limits(limits=1):
            for session in range(N_SESSIONS):
                for _ in range(N_WARMUP_PASSES):
                    for candidate_raw in order_rng.permutation(candidate_ids):
                        candidate_id = str(candidate_raw)
                        for row in row_inputs[candidate_id]:
                            fitted_models[candidate_id].predict(row)
                gc.disable()
                for _pass in range(N_MEASURED_PASSES):
                    for sample_position_raw in order_rng.permutation(len(sampled)):
                        sample_position = int(sample_position_raw)
                        for candidate_raw in order_rng.permutation(candidate_ids):
                            candidate_id = str(candidate_raw)
                            start_ns = time.perf_counter_ns()
                            fitted_models[candidate_id].predict(
                                row_inputs[candidate_id][sample_position]
                            )
                            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
                            if not math.isfinite(elapsed_ms) or elapsed_ms <= 0.0:
                                raise RuntimeError("invalid latency observation")
                            timing_values[candidate_id].append(elapsed_ms)
                            session_values[session][candidate_id].append(elapsed_ms)
                if previous_gc:
                    gc.enable()
                gc.collect()
                print(f"[{dataset}] timing session {session + 1}/{N_SESSIONS} complete", flush=True)
    finally:
        if previous_gc and not gc.isenabled():
            gc.enable()

    expected = N_SESSIONS * N_MEASURED_PASSES * len(sampled)
    for candidate_id in candidate_ids:
        values = np.asarray(timing_values[candidate_id], dtype=float)
        if len(values) != expected:
            raise AssertionError("unbalanced candidate timing count")
        arrays[f"{dataset}__{candidate_id}__latency_ms"] = values
        summary = robust_summary(values)
        summary["session_p50_ms"] = [
            float(np.median(session_values[session][candidate_id]))
            for session in range(N_SESSIONS)
        ]
        candidate_records[candidate_id]["latency"] = summary

    rows_per_session = N_MEASURED_PASSES * len(sampled)
    route_results = {
        route_name: evaluate_route(
            route_name,
            route_candidate_ids[route_name],
            candidate_records,
            {candidate_id: np.asarray(timing_values[candidate_id], dtype=float) for candidate_id in candidate_ids},
            dataset_position=dataset_position,
            route_position=route_position,
            rows_per_session=rows_per_session,
        )
        for route_position, route_name in enumerate(("mi", "typed"))
    }

    seed_results: list[dict[str, Any]] = []
    mi_predictions: list[np.ndarray] = []
    typed_predictions: list[np.ndarray] = []
    for seed_position, seed in enumerate(SEEDS):
        predictions: dict[str, np.ndarray] = {}
        for route_name in ("mi", "typed"):
            selected_features = list(route_results[route_name]["selected_features"])
            model = build_model(route_params[route_name], seed)
            model.fit(train[selected_features], y_train)
            probability = np.asarray(
                model.predict_proba(val[selected_features])[:, 1], dtype=float,
            )
            prediction = (probability >= DECISION_THRESHOLD).astype(np.int8)
            predictions[route_name] = prediction
            arrays[f"{dataset}__route_gate__{route_name}__seed{seed}__probability"] = probability
            arrays[f"{dataset}__route_gate__{route_name}__seed{seed}__prediction"] = prediction
        mi_predictions.append(predictions["mi"])
        typed_predictions.append(predictions["typed"])
        seed_results.append({
            "seed": int(seed),
            **paired_macro_f1_bootstrap(
                y_val,
                predictions["mi"],
                predictions["typed"],
                draws=BOOTSTRAP_DRAWS,
                random_state=ROUTE_BOOTSTRAP_SEED + dataset_position * 100 + seed_position,
            ),
        })

    aggregate = shared_seed_mean_macro_f1_bootstrap(
        y_val,
        np.asarray(mi_predictions, dtype=np.int8),
        np.asarray(typed_predictions, dtype=np.int8),
        draws=BOOTSTRAP_DRAWS,
        random_state=ROUTE_BOOTSTRAP_SEED + 500 + dataset_position,
    )
    typed_gate = {
        **route_results["typed"],
        "route_seed_results": seed_results,
        "macro_f1_minus_mi": float(aggregate["observed_delta_macro_f1"]),
        "one_sided_lower_95": float(aggregate["one_sided_lower_95"]),
    }
    admission = admit_route_budget(
        route_results["mi"], typed_gate, delta_f=DELTA_F,
    )
    universe_ok = bool(
        set(route_results["mi"]["selected_features"]).issubset(set(stage1_features))
        and set(route_results["typed"]["selected_features"]).issubset(set(stage2["gated_typed_features"]))
        and set(stage1_features).issubset(set(train_features))
    )
    access_ok = all(
        path.name.endswith(("_train.csv", "_val_select.csv", "_preprocess_metadata.json"))
        for path in opened_paths
    )
    admission["conditions"]["admissible_universe_satisfied"] = universe_ok
    admission["conditions"]["development_access_contract_satisfied"] = access_ok
    admission["admitted"] = bool(all(admission["conditions"].values()))
    admission["selected_route"] = "gated_typed_route" if admission["admitted"] else "mi_route"
    admission["failed_conditions"] = [
        name for name, passed in admission["conditions"].items() if not passed
    ]
    selected_route_key = "typed" if admission["admitted"] else "mi"

    csv_rows: list[dict[str, Any]] = []
    for route_name in ("mi", "typed"):
        for candidate in route_results[route_name]["candidates"]:
            csv_rows.append({
                "dataset_key": dataset,
                "dataset": DATASET_NAMES[dataset],
                "route": route_name,
                "k": int(candidate["k"]),
                "candidate_id": candidate["candidate_id"],
                "selected_within_route": int(
                    candidate["candidate_id"] == route_results[route_name]["selected_candidate_id"]
                ),
                "final_selected_route": int(route_name == selected_route_key),
                "macro_f1": float(candidate["metrics"]["macro_f1"]),
                "mcc": float(candidate["metrics"]["mcc"]),
                "p50_ms": float(candidate["latency"]["p50_ms"]),
                "effective_latency_ms": float(candidate["effective_latency_ms"]),
                "latency_classification": candidate["latency_classification"],
                "score_mode": route_results[route_name]["score"]["score_mode"],
                "budget_stable": int(route_results[route_name]["budget_stable"]),
            })

    result = {
        "dataset_key": dataset,
        "dataset": DATASET_NAMES[dataset],
        "opened_paths": [relative(path) for path in opened_paths],
        "input_hashes": {relative(path): sha256_file(path) for path in opened_paths},
        "n_train": int(len(train)),
        "n_val_select": int(len(val)),
        "source_features": train_features,
        "source_feature_count": int(len(train_features)),
        "stage1": {
            "threshold": float(stage1["threshold"]),
            "m_star": int(stage1["m_star"]),
            "selected_features": stage1_features,
            "mi_scores": {key: float(value) for key, value in stage1["mi_scores"].items()},
            "computed_on": "training_split_only",
        },
        "stage2": stage2,
        "route_universes": route_universes,
        "preliminary_search": route_preliminary,
        "preliminary_shap": route_rankings,
        "candidate_records": candidate_records,
        "latency_sample_indices": sample_indices,
        "expected_timings_per_candidate": int(expected),
        "route_results": route_results,
        "margin_sensitivity": {
            route_name: margin_sensitivity(route_results[route_name])
            for route_name in ("mi", "typed")
        },
        "selected_budget_route_gate": {
            "seed_results": seed_results,
            "aggregate_shared_row_seed_mean": aggregate,
            "admission": admission,
        },
        "final_development_route": selected_route_key,
        "final_development_k": int(route_results[selected_route_key]["selected_k"]),
        "final_development_features": list(route_results[selected_route_key]["selected_features"]),
    }
    return result, arrays, csv_rows


def package_versions() -> dict[str, str]:
    names = ("numpy", "pandas", "scikit-learn", "lightgbm", "threadpoolctl")
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not_installed"
    return versions


def run() -> tuple[dict[str, Any], dict[str, np.ndarray], list[dict[str, Any]]]:
    if not PROTOCOL.is_file():
        raise FileNotFoundError(PROTOCOL)
    if OUTPUT_DIR.exists() or OUTPUT_DIR.with_name(OUTPUT_DIR.name + "_staging").exists():
        raise FileExistsError("refusing to overwrite an existing completed or staging successor run")

    datasets: dict[str, Any] = {}
    arrays: dict[str, np.ndarray] = {}
    rows: list[dict[str, Any]] = []
    for dataset_position, dataset in enumerate(DATASETS):
        print(f"[paper-algorithm] starting {dataset}", flush=True)
        dataset_result, dataset_arrays, dataset_rows = run_dataset(dataset, dataset_position)
        datasets[dataset] = dataset_result
        arrays.update(dataset_arrays)
        rows.extend(dataset_rows)
        print(
            f"[paper-algorithm] {dataset}: route={dataset_result['final_development_route']} "
            f"k={dataset_result['final_development_k']}",
            flush=True,
        )

    runner = Path(__file__).resolve()
    sources = [
        runner,
        ROOT / "scripts" / "research" / "verify_selector_paper_algorithm_v1.py",
        ROOT / "src" / "evidence_gated_selector.py",
        ROOT / "src" / "feature_selection.py",
        ROOT / "src" / "config.py",
    ]
    result = {
        "schema_version": SCHEMA_VERSION,
        "run_date": RUN_DATE,
        "status": "development_complete",
        "evidence_boundary": (
            "Selector construction used train, val_select, and train-derived metadata only. "
            "The selector did not read calibration or terminal-test partitions."
        ),
        "allowed_splits": ["train", "val_select"],
        "calibration_split_read": False,
        "test_split_read": False,
        "previous_result_artifact_read": False,
        "canonical_artifacts_overwritten": False,
        "protocol": {"path": relative(PROTOCOL), "sha256": sha256_file(PROTOCOL)},
        "sources": {
            relative(path): sha256_file(path) for path in sources
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "packages": package_versions(),
        },
        "constants": {
            "datasets": list(DATASETS),
            "seeds": list(SEEDS),
            "tau": TAU,
            "delta_f": DELTA_F,
            "bootstrap_draws": BOOTSTRAP_DRAWS,
            "k_grid": list(K_GRID),
            "alpha": ALPHA,
            "decision_threshold": DECISION_THRESHOLD,
            "preliminary_search_n_iter": 20,
            "preliminary_search_cv": 3,
            "preliminary_search_cv_shuffle": True,
            "preliminary_search_seed": SEARCH_SEED,
            "stage2_model_params": STAGE2_MODEL_PARAMS,
        },
        "latency_contract": {
            "scope": "single_thread_classifier_prediction_proxy_only",
            "sample_seed": SAMPLE_SEED,
            "max_sample_rows": MAX_SAMPLE_ROWS,
            "n_sessions": N_SESSIONS,
            "n_warmup_passes": N_WARMUP_PASSES,
            "n_measured_passes": N_MEASURED_PASSES,
            "absolute_margin_ms": LATENCY_ABS_MARGIN_MS,
            "relative_margin": LATENCY_REL_MARGIN,
            "paired_bootstrap_draws": LATENCY_BOOTSTRAP_DRAWS,
            "session_agreement_minimum": SESSION_AGREEMENT_MIN,
        },
        "datasets": datasets,
        "final_development_routes": {
            dataset: {
                "route": payload["final_development_route"],
                "k": payload["final_development_k"],
                "features": payload["final_development_features"],
            }
            for dataset, payload in datasets.items()
        },
        "independent_verifier_required": True,
        "canonical_submission_authorized": False,
    }
    return result, arrays, rows


def write_outputs(
    result: dict[str, Any],
    arrays: dict[str, np.ndarray],
    rows: list[dict[str, Any]],
) -> None:
    staging = OUTPUT_DIR.with_name(OUTPUT_DIR.name + "_staging")
    if OUTPUT_DIR.exists() or staging.exists():
        raise FileExistsError("refusing to overwrite an existing completed or staging successor run")
    staging.mkdir(parents=True, exist_ok=False)
    staging_arrays = staging / ARRAYS_PATH.name
    staging_csv = staging / CSV_PATH.name
    staging_result = staging / RESULT_PATH.name

    with staging_arrays.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    result["arrays"] = {
        "path": relative(ARRAYS_PATH),
        "sha256": sha256_file(staging_arrays),
        "keys": sorted(arrays),
    }
    with staging_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result["csv"] = {
        "path": relative(CSV_PATH),
        "sha256": sha256_file(staging_csv),
        "row_count": int(len(rows)),
    }
    staging_result.write_text(json.dumps(result, indent=2), encoding="utf-8")
    staging.rename(OUTPUT_DIR)
    print(json.dumps({
        "result": str(RESULT_PATH),
        "arrays": str(ARRAYS_PATH),
        "csv": str(CSV_PATH),
        "final_development_routes": result["final_development_routes"],
    }, indent=2), flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if not args.execute:
        print("Refusing to run without --execute")
        return 2
    result, arrays, rows = run()
    write_outputs(result, arrays, rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
