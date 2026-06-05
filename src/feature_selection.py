"""LXE-IDS v3.1 Feature Selection Pipeline.

Stage 1: Adaptive Mutual Information Filtering
Stage 2: Type-Aware Hybrid Redundancy Filtering

Consumes ``feature_type_registry`` (v3.1) from preprocess metadata JSON.
All computation uses training split only (leakage-free).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, entropy
from sklearn.feature_selection import mutual_info_classif

import config

EXPECTED_REGISTRY_VERSION = "v3.1"


# ==============================================================================
# Registry loading and validation (Requirement 8)
# ==============================================================================


def load_and_validate_registry(
    metadata_path: Path,
    X_train: pd.DataFrame,
) -> tuple[list[dict], dict[str, str]]:
    """Load metadata, validate registry, return (registry, type_lookup).

    Validates:
      - ``feature_type_registry_version`` == "v3.1"
      - No duplicate feature names in registry
      - ``registry_feature_set == X_train.columns`` (exact match)
      - All ``final_type`` values are "numeric" or "categorical"

    Parameters
    ----------
    metadata_path : Path
        Path to dataset preprocess metadata JSON.
    X_train : pd.DataFrame
        Training split feature DataFrame (no label column).

    Returns
    -------
    tuple[list[dict], dict[str, str]]
        (feature_type_registry list, type_lookup dict[feature -> final_type])
    """
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata not found: {metadata_path}")

    with open(metadata_path, encoding="utf-8") as fh:
        meta = json.load(fh)

    version = meta.get("feature_type_registry_version")
    if version != EXPECTED_REGISTRY_VERSION:
        raise ValueError(
            f"Registry version mismatch: got {version!r}, "
            f"expected {EXPECTED_REGISTRY_VERSION!r}"
        )

    registry: list[dict] = meta.get("feature_type_registry")
    if not isinstance(registry, list) or len(registry) == 0:
        raise ValueError(
            "feature_type_registry is missing, empty, or not a list"
        )

    registry_features: list[str] = []
    seen: set[str] = set()
    for entry in registry:
        feat = entry.get("feature")
        if not feat:
            raise ValueError("Registry entry missing 'feature' key")
        if feat in seen:
            raise ValueError(f"Duplicate feature in registry: {feat!r}")
        seen.add(feat)
        registry_features.append(feat)

    train_cols = set(X_train.columns)
    registry_set = set(registry_features)
    if registry_set != train_cols:
        extra = registry_set - train_cols
        missing = train_cols - registry_set
        msg_parts = []
        if extra:
            msg_parts.append(f"registry has extra features: {sorted(extra)}")
        if missing:
            msg_parts.append(
                f"X_train has features not in registry: {sorted(missing)}"
            )
        raise ValueError(
            "Registry-X_train mismatch. " + "; ".join(msg_parts)
        )

    type_lookup: dict[str, str] = {}
    for entry in registry:
        ft = entry.get("final_type")
        if ft not in ("numeric", "categorical"):
            raise ValueError(
                f"Invalid final_type {ft!r} for feature {entry['feature']!r}"
            )
        type_lookup[entry["feature"]] = ft

    return registry, type_lookup


# ==============================================================================
# Stage 1: Adaptive Mutual Information Filtering
# ==============================================================================


def adaptive_mi_filter(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    feature_type_registry: list[dict],
    random_state: int = 42,
) -> dict:
    """Stage 1: Adaptive Mutual Information Filtering.

    Computes MI(X_j; y) for each feature, uses mean(MI) as threshold.
    Categorical features are passed as discrete to the MI estimator.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training features (no label column).
    y_train : pd.Series
        Binary label (0/1).
    feature_type_registry : list[dict]
        From metadata JSON.
    random_state : int
        For reproducible MI estimation.

    Returns
    -------
    dict with keys:
        mi_scores, threshold, selected_features, dropped_features,
        m_star, d_input
    """
    feature_order = list(X_train.columns)
    discrete_mask = np.array([
        _registry_type(ft, feature_type_registry) == "categorical"
        for ft in feature_order
    ], dtype=bool)

    # Encode categorical columns + handle stray object columns for sklearn MI
    X_encoded = X_train.copy()
    from sklearn.preprocessing import OrdinalEncoder

    cat_cols = [f for f, d in zip(feature_order, discrete_mask) if d]
    if cat_cols:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        X_encoded[cat_cols] = enc.fit_transform(
            X_train[cat_cols].astype(str)
        )

    # Convert any remaining object columns to numeric (e.g., string '0.0')
    for col in X_encoded.columns:
        if X_encoded[col].dtype == object:
            X_encoded[col] = pd.to_numeric(X_encoded[col], errors="coerce")

    X_encoded = X_encoded.fillna(0)

    mi_array = mutual_info_classif(
        X_encoded, y_train,
        discrete_features=discrete_mask,
        random_state=random_state,
    )
    mi_scores: dict[str, float] = {
        col: float(val) for col, val in zip(feature_order, mi_array)
    }

    threshold = float(np.mean(mi_array))
    selected = [col for col, score in mi_scores.items() if score > threshold]
    dropped = [col for col, score in mi_scores.items() if score <= threshold]

    if not selected:
        # Deterministic safeguard: top-min(5, d) by MI when threshold selects nothing
        sorted_by_mi = sorted(mi_scores.items(), key=lambda x: x[1], reverse=True)
        selected = [col for col, _ in sorted_by_mi[:min(5, len(feature_order))]]
        dropped = [col for col in feature_order if col not in selected]

    return {
        "mi_scores": mi_scores,
        "threshold": threshold,
        "selected_features": selected,
        "dropped_features": dropped,
        "m_star": len(selected),
        "d_input": len(feature_order),
    }


def _registry_type(feature: str, registry: list[dict]) -> str:
    """Look up final_type from registry."""
    for entry in registry:
        if entry["feature"] == feature:
            return str(entry["final_type"])
    return "numeric"


# ==============================================================================
# Metric functions (Requirements 2, 3, 4)
# ==============================================================================


def pearson_redundancy(series_a: pd.Series, series_b: pd.Series) -> float:
    """Return |Pearson rho| in [0, 1].

    Drops NaN pairwise. <3 valid paired observations -> 0.0 + warning.
    """
    mask = series_a.notna() & series_b.notna()
    a = series_a[mask].astype(float)
    b = series_b[mask].astype(float)
    if len(a) < 3:
        warnings.warn(
            f"pearson_redundancy: <3 valid pairs ({len(a)}), returning 0.0"
        )
        return 0.0
    r = np.corrcoef(a, b)[0, 1]
    if np.isnan(r):
        return 0.0
    return float(min(abs(r), 1.0))


def spearman_redundancy(series_a: pd.Series, series_b: pd.Series) -> float:
    """Return |Spearman rho| in [0, 1].

    Drops NaN pairwise. <3 valid paired observations -> 0.0 + warning.
    """
    from scipy.stats import spearmanr

    mask = series_a.notna() & series_b.notna()
    a = series_a[mask].astype(float)
    b = series_b[mask].astype(float)
    if len(a) < 3:
        warnings.warn(
            f"spearman_redundancy: <3 valid pairs ({len(a)}), returning 0.0"
        )
        return 0.0
    r, _p = spearmanr(a, b)
    if np.isnan(r):
        return 0.0
    return float(min(abs(r), 1.0))


def cramers_v(series_a: pd.Series, series_b: pd.Series) -> float:
    """Return Cramer's V in [0, 1]. Bias-corrected Bergsma-Wicher form.

    Drops NaN rows. <2 rows or <2 cols -> 0.0 + warning.
    """
    mask = series_a.notna() & series_b.notna()
    a = series_a[mask].astype(str)
    b = series_b[mask].astype(str)
    if len(a) < 2:
        warnings.warn("cramers_v: <2 valid pairs, returning 0.0")
        return 0.0

    table = pd.crosstab(a, b)
    r, c = table.shape
    if r < 2 or c < 2:
        warnings.warn(
            f"cramers_v: contingency table {r}x{c}, returning 0.0"
        )
        return 0.0

    chi2 = chi2_contingency(table, correction=False)[0]
    n = table.sum().sum()
    phi_squared = chi2 / n

    corrected_phi2 = phi_squared - ((r - 1) * (c - 1)) / (n - 1)
    corrected_r = r - (r - 1) ** 2 / (n - 1)
    corrected_c = c - (c - 1) ** 2 / (n - 1)

    if corrected_phi2 <= 0 or corrected_r <= 1 or corrected_c <= 1:
        denom = min(r - 1, c - 1)
        if denom <= 0:
            return 0.0
        V = np.sqrt(phi_squared / denom)
    else:
        V = np.sqrt(corrected_phi2 / min(corrected_r - 1, corrected_c - 1))

    return float(min(max(V, 0.0), 1.0))


def theils_u(series_a: pd.Series, series_b: pd.Series) -> float:
    """Return max(U(X|Y), U(Y|X)) in [0, 1]."""
    mask = series_a.notna() & series_b.notna()
    a = series_a[mask].astype(str)
    b = series_b[mask].astype(str)
    if len(a) < 2:
        return 0.0

    table = pd.crosstab(a, b)
    total = table.sum().sum()
    if total == 0:
        return 0.0

    p_a = table.sum(axis=1).values / total
    p_b = table.sum(axis=0).values / total
    p_ab = table.values / total

    h_a = float(entropy(p_a)) if np.any(p_a > 0) else 0.0
    h_b = float(entropy(p_b)) if np.any(p_b > 0) else 0.0

    flat = p_ab.flatten()
    h_ab = float(entropy(flat[flat > 0])) if np.any(flat > 0) else 0.0
    h_a_given_b = max(h_ab - h_b, 0.0)
    h_b_given_a = max(h_ab - h_a, 0.0)

    u_a_given_b = (h_a - h_a_given_b) / h_a if h_a > 0 else 0.0
    u_b_given_a = (h_b - h_b_given_a) / h_b if h_b > 0 else 0.0

    return float(min(max(u_a_given_b, u_b_given_a, 0.0), 1.0))


def correlation_ratio(
    numeric_series: pd.Series,
    categorical_series: pd.Series,
) -> float:
    """Return eta = sqrt(eta^2) in [0, 1].

    Accepts either argument order (detects numeric vs categorical by dtype).
    Zero-variance numeric -> 0.0 + warning.
    Single category -> 0.0 + warning.
    """
    if pd.api.types.is_numeric_dtype(numeric_series):
        num_s = numeric_series
        cat_s = categorical_series
    else:
        num_s = categorical_series
        cat_s = numeric_series

    mask = num_s.notna() & cat_s.notna()
    num = num_s[mask].astype(float)
    cat = cat_s[mask].astype(str)

    if len(num) < 2:
        return 0.0

    overall_mean = num.mean()
    ss_total = float(((num - overall_mean) ** 2).sum())

    if ss_total == 0:
        warnings.warn("correlation_ratio: zero-variance numeric, returning 0.0")
        return 0.0

    unique_cats = cat.unique()
    if len(unique_cats) < 2:
        warnings.warn("correlation_ratio: single category, returning 0.0")
        return 0.0

    ss_between = 0.0
    for cat_val in unique_cats:
        group = num[cat == cat_val]
        mean_k = group.mean()
        n_k = len(group)
        ss_between += n_k * (mean_k - overall_mean) ** 2

    eta_squared = min(ss_between / ss_total, 1.0)
    return float(np.sqrt(eta_squared))


# ==============================================================================
# Type-Aware scheduler (Requirement 1)
# ==============================================================================


def compute_redundancy(
    feature_i: str,
    feature_j: str,
    X_train: pd.DataFrame,
    type_lookup: dict[str, str],
    metric_config: str = "default",
) -> tuple[float, str]:
    """Dispatch to correct metric based on registry types.

    Returns (score in [0, 1], metric_name).
    """
    type_i = type_lookup.get(feature_i)
    type_j = type_lookup.get(feature_j)

    if type_i is None:
        raise ValueError(f"Feature {feature_i!r} not found in type_lookup")
    if type_j is None:
        raise ValueError(f"Feature {feature_j!r} not found in type_lookup")

    series_i = X_train[feature_i]
    series_j = X_train[feature_j]

    if type_i == "numeric" and type_j == "numeric":
        if metric_config == "spearman":
            return spearman_redundancy(series_i, series_j), "spearman"
        return pearson_redundancy(series_i, series_j), "pearson"

    if type_i == "categorical" and type_j == "categorical":
        if metric_config == "theils_u":
            return theils_u(series_i, series_j), "theils_u"
        return cramers_v(series_i, series_j), "cramers_v"

    return correlation_ratio(series_i, series_j), "correlation_ratio"


# ==============================================================================
# Stage 2: Type-aware hybrid redundancy filtering (Requirements 5, 7)
# ==============================================================================


def type_aware_redundancy_filter(
    X_train: pd.DataFrame,
    candidate_features: list[str],
    feature_type_registry: list[dict],
    mi_scores: dict[str, float],
    tau: float = 0.90,
    registry_version: str = EXPECTED_REGISTRY_VERSION,
    metric_config: str = "default",
) -> dict:
    """Stage 2: Type-aware hybrid redundancy filtering.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training features (no label).
    candidate_features : list[str]
        Post-MI feature list from Stage 1.
    feature_type_registry : list[dict]
        From metadata JSON.
    mi_scores : dict[str, float]
        From Stage 1 output.
    tau : float
        Redundancy threshold (default 0.90).
    registry_version : str
        Expected version string.
    metric_config : str
        "default", "spearman", or "theils_u".

    Returns
    -------
    dict with keys:
        kept_features, dropped_features, r_star, tau, m_input,
        reduction_ratio, redundancy_log, feature_type_registry_version,
        computed_on
    """
    if registry_version != EXPECTED_REGISTRY_VERSION:
        raise ValueError(
            f"Registry version mismatch: got {registry_version!r}, "
            f"expected {EXPECTED_REGISTRY_VERSION!r}"
        )

    type_lookup: dict[str, str] = {}
    for entry in feature_type_registry:
        type_lookup[entry["feature"]] = entry["final_type"]

    stable_order = sorted(candidate_features)
    order_index = {f: i for i, f in enumerate(stable_order)}

    redundancy_log: list[dict] = []
    dropped_set: set[str] = set()

    for i_idx, f_i in enumerate(stable_order):
        if f_i in dropped_set:
            continue
        for f_j in stable_order[i_idx + 1:]:
            if f_j in dropped_set:
                continue

            score, metric_name = compute_redundancy(
                f_i, f_j, X_train, type_lookup, metric_config,
            )

            type_i = type_lookup.get(f_i, "unknown")
            type_j = type_lookup.get(f_j, "unknown")
            type_pair = _pair_label(type_i, type_j)

            log_entry = {
                "pair": (f_i, f_j),
                "feature_i_type": type_i,
                "feature_j_type": type_j,
                "type_pair": type_pair,
                "metric_name": metric_name,
                "metric_value": round(score, 6),
                "tau": tau,
                "decision": "kept",
                "dropped_feature": None,
                "kept_feature": None,
                "mi_scores": {
                    f_i: mi_scores.get(f_i, 0.0),
                    f_j: mi_scores.get(f_j, 0.0),
                },
            }

            if score > tau:
                mi_i = mi_scores.get(f_i, 0.0)
                mi_j = mi_scores.get(f_j, 0.0)

                if mi_i > mi_j:
                    drop, keep = f_j, f_i
                elif mi_j > mi_i:
                    drop, keep = f_i, f_j
                else:
                    pos_i = order_index.get(f_i, 0)
                    pos_j = order_index.get(f_j, 0)
                    if pos_i < pos_j:
                        drop, keep = f_j, f_i
                    elif pos_j < pos_i:
                        drop, keep = f_i, f_j
                    else:
                        if f_i < f_j:
                            drop, keep = f_j, f_i
                        else:
                            drop, keep = f_i, f_j

                log_entry["decision"] = "dropped"
                log_entry["dropped_feature"] = drop
                log_entry["kept_feature"] = keep
                dropped_set.add(drop)

            redundancy_log.append(log_entry)

    kept = sorted(f for f in stable_order if f not in dropped_set)
    dropped = sorted(dropped_set)

    return {
        "kept_features": kept,
        "dropped_features": dropped,
        "r_star": len(kept),
        "tau": tau,
        "m_input": len(candidate_features),
        "reduction_ratio": round(
            (len(candidate_features) - len(kept))
            / max(len(candidate_features), 1), 6
        ),
        "redundancy_log": redundancy_log,
        "feature_type_registry_version": EXPECTED_REGISTRY_VERSION,
        "computed_on": "training_split_only",
    }


def _pair_label(type_i: str, type_j: str) -> str:
    if type_i == "numeric" and type_j == "numeric":
        return "numeric_numeric"
    if type_i == "categorical" and type_j == "categorical":
        return "categorical_categorical"
    return "mixed"


# ==============================================================================
# Sensitivity sweep (Requirement 6)
# ==============================================================================


def redundancy_sensitivity_sweep(
    X_train: pd.DataFrame,
    candidate_features: list[str],
    feature_type_registry: list[dict],
    mi_scores: dict[str, float],
    tau_list: list[float] | None = None,
    registry_version: str = EXPECTED_REGISTRY_VERSION,
) -> dict:
    """Run filtering for each tau in tau_list."""
    if tau_list is None:
        tau_list = list(config.REDUNDANCY_TAU_SWEEP)

    results: dict = {}
    for tau_val in tau_list:
        t0 = time.perf_counter()
        result = type_aware_redundancy_filter(
            X_train, candidate_features, feature_type_registry,
            mi_scores, tau=tau_val, registry_version=registry_version,
        )
        elapsed = round(time.perf_counter() - t0, 4)
        result["elapsed_seconds"] = elapsed
        results[str(tau_val)] = result

    return results


# ==============================================================================
# Output writer (Requirement 9)
# ==============================================================================


def save_feature_selection_results(
    stage1_result: dict,
    stage2_result: dict,
    dataset_key: str,
    output_dir: Path | None = None,
) -> dict[str, Path]:
    """Save Stage 1 and Stage 2 results to JSON."""
    if output_dir is None:
        output_dir = config.OUTPUT_TABLE_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path] = {}

    p1 = output_dir / f"{dataset_key}_mi_filtering_result.json"
    p1.write_text(
        json.dumps(stage1_result, indent=2, default=str), encoding="utf-8"
    )
    paths["mi_result"] = p1

    log = stage2_result.get("redundancy_log", [])
    log_json = []
    for entry in log:
        e = dict(entry)
        e["pair"] = list(e["pair"])
        log_json.append(e)

    p2 = output_dir / f"{dataset_key}_redundancy_log.json"
    p2.write_text(
        json.dumps(log_json, indent=2, default=str), encoding="utf-8"
    )
    paths["redundancy_log"] = p2

    summary = {
        "tau": stage2_result["tau"],
        "m_input": stage2_result["m_input"],
        "r_star": stage2_result["r_star"],
        "reduction_ratio": stage2_result["reduction_ratio"],
        "dropped_pairs_count": sum(
            1 for e in log if e.get("decision") == "dropped"
        ),
        "feature_type_registry_version": EXPECTED_REGISTRY_VERSION,
        "computed_on": "training_split_only",
    }
    p3 = output_dir / f"{dataset_key}_redundancy_summary.json"
    p3.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    paths["redundancy_summary"] = p3

    return paths


# ==============================================================================
# Pipeline orchestration and CLI
# ==============================================================================


def run_feature_selection(
    dataset_key: str = "main",
    tau: float | None = None,
) -> dict:
    """Full Stage 1 + Stage 2 pipeline for one dataset."""
    if tau is None:
        tau = config.REDUNDANCY_TAU

    train_path = config.SPLIT_DIR / f"{dataset_key}_train.csv"
    if not train_path.exists():
        raise FileNotFoundError(f"Training split not found: {train_path}")
    df = pd.read_csv(train_path)

    if config.LABEL_COL not in df.columns:
        raise KeyError(
            f"Label column {config.LABEL_COL!r} not in training split"
        )

    y_train = df[config.LABEL_COL].astype(int)
    X_train = df.drop(columns=[config.LABEL_COL])

    meta_path = config.SPLIT_DIR / f"{dataset_key}_preprocess_metadata.json"
    registry, type_lookup = load_and_validate_registry(meta_path, X_train)

    num_n = sum(1 for v in type_lookup.values() if v == "numeric")
    num_c = sum(1 for v in type_lookup.values() if v == "categorical")
    print(f"Dataset: {dataset_key}")
    print(f"  Features: {len(X_train.columns)} "
          f"(numeric={num_n}, categorical={num_c})")
    print(f"  Registry: v{EXPECTED_REGISTRY_VERSION}, {len(registry)} entries")
    print(f"  Training rows: {len(X_train)}")

    stage1 = adaptive_mi_filter(X_train, y_train, registry)
    print(f"\nStage 1 - Adaptive MI Filtering:")
    print(f"  MI threshold (mean): {stage1['threshold']:.6f}")
    print(f"  d_input: {stage1['d_input']}")
    print(f"  m* (selected): {stage1['m_star']}")
    print(f"  Dropped: {len(stage1['dropped_features'])}")

    stage2 = type_aware_redundancy_filter(
        X_train, stage1["selected_features"], registry,
        stage1["mi_scores"], tau=tau,
    )
    print(f"\nStage 2 - Type-Aware Redundancy Filtering (tau={tau}):")
    print(f"  m_input: {stage2['m_input']}")
    print(f"  r* (kept): {stage2['r_star']}")
    print(f"  Dropped (redundant): {len(stage2['dropped_features'])}")
    print(f"  Reduction ratio: {stage2['reduction_ratio']:.4f}")

    n_dropped_pairs = sum(
        1 for e in stage2["redundancy_log"] if e["decision"] == "dropped"
    )
    print(f"  Dropped pairs: {n_dropped_pairs}")

    paths = save_feature_selection_results(stage1, stage2, dataset_key)
    print(f"\nOutput files:")
    for key, path in paths.items():
        print(f"  {key}: {path}")

    return {"stage1": stage1, "stage2": stage2, "paths": paths}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LXE-IDS v3.1 Feature Selection (Stage 1 + Stage 2)"
    )
    parser.add_argument(
        "--dataset", choices=["main", "aux", "edge"], default="main",
        help="Dataset to run feature selection on.",
    )
    parser.add_argument(
        "--tau", type=float, default=None,
        help="Redundancy threshold (default: config.REDUNDANCY_TAU = 0.90).",
    )
    parser.add_argument(
        "--sweep", action="store_true",
        help="Run sensitivity sweep over tau values.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.sweep:
        _run_sweep(args.dataset)
    else:
        run_feature_selection(args.dataset, args.tau)
    return 0


def _run_sweep(dataset_key: str) -> None:
    train_path = config.SPLIT_DIR / f"{dataset_key}_train.csv"
    df = pd.read_csv(train_path)
    y_train = df[config.LABEL_COL].astype(int)
    X_train = df.drop(columns=[config.LABEL_COL])

    meta_path = config.SPLIT_DIR / f"{dataset_key}_preprocess_metadata.json"
    registry, _tl = load_and_validate_registry(meta_path, X_train)

    stage1 = adaptive_mi_filter(X_train, y_train, registry)
    print(f"Stage 1: d={stage1['d_input']}, m*={stage1['m_star']}")

    sweep = redundancy_sensitivity_sweep(
        X_train, stage1["selected_features"], registry, stage1["mi_scores"],
    )
    print(f"\nSensitivity sweep (tau in {list(sweep.keys())}):")
    for tau_str, res in sweep.items():
        print(
            f"  tau={tau_str}: r*={res['r_star']}, "
            f"reduction={res['reduction_ratio']:.4f}, "
            f"time={res.get('elapsed_seconds', '?')}s"
        )


if __name__ == "__main__":
    raise SystemExit(main())
