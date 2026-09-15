"""Evidence-gated typed redundancy selection for LXE-IDS.

The historical typed filter treated a large association statistic as proof that
the lower-MI feature was dispensable.  This module keeps that statistic as a
proposal mechanism, tests whether retaining a proposed endpoint has supported
conditional utility, and exposes the result to a route-level admission gate.
All helpers are deterministic for fixed seeds and do not read test partitions.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold


DEFAULT_SEEDS: tuple[int, ...] = (42, 2025, 2026)
DEFAULT_DELTA_F = 0.001
DEFAULT_TAU = 0.90
DEFAULT_BOOTSTRAP_DRAWS = 5000
DEFAULT_MODEL_PARAMS: dict[str, Any] = {
    "n_estimators": 300,
    "num_leaves": 63,
    "max_depth": 6,
    "learning_rate": 0.2,
}


def _macro_f1_from_counts(tn: int, fp: int, fn: int, tp: int) -> float:
    denom_neg = 2 * tn + fp + fn
    denom_pos = 2 * tp + fp + fn
    f1_neg = 2.0 * tn / denom_neg if denom_neg else 0.0
    f1_pos = 2.0 * tp / denom_pos if denom_pos else 0.0
    return 0.5 * (f1_neg + f1_pos)


def paired_macro_f1_bootstrap(
    y_true: Sequence[int] | np.ndarray,
    reference_pred: Sequence[int] | np.ndarray,
    candidate_pred: Sequence[int] | np.ndarray,
    *,
    draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    random_state: int = 2026082690,
) -> dict[str, Any]:
    """Return a stratified paired bootstrap interval for candidate-reference.

    Resampling is stratified by the observed class and paired within each row,
    so the comparison preserves the dependence between the two predictions.
    """
    y = np.asarray(y_true, dtype=np.int8)
    ref = np.asarray(reference_pred, dtype=np.int8)
    cand = np.asarray(candidate_pred, dtype=np.int8)
    if y.ndim != 1 or ref.shape != y.shape or cand.shape != y.shape:
        raise ValueError("paired predictions and labels must be one-dimensional and aligned")
    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("binary labels are required")
    if not isinstance(draws, int) or isinstance(draws, bool) or draws < 100:
        raise ValueError("draws must be an integer >= 100")

    cells: dict[int, np.ndarray] = {}
    for label in (0, 1):
        mask = y == label
        if not np.any(mask):
            raise ValueError("both classes must be present for stratified bootstrap")
        cells[label] = np.asarray(
            [
                np.count_nonzero(mask & (ref == 0) & (cand == 0)),
                np.count_nonzero(mask & (ref == 0) & (cand == 1)),
                np.count_nonzero(mask & (ref == 1) & (cand == 0)),
                np.count_nonzero(mask & (ref == 1) & (cand == 1)),
            ],
            dtype=np.int64,
        )

    rng = np.random.default_rng(random_state)
    sampled_delta = np.empty(draws, dtype=float)
    for i in range(draws):
        sampled: dict[int, np.ndarray] = {}
        for label in (0, 1):
            counts = cells[label]
            sampled[label] = rng.multinomial(int(counts.sum()), counts / counts.sum())
        neg, pos = sampled[0], sampled[1]
        ref_tn, ref_fp = int(neg[0] + neg[1]), int(neg[2] + neg[3])
        cand_tn, cand_fp = int(neg[0] + neg[2]), int(neg[1] + neg[3])
        ref_fn, ref_tp = int(pos[0] + pos[1]), int(pos[2] + pos[3])
        cand_fn, cand_tp = int(pos[0] + pos[2]), int(pos[1] + pos[3])
        sampled_delta[i] = _macro_f1_from_counts(
            cand_tn, cand_fp, cand_fn, cand_tp
        ) - _macro_f1_from_counts(ref_tn, ref_fp, ref_fn, ref_tp)

    observed = float(
        f1_score(y, cand, average="macro", zero_division=0)
        - f1_score(y, ref, average="macro", zero_division=0)
    )
    return {
        "observed_delta_macro_f1": observed,
        "ci95": [
            float(np.quantile(sampled_delta, 0.025)),
            float(np.quantile(sampled_delta, 0.975)),
        ],
        "one_sided_lower_95": float(np.quantile(sampled_delta, 0.05)),
        "one_sided_upper_95": float(np.quantile(sampled_delta, 0.95)),
        "bootstrap_mean": float(sampled_delta.mean()),
        "bootstrap_sd": float(sampled_delta.std(ddof=1)),
        "probability_delta_le_zero": float(np.mean(sampled_delta <= 0.0)),
        "draws": draws,
        "bootstrap_seed": int(random_state),
        "joint_cells_by_label": {
            str(label): cells[label].tolist() for label in (0, 1)
        },
    }


def classify_conditional_decision(
    seed_results: Sequence[Mapping[str, Any]],
    *,
    delta_f: float = DEFAULT_DELTA_F,
) -> dict[str, Any]:
    """Classify a proposed deletion using the frozen three-state rule."""
    if not np.isfinite(delta_f) or delta_f < 0.0:
        raise ValueError("delta_f must be finite and non-negative")
    rows = list(seed_results)
    if not rows:
        raise ValueError("at least one seed result is required")

    intervals: list[tuple[float, float]] = []
    for index, row in enumerate(rows):
        try:
            lower = float(row["one_sided_lower_95"])
            upper = float(row["one_sided_upper_95"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"seed result {index} lacks a valid one-sided interval"
            ) from exc
        if not np.isfinite(lower) or not np.isfinite(upper) or lower > upper:
            raise ValueError(f"seed result {index} has an invalid interval")
        intervals.append((lower, upper))

    supported_gain = bool(all(lower >= delta_f for lower, _ in intervals))
    deletion_permitted = bool(all(upper < delta_f for _, upper in intervals))
    if supported_gain and deletion_permitted:
        raise RuntimeError("conditional decision rules produced an impossible overlap")
    decision = (
        "retained_by_conditional_gain"
        if supported_gain
        else "deletion_permitted"
        if deletion_permitted
        else "inconclusive_retain"
    )
    return {
        "decision": decision,
        "retained": decision != "deletion_permitted",
        "supported_gain": supported_gain,
        "deletion_permitted": deletion_permitted,
        "inconclusive": decision == "inconclusive_retain",
        "delta_f": float(delta_f),
        "all_seed_lower_ge_delta_f": supported_gain,
        "all_seed_upper_lt_delta_f": deletion_permitted,
    }


def shared_seed_mean_macro_f1_bootstrap(
    y_true: Sequence[int] | np.ndarray,
    reference_predictions: Sequence[Sequence[int]] | np.ndarray,
    candidate_predictions: Sequence[Sequence[int]] | np.ndarray,
    *,
    draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    random_state: int = 2026082790,
) -> dict[str, Any]:
    """Bootstrap a seed-mean delta with one row resample shared by all seeds."""
    y = np.asarray(y_true, dtype=np.int8)
    ref = np.asarray(reference_predictions, dtype=np.int8)
    cand = np.asarray(candidate_predictions, dtype=np.int8)
    if y.ndim != 1 or ref.ndim != 2 or cand.shape != ref.shape:
        raise ValueError("predictions must be aligned two-dimensional seed-by-row arrays")
    if ref.shape[1] != len(y) or ref.shape[0] == 0:
        raise ValueError("prediction arrays must contain at least one seed and align to labels")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("binary labels with both classes are required")
    if not set(np.unique(ref)).issubset({0, 1}) or not set(np.unique(cand)).issubset({0, 1}):
        raise ValueError("predictions must be binary")
    if not isinstance(draws, int) or isinstance(draws, bool) or draws < 100:
        raise ValueError("draws must be an integer >= 100")

    n_seeds = int(ref.shape[0])
    if n_seeds > 8:
        raise ValueError("at most eight seeds are supported by the joint-state audit")
    n_states = 4 ** n_seeds
    powers = (4 ** np.arange(n_seeds, dtype=np.int64))[:, None]
    joint_code = np.sum(
        (2 * ref.astype(np.int64) + cand.astype(np.int64)) * powers,
        axis=0,
    )
    state_codes = np.arange(n_states, dtype=np.int64)
    decoded = np.empty((n_seeds, n_states), dtype=np.int8)
    for seed_index in range(n_seeds):
        decoded[seed_index] = (state_codes // (4 ** seed_index)) % 4

    cells = {
        label: np.bincount(joint_code[y == label], minlength=n_states).astype(np.int64)
        for label in (0, 1)
    }
    observed_by_seed = np.asarray([
        f1_score(y, cand[index], average="macro", zero_division=0)
        - f1_score(y, ref[index], average="macro", zero_division=0)
        for index in range(n_seeds)
    ], dtype=float)

    rng = np.random.default_rng(random_state)
    sampled_delta = np.empty(draws, dtype=float)
    for draw_index in range(draws):
        sampled = {
            label: rng.multinomial(
                int(cells[label].sum()), cells[label] / cells[label].sum()
            )
            for label in (0, 1)
        }
        per_seed = np.empty(n_seeds, dtype=float)
        for seed_index in range(n_seeds):
            states = decoded[seed_index]
            neg, pos = sampled[0], sampled[1]
            ref_tn = int(neg[(states == 0) | (states == 1)].sum())
            ref_fp = int(neg[(states == 2) | (states == 3)].sum())
            cand_tn = int(neg[(states == 0) | (states == 2)].sum())
            cand_fp = int(neg[(states == 1) | (states == 3)].sum())
            ref_fn = int(pos[(states == 0) | (states == 1)].sum())
            ref_tp = int(pos[(states == 2) | (states == 3)].sum())
            cand_fn = int(pos[(states == 0) | (states == 2)].sum())
            cand_tp = int(pos[(states == 1) | (states == 3)].sum())
            per_seed[seed_index] = _macro_f1_from_counts(
                cand_tn, cand_fp, cand_fn, cand_tp
            ) - _macro_f1_from_counts(ref_tn, ref_fp, ref_fn, ref_tp)
        sampled_delta[draw_index] = float(per_seed.mean())

    return {
        "observed_delta_macro_f1": float(observed_by_seed.mean()),
        "observed_delta_by_seed": observed_by_seed.tolist(),
        "ci95": [
            float(np.quantile(sampled_delta, 0.025)),
            float(np.quantile(sampled_delta, 0.975)),
        ],
        "one_sided_lower_95": float(np.quantile(sampled_delta, 0.05)),
        "one_sided_upper_95": float(np.quantile(sampled_delta, 0.95)),
        "bootstrap_mean": float(sampled_delta.mean()),
        "bootstrap_sd": float(sampled_delta.std(ddof=1)),
        "probability_delta_le_zero": float(np.mean(sampled_delta <= 0.0)),
        "draws": int(draws),
        "bootstrap_seed": int(random_state),
        "n_seeds": n_seeds,
        "resampling_unit": "validation_row_shared_across_seeds",
        "joint_state_counts_by_label": {
            str(label): cells[label].tolist() for label in (0, 1)
        },
    }


def _make_model(
    dataset_key: str | None,
    seed: int,
    model_params: Mapping[str, Any] | None,
) -> lgb.LGBMClassifier:
    params = dict(DEFAULT_MODEL_PARAMS)
    if model_params:
        params.update(dict(model_params))
    # The edge audit uses a smaller fixed model in the frozen development
    # protocol.  Keeping this override here makes the public selector callable
    # without silently changing the dataset-specific contract.
    if dataset_key == "edge" and model_params is None:
        params.update({"n_estimators": 200, "num_leaves": 31, "max_depth": 4, "learning_rate": 0.1})
    return lgb.LGBMClassifier(
        **params,
        is_unbalance=True,
        n_jobs=1,
        random_state=seed,
        verbose=-1,
    )


def _oof_probability(
    X: pd.DataFrame,
    y: np.ndarray,
    features: list[str],
    *,
    seed: int,
    n_splits: int,
    dataset_key: str | None,
    model_params: Mapping[str, Any] | None,
) -> np.ndarray:
    if not features:
        raise ValueError("feature set must not be empty")
    if any(feature not in X.columns for feature in features):
        missing = sorted(set(features) - set(X.columns))
        raise ValueError(f"feature set contains unknown columns: {missing}")
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    probabilities = np.full(len(X), np.nan, dtype=float)
    for train_idx, score_idx in splitter.split(X, y):
        model = _make_model(dataset_key, seed, model_params)
        model.fit(X.iloc[train_idx][features], y[train_idx])
        probabilities[score_idx] = model.predict_proba(X.iloc[score_idx][features])[:, 1]
    if not np.isfinite(probabilities).all():
        raise RuntimeError("OOF probability vector is incomplete")
    return probabilities


def evidence_gated_redundancy_filter(
    X_train: pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    candidate_features: list[str],
    feature_type_registry: list[dict],
    mi_scores: Mapping[str, float],
    *,
    tau: float = DEFAULT_TAU,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    n_splits: int = 3,
    delta_f: float = DEFAULT_DELTA_F,
    bootstrap_draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    bootstrap_seed: int = 2026082690,
    dataset_key: str | None = None,
    model_params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply a typed redundancy proposal followed by a retention-utility audit.

    The historical typed filter is used only to identify endpoints that would
    have been removed.  For each proposed endpoint ``x_j``, the base typed set
    and ``base + x_j`` are compared with paired OOF predictions on the training
    partition.  A field is retained by supported gain when every seed's lower
    bound clears ``delta_f``.  Deletion is permitted only when every seed's
    upper bound lies below ``delta_f``.  All intermediate outcomes are
    inconclusive and retain the field.  The returned artifact includes all
    decisions needed for an independent audit and route-level admission.
    """
    if not isinstance(n_splits, int) or isinstance(n_splits, bool) or n_splits < 2:
        raise ValueError("n_splits must be an integer >= 2")
    if not np.isfinite(delta_f) or delta_f < 0.0:
        raise ValueError("delta_f must be finite and non-negative")
    if len(tuple(seeds)) == 0:
        raise ValueError("at least one seed is required")

    # Import lazily to avoid a module cycle when feature_selection re-exports
    # this function.
    from feature_selection import type_aware_redundancy_filter

    proposal = type_aware_redundancy_filter(
        X_train=X_train,
        candidate_features=sorted(candidate_features),
        feature_type_registry=feature_type_registry,
        mi_scores=dict(mi_scores),
        tau=tau,
    )
    base_features = sorted(proposal["kept_features"])
    proposed_drops = sorted(proposal["dropped_features"])
    y = np.asarray(y_train, dtype=np.int8)
    if len(y) != len(X_train):
        raise ValueError("X_train and y_train lengths differ")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("binary labels with both classes are required")

    # Cache the base OOF predictions once per seed; every candidate remains
    # paired to exactly the same rows and folds.
    base_probabilities: dict[int, np.ndarray] = {}
    for seed in seeds:
        base_probabilities[int(seed)] = _oof_probability(
            X_train,
            y,
            base_features,
            seed=int(seed),
            n_splits=n_splits,
            dataset_key=dataset_key,
            model_params=model_params,
        )

    decisions: list[dict[str, Any]] = []
    rescued: list[str] = []
    deletion_permitted: list[str] = []
    inconclusive: list[str] = []
    for index, feature in enumerate(proposed_drops):
        candidate_features_with_field = sorted(base_features + [feature])
        per_seed: list[dict[str, Any]] = []
        for seed in seeds:
            cand_probability = _oof_probability(
                X_train,
                y,
                candidate_features_with_field,
                seed=int(seed),
                n_splits=n_splits,
                dataset_key=dataset_key,
                model_params=model_params,
            )
            ref_pred = (base_probabilities[int(seed)] >= 0.5).astype(np.int8)
            cand_pred = (cand_probability >= 0.5).astype(np.int8)
            per_seed.append({
                "seed": int(seed),
                **paired_macro_f1_bootstrap(
                    y,
                    ref_pred,
                    cand_pred,
                    draws=bootstrap_draws,
                    random_state=bootstrap_seed + index * 10 + list(seeds).index(seed),
                ),
            })
        classification = classify_conditional_decision(per_seed, delta_f=delta_f)
        if classification["supported_gain"]:
            rescued.append(feature)
        elif classification["deletion_permitted"]:
            deletion_permitted.append(feature)
        else:
            inconclusive.append(feature)
        decisions.append({
            "feature": feature,
            "base_features": base_features,
            "candidate_features": candidate_features_with_field,
            "mi_score": float(mi_scores.get(feature, 0.0)),
            "seed_results": per_seed,
            "conditional_rescue_supported": classification["supported_gain"],
            **classification,
        })

    gated = sorted(base_features + rescued + inconclusive)
    return {
        "proposal": proposal,
        "typed_proposal_features": base_features,
        "historically_dropped_features": proposed_drops,
        "conditional_decisions": decisions,
        "rescued_features": sorted(rescued),
        "deletion_permitted_features": sorted(deletion_permitted),
        "inconclusive_features": sorted(inconclusive),
        "gated_typed_features": gated,
        "gate": {
            "delta_f": float(delta_f),
            "seeds": [int(seed) for seed in seeds],
            "n_splits": int(n_splits),
            "bootstrap_draws": int(bootstrap_draws),
            "bootstrap_seed": int(bootstrap_seed),
            "decision_threshold": 0.5,
            "computed_on": "training_split_only",
        },
    }


def admit_route_budget(
    mi_route: Mapping[str, Any],
    typed_route: Mapping[str, Any],
    *,
    delta_f: float = DEFAULT_DELTA_F,
    min_stable_seeds: int = 2,
    min_complexity_reduction: int = 1,
) -> dict[str, Any]:
    """Apply the frozen route--budget gate to two validation summaries.

    ``typed_route`` must contain ``route_seed_results`` with the paired
    candidate-reference bootstrap summaries at the selected budgets.  The
    function does not fit models and does not access test data; it only turns a
    frozen validation artifact into a deterministic route decision.
    """
    for name, result in (("mi_route", mi_route), ("typed_route", typed_route)):
        if "selected_k" not in result or "selected_features" not in result:
            raise ValueError(f"{name} is missing selected budget information")
        if not isinstance(result.get("budget_stable"), bool):
            raise ValueError(f"{name}.budget_stable must be boolean")
    seed_results = typed_route.get("route_seed_results")
    if not isinstance(seed_results, list):
        raise ValueError("typed_route.route_seed_results must be a list")
    noninferior_count = sum(
        1
        for row in seed_results
        if float(row.get("one_sided_lower_95", -np.inf)) >= -delta_f
    )
    observed_delta = float(typed_route.get("macro_f1_minus_mi", np.nan))
    lower_bound = float(typed_route.get("one_sided_lower_95", np.nan))
    complexity_reduction = int(
        len(mi_route["selected_features"]) - len(typed_route["selected_features"])
    )
    conditions = {
        "mi_budget_stable": bool(mi_route["budget_stable"]),
        "typed_budget_stable": bool(typed_route["budget_stable"]),
        "minimum_noninferior_seeds_met": bool(noninferior_count >= min_stable_seeds),
        "aggregate_delta_finite": bool(np.isfinite(observed_delta)),
        "aggregate_lower_bound_finite": bool(np.isfinite(lower_bound)),
        "aggregate_noninferiority_met": bool(
            np.isfinite(lower_bound) and lower_bound >= -delta_f
        ),
        "complexity_reduction_met": bool(
            complexity_reduction >= min_complexity_reduction
        ),
    }
    admitted = bool(all(conditions.values()))
    return {
        "admitted": admitted,
        "selected_route": "gated_typed_route" if admitted else "mi_route",
        "noninferior_seed_count": int(noninferior_count),
        "min_stable_seeds": int(min_stable_seeds),
        "complexity_reduction": complexity_reduction,
        "delta_f": float(delta_f),
        "min_complexity_reduction": int(min_complexity_reduction),
        "observed_macro_f1_delta": observed_delta,
        "one_sided_lower_95": lower_bound,
        "conditions": conditions,
        "failed_conditions": [name for name, passed in conditions.items() if not passed],
        "decision_stage": "final_route_budget_admission",
    }
