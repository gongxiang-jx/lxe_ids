"""Preliminary LightGBM, SHAP ranking, and ranking-stability check.

A preliminary LightGBM is fit on the r* redundancy survivors, features are
ranked by mean(|SHAP|) on the training split, and ranking stability is probed by
stratified resampling (about a 10% subset, at most five repeats).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.model_selection import RandomizedSearchCV, StratifiedShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

PRELIM_N_ITER = config.LGBM_N_ITER
PRELIM_CV = config.LGBM_CV
PRELIM_SCORING = config.LGBM_SCORING

STABILITY_SUBSET_RATIO = 0.10
STABILITY_N_REPEATS = 5
STABILITY_RANDOM_STATES = [42, 123, 456, 789, 1024]


def load_r_star_features(dataset_key: str = "main") -> list[str]:
    mi_path = config.OUTPUT_TABLE_DIR / f"{dataset_key}_mi_filtering_result.json"
    log_path = config.OUTPUT_TABLE_DIR / f"{dataset_key}_redundancy_log.json"

    mi = json.loads(mi_path.read_text())
    log = json.loads(log_path.read_text())

    m_features = mi["selected_features"]
    if isinstance(log, dict) and "redundancy_log" in log:
        log_entries = log["redundancy_log"]
    else:
        log_entries = log

    dropped = {
        e["dropped_feature"]
        for e in log_entries
        if e.get("decision") == "dropped" and e.get("dropped_feature")
    }
    return [f for f in m_features if f not in dropped]


def train_preliminary_lightgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_iter: int = PRELIM_N_ITER,
    cv: int = PRELIM_CV,
    scoring: str = PRELIM_SCORING,
    random_state: int = 42,
) -> tuple[lgb.LGBMClassifier, dict]:
    estimator = lgb.LGBMClassifier(
        n_jobs=1,
        is_unbalance=True,
        random_state=random_state,
        verbose=-1,
    )

    param_dist = {
        k: v for k, v in config.LGBM_PARAM_DIST.items()
        if k != "class_weight"
    }

    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=param_dist,
        n_iter=n_iter,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        random_state=random_state,
        verbose=0,
    )

    t0 = time.perf_counter()
    search.fit(X_train, y_train)
    t1 = time.perf_counter()

    summary = {
        "best_params": search.best_params_,
        "best_cv_score": float(search.best_score_),
        "training_time_sec": round(t1 - t0, 2),
        "n_iter": n_iter,
        "cv": cv,
        "scoring": scoring,
        "n_features": X_train.shape[1],
        "n_samples": len(X_train),
        "feature_columns": list(X_train.columns),
    }
    return search.best_estimator_, summary


def compute_shap_ranking(
    model: lgb.LGBMClassifier,
    X: pd.DataFrame,
    sample_size: int | None = None,
) -> dict:
    if sample_size and len(X) > sample_size:
        X_eval = X.sample(n=sample_size, random_state=42)
    else:
        X_eval = X

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_eval)

    if isinstance(shap_values, list):
        shap_arr = shap_values[1] if len(shap_values) == 2 else shap_values[0]
    else:
        shap_arr = shap_values

    mean_abs = np.mean(np.abs(shap_arr), axis=0)
    feature_cols = list(X_eval.columns)

    importance_series = pd.Series(
        mean_abs, index=feature_cols
    ).sort_values(ascending=False)
    ranked_features = importance_series.index.tolist()
    ranking = {f: i + 1 for i, f in enumerate(ranked_features)}

    return {
        "feature_columns": feature_cols,
        "mean_abs_shap": importance_series.to_dict(),
        "ranked_features": ranked_features,
        "ranking": ranking,
        "n_samples_used": len(X_eval),
    }


def plot_shap_bar(
    ranking_result: dict,
    title: str,
    output_path: Path,
) -> None:
    series = pd.Series(ranking_result["mean_abs_shap"]).sort_values(
        ascending=True
    )
    fig, ax = plt.subplots(figsize=(7, max(3, 0.3 * len(series))))
    ax.barh(series.index, series.values, color="steelblue")
    ax.set_xlabel("Mean(|SHAP|)")
    ax.set_title(title)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def evaluate_ranking_stability(
    X_train_full: pd.DataFrame,
    y_train_full: pd.Series,
    feature_columns: list[str],
    subset_ratio: float = STABILITY_SUBSET_RATIO,
    n_repeats: int = STABILITY_N_REPEATS,
    base_lgbm_params: dict | None = None,
    random_states: list[int] | None = None,
) -> dict:
    random_states = random_states or STABILITY_RANDOM_STATES[:n_repeats]
    base_lgbm_params = base_lgbm_params or {}

    rankings = []
    per_repeat_summary = []

    for i, rs in enumerate(random_states):
        sss = StratifiedShuffleSplit(
            n_splits=1, train_size=subset_ratio, random_state=rs
        )
        for sub_idx, _ in sss.split(X_train_full, y_train_full):
            X_sub = X_train_full.iloc[sub_idx][feature_columns]
            y_sub = y_train_full.iloc[sub_idx]

        model = lgb.LGBMClassifier(
            n_jobs=1,
            is_unbalance=True,
            random_state=rs,
            verbose=-1,
            **base_lgbm_params,
        )
        model.fit(X_sub, y_sub)

        rk = compute_shap_ranking(model, X_sub)
        rankings.append(rk["ranking"])
        per_repeat_summary.append({
            "repeat_id": i,
            "random_state": rs,
            "n_samples": len(X_sub),
            "ranked_features": rk["ranked_features"],
        })

    feature_columns_sorted = sorted(feature_columns)
    rho_values = []
    pairs = []
    for i in range(len(rankings)):
        for j in range(i + 1, len(rankings)):
            r_i = [rankings[i][f] for f in feature_columns_sorted]
            r_j = [rankings[j][f] for f in feature_columns_sorted]
            rho, _ = spearmanr(r_i, r_j)
            rho_values.append(float(rho))
            pairs.append((i, j))

    return {
        "n_repeats": n_repeats,
        "subset_ratio": subset_ratio,
        "feature_columns": feature_columns,
        "rho_values": rho_values,
        "rho_mean": float(np.mean(rho_values)) if rho_values else None,
        "rho_min": float(np.min(rho_values)) if rho_values else None,
        "rho_max": float(np.max(rho_values)) if rho_values else None,
        "rho_std": float(np.std(rho_values)) if rho_values else None,
        "n_pairs": len(rho_values),
        "per_repeat": per_repeat_summary,
    }


def run_preliminary_shap_ranking(
    dataset_key: str = "main",
    output_dir: Path | None = None,
) -> dict:
    output_dir = output_dir or config.OUTPUT_TABLE_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[shap-ranking] {dataset_key}")
    print("=" * 60)

    r_features = load_r_star_features(dataset_key)
    print(f"r* features ({len(r_features)}): {r_features}")

    train_df = pd.read_csv(config.SPLIT_DIR / f"{dataset_key}_train.csv")
    X_full = train_df.iloc[:, :-1]
    y_full = train_df["label"]
    X_r = X_full[r_features]

    print(
        f"\nTraining Preliminary LightGBM on {len(X_r)} samples "
        f"x {X_r.shape[1]} features..."
    )
    prelim_model, prelim_summary = train_preliminary_lightgbm(X_r, y_full)
    print(f"  best_cv_score: {prelim_summary['best_cv_score']:.6f}")
    print(f"  best_params: {prelim_summary['best_params']}")
    print(f"  training_time: {prelim_summary['training_time_sec']}s")

    model_path = config.MODEL_DIR / f"preliminary_lgbm_{dataset_key}.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(prelim_model, model_path)
    prelim_summary["model_path"] = str(model_path)

    print(f"\nComputing SHAP global ranking...")
    ranking_result = compute_shap_ranking(prelim_model, X_r)
    print(f"  Top-5 features:")
    for f in ranking_result["ranked_features"][:5]:
        print(f"    {f}: {ranking_result['mean_abs_shap'][f]:.6f}")

    ranking_path = output_dir / f"{dataset_key}_shap_ranking.json"
    with ranking_path.open("w") as f:
        json.dump(ranking_result, f, indent=2)
    print(f"  Saved: {ranking_path}")

    bar_path = (
        config.OUTPUT_FIGURE_DIR
        / f"shap_ranking_preliminary_{dataset_key}.png"
    )
    plot_shap_bar(
        ranking_result,
        title=f"Preliminary LightGBM SHAP Ranking "
        f"({dataset_key}, r*={len(r_features)})",
        output_path=bar_path,
    )
    print(f"  Saved: {bar_path}")

    print(
        f"\nValidating ranking stability ({STABILITY_N_REPEATS} repeats, "
        f"{STABILITY_SUBSET_RATIO * 100:.0f}% subsets)..."
    )
    stability = evaluate_ranking_stability(
        X_train_full=X_full,
        y_train_full=y_full,
        feature_columns=r_features,
        subset_ratio=STABILITY_SUBSET_RATIO,
        n_repeats=STABILITY_N_REPEATS,
        base_lgbm_params=prelim_summary["best_params"],
    )
    print(f"  Spearman rho mean: {stability['rho_mean']:.4f}")
    print(f"  Spearman rho min:  {stability['rho_min']:.4f}")
    print(f"  Spearman rho max:  {stability['rho_max']:.4f}")

    stability_path = (
        output_dir / f"{dataset_key}_shap_ranking_stability.json"
    )
    with stability_path.open("w") as f:
        json.dump(stability, f, indent=2)
    print(f"  Saved: {stability_path}")

    summary_path = (
        output_dir / f"{dataset_key}_preliminary_lgbm_summary.json"
    )
    with summary_path.open("w") as f:
        json.dump(prelim_summary, f, indent=2)

    print("\n[shap-ranking] Done.")
    return {
        "r_features": r_features,
        "preliminary_summary": prelim_summary,
        "shap_ranking": ranking_result,
        "stability": stability,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", default="main", choices=["main", "aux", "edge"],
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    run_preliminary_shap_ranking(args.dataset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
