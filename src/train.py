"""Baseline model training for LXE-IDS v3.1.

Single-thread CPU-only protocol. RandomizedSearchCV n_iter=20, cv=3,
scoring=f1_macro.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import RandomizedSearchCV
try:
    import xgboost as xgb
except ImportError:
    xgb = None
try:
    import lightgbm as lgb
except ImportError:
    lgb = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

PARAM_DISTS = {
    "logistic_regression": {
        "C": [0.01, 0.1, 1.0, 10.0],
        "penalty": ["l2"],
        "solver": ["lbfgs"],
    },
    "decision_tree": {
        "max_depth": [None, 6, 10, 20],
        "min_samples_split": [2, 10, 20],
        "min_samples_leaf": [1, 5, 10],
    },
    "random_forest": {
        "n_estimators": [100, 200],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 10],
    },
    "xgboost": {
        "n_estimators": [100, 200, 300],
        "max_depth": [4, 6, 8],
        "learning_rate": [0.05, 0.1, 0.2],
    },
    "mlp": {
        "hidden_layer_sizes": [(64,), (128,), (64, 32)],
        "alpha": [1e-4, 1e-3],
        "learning_rate_init": [1e-3, 1e-2],
    },
    "lightgbm_full": config.LGBM_PARAM_DIST,
}

ALL_BASELINES = list(PARAM_DISTS.keys())
for missing, name in [(xgb, "xgboost"), (lgb, "lightgbm_full")]:
    if missing is None and name in ALL_BASELINES:
        ALL_BASELINES.remove(name)


def get_baseline_estimator(
    name: str,
    random_state: int = 42,
    scale_pos_weight: float | None = None,
):
    if name == "logistic_regression":
        return LogisticRegression(
            max_iter=1000, n_jobs=1, class_weight="balanced",
            random_state=random_state,
        )
    if name == "decision_tree":
        return DecisionTreeClassifier(
            class_weight="balanced", random_state=random_state,
        )
    if name == "random_forest":
        return RandomForestClassifier(
            n_jobs=1, class_weight="balanced", random_state=random_state,
        )
    if name == "xgboost":
        if xgb is None:
            raise ImportError("xgboost is not installed")
        return xgb.XGBClassifier(
            n_jobs=1, random_state=random_state,
            scale_pos_weight=scale_pos_weight or 1.0,
            eval_metric="logloss", verbosity=0,
        )
    if name == "mlp":
        return MLPClassifier(
            random_state=random_state, max_iter=200,
        )
    if name == "lightgbm_full":
        if lgb is None:
            raise ImportError("lightgbm is not installed")
        # is_unbalance=True is the LightGBM-native way to handle class
        # imbalance and is more stable than sklearn class_weight="balanced"
        # which can interact poorly with boosting objectives.
        return lgb.LGBMClassifier(
            n_jobs=1,
            is_unbalance=True,
            random_state=random_state,
            verbose=-1,
        )
    raise ValueError(f"Unknown baseline: {name}")


def train_baseline(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_iter: int | None = None,
    cv: int | None = None,
    scoring: str | None = None,
    random_state: int = 42,
) -> tuple[object, dict]:
    n_iter = n_iter or config.LGBM_N_ITER
    cv = cv or config.LGBM_CV
    scoring = scoring or config.LGBM_SCORING

    pos = int((y_train == 1).sum())
    neg = int((y_train == 0).sum())
    spw = neg / max(pos, 1)

    estimator = get_baseline_estimator(
        model_name, random_state=random_state, scale_pos_weight=spw,
    )
    param_dist = dict(PARAM_DISTS[model_name])
    # LightGBM: is_unbalance is set on the estimator; strip class_weight
    # from search space to avoid incompatible sklearn-style balancing.
    if model_name == "lightgbm_full":
        param_dist.pop("class_weight", None)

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

    return search.best_estimator_, {
        "best_params": search.best_params_,
        "best_cv_score": float(search.best_score_),
        "training_time_sec": round(t1 - t0, 2),
        "n_iter": n_iter,
        "cv": cv,
        "scoring": scoring,
    }


def save_baseline_model(
    estimator: object,
    dataset_key: str,
    model_name: str,
    output_dir: Path | None = None,
) -> Path:
    output_dir = output_dir or config.MODEL_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"baseline_{dataset_key}_{model_name}.joblib"
    joblib.dump(estimator, path)
    return path


def measure_model_size_mb(model_path: Path) -> float:
    return model_path.stat().st_size / (1024 * 1024)


def run_train(
    dataset_key: str = "main",
    models: list[str] | None = None,
) -> dict:
    train_path = config.SPLIT_DIR / f"{dataset_key}_train.csv"
    df = pd.read_csv(train_path)
    X = df.iloc[:, :-1]
    y = df["label"]

    models = models or ALL_BASELINES
    summaries: dict = {}
    for model_name in models:
        print(
            f"\n[Train] {model_name} on {dataset_key} "
            f"(n={len(df)}, p={X.shape[1]})..."
        )
        try:
            best_est, summary = train_baseline(model_name, X, y)
            path = save_baseline_model(best_est, dataset_key, model_name)
            summary["model_path"] = str(path)
            summary["model_size_mb"] = round(measure_model_size_mb(path), 4)
            summaries[model_name] = summary
            print(
                f"  done: best_cv_score={summary['best_cv_score']:.4f}, "
                f"time={summary['training_time_sec']}s, "
                f"size={summary['model_size_mb']} MB"
            )
        except Exception as e:
            print(f"  ERROR: {e}")
            summaries[model_name] = {"error": str(e)}

    summary_path = (
        config.OUTPUT_TABLE_DIR / f"{dataset_key}_baseline_training_summary.json"
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w") as f:
        json.dump(summaries, f, indent=2)
    print(f"\nSaved training summary: {summary_path}")
    return summaries


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="LXE-IDS Baseline Model Training"
    )
    parser.add_argument(
        "--dataset", default="main", choices=["main", "aux", "edge"],
    )
    parser.add_argument(
        "--models", nargs="+", default=None, choices=ALL_BASELINES,
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    run_train(args.dataset, args.models)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
