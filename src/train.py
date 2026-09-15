"""Baseline model training.

All baselines run under the single-thread CPU-only protocol with
RandomizedSearchCV (n_iter=20, cv=3, scoring=f1_macro).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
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
        "model__C": [
            0.0001, 0.0002, 0.0005, 0.001, 0.002,
            0.005, 0.01, 0.02, 0.05, 0.1,
            0.2, 0.5, 1.0, 2.0, 5.0,
            10.0, 20.0, 50.0, 100.0, 200.0,
        ],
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
        "max_features": ["sqrt", "log2", None],
    },
    "xgboost": {
        "n_estimators": [100, 200, 300],
        "max_depth": [4, 6, 8],
        "learning_rate": [0.05, 0.1, 0.2],
    },
    "mlp": {
        "model__hidden_layer_sizes": [(64,), (128,), (64, 32)],
        "model__alpha": [1e-4, 1e-3],
        "model__learning_rate_init": [1e-3, 1e-2],
        "model__activation": ["relu", "tanh"],
    },
    "lightgbm_full": config.LGBM_PARAM_DIST,
}

BASELINE_NAMES = list(PARAM_DISTS.keys())
ALL_BASELINES = list(BASELINE_NAMES)
for missing, name in [(xgb, "xgboost"), (lgb, "lightgbm_full")]:
    if missing is None and name in ALL_BASELINES:
        ALL_BASELINES.remove(name)


def validate_requested_baselines(models: list[str]) -> None:
    """Reject incomplete or ambiguous baseline requests before training starts."""
    unknown = [name for name in models if name not in BASELINE_NAMES]
    if unknown:
        raise ValueError(f"Unknown baseline model(s): {unknown}")
    duplicates = sorted({name for name in models if models.count(name) > 1})
    if duplicates:
        raise ValueError(f"Duplicate baseline model(s): {duplicates}")
    unavailable = []
    if "xgboost" in models and xgb is None:
        unavailable.append("xgboost")
    if "lightgbm_full" in models and lgb is None:
        unavailable.append("lightgbm_full")
    if unavailable:
        raise ImportError(
            "Required baseline dependencies are unavailable for: "
            f"{unavailable}"
        )


def get_baseline_estimator(
    name: str,
    random_state: int = 42,
    scale_pos_weight: float | None = None,
):
    if name == "logistic_regression":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=2000,
                        n_jobs=1,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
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
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    MLPClassifier(
                        random_state=random_state,
                        max_iter=500,
                    ),
                ),
            ]
        )
    if name == "lightgbm_full":
        if lgb is None:
            raise ImportError("lightgbm is not installed")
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
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        search.fit(X_train, y_train)
    t1 = time.perf_counter()

    convergence_warnings = [
        warning for warning in caught
        if issubclass(warning.category, ConvergenceWarning)
    ]
    if convergence_warnings:
        raise RuntimeError(
            f"{model_name}: {len(convergence_warnings)} convergence warning(s) "
            "during CV/refit; refusing to save a non-converged baseline"
        )

    n_candidates_evaluated = len(search.cv_results_["params"])

    return search.best_estimator_, {
        "best_params": search.best_params_,
        "best_cv_score": float(search.best_score_),
        "training_time_sec": round(t1 - t0, 2),
        "n_iter": n_candidates_evaluated,
        "n_iter_requested": n_iter,
        "n_candidates_evaluated": n_candidates_evaluated,
        "cv": cv,
        "scoring": scoring,
        "convergence_warning_count": 0,
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_baseline_model(
    estimator: object,
    dataset_key: str,
    model_name: str,
    output_dir: Path | None = None,
    artifact_suffix: str = "_v2",
) -> Path:
    if artifact_suffix and not artifact_suffix.startswith("_"):
        raise ValueError("artifact_suffix must be empty or start with '_'")
    output_dir = output_dir or config.MODEL_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"baseline_{dataset_key}_{model_name}{artifact_suffix}.joblib"
    joblib.dump(estimator, path)
    return path


def measure_model_size_mb(model_path: Path) -> float:
    return model_path.stat().st_size / (1024 * 1024)


def run_train(
    dataset_key: str = "main",
    models: list[str] | None = None,
    artifact_suffix: str = "_v2",
    allow_overwrite_v2: bool = False,
) -> dict:
    if artifact_suffix and not artifact_suffix.startswith("_"):
        raise ValueError("artifact_suffix must be empty or start with '_'")
    models = list(BASELINE_NAMES if models is None else models)
    validate_requested_baselines(models)

    train_path = config.SPLIT_DIR / f"{dataset_key}_train.csv"
    summary_path = (
        config.OUTPUT_TABLE_DIR
        / f"{dataset_key}_baseline_training_summary{artifact_suffix}.json"
    )
    model_targets = [
        config.MODEL_DIR
        / f"baseline_{dataset_key}_{model_name}{artifact_suffix}.joblib"
        for model_name in models
    ]
    existing_targets = [
        path for path in [summary_path, *model_targets] if path.exists()
    ]
    if artifact_suffix == "_v2" and existing_targets and not allow_overwrite_v2:
        raise FileExistsError(
            "Refusing to overwrite existing v2 baseline targets without "
            f"allow_overwrite_v2=True: {[str(path) for path in existing_targets]}"
        )

    df = pd.read_csv(train_path)
    X = df.drop(columns=[config.LABEL_COL])
    y = df[config.LABEL_COL]

    summaries: dict = {}
    failure: Exception | None = None
    for model_name in models:
        print(
            f"\n[Train] {model_name} on {dataset_key} "
            f"(n={len(df)}, p={X.shape[1]})..."
        )
        try:
            best_est, summary = train_baseline(model_name, X, y)
            path = save_baseline_model(
                best_est, dataset_key, model_name,
                artifact_suffix=artifact_suffix,
            )
            summary["model_path"] = str(path)
            summary["model_size_mb"] = round(measure_model_size_mb(path), 4)
            summary["model_sha256"] = sha256_file(path)
            summary["status"] = "completed"
            summaries[model_name] = summary
            print(
                f"  done: best_cv_score={summary['best_cv_score']:.4f}, "
                f"time={summary['training_time_sec']}s, "
                f"size={summary['model_size_mb']} MB"
            )
        except Exception as e:
            print(f"  ERROR: {e}")
            summaries[model_name] = {
                "status": "failed",
                "error_type": type(e).__name__,
                "error": str(e),
            }
            failure = e
            break

    if failure is not None:
        for model_name in models:
            summaries.setdefault(
                model_name,
                {"status": "not_run_due_to_prior_failure"},
            )

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w") as f:
        json.dump(
            {
                "protocol_revision": 2 if artifact_suffix == "_v2" else None,
                "dataset_key": dataset_key,
                "status": "failed" if failure is not None else "completed",
                "requested_models": models,
                "random_state": 42,
                "feature_columns": list(X.columns),
                "train_rows": len(X),
                "train_data_sha256": sha256_file(train_path),
                "train_code_sha256": sha256_file(Path(__file__).resolve()),
                "models": summaries,
            },
            f,
            indent=2,
        )
    print(f"\nSaved training summary: {summary_path}")
    if failure is not None:
        raise RuntimeError(
            "Baseline training failed; no evaluation or aggregate artifact "
            "may consume this run. See the failed training summary at "
            f"{summary_path}."
        ) from failure
    return summaries


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="LXE-IDS Baseline Model Training"
    )
    parser.add_argument(
        "--dataset", default="main", choices=["main", "aux", "edge"],
    )
    parser.add_argument(
        "--models", nargs="+", default=None, choices=BASELINE_NAMES,
    )
    parser.add_argument(
        "--allow-overwrite-v2",
        action="store_true",
        help="Replace existing protocol-v2 baseline targets after explicit review.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    run_train(
        args.dataset,
        args.models,
        allow_overwrite_v2=args.allow_overwrite_v2,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
