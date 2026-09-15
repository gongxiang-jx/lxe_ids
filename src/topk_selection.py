"""Budget-aware k* selection over the Top-k SHAP ranking.

For every k in K_eff (the candidate budgets that satisfy k <= r*), a LightGBM is
trained on the top-k SHAP-ranked features using the fixed preliminary
best_params, and its val_select macro-F1 and single-thread CPU-only latency feed
the Score(k) rule that picks k*.
- Compute Score(k) = alpha*F1_norm - (1-alpha)*L_norm with alpha sweep.
- Select k* = argmax Score(k). Generate Table 3 (NO test F1) + Figure 5.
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
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import measure_inference_latency

SCORE_EPS = config.SCORE_EPS
ALPHA_DEFAULT = config.ALPHA
ALPHA_SWEEP = config.ALPHA_SWEEP
K_CANDIDATES = config.K_CANDIDATES


def load_shap_ranking(
    dataset_key: str = "main",
    artifact_suffix: str = "",
    output_dir: Path | None = None,
) -> list[str]:
    output_dir = output_dir or config.OUTPUT_TABLE_DIR
    path = output_dir / f"{dataset_key}_shap_ranking{artifact_suffix}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["ranked_features"]


def load_preliminary_best_params(
    dataset_key: str = "main",
    artifact_suffix: str = "",
    output_dir: Path | None = None,
) -> dict:
    output_dir = output_dir or config.OUTPUT_TABLE_DIR
    path = (
        output_dir
        / f"{dataset_key}_preliminary_lgbm_summary{artifact_suffix}.json"
    )
    summary = json.loads(path.read_text(encoding="utf-8"))
    return summary["best_params"]


def train_topk_lgbm(
    X_train_topk: pd.DataFrame,
    y_train: pd.Series,
    base_params: dict,
    random_state: int = 42,
) -> lgb.LGBMClassifier:
    params = {k: v for k, v in base_params.items() if k != "class_weight"}
    model = lgb.LGBMClassifier(
        n_jobs=1,
        is_unbalance=True,
        random_state=random_state,
        verbose=-1,
        **params,
    )
    model.fit(X_train_topk, y_train)
    return model


def evaluate_topk(
    model: lgb.LGBMClassifier,
    X_val_topk: pd.DataFrame,
    y_val: pd.Series,
    n_latency_reps: int | None = None,
) -> dict:
    n_latency_reps = n_latency_reps or config.LATENCY_REPETITIONS

    y_pred = model.predict(X_val_topk)
    f1_macro = float(
        f1_score(y_val, y_pred, average="macro", zero_division=0)
    )

    latency = measure_inference_latency(
        model, X_val_topk,
        n_repetitions=n_latency_reps,
        drop_warmup=config.LATENCY_DROP_WARMUP,
    )

    return {
        "val_select_macro_f1": f1_macro,
        "latency_mean_ms": latency["mean_ms"],
        "latency_std_ms": latency["std_ms"],
        "latency_n_reps": latency["n_repetitions"],
        "latency_n_kept": latency["n_kept_after_warmup"],
    }


def compute_score_curve(
    k_values: list[int],
    f1_values: list[float],
    latency_values: list[float],
    alpha: float = ALPHA_DEFAULT,
    eps: float = SCORE_EPS,
) -> dict:
    """Compute the paper-defined normalized validation score for every k."""
    if not k_values:
        raise ValueError("k_values must not be empty")
    if len(k_values) != len(f1_values) or len(k_values) != len(latency_values):
        raise ValueError(
            "k_values, f1_values, and latency_values must have equal length"
        )
    if not np.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be finite and in [0, 1]")
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError("eps must be a finite positive number")
    if any(
        not isinstance(k, (int, np.integer))
        or isinstance(k, (bool, np.bool_))
        or int(k) <= 0
        for k in k_values
    ):
        raise ValueError("k_values must contain positive integers")
    if len(set(int(k) for k in k_values)) != len(k_values):
        raise ValueError("k_values must not contain duplicates")

    f1_arr = np.asarray(f1_values, dtype=float)
    l_arr = np.asarray(latency_values, dtype=float)
    if not np.all(np.isfinite(f1_arr)) or not np.all(np.isfinite(l_arr)):
        raise ValueError("F1 and latency values must all be finite")
    if np.any((f1_arr < 0.0) | (f1_arr > 1.0)):
        raise ValueError("F1 values must be in [0, 1]")
    if np.any(l_arr < 0.0):
        raise ValueError("latency values must be non-negative")

    f1_range = f1_arr.max() - f1_arr.min()
    latency_range = l_arr.max() - l_arr.min()
    f1_norm = (f1_arr - f1_arr.min()) / (f1_range + eps)

    if latency_range <= eps:
        score_mode = "f1_only"
        l_norm = np.zeros_like(l_arr)
    else:
        score_mode = "balanced_score"
        l_norm = (l_arr - l_arr.min()) / (latency_range + eps)
    scores = alpha * f1_norm - (1 - alpha) * l_norm

    return {
        "alpha": alpha,
        "score_mode": score_mode,
        "k_values": list(k_values),
        "f1_norm": f1_norm.tolist(),
        "l_norm": l_norm.tolist(),
        "scores": scores.tolist(),
        "k_star": int(k_values[int(np.argmax(scores))]),
        "best_score": float(np.max(scores)),
    }


def plot_figure5(
    per_k_results: list[dict],
    score_default: dict,
    score_sweep: dict,
    dataset_key: str,
    output_path: Path,
) -> None:
    k_vals = [r["k"] for r in per_k_results]
    f1_vals = [r["val_select_macro_f1"] for r in per_k_results]
    lat_vals = [r["latency_mean_ms"] for r in per_k_results]
    lat_std = [r["latency_std_ms"] for r in per_k_results]
    k_star = score_default["k_star"]

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(8, 6.5))

    ax_top.plot(
        k_vals, f1_vals, "o-", color="steelblue",
        label="val_select Macro-F1",
    )
    ax_top.set_xlabel("k (number of features)")
    ax_top.set_ylabel("val_select Macro-F1", color="steelblue")
    ax_top.tick_params(axis="y", labelcolor="steelblue")
    ax_top.set_xticks(k_vals)

    ax_top_r = ax_top.twinx()
    ax_top_r.errorbar(
        k_vals, lat_vals, yerr=lat_std, fmt="s--",
        color="darkorange", label="Latency (mean +/- std)",
    )
    ax_top_r.set_ylabel("Single-thread latency (ms)", color="darkorange")
    ax_top_r.tick_params(axis="y", labelcolor="darkorange")

    ax_top.axvline(
        k_star, color="red", linestyle=":", alpha=0.7,
        label=f"k* = {k_star}",
    )
    ax_top.set_title(f"Top-k Selection ({dataset_key}): F1 vs Latency")
    ax_top.legend(loc="lower right", fontsize=8)
    ax_top.grid(alpha=0.3)

    for alpha_key, score_data in score_sweep.items():
        alpha_val = float(alpha_key.replace("alpha_", ""))
        ax_bot.plot(
            score_data["k_values"], score_data["scores"],
            "o-", label=f"alpha = {alpha_val}",
        )
    ax_bot.axvline(
        k_star, color="red", linestyle=":", alpha=0.7,
        label=f"k* = {k_star} (alpha={ALPHA_DEFAULT})",
    )
    ax_bot.set_xlabel("k (number of features)")
    ax_bot.set_ylabel("Score(k)")
    ax_bot.set_xticks(k_vals)
    ax_bot.set_title(f"Score(k) Sensitivity (alpha in {ALPHA_SWEEP})")
    ax_bot.legend(fontsize=8)
    ax_bot.grid(alpha=0.3)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_topk_selection(
    dataset_key: str = "main",
    output_dir: Path | None = None,
    artifact_suffix: str = "_v2",
) -> dict:
    if artifact_suffix and not artifact_suffix.startswith("_"):
        raise ValueError("artifact_suffix must be empty or start with '_'")
    output_dir = output_dir or config.OUTPUT_TABLE_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[topk] Top-k selection for {dataset_key}")
    print("=" * 60)

    train_df = pd.read_csv(config.SPLIT_DIR / f"{dataset_key}_train.csv")
    val_df = pd.read_csv(
        config.SPLIT_DIR / f"{dataset_key}_val_select.csv"
    )
    X_train_full = train_df.drop(columns=[config.LABEL_COL])
    y_train = train_df[config.LABEL_COL]
    X_val_full = val_df.drop(columns=[config.LABEL_COL])
    y_val = val_df[config.LABEL_COL]

    ranked_features = load_shap_ranking(
        dataset_key, artifact_suffix=artifact_suffix, output_dir=output_dir,
    )
    r_star = len(ranked_features)
    print(f"r* = {r_star}, SHAP ranked features: {ranked_features}")

    k_eff = [k for k in K_CANDIDATES if k <= r_star]
    if r_star not in k_eff:
        k_eff = sorted(set(k_eff + [r_star]))
    print(f"K_eff (K intersect k<=r*): {k_eff}")

    base_params = load_preliminary_best_params(
        dataset_key, artifact_suffix=artifact_suffix, output_dir=output_dir,
    )
    print(f"Using preliminary best_params (fixed): {base_params}")

    per_k_results = []
    for k in k_eff:
        print(f"\n  k={k}: training...")
        topk_features = ranked_features[:k]
        X_tr = X_train_full[topk_features]
        X_va = X_val_full[topk_features]

        t0 = time.perf_counter()
        model = train_topk_lgbm(X_tr, y_train, base_params)
        t1 = time.perf_counter()

        eval_result = evaluate_topk(model, X_va, y_val)

        model_path = (
            config.MODEL_DIR
            / f"topk_lgbm_{dataset_key}_k{k}{artifact_suffix}.joblib"
        )
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, model_path)

        result = {
            "k": k,
            "features": topk_features,
            "training_time_sec": round(t1 - t0, 2),
            "model_path": str(model_path),
            **eval_result,
        }
        per_k_results.append(result)
        print(
            f"    val_F1={eval_result['val_select_macro_f1']:.4f}, "
            f"latency={eval_result['latency_mean_ms']:.3f}+/-"
            f"{eval_result['latency_std_ms']:.3f} ms"
        )

    k_values = [r["k"] for r in per_k_results]
    f1_values = [r["val_select_macro_f1"] for r in per_k_results]
    latency_values = [r["latency_mean_ms"] for r in per_k_results]

    score_default = compute_score_curve(
        k_values, f1_values, latency_values, alpha=ALPHA_DEFAULT,
    )
    print(f"\nScore(k) at alpha={ALPHA_DEFAULT}:")
    for k, s in zip(score_default["k_values"], score_default["scores"]):
        marker = " <- k*" if k == score_default["k_star"] else ""
        print(f"  k={k}: {s:.4f}{marker}")
    print(f"score_mode: {score_default['score_mode']}")
    print(f"k* = {score_default['k_star']}")

    score_sweep = {}
    for alpha in ALPHA_SWEEP:
        sc = compute_score_curve(
            k_values, f1_values, latency_values, alpha=alpha,
        )
        score_sweep[f"alpha_{alpha}"] = sc

    f1n = dict(zip(score_default["k_values"], score_default["f1_norm"]))
    ln = dict(zip(score_default["k_values"], score_default["l_norm"]))
    sd = dict(zip(score_default["k_values"], score_default["scores"]))

    table3_rows = []
    for r in per_k_results:
        k = r["k"]
        table3_rows.append({
            "k": k,
            "val_select_macro_f1": r["val_select_macro_f1"],
            "latency_mean_ms": r["latency_mean_ms"],
            "latency_std_ms": r["latency_std_ms"],
            "F1_norm": f1n[k],
            "L_norm": ln[k],
            f"Score_alpha_{ALPHA_DEFAULT}": sd[k],
            "Selected": (k == score_default["k_star"]),
        })

    table3_df = pd.DataFrame(table3_rows)
    table3_path = (
        output_dir / f"{dataset_key}_topk_selection_table3{artifact_suffix}.csv"
    )
    table3_df.to_csv(table3_path, index=False, float_format="%.6f")
    print(f"\nSaved Table 3: {table3_path}")

    full_result = {
        "dataset_key": dataset_key,
        "r_star": r_star,
        "k_candidates_full": K_CANDIDATES,
        "k_effective": k_eff,
        "ranked_features": ranked_features,
        "base_params": base_params,
        "per_k_results": per_k_results,
        "score_default": score_default,
        "score_sweep": score_sweep,
        "k_star": score_default["k_star"],
        "score_mode": score_default["score_mode"],
        "selected_features_at_k_star":
            ranked_features[:score_default["k_star"]],
    }
    if artifact_suffix == "_v2":
        full_result["protocol_revision"] = 2
    full_path = (
        output_dir / f"{dataset_key}_topk_selection_full{artifact_suffix}.json"
    )
    with full_path.open("w") as f:
        json.dump(full_result, f, indent=2)
    print(f"Saved full result: {full_path}")

    fig5_path = (
        config.OUTPUT_FIGURE_DIR
        / f"figure5_topk_selection_{dataset_key}{artifact_suffix}.png"
    )
    plot_figure5(
        per_k_results, score_default, score_sweep,
        dataset_key, fig5_path,
    )
    print(f"Saved Figure 5: {fig5_path}")

    print("\n[topk] Done.")
    return full_result


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", default="main", choices=["main", "aux", "edge"],
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    run_topk_selection(args.dataset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
