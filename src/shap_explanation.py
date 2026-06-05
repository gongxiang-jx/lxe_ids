"""SHAP global + local explanation for LXE-IDS v3.1.

Day 12 of the v3.1 pipeline.
- Global: Final LightGBM on test subset, bar + beeswarm (Figure 3).
- Local: representative TP/TN/FP/FN waterfall plots.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

sys.path.insert(0, str(Path(__file__).resolve().parent))
from final_model import load_top_k_star_features

DEFAULT_TEST_SUBSET_SIZE = 5000
DEFAULT_RANDOM_STATE = 42


def stratified_test_subset(
    test_df: pd.DataFrame,
    n_samples: int = DEFAULT_TEST_SUBSET_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> pd.DataFrame:
    if n_samples >= len(test_df):
        return test_df.copy()
    return (
        test_df
        .groupby("label", group_keys=False)
        .apply(
            lambda g: g.sample(
                n=int(round(n_samples * len(g) / len(test_df))),
                random_state=random_state,
            )
        )
        .reset_index(drop=True)
    )


def compute_shap_values(
    model,
    X: pd.DataFrame,
) -> tuple[np.ndarray, object]:
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    if isinstance(shap_values, list):
        shap_arr = (
            shap_values[1] if len(shap_values) == 2 else shap_values[0]
        )
    elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        shap_arr = shap_values[..., 1]
    else:
        shap_arr = shap_values

    return shap_arr, explainer


def plot_global_shap(
    X: pd.DataFrame,
    shap_arr: np.ndarray,
    output_path: Path,
    title: str = "SHAP Global Explanation",
) -> None:
    fig, (ax_bar, ax_swarm) = plt.subplots(1, 2, figsize=(13, 6))

    plt.sca(ax_bar)
    shap.summary_plot(
        shap_arr, X, plot_type="bar", show=False,
        max_display=len(X.columns),
    )
    ax_bar.set_title(f"{title} — Mean(|SHAP|)")

    plt.sca(ax_swarm)
    shap.summary_plot(
        shap_arr, X, plot_type="dot", show=False,
        max_display=len(X.columns),
    )
    ax_swarm.set_title(f"{title} — Beeswarm")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def select_representative_samples(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    y_arr = y_test.values
    results = {}

    mask_tp = (y_arr == 1) & (pred == 1)
    if mask_tp.sum() > 0:
        idx = np.where(mask_tp)[0]
        best = idx[np.argmax(proba[idx])]
        results["TP"] = {
            "row_index": int(best), "label": int(y_arr[best]),
            "pred": int(pred[best]), "proba": float(proba[best]),
        }

    mask_tn = (y_arr == 0) & (pred == 0)
    if mask_tn.sum() > 0:
        idx = np.where(mask_tn)[0]
        best = idx[np.argmin(proba[idx])]
        results["TN"] = {
            "row_index": int(best), "label": int(y_arr[best]),
            "pred": int(pred[best]), "proba": float(proba[best]),
        }

    mask_fp = (y_arr == 0) & (pred == 1)
    if mask_fp.sum() > 0:
        idx = np.where(mask_fp)[0]
        best = idx[np.argmax(proba[idx])]
        results["FP"] = {
            "row_index": int(best), "label": int(y_arr[best]),
            "pred": int(pred[best]), "proba": float(proba[best]),
        }

    mask_fn = (y_arr == 1) & (pred == 0)
    if mask_fn.sum() > 0:
        idx = np.where(mask_fn)[0]
        best = idx[np.argmin(proba[idx])]
        results["FN"] = {
            "row_index": int(best), "label": int(y_arr[best]),
            "pred": int(pred[best]), "proba": float(proba[best]),
        }

    return results


def plot_local_shap(
    explainer,
    X_row: pd.DataFrame,
    case_label: str,
    proba: float,
    output_path: Path,
) -> dict:
    shap_values = explainer.shap_values(X_row)

    if isinstance(shap_values, list):
        sv = (
            shap_values[1] if len(shap_values) == 2
            else shap_values[0]
        )
        expected = explainer.expected_value
        base_value = float(
            expected[1] if (
                isinstance(expected, (list, np.ndarray))
                and len(np.atleast_1d(expected)) == 2
            ) else np.atleast_1d(expected)[0]
        )
    elif hasattr(shap_values, 'ndim') and shap_values.ndim == 3:
        sv = shap_values[..., 1]
        expected = explainer.expected_value
        base_value = float(
            expected[1] if (
                isinstance(expected, (list, np.ndarray))
                and len(np.atleast_1d(expected)) == 2
            ) else expected[0]
        )
    else:
        sv = shap_values
        base_value = float(np.atleast_1d(explainer.expected_value)[0])

    sv_row = sv[0]
    feature_names = list(X_row.columns)
    sorted_idx = np.argsort(-np.abs(sv_row))

    fig, ax = plt.subplots(figsize=(8, 5))
    y_pos = np.arange(len(feature_names))
    sorted_sv = sv_row[sorted_idx]
    sorted_names = [
        f"{feature_names[i]} = {X_row.iloc[0, i]}" for i in sorted_idx
    ]
    colors = ["red" if v > 0 else "blue" for v in sorted_sv]

    ax.barh(y_pos, sorted_sv, color=colors, alpha=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sorted_names)
    ax.invert_yaxis()
    ax.axvline(0, color="black", linewidth=0.5)
    ax.set_xlabel("SHAP value (contribution to log-odds)")
    ax.set_title(
        f"Local Explanation: {case_label}\n"
        f"Predicted attack probability = {proba:.4f}, "
        f"base value = {base_value:.4f}"
    )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    top3 = []
    for k in range(min(3, len(sorted_idx))):
        idx = sorted_idx[k]
        top3.append({
            "feature": feature_names[idx],
            "value": (
                float(X_row.iloc[0, idx])
                if pd.api.types.is_numeric_dtype(X_row.iloc[:, idx])
                else str(X_row.iloc[0, idx])
            ),
            "shap_contribution": float(sv_row[idx]),
        })

    return {"base_value": base_value, "top3_contributions": top3}


def run_shap_explanation(
    dataset_key: str = "main",
    test_subset_size: int = DEFAULT_TEST_SUBSET_SIZE,
    output_dir: Path | None = None,
) -> dict:
    output_dir = output_dir or config.OUTPUT_TABLE_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[Day 12] SHAP Explanation: {dataset_key}")
    print("=" * 60)

    model_path = config.MODEL_DIR / f"final_lgbm_{dataset_key}.joblib"
    final_model = joblib.load(model_path)
    print(f"Loaded Final LightGBM: {model_path}")

    k_star, top_features = load_top_k_star_features(dataset_key)
    test_df = pd.read_csv(
        config.SPLIT_DIR / f"{dataset_key}_test.csv"
    )
    print(f"Test: {len(test_df)} samples, k*={k_star}")

    print(
        f"\nGlobal explanation: stratified subsample "
        f"of {test_subset_size}..."
    )
    subset_df = stratified_test_subset(test_df, test_subset_size)
    X_subset = subset_df[top_features]
    print(f"  Subset: {len(X_subset)} samples")

    print(f"  Computing SHAP (TreeExplainer)...")
    shap_arr, explainer = compute_shap_values(final_model, X_subset)
    print(f"  SHAP shape: {shap_arr.shape}")

    mean_abs = np.mean(np.abs(shap_arr), axis=0)
    global_summary = pd.Series(
        mean_abs, index=top_features
    ).sort_values(ascending=False)

    global_json = {
        "dataset_key": dataset_key,
        "model": "final_lgbm",
        "data_source": "test_subset",
        "n_samples": len(X_subset),
        "feature_columns": top_features,
        "mean_abs_shap": global_summary.to_dict(),
        "ranked_features": global_summary.index.tolist(),
    }
    p1 = output_dir / f"{dataset_key}_shap_global_explanation.json"
    with p1.open("w") as f:
        json.dump(global_json, f, indent=2)
    print(f"  Saved: {p1}")

    fig3_path = (
        config.OUTPUT_FIGURE_DIR
        / f"figure3_shap_global_{dataset_key}.png"
    )
    plot_global_shap(
        X_subset, shap_arr, fig3_path,
        title=f"Final LightGBM ({dataset_key}, k*={k_star})",
    )
    print(f"  Saved Figure 3: {fig3_path}")

    # Local
    print(f"\nLocal explanation: selecting TP/TN/FP/FN...")
    X_test_full = test_df[top_features]
    y_test = test_df["label"]
    cases = select_representative_samples(
        final_model, X_test_full, y_test,
    )
    print(f"  Found cases: {list(cases.keys())}")

    local_results = {}
    for case_label, info in cases.items():
        idx = info["row_index"]
        X_row = X_test_full.iloc[[idx]]
        out = (
            config.OUTPUT_FIGURE_DIR
            / f"shap_local_{dataset_key}_{case_label.lower()}.png"
        )
        ls = plot_local_shap(
            explainer, X_row, case_label, info["proba"], out,
        )
        local_results[case_label] = {**info, **ls, "figure_path": str(out)}
        print(
            f"  {case_label}: proba={info['proba']:.4f}, "
            f"top: {[c['feature'] for c in ls['top3_contributions']]}"
        )
        print(f"    Saved: {out}")

    local_json = {
        "dataset_key": dataset_key,
        "n_test": len(test_df),
        "cases": local_results,
    }
    p2 = output_dir / f"{dataset_key}_shap_local_explanation.json"
    with p2.open("w") as f:
        json.dump(local_json, f, indent=2, default=str)
    print(f"\n  Saved: {p2}")

    # Compare with Day 8 preliminary ranking
    try:
        from scipy.stats import spearmanr

        prelim_path = (
            config.OUTPUT_TABLE_DIR / f"{dataset_key}_shap_ranking.json"
        )
        prelim = json.loads(prelim_path.read_text())
        prelim_rank = {
            f: i + 1 for i, f in enumerate(prelim["ranked_features"])
        }
        final_rank = {
            f: i + 1
            for i, f in enumerate(global_summary.index)
        }
        common = sorted(set(prelim_rank) & set(final_rank))
        if len(common) >= 2:
            r_prelim = [prelim_rank[f] for f in common]
            r_final = [final_rank[f] for f in common]
            rho, _ = spearmanr(r_prelim, r_final)
            print(
                f"\n  Spearman rho (Final-vs-Preliminary): {rho:.4f}"
            )
            global_json["spearman_rho_vs_preliminary"] = float(rho)
            with p1.open("w") as f:
                json.dump(global_json, f, indent=2)
    except Exception as e:
        print(f"  (Could not compare rankings: {e})")

    print("\n[Day 12] Done.")
    return {"global": global_json, "local": local_json}


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", default="main", choices=["main", "aux", "edge"],
    )
    parser.add_argument(
        "--subset-size", type=int, default=DEFAULT_TEST_SUBSET_SIZE,
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    run_shap_explanation(args.dataset, test_subset_size=args.subset_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
