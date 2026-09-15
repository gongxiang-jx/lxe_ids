"""LXE-IDS 检测器的概率校准与部署先验修正。

在 ``val_calib`` 内通过三折 OOF-ECE 比较 Platt 与等距回归，再用完整
``val_calib`` 重拟合获胜方法。测试集只用于最终 ECE/Brier 评估，不参与
校准方法选择、拟合或目标先验估计。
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
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

sys.path.insert(0, str(Path(__file__).resolve().parent))
from final_model import load_top_k_star_features
from artifact_validation import validate_model_feature_contract

N_ECE_BINS = 10
ECE_STRATEGY = "uniform"


def compute_ece(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = N_ECE_BINS,
    strategy: str = ECE_STRATEGY,
) -> float:
    y_true_raw = np.asarray(y_true)
    y_proba = np.asarray(y_proba, dtype=float)
    if y_true_raw.ndim != 1 or y_proba.ndim != 1:
        raise ValueError("y_true and y_proba must be one-dimensional")
    if len(y_true_raw) == 0 or len(y_true_raw) != len(y_proba):
        raise ValueError("y_true and y_proba must have the same non-zero length")
    if (
        not isinstance(n_bins, (int, np.integer))
        or isinstance(n_bins, (bool, np.bool_))
        or n_bins < 1
    ):
        raise ValueError("n_bins must be a positive integer")
    try:
        y_true_float = y_true_raw.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("y_true must contain only binary labels 0 and 1") from exc
    if not np.all(np.isfinite(y_true_float)) or not np.all(
        np.isin(y_true_float, [0.0, 1.0])
    ):
        raise ValueError("y_true must contain only binary labels 0 and 1")
    if not np.all(np.isfinite(y_proba)):
        raise ValueError("y_proba must contain only finite values")
    if np.any((y_proba < 0.0) | (y_proba > 1.0)):
        raise ValueError("y_proba must be in [0, 1]")
    y_true = y_true_float.astype(int)

    if strategy == "uniform":
        bin_edges = np.linspace(0, 1, n_bins + 1)
    elif strategy == "quantile":
        bin_edges = np.quantile(y_proba, np.linspace(0, 1, n_bins + 1))
        bin_edges[0] = 0.0
        bin_edges[-1] = 1.0
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    bin_indices = np.digitize(y_proba, bin_edges[1:-1])
    n = len(y_true)
    ece = 0.0
    for b in range(n_bins):
        mask = bin_indices == b
        if mask.sum() == 0:
            continue
        bin_acc = float(np.mean(y_true[mask]))
        bin_conf = float(np.mean(y_proba[mask]))
        ece += (mask.sum() / n) * abs(bin_acc - bin_conf)
    return float(ece)


class PlattCalibrator:
    def __init__(self):
        self.lr = LogisticRegression()

    def fit(self, proba: np.ndarray, y: np.ndarray):
        p = np.asarray(proba, dtype=float).reshape(-1, 1)
        self.lr.fit(p, y)
        return self

    def predict_proba(self, proba: np.ndarray) -> np.ndarray:
        p = np.asarray(proba, dtype=float).reshape(-1, 1)
        return self.lr.predict_proba(p)[:, 1]


class IsotonicCalibrator:
    def __init__(self):
        self.iso = IsotonicRegression(
            out_of_bounds="clip", y_min=0.0, y_max=1.0,
        )

    def fit(self, proba: np.ndarray, y: np.ndarray):
        p = np.asarray(proba, dtype=float)
        self.iso.fit(p, y)
        return self

    def predict_proba(self, proba: np.ndarray) -> np.ndarray:
        p = np.asarray(proba, dtype=float)
        return self.iso.transform(p)


def make_calibrator(method: str):
    if method == "platt":
        return PlattCalibrator()
    if method == "isotonic":
        return IsotonicCalibrator()
    raise ValueError(f"Unknown method: {method}")


def select_calibration_method(
    raw_proba: np.ndarray,
    y_calib: np.ndarray,
    n_folds: int | None = None,
    methods: list[str] | None = None,
) -> dict:
    n_folds = n_folds or config.CALIBRATION_INTERNAL_FOLDS
    methods = methods or config.CALIBRATION_CANDIDATES

    raw_proba = np.asarray(raw_proba, dtype=float)
    y_calib = np.asarray(y_calib, dtype=int)

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

    oof_results = {}
    for method in methods:
        oof_proba = np.full_like(raw_proba, fill_value=np.nan, dtype=float)
        for tr_idx, va_idx in skf.split(raw_proba, y_calib):
            cal = make_calibrator(method)
            cal.fit(raw_proba[tr_idx], y_calib[tr_idx])
            oof_proba[va_idx] = cal.predict_proba(raw_proba[va_idx])

        ece = compute_ece(y_calib, oof_proba)
        brier = float(brier_score_loss(y_calib, oof_proba))
        oof_results[method] = {
            "oof_ece": ece,
            "oof_brier": brier,
            "n_folds": n_folds,
        }

    selected = min(oof_results, key=lambda m: oof_results[m]["oof_ece"])

    return {
        "selected_method": selected,
        "oof_results": oof_results,
        "n_folds": n_folds,
    }


def fit_final_calibrator(
    method: str,
    raw_proba: np.ndarray,
    y_calib: np.ndarray,
):
    cal = make_calibrator(method)
    cal.fit(np.asarray(raw_proba), np.asarray(y_calib))
    return cal


def prior_correct_binary(
    proba: np.ndarray,
    pi_source: float,
    pi_target: float,
    eps: float = 1e-6,
) -> np.ndarray:
    """对二分类攻击概率执行贝叶斯先验偏移修正。"""
    if not np.isfinite(eps) or not 0.0 < eps < 0.5:
        raise ValueError("eps must be finite and in (0, 0.5)")
    p_raw = np.asarray(proba, dtype=float)
    if p_raw.ndim != 1 or len(p_raw) == 0:
        raise ValueError("proba must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(p_raw)) or np.any(
        (p_raw < 0.0) | (p_raw > 1.0)
    ):
        raise ValueError("proba must contain finite values in [0, 1]")
    if not np.isfinite(pi_source) or not 0.0 < pi_source < 1.0:
        raise ValueError("pi_source must be finite and in (0, 1)")
    if not np.isfinite(pi_target) or not 0.0 < pi_target < 1.0:
        raise ValueError("pi_target must be finite and in (0, 1)")
    p = np.clip(p_raw, eps, 1.0 - eps)
    pi_s = float(np.clip(pi_source, eps, 1.0 - eps))
    pi_t = float(np.clip(pi_target, eps, 1.0 - eps))
    odds = p / (1.0 - p)
    odds *= (pi_t / (1.0 - pi_t)) / (pi_s / (1.0 - pi_s))
    return odds / (1.0 + odds)


def em_prior_estimation(
    scores: np.ndarray,
    pi_s: float,
    pi_init: float | None = None,
    max_iter: int = 1000,
    tol: float = 1e-8,
    eps: float = 1e-8,
) -> dict:
    """使用 EM/MLLS 从无标签目标分数估计攻击先验。

    ``scores`` 为源域后验概率，``pi_s`` 为已知源域攻击先验。该方法只在
    标签偏移假设下使用目标域分数，不读取目标标签。
    """
    if not isinstance(max_iter, int) or isinstance(max_iter, bool) or max_iter < 1:
        raise ValueError("max_iter 必须是正整数")
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("tol 必须是有限正数")
    if not np.isfinite(eps) or not (0.0 < eps < 0.5):
        raise ValueError("eps 必须位于 (0, 0.5)")

    eta = np.asarray(scores, dtype=float)
    if eta.ndim != 1 or len(eta) < 2:
        raise ValueError("scores 必须是一维且至少包含两个样本")
    if not np.all(np.isfinite(eta)):
        raise ValueError("scores 包含 NaN 或无穷值")
    if np.any((eta < 0.0) | (eta > 1.0)):
        raise ValueError("scores 必须位于 [0, 1]")
    if not np.isfinite(pi_s):
        raise ValueError("pi_s 必须是有限数值")
    if not (eps < pi_s < 1.0 - eps):
        raise ValueError(f"pi_s 必须位于 ({eps}, {1.0 - eps})")
    if pi_init is not None:
        if not np.isfinite(pi_init) or not (eps < pi_init < 1.0 - eps):
            raise ValueError(f"pi_init 必须位于 ({eps}, {1.0 - eps})")

    eta = np.clip(eta, eps, 1.0 - eps)
    pi_s = float(np.clip(pi_s, eps, 1.0 - eps))
    pi = pi_s if pi_init is None else float(pi_init)
    history = [pi]
    log_likelihood = []
    converged = False

    for iteration in range(max_iter):
        # E 步：根据当前目标先验更新每个样本的后验成员概率。
        weight_attack = pi / pi_s
        weight_normal = (1.0 - pi) / (1.0 - pi_s)
        numerator = eta * weight_attack
        denominator = numerator + (1.0 - eta) * weight_normal
        posterior = numerator / denominator

        # M 步：以后验成员概率的均值更新目标先验。
        pi_new = float(np.clip(np.mean(posterior), eps, 1.0 - eps))
        history.append(pi_new)
        log_likelihood.append(float(np.sum(np.log(denominator))))
        if abs(pi_new - pi) < tol:
            pi = pi_new
            converged = True
            break
        pi = pi_new

    return {
        "estimated_prior": round(pi, 6),
        "n_iterations": iteration + 1,
        "converged": converged,
        "history": [round(value, 6) for value in history],
        "log_likelihood": [round(value, 6) for value in log_likelihood],
    }


def select_calibration_shift_aware(
    raw_proba: np.ndarray,
    y_calib: np.ndarray,
    pi_calib: float,
    pi_monitor: float,
    prior_shift_threshold: float = 0.10,
    pi_deploy_est: float | None = None,
    n_folds: int | None = None,
) -> dict:
    """在不访问测试标签的前提下选择带先验偏移保护的校准方案。

    当部署先验估计与校准集先验之差超过阈值时推荐使用原始分数；否则使用
    OOF-ECE 在 Platt 与等距回归之间选择的校准器。
    """
    selection = select_calibration_method(
        raw_proba, y_calib, n_folds=n_folds,
    )
    pi_ref = pi_deploy_est if pi_deploy_est is not None else pi_monitor
    shift_pp = abs(float(pi_ref) - float(pi_calib))
    if shift_pp > prior_shift_threshold:
        return {
            **selection,
            "deploy_method": "raw",
            "prior_shift_pp": shift_pp,
            "prior_shift_threshold": prior_shift_threshold,
            "rationale": (
                "Monitored attack prior differs from val_calib by more than "
                f"{prior_shift_threshold:.0%}; skip post-hoc calibration."
            ),
        }
    return {
        **selection,
        "deploy_method": selection["selected_method"],
        "prior_shift_pp": shift_pp,
        "prior_shift_threshold": prior_shift_threshold,
        "rationale": "Prior shift within threshold; use OOF-selected calibrator.",
    }


def _reliability_bin_stats(
    y_true: np.ndarray,
    proba: np.ndarray,
    n_bins: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-bin (mean_pred, frac_pos, count) using the SAME uniform bins as
    ``compute_ece`` so the diagram, the count histogram, and the reported ECE
    are mutually consistent. Empty bins are skipped for the curve."""
    y_true = np.asarray(y_true, dtype=int)
    proba = np.asarray(proba, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ids = np.digitize(proba, edges[1:-1])
    mean_pred, frac_pos, counts = [], [], []
    for b in range(n_bins):
        mask = ids == b
        c = int(mask.sum())
        if c == 0:
            continue
        mean_pred.append(float(proba[mask].mean()))
        frac_pos.append(float(y_true[mask].mean()))
        counts.append(c)
    return np.array(mean_pred), np.array(frac_pos), np.array(counts)


def _marker_sizes(counts: np.ndarray, smin: float = 22.0,
                  smax: float = 190.0) -> np.ndarray:
    """Map bin counts to marker areas via sqrt scaling so densely populated
    bins read as large markers and sparse (noisy) bins as small markers."""
    if counts.size == 0:
        return counts
    s = np.sqrt(counts.astype(float))
    if s.max() <= s.min():
        return np.full_like(s, (smin + smax) / 2.0)
    s = (s - s.min()) / (s.max() - s.min())
    return smin + s * (smax - smin)


def plot_reliability_diagram(
    y_true: np.ndarray,
    raw_proba: np.ndarray,
    calibrated_proba: np.ndarray,
    ece_before: float,
    ece_after: float,
    method: str,
    output_path: Path,
    n_bins: int = N_ECE_BINS,
) -> None:
    """Reliability diagram augmented with a per-bin sample-count histogram.

    On near-separable benchmarks the predictions concentrate near 0 and 1, so
    the mid-range probability bins hold very few samples and their fraction-of-
    positives estimate is high-variance. Encoding bin population both as marker
    size (top panel) and as an explicit count histogram (bottom panel) makes
    clear that any wiggle around the diagonal in sparse bins is sampling noise,
    not systematic miscalibration; ECE is sample-count weighted and therefore
    dominated by the densely populated extreme bins.
    """
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2.0
    width = edges[1] - edges[0]

    mp_b, fp_b, cnt_b = _reliability_bin_stats(y_true, raw_proba, n_bins)
    mp_a, fp_a, cnt_a = _reliability_bin_stats(y_true, calibrated_proba, n_bins)

    counts_before_all = np.histogram(raw_proba, bins=edges)[0]
    counts_after_all = np.histogram(calibrated_proba, bins=edges)[0]

    fig, (ax, axh) = plt.subplots(
        2, 1, figsize=(6, 6.3), sharex=True,
        gridspec_kw={"height_ratios": [3.0, 1.0], "hspace": 0.08},
    )

    ax.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated", alpha=0.7)

    ax.plot(mp_b, fp_b, "-", color="darkorange", linewidth=1.2, alpha=0.8,
            zorder=2)
    ax.scatter(mp_b, fp_b, s=_marker_sizes(cnt_b), color="darkorange",
               edgecolor="white", linewidth=0.5, zorder=3,
               label=f"Before calibration (ECE={ece_before:.4f})")

    ax.plot(mp_a, fp_a, "-", color="steelblue", linewidth=1.2, alpha=0.8,
            zorder=2)
    ax.scatter(mp_a, fp_a, s=_marker_sizes(cnt_a), color="steelblue",
               marker="s", edgecolor="white", linewidth=0.5, zorder=3,
               label=f"After {method} (ECE={ece_after:.4f})")

    ax.set_ylabel("Fraction of positives")
    ax.set_title(f"Reliability Diagram: {method.title()} Calibration")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.grid(alpha=0.3)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.02, 1.02)
    ax.text(0.98, 0.03, r"marker size $\propto$ samples in bin",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=7.5, style="italic", color="#555555")

    axh.bar(centers - width * 0.22, np.maximum(counts_before_all, 0),
            width=width * 0.40, color="darkorange", alpha=0.85,
            label="Before", edgecolor="white", linewidth=0.3)
    axh.bar(centers + width * 0.22, np.maximum(counts_after_all, 0),
            width=width * 0.40, color="steelblue", alpha=0.85,
            label="After", edgecolor="white", linewidth=0.3)
    axh.set_yscale("log")
    axh.set_ylim(bottom=0.5)
    axh.set_ylabel("Samples\nper bin")
    axh.set_xlabel("Mean predicted probability")
    axh.grid(axis="y", alpha=0.3, which="both")
    axh.legend(fontsize=7.5, loc="upper center", ncol=2, framealpha=0.9)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_calibration(
    dataset_key: str = "main",
    output_dir: Path | None = None,
    artifact_suffix: str = "_v2",
) -> dict:
    if artifact_suffix and not artifact_suffix.startswith("_"):
        raise ValueError("artifact_suffix must be empty or start with '_'")
    output_dir = output_dir or config.OUTPUT_TABLE_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[calibration] Probability Calibration: {dataset_key}")
    print("=" * 60)

    model_path = (
        config.MODEL_DIR / f"final_lgbm_{dataset_key}{artifact_suffix}.joblib"
    )
    final_model = joblib.load(model_path)
    print(f"Loaded Final LightGBM: {model_path}")

    k_star, top_features = load_top_k_star_features(
        dataset_key,
        validate_current=True,
        artifact_suffix=artifact_suffix,
        output_dir=output_dir,
    )
    validate_model_feature_contract(final_model, top_features)
    val_df = pd.read_csv(
        config.SPLIT_DIR / f"{dataset_key}_val_calib.csv"
    )
    test_df = pd.read_csv(config.SPLIT_DIR / f"{dataset_key}_test.csv")
    X_calib = val_df[top_features]
    y_calib = val_df["label"].values
    X_test = test_df[top_features]
    y_test = test_df["label"].values

    print(
        f"\nval_calib: {len(X_calib)} samples, "
        f"attack ratio {y_calib.mean():.4f}"
    )
    print(
        f"test:      {len(X_test)} samples, "
        f"attack ratio {y_test.mean():.4f}"
    )

    raw_calib = final_model.predict_proba(X_calib)[:, 1]
    raw_test = final_model.predict_proba(X_test)[:, 1]

    print(
        f"\n[Method Selection] Internal "
        f"{config.CALIBRATION_INTERNAL_FOLDS}-fold OOF-ECE on val_calib..."
    )
    selection = select_calibration_method(raw_calib, y_calib)
    print(
        f"  Platt    OOF-ECE: "
        f"{selection['oof_results']['platt']['oof_ece']:.6f}"
    )
    print(
        f"  Isotonic OOF-ECE: "
        f"{selection['oof_results']['isotonic']['oof_ece']:.6f}"
    )
    print(f"  Selected: {selection['selected_method']}")

    method = selection["selected_method"]
    print(
        f"\n[Calibrator Fit] Refitting {method} on full val_calib..."
    )
    calibrator = fit_final_calibrator(method, raw_calib, y_calib)

    calibrator_path = (
        config.MODEL_DIR
        / f"calibrator_{dataset_key}_{method}{artifact_suffix}.joblib"
    )
    joblib.dump(calibrator, calibrator_path)
    print(f"  Saved: {calibrator_path}")

    print(
        f"\n[Test Evaluation] (test used ONLY for ECE/Brier evaluation)"
    )

    ece_before = compute_ece(y_test, raw_test)
    brier_before = float(brier_score_loss(y_test, raw_test))

    calibrated_test = calibrator.predict_proba(raw_test)
    ece_after = compute_ece(y_test, calibrated_test)
    brier_after = float(brier_score_loss(y_test, calibrated_test))

    print(f"  ECE   before: {ece_before:.6f}")
    print(
        f"  ECE   after : {ece_after:.6f}  "
        f"(delta = {ece_before - ece_after:+.6f})"
    )
    print(f"  Brier before: {brier_before:.6f}")
    print(
        f"  Brier after : {brier_after:.6f}  "
        f"(delta = {brier_before - brier_after:+.6f})"
    )

    fig4_path = (
        config.OUTPUT_FIGURE_DIR
        / f"figure4_reliability_diagram_{dataset_key}{artifact_suffix}.png"
    )
    plot_reliability_diagram(
        y_test, raw_test, calibrated_test,
        ece_before, ece_after, method, fig4_path,
    )
    print(f"\n  Saved Figure 4: {fig4_path}")

    full_result = {
        "dataset_key": dataset_key,
        "k_star": k_star,
        "selected_features": top_features,
        "source_model_path": str(model_path),
        "method": method,
        "selection": selection,
        "test_metrics": {
            "ece_before": ece_before,
            "ece_after": ece_after,
            "ece_improvement": ece_before - ece_after,
            "brier_before": brier_before,
            "brier_after": brier_after,
            "brier_improvement": brier_before - brier_after,
            "n_test_samples": len(y_test),
            "n_bins": N_ECE_BINS,
            "ece_strategy": ECE_STRATEGY,
        },
        "val_calib_size": len(y_calib),
        "calibrator_path": str(calibrator_path),
        "test_used_for": (
            "ECE/Brier evaluation ONLY (not method selection or fitting)"
        ),
    }
    if artifact_suffix in {"_v2", "_v3"}:
        full_result["protocol_revision"] = 2 if artifact_suffix == "_v2" else 3
    full_path = (
        output_dir
        / f"{dataset_key}_calibration_evaluation{artifact_suffix}.json"
    )
    with full_path.open("w") as f:
        json.dump(full_result, f, indent=2)
    print(f"  Saved: {full_path}")

    panel_a_rows = []
    for m_name, m_data in selection["oof_results"].items():
        panel_a_rows.append({
            "Method": m_name,
            "OOF_ECE": m_data["oof_ece"],
            "OOF_Brier": m_data["oof_brier"],
            "Selected": (m_name == method),
            "Test_ECE_before": ece_before if m_name == method else None,
            "Test_ECE_after": ece_after if m_name == method else None,
            "Test_Brier_before": brier_before if m_name == method else None,
            "Test_Brier_after": brier_after if m_name == method else None,
        })
    panel_a_df = pd.DataFrame(panel_a_rows)
    panel_a_path = (
        output_dir
        / f"{dataset_key}_table6_panel_a_calibration{artifact_suffix}.csv"
    )
    panel_a_df.to_csv(panel_a_path, index=False, float_format="%.6f")
    print(f"  Saved Table 6 Panel A: {panel_a_path}")

    print("\n[calibration] Done.")
    return full_result


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", default="main", choices=["main", "aux", "edge"],
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    run_calibration(args.dataset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
