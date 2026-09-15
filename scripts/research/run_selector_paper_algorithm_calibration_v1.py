"""Select and fit ordinary calibrators from the frozen final-model artifact."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from calibration import (  # noqa: E402
    compute_ece,
    fit_final_calibrator,
    plot_reliability_diagram,
    select_calibration_method,
)


OUTPUT_DIR = ROOT / "outputs" / "research" / "selector_paper_algorithm_downstream_v1_20260827"
FINAL = OUTPUT_DIR / "final_evaluation_v1_20260827.json"
FINAL_VERIFICATION = OUTPUT_DIR / "final_evaluation_v1_20260827_verification.json"
RESULT = OUTPUT_DIR / "calibration_v1_20260827.json"
DATASETS = ("main", "aux", "edge")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")


def run_dataset(dataset: str, final: dict[str, Any]) -> dict[str, Any]:
    result = final["datasets"][dataset]
    features = list(result["selected_features"])
    model = joblib.load(ROOT / result["model_path"])
    model_hash = sha256(ROOT / result["model_path"])

    val_path = ROOT / "data" / "splits" / f"{dataset}_val_calib.csv"
    test_path = ROOT / "data" / "splits" / f"{dataset}_test.csv"
    val = pd.read_csv(val_path, low_memory=False)
    raw_calib = np.asarray(model.predict_proba(val[features])[:, 1], dtype=float)
    y_calib = val["label"].to_numpy(dtype=np.int8)
    selection = select_calibration_method(raw_calib, y_calib, n_folds=3)
    method = str(selection["selected_method"])
    calibrator = fit_final_calibrator(method, raw_calib, y_calib)

    # The test partition is opened only after method selection and calibrator
    # fitting are complete.
    test = pd.read_csv(test_path, low_memory=False)
    raw_test = np.asarray(model.predict_proba(test[features])[:, 1], dtype=float)
    y_test = test["label"].to_numpy(dtype=np.int8)
    calibrated_test = np.asarray(calibrator.predict_proba(raw_test), dtype=float)

    cal_dir = OUTPUT_DIR / "calibrators"
    cal_dir.mkdir(parents=True, exist_ok=True)
    calibrator_path = cal_dir / f"calibrator_{dataset}_{method}_paper_algorithm_v1_20260827.joblib"
    if calibrator_path.exists():
        raise FileExistsError(calibrator_path)
    joblib.dump(calibrator, calibrator_path)
    figure_dir = OUTPUT_DIR / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    figure_png = figure_dir / f"reliability_{dataset}_paper_algorithm_v1_20260827.png"
    figure_pdf = figure_dir / f"reliability_{dataset}_paper_algorithm_v1_20260827.pdf"
    plot_reliability_diagram(
        y_test,
        raw_test,
        calibrated_test,
        compute_ece(y_test, raw_test),
        compute_ece(y_test, calibrated_test),
        method,
        figure_png,
    )
    plot_reliability_diagram(
        y_test,
        raw_test,
        calibrated_test,
        compute_ece(y_test, raw_test),
        compute_ece(y_test, calibrated_test),
        method,
        figure_pdf,
    )
    return {
        "dataset_key": dataset,
        "selected_route": result["selected_route"],
        "k_star": int(result["k_star"]),
        "selected_features": features,
        "model_path": result["model_path"],
        "model_sha256": model_hash,
        "method": method,
        "selection": selection,
        "test_metrics": {
            "ece_before": float(compute_ece(y_test, raw_test)),
            "ece_after": float(compute_ece(y_test, calibrated_test)),
            "ece_improvement": float(compute_ece(y_test, raw_test) - compute_ece(y_test, calibrated_test)),
            "brier_before": float(brier_score_loss(y_test, raw_test)),
            "brier_after": float(brier_score_loss(y_test, calibrated_test)),
            "brier_improvement": float(brier_score_loss(y_test, raw_test) - brier_score_loss(y_test, calibrated_test)),
            "n_test_samples": int(len(y_test)),
        },
        "val_calib_size": int(len(y_calib)),
        "calibrator_path": relative(calibrator_path),
        "calibrator_sha256": sha256(calibrator_path),
        "figure_png_path": relative(figure_png),
        "figure_pdf_expected_path": relative(figure_pdf),
        "input_hashes": {
            relative(val_path): sha256(val_path),
            relative(test_path): sha256(test_path),
        },
        "test_used_for_method_selection_or_fitting": False,
        "evidence_status": "recorded_calibration_transfer",
    }


def run() -> None:
    if RESULT.exists():
        raise FileExistsError(RESULT)
    final = json.loads(FINAL.read_text(encoding="utf-8"))
    verification = json.loads(FINAL_VERIFICATION.read_text(encoding="utf-8"))
    if verification.get("status") != "verified":
        raise ValueError("final evaluation is not independently verified")
    results = {dataset: run_dataset(dataset, final) for dataset in DATASETS}
    payload = {
        "schema_version": "selector_paper_algorithm_calibration_v1",
        "final_evaluation_sha256": sha256(FINAL),
        "final_verification_sha256": sha256(FINAL_VERIFICATION),
        "runner_path": relative(Path(__file__).resolve()),
        "runner_sha256": sha256(Path(__file__).resolve()),
        "datasets": results,
        "test_used_for_method_selection_or_fitting": False,
        "evidence_status": "recorded_calibration_transfer",
        "status": "complete",
    }
    RESULT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({
        dataset: {
            "method": value["method"],
            "ece_before": value["test_metrics"]["ece_before"],
            "ece_after": value["test_metrics"]["ece_after"],
            "brier_before": value["test_metrics"]["brier_before"],
            "brier_after": value["test_metrics"]["brier_after"],
        }
        for dataset, value in results.items()
    }, indent=2), flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if not args.execute:
        print("Refusing to run without --execute")
        return 2
    run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
