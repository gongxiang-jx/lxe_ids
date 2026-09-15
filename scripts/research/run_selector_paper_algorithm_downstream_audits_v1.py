"""Run paired comparisons, recurrence slices, and protocol-matched baselines."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, f1_score


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for path in (SRC, SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from evaluate import compute_detection_metrics  # noqa: E402
from model_input_recurrence_sensitivity_20260825 import (  # noqa: E402
    classification_summary,
    matched_vector_count,
    recurrence_mask,
    singleton_opposite_label_count,
)


OUTPUT_DIR = ROOT / "outputs" / "research" / "selector_paper_algorithm_downstream_v1_20260827"
FINAL = OUTPUT_DIR / "final_evaluation_v1_20260827.json"
FINAL_VERIFICATION = OUTPUT_DIR / "final_evaluation_v1_20260827_verification.json"
OLD_COMPARISON = ROOT / "outputs" / "revision" / "tables" / "protocol_matched_external_baselines_v3_20260825_predictions.csv"
JSON_OUT = OUTPUT_DIR / "downstream_audits_v1_20260827.json"
CSV_OUT = OUTPUT_DIR / "external_comparison_v1_20260827.csv"
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 20260827


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def metrics(y: np.ndarray, prediction: np.ndarray, score: np.ndarray | None = None) -> dict[str, Any]:
    if score is None:
        score = prediction.astype(float)
    result = compute_detection_metrics(y, prediction, score)
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    result.update({
        "fpr": float(fp / (fp + tn)) if fp + tn else 0.0,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    })
    return result


def mcnemar(reference: np.ndarray, comparator: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    reference_correct = reference == y
    comparator_correct = comparator == y
    reference_only = int(np.count_nonzero(reference_correct & ~comparator_correct))
    comparator_only = int(np.count_nonzero(~reference_correct & comparator_correct))
    discordant = reference_only + comparator_only
    p = float(binomtest(min(reference_only, comparator_only), n=discordant, p=0.5).pvalue) if discordant else 1.0
    return {
        "reference_correct_only": reference_only,
        "comparator_correct_only": comparator_only,
        "discordant_pairs": discordant,
        "exact_two_sided_p": p,
    }


def paired_bootstrap(y: np.ndarray, reference: np.ndarray, candidate: np.ndarray, seed: int) -> dict[str, Any]:
    cells = {}
    for label in (0, 1):
        mask = y == label
        encoded = 2 * reference[mask] + candidate[mask]
        cells[label] = np.bincount(encoded, minlength=4).astype(np.int64)
    rng = np.random.default_rng(seed)
    values = np.empty(BOOTSTRAP_DRAWS, dtype=float)
    for index in range(BOOTSTRAP_DRAWS):
        neg = rng.multinomial(int(cells[0].sum()), cells[0] / cells[0].sum())
        pos = rng.multinomial(int(cells[1].sum()), cells[1] / cells[1].sum())
        ref_tn, ref_fp = int(neg[0] + neg[1]), int(neg[2] + neg[3])
        cand_tn, cand_fp = int(neg[0] + neg[2]), int(neg[1] + neg[3])
        ref_fn, ref_tp = int(pos[0] + pos[1]), int(pos[2] + pos[3])
        cand_fn, cand_tp = int(pos[0] + pos[2]), int(pos[1] + pos[3])
        ref_macro = 0.5 * (
            (2 * ref_tn / (2 * ref_tn + ref_fp + ref_fn) if 2 * ref_tn + ref_fp + ref_fn else 0.0)
            + (2 * ref_tp / (2 * ref_tp + ref_fp + ref_fn) if 2 * ref_tp + ref_fp + ref_fn else 0.0)
        )
        cand_macro = 0.5 * (
            (2 * cand_tn / (2 * cand_tn + cand_fp + cand_fn) if 2 * cand_tn + cand_fp + cand_fn else 0.0)
            + (2 * cand_tp / (2 * cand_tp + cand_fp + cand_fn) if 2 * cand_tp + cand_fp + cand_fn else 0.0)
        )
        values[index] = cand_macro - ref_macro
    observed = float(f1_score(y, candidate, average="macro", zero_division=0) - f1_score(y, reference, average="macro", zero_division=0))
    return {
        "estimand": "candidate_minus_reference Macro-F1",
        "observed_difference": observed,
        "ci95_percentile": [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))],
        "draws": BOOTSTRAP_DRAWS,
        "seed": seed,
        "paired_outcome_cells_by_label": {str(label): cells[label].tolist() for label in (0, 1)},
    }


def paired_main(final: dict[str, Any]) -> dict[str, Any]:
    result = final["datasets"]["main"]
    test_path = ROOT / "data" / "splits" / "main_test.csv"
    full_path = ROOT / "outputs" / "models" / "baseline_main_lightgbm_full_v2.joblib"
    test = pd.read_csv(test_path, low_memory=False)
    compact = joblib.load(ROOT / result["model_path"])
    full = joblib.load(full_path)
    y = test["label"].to_numpy(dtype=np.int8)
    compact_features = list(result["selected_features"])
    full_features = list(getattr(full, "feature_name_", [])) or [column for column in test.columns if column != "label"]
    compact_score = compact.predict_proba(test[compact_features])[:, 1]
    full_score = full.predict_proba(test[full_features])[:, 1]
    compact_prediction = (compact_score >= 0.5).astype(np.int8)
    full_prediction = (full_score >= 0.5).astype(np.int8)
    return {
        "reference": "LXE-IDS final paper-algorithm route",
        "comparator": "full-input LightGBM",
        "reference_metrics": metrics(y, compact_prediction, compact_score),
        "comparator_metrics": metrics(y, full_prediction, full_score),
        "mcnemar": mcnemar(compact_prediction, full_prediction, y),
        "macro_f1_bootstrap": paired_bootstrap(y, full_prediction, compact_prediction, BOOTSTRAP_SEED),
        "compact_model_sha256": sha256(ROOT / result["model_path"]),
        "full_model_sha256": sha256(full_path),
        "test_hash": sha256(test_path),
    }


def paired_external(final: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    result = final["datasets"]["aux"]
    test_path = ROOT / "data" / "splits" / "aux_test.csv"
    test = pd.read_csv(test_path, low_memory=False)
    old = pd.read_csv(OLD_COMPARISON, low_memory=False)
    if len(old) != len(test) or not np.array_equal(old["label"].to_numpy(dtype=np.int8), test["label"].to_numpy(dtype=np.int8)):
        raise ValueError("protocol-matched comparator prediction rows do not align with aux_test")
    y = test["label"].to_numpy(dtype=np.int8)
    model = joblib.load(ROOT / result["model_path"])
    features = list(result["selected_features"])
    score = model.predict_proba(test[features])[:, 1]
    prediction = (score >= 0.5).astype(np.int8)
    names = {"kasongo_sun": "XGBoost-FS + DT", "disha_waheed": "GIWRF + DT"}
    comparisons: dict[str, Any] = {}
    rows = [{"method_key": "lxe_ids_paper_algorithm", "method": "LXE-IDS", "n_features": len(features), **metrics(y, prediction, score)}]
    raw_p: dict[str, float] = {}
    for offset, (key, display) in enumerate(names.items()):
        comparator = old[f"{key}_prediction"].to_numpy(dtype=np.int8)
        comparator_score = old[f"{key}_score"].to_numpy(dtype=float)
        comparator_metrics = metrics(y, comparator, comparator_score)
        pair = mcnemar(prediction, comparator, y)
        raw_p[key] = pair["exact_two_sided_p"]
        comparisons[key] = {
            "method": display,
            "metrics": comparator_metrics,
            "mcnemar": pair,
            "macro_f1_bootstrap": paired_bootstrap(y, comparator, prediction, BOOTSTRAP_SEED + 1009 * (offset + 1)),
        }
        rows.append({"method_key": key, "method": display, "n_features": 15, **comparator_metrics})
    ordered = sorted(raw_p, key=raw_p.get)
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, key in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - rank) * raw_p[key]))
        adjusted[key] = running
        comparisons[key]["mcnemar"]["holm_adjusted_p"] = running
    return {
        "revised_lxe_metrics": metrics(y, prediction, score),
        "comparisons": comparisons,
        "holm_adjusted_p": adjusted,
        "comparator_predictions_sha256": sha256(OLD_COMPARISON),
        "test_hash": sha256(test_path),
    }, rows


def recurrence(final: dict[str, Any]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    display = {"main": "TON-IoT", "aux": "UNSW-NB15", "edge": "Edge-IIoTset"}
    for dataset, name in display.items():
        result = final["datasets"][dataset]
        features = list(result["selected_features"])
        train_path = ROOT / "data" / "splits" / f"{dataset}_train.csv"
        test_path = ROOT / "data" / "splits" / f"{dataset}_test.csv"
        train = pd.read_csv(train_path, low_memory=False)
        test = pd.read_csv(test_path, low_memory=False)
        admissible = [column for column in train.columns if column != "label"]
        full_mask = recurrence_mask(train, test, admissible)
        selected_mask = recurrence_mask(train, test, features)
        model = joblib.load(ROOT / result["model_path"])
        prediction = np.asarray(model.predict(test[features]), dtype=np.int8)
        truth = test["label"].to_numpy(dtype=np.int8)
        output[name] = {
            "dataset_key": dataset,
            "selected_features": features,
            "test_hash": sha256(test_path),
            "selected_model_input_space": {
                "feature_count": len(features),
                "recurrent_test_rows": int(selected_mask.sum()),
                "recurrent_test_fraction": float(selected_mask.mean()),
                "unique_recurrent_test_vectors": matched_vector_count(test, features, selected_mask),
                "singleton_opposite_training_label_test_rows": singleton_opposite_label_count(train, test, features),
                "descriptive_subsets": {
                    "all_test": classification_summary(truth, prediction),
                    "recurrent": classification_summary(truth[selected_mask], prediction[selected_mask]),
                    "non_recurrent": classification_summary(truth[~selected_mask], prediction[~selected_mask]),
                },
            },
            "admissible_model_input_space": {
                "feature_count": len(admissible),
                "recurrent_test_rows": int(full_mask.sum()),
                "recurrent_test_fraction": float(full_mask.mean()),
                "unique_recurrent_test_vectors": matched_vector_count(test, admissible, full_mask),
                "singleton_opposite_training_label_test_rows": singleton_opposite_label_count(train, test, admissible),
            },
        }
    return output


def run() -> None:
    if JSON_OUT.exists() or CSV_OUT.exists():
        raise FileExistsError("refusing to overwrite downstream audit outputs")
    final = json.loads(FINAL.read_text(encoding="utf-8"))
    verification = json.loads(FINAL_VERIFICATION.read_text(encoding="utf-8"))
    if verification.get("status") != "verified":
        raise ValueError("final evaluation must be independently verified")
    external, rows = paired_external(final)
    report = {
        "schema_version": "selector_paper_algorithm_downstream_audits_v1",
        "final_evaluation_sha256": sha256(FINAL),
        "final_verification_sha256": sha256(FINAL_VERIFICATION),
        "runner_path": str(Path(__file__).resolve().relative_to(ROOT)).replace("\\", "/"),
        "runner_sha256": sha256(Path(__file__).resolve()),
        "ton_iot_compact_vs_full": paired_main(final),
        "unsw_protocol_matched_external": external,
        "model_input_recurrence": recurrence(final),
        "test_access_scope": "Terminal measurements after upstream choices are frozen.",
        "evidence_status": "recorded_downstream_diagnostics",
        "claim_boundary": "fixed benchmark rows; not independent temporal, device-group, or external validation",
        "status": "complete",
    }
    JSON_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(CSV_OUT, index=False)
    print(json.dumps({
        "ton_iot": report["ton_iot_compact_vs_full"]["mcnemar"],
        "external": {
            key: {
                "delta_lxe_minus_comparator": value["macro_f1_bootstrap"]["observed_difference"],
                "ci95": value["macro_f1_bootstrap"]["ci95_percentile"],
                "holm_p": value["mcnemar"]["holm_adjusted_p"],
            }
            for key, value in external["comparisons"].items()
        },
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
