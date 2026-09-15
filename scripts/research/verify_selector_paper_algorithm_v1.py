"""Independently verify the frozen paper-algorithm selector development run."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, matthews_corrcoef


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "outputs" / "research" / "selector_paper_algorithm_v1_20260827"
RESULT_PATH = OUTPUT_DIR / "selector_paper_algorithm_v1_20260827.json"
CSV_PATH = OUTPUT_DIR / "selector_paper_algorithm_v1_20260827.csv"
ARRAYS_PATH = OUTPUT_DIR / "selector_paper_algorithm_v1_20260827_arrays.npz"
REPORT_PATH = OUTPUT_DIR / "selector_paper_algorithm_v1_20260827_verification.json"

DATASETS = ("main", "aux", "edge")
SEEDS = (42, 2025, 2026)
K_GRID = (5, 10, 15, 20, 25, 30, 35, 40)
DELTA_F = 0.001
ALPHA = 0.60
EPSILON = 1e-6
TIE_TOL = 1e-12


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def macro_f1_counts(tn: int, fp: int, fn: int, tp: int) -> float:
    denominator_negative = 2 * tn + fp + fn
    denominator_positive = 2 * tp + fp + fn
    negative = 2.0 * tn / denominator_negative if denominator_negative else 0.0
    positive = 2.0 * tp / denominator_positive if denominator_positive else 0.0
    return 0.5 * (negative + positive)


def score_curve(k_values: list[int], f1_values: list[float], latency_values: list[float]) -> dict[str, Any]:
    f1 = np.asarray(f1_values, dtype=float)
    latency = np.asarray(latency_values, dtype=float)
    f1_norm = (f1 - f1.min()) / (np.ptp(f1) + EPSILON)
    if float(np.ptp(latency)) <= EPSILON:
        latency_norm = np.zeros_like(latency)
        mode = "f1_only"
    else:
        latency_norm = (latency - latency.min()) / (np.ptp(latency) + EPSILON)
        mode = "balanced_score"
    scores = ALPHA * f1_norm - (1.0 - ALPHA) * latency_norm
    best = float(scores.max())
    ties = [
        int(k) for k, score in zip(k_values, scores)
        if abs(float(score) - best) <= TIE_TOL
    ]
    return {"k_star": min(ties), "scores": scores, "mode": mode, "ties": ties}


def paired_bootstrap(
    y: np.ndarray,
    reference: np.ndarray,
    candidate: np.ndarray,
    *,
    draws: int,
    seed: int,
) -> dict[str, float]:
    cells: dict[int, np.ndarray] = {}
    for label in (0, 1):
        mask = y == label
        encoded = 2 * reference[mask] + candidate[mask]
        cells[label] = np.bincount(encoded, minlength=4).astype(np.int64)
    rng = np.random.default_rng(seed)
    values = np.empty(draws, dtype=float)
    for draw in range(draws):
        neg = rng.multinomial(int(cells[0].sum()), cells[0] / cells[0].sum())
        pos = rng.multinomial(int(cells[1].sum()), cells[1] / cells[1].sum())
        ref_tn, ref_fp = int(neg[0] + neg[1]), int(neg[2] + neg[3])
        cand_tn, cand_fp = int(neg[0] + neg[2]), int(neg[1] + neg[3])
        ref_fn, ref_tp = int(pos[0] + pos[1]), int(pos[2] + pos[3])
        cand_fn, cand_tp = int(pos[0] + pos[2]), int(pos[1] + pos[3])
        values[draw] = (
            macro_f1_counts(cand_tn, cand_fp, cand_fn, cand_tp)
            - macro_f1_counts(ref_tn, ref_fp, ref_fn, ref_tp)
        )
    return {
        "observed": float(
            f1_score(y, candidate, average="macro", zero_division=0)
            - f1_score(y, reference, average="macro", zero_division=0)
        ),
        "lower": float(np.quantile(values, 0.05)),
        "upper": float(np.quantile(values, 0.95)),
    }


def shared_seed_bootstrap(
    y: np.ndarray,
    reference: np.ndarray,
    candidate: np.ndarray,
    *,
    draws: int,
    seed: int,
) -> dict[str, float]:
    n_seeds = int(reference.shape[0])
    n_states = 4 ** n_seeds
    powers = (4 ** np.arange(n_seeds, dtype=np.int64))[:, None]
    code = np.sum((2 * reference + candidate).astype(np.int64) * powers, axis=0)
    cells = {
        label: np.bincount(code[y == label], minlength=n_states).astype(np.int64)
        for label in (0, 1)
    }
    state_codes = np.arange(n_states, dtype=np.int64)
    decoded = np.asarray([
        (state_codes // (4 ** index)) % 4 for index in range(n_seeds)
    ], dtype=np.int8)
    rng = np.random.default_rng(seed)
    values = np.empty(draws, dtype=float)
    for draw in range(draws):
        neg = rng.multinomial(int(cells[0].sum()), cells[0] / cells[0].sum())
        pos = rng.multinomial(int(cells[1].sum()), cells[1] / cells[1].sum())
        seed_delta = np.empty(n_seeds, dtype=float)
        for index in range(n_seeds):
            states = decoded[index]
            ref_tn = int(neg[(states == 0) | (states == 1)].sum())
            ref_fp = int(neg[(states == 2) | (states == 3)].sum())
            cand_tn = int(neg[(states == 0) | (states == 2)].sum())
            cand_fp = int(neg[(states == 1) | (states == 3)].sum())
            ref_fn = int(pos[(states == 0) | (states == 1)].sum())
            ref_tp = int(pos[(states == 2) | (states == 3)].sum())
            cand_fn = int(pos[(states == 0) | (states == 2)].sum())
            cand_tp = int(pos[(states == 1) | (states == 3)].sum())
            seed_delta[index] = (
                macro_f1_counts(cand_tn, cand_fp, cand_fn, cand_tp)
                - macro_f1_counts(ref_tn, ref_fp, ref_fn, ref_tp)
            )
        values[draw] = float(seed_delta.mean())
    observed = np.asarray([
        f1_score(y, candidate[index], average="macro", zero_division=0)
        - f1_score(y, reference[index], average="macro", zero_division=0)
        for index in range(n_seeds)
    ])
    return {
        "observed": float(observed.mean()),
        "lower": float(np.quantile(values, 0.05)),
        "upper": float(np.quantile(values, 0.95)),
    }


class Audit:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []

    def check(self, name: str, passed: bool, detail: Any = None) -> None:
        self.checks.append({"name": name, "passed": bool(passed), "detail": detail})

    def close(self, name: str, observed: float, expected: float, tolerance: float = 1e-12) -> None:
        self.check(
            name,
            bool(math.isclose(float(observed), float(expected), rel_tol=0.0, abs_tol=tolerance)),
            {"observed": float(observed), "expected": float(expected), "tolerance": tolerance},
        )


def verify_dataset(
    dataset: str,
    payload: dict[str, Any],
    arrays: Any,
    audit: Audit,
) -> None:
    prefix = f"{dataset}:"
    expected_paths = {
        f"data/splits/{dataset}_train.csv",
        f"data/splits/{dataset}_val_select.csv",
        f"data/splits/{dataset}_preprocess_metadata.json",
    }
    opened = set(payload["opened_paths"])
    audit.check(prefix + " exact development-only opened paths", opened == expected_paths, sorted(opened))
    audit.check(
        prefix + " no calibration/test path",
        all("test" not in path and "val_calib" not in path for path in opened),
    )
    for path_text, expected_hash in payload["input_hashes"].items():
        path = ROOT / path_text
        audit.check(prefix + f" input exists {path_text}", path.is_file())
        audit.check(prefix + f" input hash {path_text}", sha256_file(path) == expected_hash)

    stage1 = payload["stage1"]
    scores = {name: float(value) for name, value in stage1["mi_scores"].items()}
    selected_expected = {name for name, value in scores.items() if value > float(stage1["threshold"])}
    if not selected_expected:
        source_position = {name: index for index, name in enumerate(payload["source_features"])}
        selected_expected = set(
            sorted(scores, key=lambda name: (-scores[name], source_position[name]))[
                : min(5, len(scores))
            ]
        )
    audit.check(
        prefix + " Stage-1 threshold reconstruction",
        set(stage1["selected_features"]) == selected_expected,
        {"reported": stage1["selected_features"], "reconstructed": sorted(selected_expected)},
    )
    audit.check(prefix + " Stage-1 m_star", int(stage1["m_star"]) == len(stage1["selected_features"]))

    stage2 = payload["stage2"]
    rescued: list[str] = []
    deleted: list[str] = []
    inconclusive: list[str] = []
    for decision in stage2["conditional_decisions"]:
        all_lower = all(float(row["one_sided_lower_95"]) >= DELTA_F for row in decision["seed_results"])
        all_upper = all(float(row["one_sided_upper_95"]) < DELTA_F for row in decision["seed_results"])
        reconstructed = (
            "retained_by_conditional_gain" if all_lower
            else "deletion_permitted" if all_upper
            else "inconclusive_retain"
        )
        audit.check(prefix + f" Stage-2 decision {decision['feature']}", decision["decision"] == reconstructed)
        if reconstructed == "retained_by_conditional_gain":
            rescued.append(decision["feature"])
        elif reconstructed == "deletion_permitted":
            deleted.append(decision["feature"])
        else:
            inconclusive.append(decision["feature"])
    audit.check(prefix + " Stage-2 rescued list", sorted(rescued) == sorted(stage2["rescued_features"]))
    audit.check(prefix + " Stage-2 deletion-permitted list", sorted(deleted) == sorted(stage2["deletion_permitted_features"]))
    audit.check(prefix + " Stage-2 inconclusive list", sorted(inconclusive) == sorted(stage2["inconclusive_features"]))
    reconstructed_typed = sorted(stage2["typed_proposal_features"] + rescued + inconclusive)
    audit.check(prefix + " Stage-2 gated typed set", reconstructed_typed == sorted(stage2["gated_typed_features"]))

    source_order = {feature: index for index, feature in enumerate(payload["source_features"])}
    candidate_records = payload["candidate_records"]
    y = np.asarray(arrays[f"{dataset}__val_label"], dtype=np.int8)
    for route in ("mi", "typed"):
        search = payload["preliminary_search"][route]
        audit.check(prefix + f" {route} search n_iter", int(search["n_iter"]) == 20)
        audit.check(prefix + f" {route} search cv", int(search["cv"]) == 3 and bool(search["cv_shuffle"]))
        audit.check(prefix + f" {route} search count", len(search["search_candidates"]) == 20)
        rank_one = [row for row in search["search_candidates"] if int(row["rank_test_score"]) == 1]
        best_match = next(
            (row for row in rank_one if row["params"] == search["best_params"]), None
        )
        audit.check(prefix + f" {route} best params trace", best_match is not None)
        if best_match is not None:
            audit.close(prefix + f" {route} best CV trace", search["best_cv_macro_f1"], best_match["mean_test_macro_f1"])

        shap = payload["preliminary_shap"][route]
        reconstructed_ranking = sorted(
            shap["mean_abs_tree_shap"],
            key=lambda feature: (-float(shap["mean_abs_tree_shap"][feature]), source_order[feature]),
        )
        audit.check(prefix + f" {route} SHAP ranking", reconstructed_ranking == shap["ranked_features"])
        audit.check(
            prefix + f" {route} SHAP universe",
            set(shap["ranked_features"]) == set(payload["route_universes"][route]),
        )

        route_result = payload["route_results"][route]
        k_expected = [value for value in K_GRID if value <= len(reconstructed_ranking)]
        if len(reconstructed_ranking) not in k_expected:
            k_expected.append(len(reconstructed_ranking))
        k_expected = sorted(set(k_expected))
        reported_k = [int(row["k"]) for row in route_result["candidates"]]
        audit.check(prefix + f" {route} candidate budget grid", reported_k == k_expected)
        for row in route_result["candidates"]:
            candidate_id = row["candidate_id"]
            k = int(row["k"])
            audit.check(prefix + f" {candidate_id} SHAP prefix", row["features"] == reconstructed_ranking[:k])
            probability = np.asarray(arrays[f"{dataset}__{candidate_id}__val_probability"], dtype=float)
            prediction = (probability >= 0.5).astype(np.int8)
            tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
            macro = float(f1_score(y, prediction, average="macro", zero_division=0))
            mcc = float(matthews_corrcoef(y, prediction))
            audit.close(prefix + f" {candidate_id} Macro-F1", row["metrics"]["macro_f1"], macro)
            audit.close(prefix + f" {candidate_id} MCC", row["metrics"]["mcc"], mcc)
            audit.check(prefix + f" {candidate_id} confusion", [row["metrics"][key] for key in ("tn", "fp", "fn", "tp")] == [int(tn), int(fp), int(fn), int(tp)])
            timing = np.asarray(arrays[f"{dataset}__{candidate_id}__latency_ms"], dtype=float)
            audit.check(prefix + f" {candidate_id} timing count", len(timing) == int(payload["expected_timings_per_candidate"]))
            audit.close(prefix + f" {candidate_id} p50", row["latency"]["p50_ms"], float(np.median(timing)))
            audit.check(prefix + f" {candidate_id} model params", row["model_params"] == search["best_params"])

        fastest = route_result["fastest_candidate"]
        fastest_p50 = next(float(row["latency"]["p50_ms"]) for row in route_result["candidates"] if row["candidate_id"] == fastest)
        effective: list[float] = []
        f1_values: list[float] = []
        for row in route_result["candidates"]:
            candidate_id = row["candidate_id"]
            comparison = route_result["pairwise_vs_fastest"][candidate_id]
            reconstructed_class = (
                "fastest" if candidate_id == fastest
                else "materially_slower"
                if float(comparison["ci95_low_ms"]) > float(comparison["margin_ms"])
                else "practically_equivalent"
            )
            audit.check(prefix + f" {route}/{candidate_id} latency class", comparison["classification"] == reconstructed_class)
            effective.append(
                float(row["latency"]["p50_ms"])
                if reconstructed_class == "materially_slower" else fastest_p50
            )
            f1_values.append(float(row["metrics"]["macro_f1"]))
        curve = score_curve(reported_k, f1_values, effective)
        audit.check(prefix + f" {route} selected budget", int(route_result["selected_k"]) == int(curve["k_star"]))
        audit.check(prefix + f" {route} score mode", route_result["score"]["score_mode"] == curve["mode"])
        audit.check(prefix + f" {route} selected features", route_result["selected_features"] == reconstructed_ranking[: int(route_result["selected_k"])])
        session_selected = [int(row["score"]["k_star"]) for row in route_result["session_scores"].values()]
        agreement = int(np.count_nonzero(np.asarray(session_selected) == int(route_result["selected_k"])))
        audit.check(prefix + f" {route} session selections", session_selected == route_result["session_selections"])
        audit.check(prefix + f" {route} budget stability", bool(route_result["budget_stable"]) == bool(agreement >= 4))

        sensitivity = payload["margin_sensitivity"][route]
        audit.check(prefix + f" {route} sensitivity cells", len(sensitivity["rows"]) == 16)
        for index, row in enumerate(sensitivity["rows"]):
            audit.check(prefix + f" {route} sensitivity cell {index}", int(row["selected_k"]) == int(row["score"]["k_star"]))

    gate = payload["selected_budget_route_gate"]
    ref_predictions = []
    cand_predictions = []
    noninferior = 0
    for position, row in enumerate(gate["seed_results"]):
        seed = int(row["seed"])
        ref = np.asarray(arrays[f"{dataset}__route_gate__mi__seed{seed}__prediction"], dtype=np.int8)
        cand = np.asarray(arrays[f"{dataset}__route_gate__typed__seed{seed}__prediction"], dtype=np.int8)
        ref_predictions.append(ref)
        cand_predictions.append(cand)
        reconstructed = paired_bootstrap(
            y, ref, cand, draws=int(row["draws"]), seed=int(row["bootstrap_seed"]),
        )
        audit.close(prefix + f" route seed {seed} observed", row["observed_delta_macro_f1"], reconstructed["observed"])
        audit.close(prefix + f" route seed {seed} lower", row["one_sided_lower_95"], reconstructed["lower"])
        audit.close(prefix + f" route seed {seed} upper", row["one_sided_upper_95"], reconstructed["upper"])
        noninferior += int(reconstructed["lower"] >= -DELTA_F)
    aggregate = gate["aggregate_shared_row_seed_mean"]
    reconstructed_aggregate = shared_seed_bootstrap(
        y,
        np.asarray(ref_predictions, dtype=np.int8),
        np.asarray(cand_predictions, dtype=np.int8),
        draws=int(aggregate["draws"]),
        seed=int(aggregate["bootstrap_seed"]),
    )
    audit.close(prefix + " aggregate observed", aggregate["observed_delta_macro_f1"], reconstructed_aggregate["observed"])
    audit.close(prefix + " aggregate lower", aggregate["one_sided_lower_95"], reconstructed_aggregate["lower"])
    audit.close(prefix + " aggregate upper", aggregate["one_sided_upper_95"], reconstructed_aggregate["upper"])

    admission = gate["admission"]
    mi_route = payload["route_results"]["mi"]
    typed_route = payload["route_results"]["typed"]
    complexity = len(mi_route["selected_features"]) - len(typed_route["selected_features"])
    reconstructed_conditions = {
        "mi_budget_stable": bool(mi_route["budget_stable"]),
        "typed_budget_stable": bool(typed_route["budget_stable"]),
        "minimum_noninferior_seeds_met": bool(noninferior >= 2),
        "aggregate_delta_finite": bool(np.isfinite(reconstructed_aggregate["observed"])),
        "aggregate_lower_bound_finite": bool(np.isfinite(reconstructed_aggregate["lower"])),
        "aggregate_noninferiority_met": bool(reconstructed_aggregate["lower"] >= -DELTA_F),
        "complexity_reduction_met": bool(complexity >= 1),
        "admissible_universe_satisfied": bool(
            set(mi_route["selected_features"]).issubset(set(payload["stage1"]["selected_features"]))
            and set(typed_route["selected_features"]).issubset(set(payload["stage2"]["gated_typed_features"]))
        ),
        "development_access_contract_satisfied": opened == expected_paths,
    }
    audit.check(prefix + " admission conditions", admission["conditions"] == reconstructed_conditions, {"reported": admission["conditions"], "reconstructed": reconstructed_conditions})
    admitted = bool(all(reconstructed_conditions.values()))
    expected_route = "typed" if admitted else "mi"
    audit.check(prefix + " admission decision", bool(admission["admitted"]) == admitted)
    audit.check(prefix + " final development route", payload["final_development_route"] == expected_route)
    audit.check(prefix + " final development k", int(payload["final_development_k"]) == int(payload["route_results"][expected_route]["selected_k"]))
    audit.check(prefix + " final development features", payload["final_development_features"] == payload["route_results"][expected_route]["selected_features"])


def verify() -> dict[str, Any]:
    for path in (RESULT_PATH, CSV_PATH, ARRAYS_PATH):
        if not path.is_file():
            raise FileNotFoundError(path)
    result = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
    audit = Audit()
    audit.check("schema version", result.get("schema_version") == "selector_paper_algorithm_v1")
    audit.check("development status", result.get("status") == "retrospective_train_val_development_pending_independent_verification")
    audit.check("test split flag", result.get("test_split_read") is False)
    audit.check("calibration split flag", result.get("calibration_split_read") is False)
    audit.check("previous result flag", result.get("previous_result_artifact_read") is False)
    audit.check("arrays hash", sha256_file(ARRAYS_PATH) == result["arrays"]["sha256"])
    audit.check("csv hash", sha256_file(CSV_PATH) == result["csv"]["sha256"])
    csv_frame = pd.read_csv(CSV_PATH)
    audit.check("csv row count", len(csv_frame) == int(result["csv"]["row_count"]))
    audit.check("protocol hash", sha256_file(ROOT / result["protocol"]["path"]) == result["protocol"]["sha256"])
    for source_text, expected_hash in result["sources"].items():
        path = ROOT / source_text
        audit.check(f"source exists {source_text}", path.is_file())
        audit.check(f"source hash {source_text}", sha256_file(path) == expected_hash)

    with np.load(ARRAYS_PATH, allow_pickle=False) as arrays:
        audit.check("array keys", sorted(arrays.files) == sorted(result["arrays"]["keys"]))
        for dataset in DATASETS:
            verify_dataset(dataset, result["datasets"][dataset], arrays, audit)

    failed = [row for row in audit.checks if not row["passed"]]
    return {
        "schema_version": "selector_paper_algorithm_v1_verification_1",
        "verified_result": str(RESULT_PATH.relative_to(ROOT)).replace("\\", "/"),
        "verified_result_sha256": sha256_file(RESULT_PATH),
        "verifier": str(Path(__file__).resolve().relative_to(ROOT)).replace("\\", "/"),
        "verifier_sha256": sha256_file(Path(__file__).resolve()),
        "status": "verified" if not failed else "failed",
        "successor_development_verified": not failed,
        "canonical_submission_authorized": False,
        "check_count": len(audit.checks),
        "failed_count": len(failed),
        "failed_checks": failed,
        "checks": audit.checks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if not args.execute:
        print("Refusing to verify without --execute")
        return 2
    if REPORT_PATH.exists():
        raise FileExistsError(f"refusing to overwrite {REPORT_PATH}")
    report = verify()
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "check_count": report["check_count"],
        "failed_count": report["failed_count"],
        "report": str(REPORT_PATH),
    }, indent=2), flush=True)
    return 0 if report["status"] == "verified" else 1


if __name__ == "__main__":
    raise SystemExit(main())
