"""Audit and repair the Stage-3 top-k latency measurement protocol.

This script deliberately lives outside the protocol-v2 pipeline.  It loads
the frozen v2 candidate models and validation Macro-F1 values, measures only
feature columns from ``val_select``, and writes a new audit namespace.  It does
not read the train or test splits and it never recomputes labels or metrics.

The timing design is deterministic, multi-row, interleaved, and session-based.
The public functions are kept small so that the protocol rules can be tested
without loading the project models.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
import platform
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import config  # noqa: E402
from topk_selection import compute_score_curve  # noqa: E402


PROTOCOL_REVISION = "stage3-latency-v3-audit-20260822"
DATASETS = ("main", "aux", "edge")
DATASET_STREAM_OFFSET = {"main": 11, "aux": 23, "edge": 37}
SAMPLE_SEED = 20260822
MAX_SAMPLE_ROWS = 128
N_SESSIONS = 5
N_MEASURED_PASSES = 8
N_WARMUP_PASSES = 1
LATENCY_ABS_MARGIN_MS = 0.05
LATENCY_REL_MARGIN = 0.05
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 2026082201
SESSION_AGREEMENT_MIN = 4
SCORE_TIE_TOL = 1e-12


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def deterministic_sample_indices(
    n_rows: int,
    dataset_key: str,
    seed: int = SAMPLE_SEED,
    max_rows: int = MAX_SAMPLE_ROWS,
) -> list[int]:
    """Return deterministic, without-replacement source-row positions."""
    if n_rows <= 0:
        raise ValueError("n_rows must be positive")
    if dataset_key not in DATASET_STREAM_OFFSET:
        raise ValueError(f"unknown dataset_key: {dataset_key}")
    if max_rows <= 0:
        raise ValueError("max_rows must be positive")
    n = min(int(n_rows), int(max_rows))
    rng = np.random.default_rng(seed + DATASET_STREAM_OFFSET[dataset_key])
    return sorted(int(i) for i in rng.choice(n_rows, size=n, replace=False))


def robust_summary(values_ms: Iterable[float]) -> dict[str, float | int]:
    values = np.asarray(list(values_ms), dtype=float)
    if values.size == 0 or not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError("timings must be finite and strictly positive")
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    return {
        "n": int(values.size),
        "p50_ms": median,
        "p95_ms": float(np.percentile(values, 95)),
        "mean_ms": float(np.mean(values)),
        "std_ms": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
        "mad_ms": mad,
        "min_ms": float(np.min(values)),
        "max_ms": float(np.max(values)),
    }


def latency_margin_ms(fastest_p50_ms: float) -> float:
    if not math.isfinite(fastest_p50_ms) or fastest_p50_ms <= 0:
        raise ValueError("fastest_p50_ms must be finite and positive")
    return max(LATENCY_ABS_MARGIN_MS, LATENCY_REL_MARGIN * fastest_p50_ms)


def bootstrap_median_ci(
    differences_ms: Iterable[float],
    *,
    seed: int,
    draws: int = BOOTSTRAP_DRAWS,
) -> tuple[float, float, float]:
    """Return observed median and a deterministic percentile bootstrap CI."""
    values = np.asarray(list(differences_ms), dtype=float)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("differences must be finite and non-empty")
    if draws < 100:
        raise ValueError("draws must be at least 100")
    observed = float(np.median(values))
    rng = np.random.default_rng(seed)
    medians: list[np.ndarray] = []
    # Keep peak memory bounded when the raw audit contains thousands of blocks.
    for start in range(0, draws, 100):
        count = min(100, draws - start)
        indices = rng.integers(0, values.size, size=(count, values.size))
        medians.append(np.median(values[indices], axis=1))
    boot = np.concatenate(medians)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return observed, float(lo), float(hi)


def build_effective_latencies(
    candidate_summaries: dict[int, dict],
    block_timings: dict[int, np.ndarray],
    *,
    bootstrap_seed: int = BOOTSTRAP_SEED,
) -> tuple[dict[int, float], dict[int, dict], int, float]:
    """Collapse practically equivalent latency penalties to the fastest p50."""
    if not candidate_summaries:
        raise ValueError("candidate_summaries must not be empty")
    keys = sorted(int(k) for k in candidate_summaries)
    fastest_k = min(keys, key=lambda k: (candidate_summaries[k]["p50_ms"], k))
    fastest = float(candidate_summaries[fastest_k]["p50_ms"])
    margin = latency_margin_ms(fastest)
    effective = {k: float(candidate_summaries[k]["p50_ms"]) for k in keys}
    comparisons: dict[int, dict] = {}
    for k in keys:
        if k == fastest_k:
            comparisons[k] = {
                "reference_k": fastest_k,
                "median_difference_ms": 0.0,
                "ci95_low_ms": 0.0,
                "ci95_high_ms": 0.0,
                "margin_ms": margin,
                "classification": "fastest",
            }
            effective[k] = fastest
            continue
        if k not in block_timings or fastest_k not in block_timings:
            raise ValueError("block timings are missing a candidate")
        diffs = np.asarray(block_timings[k]) - np.asarray(block_timings[fastest_k])
        if diffs.size == 0 or not np.all(np.isfinite(diffs)):
            raise ValueError("paired block timings must be finite and non-empty")
        observed, lo, hi = bootstrap_median_ci(
            diffs,
            seed=bootstrap_seed + k * 1009 + fastest_k,
        )
        materially_slower = lo > margin
        comparisons[k] = {
            "reference_k": fastest_k,
            "median_difference_ms": observed,
            "ci95_low_ms": lo,
            "ci95_high_ms": hi,
            "margin_ms": margin,
            "classification": (
                "materially_slower" if materially_slower else "practically_equivalent"
            ),
        }
        if not materially_slower:
            effective[k] = fastest
    return effective, comparisons, fastest_k, margin


def select_from_latency(
    k_values: list[int],
    f1_values: list[float],
    effective_latency_values: list[float],
    *,
    alpha: float = config.ALPHA,
) -> dict:
    """Apply the unchanged paper score, with deterministic smallest-k ties."""
    score = compute_score_curve(
        k_values,
        f1_values,
        effective_latency_values,
        alpha=alpha,
    )
    scores = np.asarray(score["scores"], dtype=float)
    best = float(np.max(scores))
    tied = [int(k) for k, value in zip(k_values, scores) if abs(float(value) - best) <= SCORE_TIE_TOL]
    selected = min(tied)
    score["k_star"] = selected
    score["best_score"] = best
    score["tie_candidates"] = tied
    return score


def _package_versions() -> dict[str, str | None]:
    names = ("numpy", "pandas", "scikit-learn", "lightgbm", "joblib", "threadpoolctl")
    result: dict[str, str | None] = {}
    for name in names:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def _load_frozen_candidates(dataset_key: str) -> tuple[dict, list[dict]]:
    source = ROOT / "outputs" / "tables" / f"{dataset_key}_topk_selection_full_v2.json"
    data = json.loads(source.read_text(encoding="utf-8"))
    rows = data.get("per_k_results", [])
    if not rows:
        raise ValueError(f"no frozen candidates in {source}")
    for row in rows:
        model_path = ROOT / Path(row["model_path"])
        if not model_path.exists():
            raise FileNotFoundError(model_path)
    return {"path": source, "hash": sha256_file(source), "data": data}, rows


def _load_feature_only_val(dataset_key: str, features: list[str]) -> tuple[pd.DataFrame, dict]:
    path = ROOT / "data" / "splits" / f"{dataset_key}_val_select.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    # Read the header first, then explicitly request feature columns.  This
    # prevents label values from entering the audit process.
    header = pd.read_csv(path, nrows=0)
    missing = [name for name in features if name not in header.columns]
    if missing:
        raise ValueError(f"missing validation features for {dataset_key}: {missing}")
    frame = pd.read_csv(path, usecols=features, low_memory=False)
    manifest_path = ROOT / "outputs" / "tables" / f"{dataset_key}_pipeline_manifest_v2.json"
    manifest_hash = None
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_hash = manifest.get("input_hashes", {}).get(
            f"data/splits/{dataset_key}_val_select.csv"
        )
    return frame, {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "feature_columns": list(features),
        "manifest_sha256": manifest_hash,
        "frame_feature_hash": hashlib.sha256(
            pd.util.hash_pandas_object(frame, index=True).values.tobytes()
        ).hexdigest(),
    }


def _verify_model_contract(model: object, features: list[str], path: Path) -> None:
    if getattr(model, "n_jobs", 1) not in (None, 1):
        raise ValueError(f"{path} is not single-threaded")
    if hasattr(model, "feature_name_"):
        actual = list(model.feature_name_)
    elif hasattr(model, "booster_"):
        actual = list(model.booster_.feature_name())
    else:
        actual = None
    if actual is not None and actual != list(features):
        raise ValueError(f"feature contract mismatch for {path}: {actual} != {features}")


def _thread_context():
    try:
        from threadpoolctl import threadpool_limits
        return threadpool_limits(limits=1)
    except ImportError:
        return nullcontext()


def _measure_dataset(dataset_key: str, *, seed: int = SAMPLE_SEED) -> dict:
    frozen, rows = _load_frozen_candidates(dataset_key)
    rows = sorted(rows, key=lambda row: int(row["k"]))
    k_values = [int(row["k"]) for row in rows]
    features_union: list[str] = []
    for row in rows:
        for feature in row["features"]:
            if feature not in features_union:
                features_union.append(feature)
    if config.LABEL_COL in features_union:
        raise ValueError("label column cannot be a candidate feature")
    frame, input_metadata = _load_feature_only_val(dataset_key, features_union)
    sample_indices = deterministic_sample_indices(len(frame), dataset_key, seed=seed)
    sampled = frame.iloc[sample_indices].reset_index(drop=True)

    candidates: dict[int, dict] = {}
    for row in rows:
        k = int(row["k"])
        model_path = ROOT / Path(row["model_path"])
        model = joblib.load(model_path)
        _verify_model_contract(model, list(row["features"]), model_path)
        candidates[k] = {
            "k": k,
            "features": list(row["features"]),
            "f1": float(row["val_select_macro_f1"]),
            "model_path": str(model_path),
            "model_sha256": sha256_file(model_path),
            "model": model,
            "rows": [sampled.loc[[i], list(row["features"])] for i in range(len(sampled))],
        }

    order_rng = np.random.default_rng(seed + 100000 + DATASET_STREAM_OFFSET[dataset_key])
    raw: list[dict] = []
    previous_gc = gc.isenabled()
    block_values: dict[int, list[float]] = {k: [] for k in k_values}
    session_values: dict[int, dict[int, list[float]]] = {
        session: {k: [] for k in k_values} for session in range(N_SESSIONS)
    }
    try:
        with _thread_context():
            for session in range(N_SESSIONS):
                for _ in range(N_WARMUP_PASSES):
                    for k in order_rng.permutation(k_values):
                        for row in candidates[int(k)]["rows"]:
                            candidates[int(k)]["model"].predict(row)
                gc.disable()
                for pass_index in range(N_MEASURED_PASSES):
                    row_order = order_rng.permutation(len(sampled))
                    for sample_position in row_order:
                        candidate_order = order_rng.permutation(k_values)
                        for order_position, k_raw in enumerate(candidate_order):
                            k = int(k_raw)
                            row = candidates[k]["rows"][int(sample_position)]
                            start_ns = time.perf_counter_ns()
                            candidates[k]["model"].predict(row)
                            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
                            if not math.isfinite(elapsed_ms) or elapsed_ms <= 0:
                                raise RuntimeError("non-positive or non-finite timing observed")
                            raw.append({
                                "dataset_key": dataset_key,
                                "session": session,
                                "pass": pass_index,
                                "sample_position": int(sample_position),
                                "source_row_index": int(sample_indices[int(sample_position)]),
                                "candidate_order_position": order_position,
                                "k": k,
                                "elapsed_ms": elapsed_ms,
                            })
                            block_values[k].append(elapsed_ms)
                            session_values[session][k].append(elapsed_ms)
                if previous_gc:
                    gc.enable()
                gc.collect()
    finally:
        if previous_gc and not gc.isenabled():
            gc.enable()

    expected = N_SESSIONS * N_MEASURED_PASSES * len(sampled)
    if any(len(values) != expected for values in block_values.values()):
        raise AssertionError("candidate timing counts are not balanced")
    summaries = {k: robust_summary(values) for k, values in block_values.items()}
    for k in k_values:
        summaries[k]["session_p50_ms"] = [
            float(np.median(session_values[session][k])) for session in range(N_SESSIONS)
        ]

    # Pair blocks by session, pass, and sample position.  Candidate order is
    # intentionally ignored for pairing because it is recorded separately.
    raw_frame = pd.DataFrame(raw)
    pivot = raw_frame.pivot_table(
        index=["session", "pass", "sample_position"],
        columns="k",
        values="elapsed_ms",
        aggfunc="first",
    )
    block_timings = {k: pivot[k].to_numpy(dtype=float) for k in k_values}
    effective, comparisons, fastest_k, margin = build_effective_latencies(
        summaries, block_timings,
    )
    f1_values = [float(summaries[k].get("f1", candidates[k]["f1"])) for k in k_values]
    # The f1 field is copied explicitly from the frozen JSON; keeping it beside
    # timing summaries makes accidental recomputation visible in the output.
    f1_values = [candidates[k]["f1"] for k in k_values]
    score = select_from_latency(k_values, f1_values, [effective[k] for k in k_values])
    score_sweep = {
        f"alpha_{alpha}": select_from_latency(
            k_values,
            f1_values,
            [effective[k] for k in k_values],
            alpha=float(alpha),
        )
        for alpha in config.ALPHA_SWEEP
    }

    session_selections: list[int] = []
    session_scores: dict[str, dict] = {}
    for session in range(N_SESSIONS):
        session_summary = {k: robust_summary(session_values[session][k]) for k in k_values}
        session_fastest = min(k_values, key=lambda k: (session_summary[k]["p50_ms"], k))
        session_margin = latency_margin_ms(session_summary[session_fastest]["p50_ms"])
        session_effective = {
            k: session_summary[k]["p50_ms"]
            if session_summary[k]["p50_ms"] - session_summary[session_fastest]["p50_ms"] > session_margin
            else session_summary[session_fastest]["p50_ms"]
            for k in k_values
        }
        selected = select_from_latency(k_values, f1_values, [session_effective[k] for k in k_values])
        session_selections.append(int(selected["k_star"]))
        session_scores[str(session)] = {
            "summary": session_summary,
            "fastest_k": session_fastest,
            "margin_ms": session_margin,
            "effective_latency_ms": session_effective,
            "score": selected,
        }

    agreement = sum(int(k == score["k_star"]) for k in session_selections)
    promoted = agreement >= SESSION_AGREEMENT_MIN
    model_output = {
        k: {name: value for name, value in candidate.items() if name not in {"model", "rows"}}
        for k, candidate in candidates.items()
    }
    return {
        "dataset_key": dataset_key,
        "protocol_revision": PROTOCOL_REVISION,
        "source_frozen_selection": {
            "path": str(frozen["path"]),
            "sha256": frozen["hash"],
            "v2_k_star": int(frozen["data"]["k_star"]),
            "v2_k_effective": [int(k) for k in frozen["data"]["k_effective"]],
        },
        "input": {
            **input_metadata,
            "sample_seed": seed,
            "sample_indices": sample_indices,
            "n_rows_available": int(len(frame)),
            "n_rows_sampled": int(len(sampled)),
            "access_scope": [
                f"data/splits/{dataset_key}_val_select.csv feature columns only",
                "frozen v2 candidate tables and model files",
            ],
            "test_split_accessed": False,
            "test_labels_accessed": False,
            "train_split_accessed": False,
        },
        "locked_timing": {
            "n_sessions": N_SESSIONS,
            "n_measured_passes": N_MEASURED_PASSES,
            "n_warmup_passes": N_WARMUP_PASSES,
            "expected_measurements_per_candidate": expected,
            "single_thread": True,
            "timer": "time.perf_counter_ns",
            "gc_disabled_during_measurement": True,
            "candidate_order": "deterministic permutation per source row",
        },
        "candidates": model_output,
        "latency_summary": summaries,
        "pairwise_vs_fastest": comparisons,
        "fastest_k_by_p50": fastest_k,
        "practical_margin_ms": margin,
        "effective_latency_ms": effective,
        "score": score,
        "score_sweep": score_sweep,
        "session_selections": session_selections,
        "session_scores": session_scores,
        "promotion": {
            "session_agreement": agreement,
            "minimum_agreement": SESSION_AGREEMENT_MIN,
            "promoted": promoted,
            "v2_k_star": int(frozen["data"]["k_star"]),
            "selection_changed_from_v2": int(score["k_star"]) != int(frozen["data"]["k_star"]),
            "next_namespace": "protocol-v3" if promoted else "none-until-rerun",
        },
    }, raw


def run_audit(
    datasets: Iterable[str] = DATASETS,
    *,
    output_json: Path | None = None,
    output_csv: Path | None = None,
    overwrite: bool = False,
) -> dict:
    datasets = tuple(datasets)
    unknown = set(datasets) - set(DATASETS)
    if unknown:
        raise ValueError(f"unknown datasets: {sorted(unknown)}")
    output_json = output_json or ROOT / "outputs" / "audits" / "topk_latency_robustness_20260822.json"
    output_csv = output_csv or ROOT / "outputs" / "audits" / "topk_latency_robustness_20260822.csv"
    if not overwrite and (output_json.exists() or output_csv.exists()):
        raise FileExistsError("audit outputs exist; pass --overwrite to replace them")

    result: dict = {
        "protocol_revision": PROTOCOL_REVISION,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "packages": _package_versions(),
        },
        "datasets": {},
    }
    raw_frames: list[pd.DataFrame] = []
    for dataset_key in datasets:
        print(f"[p1-4] measuring {dataset_key}")
        dataset_result, raw = _measure_dataset(dataset_key)
        result["datasets"][dataset_key] = dataset_result
        raw_frames.append(pd.DataFrame(raw))
    all_raw = pd.concat(raw_frames, ignore_index=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    all_raw.to_csv(output_csv, index=False, float_format="%.9f")
    result["raw_timing_csv"] = {
        "path": str(output_csv),
        "sha256": sha256_file(output_csv),
        "rows": int(len(all_raw)),
    }
    output_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[p1-4] wrote {output_json}")
    print(f"[p1-4] wrote {output_csv}")
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="append", choices=DATASETS, dest="datasets")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    run_audit(args.datasets or DATASETS, overwrite=args.overwrite)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
