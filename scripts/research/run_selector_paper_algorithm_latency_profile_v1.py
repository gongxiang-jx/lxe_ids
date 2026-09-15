"""Measure paired classifier-only latency for the frozen compact/full models."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from p1_4_topk_latency_robustness_audit_20260822 import (  # noqa: E402
    DATASET_STREAM_OFFSET,
    _thread_context,
    deterministic_sample_indices,
    robust_summary,
)


OUTPUT_DIR = ROOT / "outputs" / "research" / "selector_paper_algorithm_downstream_v1_20260827"
FINAL = OUTPUT_DIR / "final_evaluation_v1_20260827.json"
FINAL_VERIFICATION = OUTPUT_DIR / "final_evaluation_v1_20260827_verification.json"
JSON_OUT = OUTPUT_DIR / "latency_profile_v1_20260827.json"
CSV_OUT = OUTPUT_DIR / "latency_profile_v1_20260827.csv"
DATASETS = ("main", "aux", "edge")
SEED = 20260827
N_SESSIONS = 5
N_MEASURED_PASSES = 4
N_WARMUP_PASSES = 1
MAX_SAMPLE_ROWS = 64
BOOTSTRAP_DRAWS = 10000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def measure(dataset: str, final: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    compact_result = final["datasets"][dataset]
    compact_path = ROOT / compact_result["model_path"]
    full_path = ROOT / "outputs" / "models" / f"baseline_{dataset}_lightgbm_full_v2.joblib"
    compact = joblib.load(compact_path)
    full = joblib.load(full_path)
    compact_features = list(compact_result["selected_features"])
    val_path = ROOT / "data" / "splits" / f"{dataset}_val_select.csv"
    val = pd.read_csv(val_path, low_memory=False)
    full_features = list(getattr(full, "feature_name_", [])) or [column for column in val.columns if column != "label"]
    models = {
        "LXE-IDS": {"model": compact, "features": compact_features, "path": compact_path},
        "lightgbm_full": {"model": full, "features": full_features, "path": full_path},
    }
    sample_indices = deterministic_sample_indices(
        len(val), dataset, seed=SEED, max_rows=MAX_SAMPLE_ROWS,
    )
    sampled = val.iloc[sample_indices].reset_index(drop=True)
    for specification in models.values():
        specification["rows"] = [
            sampled.loc[[index], specification["features"]]
            for index in range(len(sampled))
        ]
    rng = np.random.default_rng(SEED + DATASET_STREAM_OFFSET[dataset])
    raw: list[dict[str, Any]] = []
    values: dict[str, list[float]] = {name: [] for name in models}
    session_values = {
        session: {name: [] for name in models} for session in range(N_SESSIONS)
    }
    previous_gc = gc.isenabled()
    try:
        with _thread_context():
            for session in range(N_SESSIONS):
                for _ in range(N_WARMUP_PASSES):
                    for name_raw in rng.permutation(list(models)):
                        specification = models[str(name_raw)]
                        for row in specification["rows"]:
                            specification["model"].predict(row)
                gc.disable()
                for pass_index in range(N_MEASURED_PASSES):
                    for sample_position_raw in rng.permutation(len(sampled)):
                        sample_position = int(sample_position_raw)
                        for order_position, name_raw in enumerate(rng.permutation(list(models))):
                            name = str(name_raw)
                            specification = models[name]
                            started = time.perf_counter_ns()
                            specification["model"].predict(
                                specification["rows"][sample_position]
                            )
                            elapsed = (time.perf_counter_ns() - started) / 1_000_000.0
                            if not math.isfinite(elapsed) or elapsed <= 0.0:
                                raise RuntimeError("invalid timing")
                            values[name].append(elapsed)
                            session_values[session][name].append(elapsed)
                            raw.append({
                                "dataset_key": dataset,
                                "session": session,
                                "pass": pass_index,
                                "sample_position": sample_position,
                                "source_row_index": int(sample_indices[sample_position]),
                                "model_order_position": int(order_position),
                                "model": name,
                                "elapsed_ms": elapsed,
                            })
                if previous_gc:
                    gc.enable()
                gc.collect()
    finally:
        if previous_gc and not gc.isenabled():
            gc.enable()
    summaries = {}
    for name in models:
        summaries[name] = robust_summary(values[name])
        summaries[name]["session_p50_ms"] = [
            float(np.median(session_values[session][name]))
            for session in range(N_SESSIONS)
        ]
    return {
        "dataset_key": dataset,
        "sample_indices": sample_indices,
        "n_rows_sampled": int(len(sampled)),
        "measurements_per_model": int(len(values["LXE-IDS"])),
        "latency_summary": summaries,
        "models": {
            name: {
                "path": str(specification["path"].relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256(specification["path"]),
                "features": specification["features"],
                "serialized_size_mib": float(specification["path"].stat().st_size / (1024 * 1024)),
            }
            for name, specification in models.items()
        },
        "val_select_hash": sha256(val_path),
    }, raw


def equivalence(raw: pd.DataFrame, dataset: str) -> dict[str, Any]:
    selected = raw[raw["dataset_key"] == dataset]
    paired = selected.pivot_table(
        index=["session", "pass", "sample_position", "source_row_index"],
        columns="model",
        values="elapsed_ms",
        aggfunc="first",
    ).reset_index()
    if paired[["LXE-IDS", "lightgbm_full"]].isna().any().any():
        raise ValueError(f"{dataset}: incomplete timing pairs")
    compact = paired["LXE-IDS"].to_numpy(float)
    full = paired["lightgbm_full"].to_numpy(float)
    compact_p50, full_p50 = float(np.median(compact)), float(np.median(full))
    margin = max(0.05, 0.05 * min(compact_p50, full_p50))
    rng = np.random.default_rng(SEED + 5000 + DATASET_STREAM_OFFSET[dataset])
    sessions = sorted(int(value) for value in paired["session"].unique())
    by_session = {
        session: paired[paired["session"] == session][["LXE-IDS", "lightgbm_full"]].to_numpy(float)
        for session in sessions
    }
    draws = np.empty(BOOTSTRAP_DRAWS, dtype=float)
    for index in range(BOOTSTRAP_DRAWS):
        compact_parts, full_parts = [], []
        for session_raw in rng.choice(sessions, size=len(sessions), replace=True):
            block = by_session[int(session_raw)]
            row_indices = rng.integers(0, len(block), size=len(block))
            compact_parts.append(block[row_indices, 0])
            full_parts.append(block[row_indices, 1])
        draws[index] = np.median(np.concatenate(full_parts)) - np.median(np.concatenate(compact_parts))
    low, high = np.quantile(draws, [0.025, 0.975])
    if low >= -margin and high <= margin:
        classification = "practically_equivalent"
    elif low > margin:
        classification = "compact_materially_faster"
    elif high < -margin:
        classification = "full_materially_faster"
    else:
        classification = "inconclusive_against_equivalence_margin"
    return {
        "compact_p50_ms": compact_p50,
        "full_p50_ms": full_p50,
        "difference_full_minus_compact_ms": full_p50 - compact_p50,
        "practical_margin_ms": margin,
        "bootstrap_ci95_difference_ms": [float(low), float(high)],
        "classification": classification,
        "paired_blocks": int(len(paired)),
        "sessions": int(len(sessions)),
        "bootstrap_draws": BOOTSTRAP_DRAWS,
    }


def run() -> None:
    if JSON_OUT.exists() or CSV_OUT.exists():
        raise FileExistsError("refusing to overwrite latency outputs")
    final = json.loads(FINAL.read_text(encoding="utf-8"))
    verification = json.loads(FINAL_VERIFICATION.read_text(encoding="utf-8"))
    if verification.get("status") != "verified":
        raise ValueError("final evaluation must be independently verified")
    datasets, raw_rows = {}, []
    for dataset in DATASETS:
        summary, rows = measure(dataset, final)
        datasets[dataset] = summary
        raw_rows.extend(rows)
    raw_frame = pd.DataFrame(raw_rows)
    for dataset in DATASETS:
        datasets[dataset]["paired_equivalence"] = equivalence(raw_frame, dataset)
    raw_frame.to_csv(CSV_OUT, index=False)
    report = {
        "schema_version": "selector_paper_algorithm_latency_profile_v1",
        "final_evaluation_sha256": sha256(FINAL),
        "final_verification_sha256": sha256(FINAL_VERIFICATION),
        "runner_path": str(Path(__file__).resolve().relative_to(ROOT)).replace("\\", "/"),
        "runner_sha256": sha256(Path(__file__).resolve()),
        "profile": {
            "sessions": N_SESSIONS,
            "measured_passes": N_MEASURED_PASSES,
            "warmup_passes": N_WARMUP_PASSES,
            "sample_rows": MAX_SAMPLE_ROWS,
            "single_thread": True,
            "timer": "time.perf_counter_ns",
        },
        "datasets": datasets,
        "test_split_accessed": False,
        "claim_boundary": "single-thread one-row classifier-only laptop proxy; excludes feature acquisition and end-to-end gateway cost",
        "raw_csv_sha256": sha256(CSV_OUT),
        "status": "complete",
    }
    JSON_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({dataset: datasets[dataset]["paired_equivalence"] for dataset in DATASETS}, indent=2), flush=True)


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
