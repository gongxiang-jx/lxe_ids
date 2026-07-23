"""测量三套最终模型的单样本推理时延并给出保守边缘侧外推。

在 ``val_select`` 上测量 p50、p95 和 p99 时延，并给出 5、10、30 倍缩放下
的外推值。

输出：
  outputs/revision/tables/latency_profile_multibench.csv
  outputs/revision/json/latency_profile_multibench.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import config
from final_model import load_top_k_star_features
from revision_experiments.revision_paths import (
    REVISION_JSON,
    REVISION_TABLES,
    ensure_revision_dirs,
)

N_REPS = 100
DROP_WARMUP = 5
SCALE_FACTORS = (5, 10, 30)
DATASETS = ("main", "aux", "edge")
NAMES = {
    "main": "TON-IoT",
    "aux": "UNSW-NB15",
    "edge": "Edge-IIoTset",
}


def measure_ms(estimator, sample: pd.DataFrame, n_reps: int) -> dict:
    row = sample.iloc[[0]]
    times = []
    for _ in range(n_reps):
        t0 = time.perf_counter()
        _ = estimator.predict(row)
        times.append((time.perf_counter() - t0) * 1000.0)
    kept = times[DROP_WARMUP:] if len(times) > DROP_WARMUP else times
    arr = np.array(kept)
    return {
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "n_reps": n_reps,
        "n_kept": len(kept),
    }


def main() -> int:
    ensure_revision_dirs()
    rows = []
    detail = {}

    for key in DATASETS:
        model_path = config.MODEL_DIR / f"final_lgbm_{key}.joblib"
        if not model_path.exists():
            raise FileNotFoundError(model_path)
        model = joblib.load(model_path)
        _, feats = load_top_k_star_features(key)
        vs = pd.read_csv(config.SPLIT_DIR / f"{key}_val_select.csv")
        stats = measure_ms(model, vs[feats], N_REPS)
        row = {
            "dataset_key": key,
            "dataset": NAMES[key],
            "k_star": len(feats),
            **stats,
        }
        for sf in SCALE_FACTORS:
            row[f"extrap_p50_{sf}x_ms"] = round(stats["p50_ms"] * sf, 3)
            row[f"extrap_p95_{sf}x_ms"] = round(stats["p95_ms"] * sf, 3)
        rows.append(row)
        detail[key] = row

    df = pd.DataFrame(rows)
    csv_path = REVISION_TABLES / "latency_profile_multibench.csv"
    json_path = REVISION_JSON / "latency_profile_multibench.json"
    df.to_csv(csv_path, index=False, float_format="%.4f")
    json_path.write_text(
        json.dumps(
            {
                "hardware_note": (
                    "Laptop proxy only; not on Raspberry Pi / Jetson. "
                    "Extrapolation factors are conservative bounds, not measurements."
                ),
                "scale_factors": list(SCALE_FACTORS),
                "datasets": detail,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {csv_path}")
    print(df[["dataset", "p50_ms", "p95_ms", "extrap_p50_10x_ms"]].to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
