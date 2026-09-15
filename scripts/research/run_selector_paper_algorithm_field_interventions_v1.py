"""Run fixed-subspace field interventions for the frozen final routes."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Callable

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from evaluate import compute_detection_metrics  # noqa: E402


OUTPUT_DIR = ROOT / "outputs" / "research" / "selector_paper_algorithm_downstream_v1_20260827"
FINAL = OUTPUT_DIR / "final_evaluation_v1_20260827.json"
FINAL_VERIFICATION = OUTPUT_DIR / "final_evaluation_v1_20260827_verification.json"
OUTPUT = OUTPUT_DIR / "field_interventions_v1_20260827.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fit_score(
    dataset: str,
    final_result: dict[str, Any],
    features: list[str],
) -> dict[str, Any]:
    train_path = ROOT / "data" / "splits" / f"{dataset}_train.csv"
    test_path = ROOT / "data" / "splits" / f"{dataset}_test.csv"
    train = pd.read_csv(train_path, low_memory=False)
    test = pd.read_csv(test_path, low_memory=False)
    if not features or not set(features).issubset(train.columns) or not set(features).issubset(test.columns):
        raise ValueError(f"{dataset}: invalid intervention feature set")
    source_model = joblib.load(ROOT / final_result["model_path"])
    params = source_model.get_params(deep=False)
    params.update({"n_jobs": 1, "random_state": 42, "verbose": -1})
    model = lgb.LGBMClassifier(**params)
    model.fit(train[features], train["label"])
    score = np.asarray(model.predict_proba(test[features])[:, 1], dtype=float)
    prediction = (score >= 0.5).astype(np.int8)
    y = test["label"].to_numpy(dtype=np.int8)
    metric = compute_detection_metrics(y, prediction, score)
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {
        "features": features,
        "k": len(features),
        "metrics": metric,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "input_hashes": {
            str(path.relative_to(ROOT)).replace("\\", "/"): sha256(path)
            for path in (train_path, test_path)
        },
        "fit_contract": "refit on train with frozen final-model hyperparameters; no feature reselection or retuning",
    }


def run() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    final = json.loads(FINAL.read_text(encoding="utf-8"))
    final_verification = json.loads(FINAL_VERIFICATION.read_text(encoding="utf-8"))
    if final_verification.get("status") != "verified":
        raise ValueError("final evaluation must be independently verified")
    specifications: dict[str, dict[str, Callable[[list[str]], list[str]]]] = {
        "main": {
            "remove_selected_ports": lambda fields: [
                field for field in fields if field not in {"src_port", "dst_port"}
            ],
        },
        "aux": {
            "remove_sttl": lambda fields: [field for field in fields if field != "sttl"],
            "remove_sttl_and_ct_state_ttl": lambda fields: [
                field for field in fields if field not in {"sttl", "ct_state_ttl"}
            ],
        },
        "edge": {
            "single_mqtt_protoname": lambda _fields: ["mqtt.protoname"],
            "remove_selected_mqtt_trio": lambda fields: [
                field for field in fields
                if field not in {"mqtt.protoname", "mqtt.conack.flags", "mqtt.topic"}
            ],
        },
    }
    interventions: dict[str, Any] = {}
    for dataset, variants in specifications.items():
        selected = list(final["datasets"][dataset]["selected_features"])
        interventions[dataset] = {}
        for name, transform in variants.items():
            fields = transform(selected)
            if not fields or fields == selected:
                raise ValueError(f"{dataset}/{name}: invalid intervention feature set")
            interventions[dataset][name] = fit_score(
                dataset, final["datasets"][dataset], fields,
            )
    payload = {
        "schema_version": "selector_paper_algorithm_field_interventions_v1",
        "final_evaluation_sha256": sha256(FINAL),
        "final_verification_sha256": sha256(FINAL_VERIFICATION),
        "runner_path": str(Path(__file__).resolve().relative_to(ROOT)).replace("\\", "/"),
        "runner_sha256": sha256(Path(__file__).resolve()),
        "interventions": interventions,
        "test_access_scope": "Terminal metrics for fixed-parameter diagnostic refits.",
        "evidence_status": "recorded_post_freeze_diagnostic",
        "interpretation_boundary": "fixed-subspace ablations isolate dependence of the revised fitted route; they are not new independent validation or full-pipeline reselection",
        "status": "complete",
    }
    OUTPUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({
        dataset: {
            name: {"k": row["k"], "macro_f1": row["metrics"]["macro_f1"]}
            for name, row in variants.items()
        }
        for dataset, variants in interventions.items()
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
