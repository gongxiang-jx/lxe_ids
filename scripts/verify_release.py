"""Verify public result consistency and recompute reported metrics from JSON."""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def relative(path):
    return path.relative_to(ROOT).as_posix()


def macro_f1(matrix):
    tn, fp, fn, tp = [int(matrix[x]) for x in ("tn", "fp", "fn", "tp")]
    positive = 2 * tp / (2 * tp + fp + fn)
    negative = 2 * tn / (2 * tn + fp + fn)
    return (positive + negative) / 2


def count_metrics(matrix):
    tn, fp, fn, tp = [int(matrix[x]) for x in ("tn", "fp", "fn", "tp")]
    total = tn + fp + fn + tp
    denominator = math.sqrt(
        (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    )
    return {
        "accuracy": (tn + tp) / total,
        "precision_attack": tp / (tp + fp),
        "recall_attack": tp / (tp + fn),
        "f1_attack": 2 * tp / (2 * tp + fp + fn),
        "macro_f1": macro_f1(matrix),
        "mcc": ((tp * tn) - (fp * fn)) / denominator if denominator else 0.0,
        "tpr": tp / (tp + fn),
        "fpr": fp / (fp + tn),
        "fnr": fn / (tp + fn),
    }


def close(left, right, tolerance=1e-13):
    return abs(float(left) - float(right)) <= tolerance


def select_threshold(rows):
    """Reconstruct the declared validation/test tie rule from an export."""
    return sorted(
        rows,
        key=lambda row: (
            -float(row["macro_f1"]),
            -float(row["tpr"]),
            float(row["fpr"]),
            float(row["threshold"]),
        ),
    )[0]


def main():
    checks = []

    def check(name, condition):
        if not condition:
            raise SystemExit("FAIL: " + name)
        checks.append(name)

    actual = {
        path.relative_to(ROOT).as_posix(): path
        for path in ROOT.rglob("*") if path.is_file()
        and path.relative_to(ROOT).parts[0]
        not in {"build", ".matplotlib-cache", ".git"}
        and "__pycache__" not in path.relative_to(ROOT).parts
        and path.suffix != ".pyc"
    }
    allowed = {".py", ".json", ".md", ".txt", ".pdf", ".eps", ".png"}
    allowed_extensionless = {".gitignore", ".gitattributes"}
    check("only authorized file types", all(
        path.suffix.lower() in allowed or relative(path) in allowed_extensionless
        for path in actual.values()
    ))
    forbidden_names = ("ledger", "report", "manuscript", "paper.pdf", "paper.tex")
    check("no ledger, report, or manuscript", not any(
        token in name.lower() for name in actual for token in forbidden_names
    ))
    forbidden_text = (
        "official_test_partitions_" + "historically_accessed",
        "post_hoc_protocol_" + "revision_reanalysis",
        "retrospective_train_val_" + "development_pending_independent_verification",
        "\"historical_" + "exposure\"",
    )
    # The archived selector verifier contains a legacy record-schema literal.
    # Its scope is documented in the manifest; it is not a current claim.
    archived_verifier = "scripts/research/verify_selector_paper_algorithm_v1.py"
    textual = [
        p for p in actual.values()
        if p.suffix in {".py", ".json"}
        and p.name != "verify_release.py"
        and relative(p) != archived_verifier
    ]
    check("corrected method-history metadata", not any(
        token in p.read_text(encoding="utf-8")
        for p in textual for token in forbidden_text
    ))

    check("selector verifier included", (ROOT / archived_verifier).is_file())
    check("baseline training module included", (ROOT / "src" / "train.py").is_file())
    check("public documentation included", (ROOT / "README.md").is_file())
    check("installation requirements included",
          (ROOT / "requirements.txt").is_file())
    check("repository exclusions included", (ROOT / ".gitignore").is_file())
    check("checkout rules included", (ROOT / ".gitattributes").is_file())

    environment = read("environment.json")
    captured = environment["executed_environment"]["packages"]
    requirements = [
        line.strip()
        for line in (ROOT / "requirements.txt").read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    pinned = dict(
        line.split("==", 1) for line in requirements if "==" in line
    )
    for package in (
        "numpy",
        "pandas",
        "scikit-learn",
        "lightgbm",
        "threadpoolctl",
    ):
        check("recorded requirement " + package,
              pinned.get(package) == captured[package])
    for package in ("scipy", "matplotlib", "joblib"):
        check("unrecorded requirement " + package,
              package in requirements and package not in pinned)
    check("optional xgboost not required", not any(
        line.split("=", 1)[0].strip() == "xgboost"
        for line in requirements
    ))

    ignored = set(
        line.strip()
        for line in (ROOT / ".gitignore").read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    )
    check("generated and local artifacts ignored", {
        "__pycache__/",
        "*.pyc",
        ".venv/",
        "build/",
        "data/",
        "outputs/",
        "*.joblib",
        "*.npz",
    } <= ignored)

    attributes = set(
        line.strip()
        for line in (ROOT / ".gitattributes").read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    )
    check("stable text and binary checkout rules", {
        "* -text",
        "*.eps binary",
        "*.pdf binary",
        "*.png binary",
    } <= attributes)

    verification_summary = read("verification_results.json")
    selector_verification = verification_summary["selector"]["result"]
    recorded_verifier = ROOT / selector_verification["verifier"]
    check("selector verifier binding", recorded_verifier.is_file()
          and sha(recorded_verifier) == selector_verification["verifier_sha256"])

    threshold = read("threshold_authority.json")
    candidates = threshold["candidates"]
    check("threshold candidate count", len(candidates) == 5994)
    groups = {}
    for row in candidates:
        groups.setdefault((row["dataset"], row["partition"]), []).append(row)
        matrix = row["confusion_matrix"]
        check("threshold Macro-F1", close(macro_f1(matrix), row["macro_f1"]))
        tn, fp, fn, tp = [matrix[x] for x in ("tn", "fp", "fn", "tp")]
        check("threshold TPR", close(tp / (tp + fn), row["tpr"]))
        check("threshold FPR", close(fp / (fp + tn), row["fpr"]))
    check("six complete threshold curves",
          len(groups) == 6 and all(len(rows) == 999 for rows in groups.values()))
    for dataset, point in threshold["operating_points"].items():
        validation_rows = groups[(dataset, "val_select")]
        test_rows = groups[(dataset, "test")]
        check(dataset + " validation threshold rule",
              float(point["validation_owned_threshold"])
              == float(select_threshold(validation_rows)["threshold"]))
        check(dataset + " test diagnostic threshold rule",
              float(point["test_owned_threshold"])
              == float(select_threshold(test_rows)["threshold"]))
        test = {row["threshold"]: row["macro_f1"]
                for row in test_rows}
        check(dataset + " policy point", close(test[.5], point["canonical_test_macro_f1"]))
        check(dataset + " validation point", close(
            test[float(point["validation_owned_threshold"])],
            point["validation_owned_test_macro_f1"]))
        check(dataset + " oracle point", close(
            test[float(point["test_owned_threshold"])],
            point["test_owned_test_macro_f1"]))

    budget = read("budget_and_construction.json")
    check("budget row count", len(budget["budget_candidates"]) == 13)
    check("construction row count", len(budget["construction_candidates"]) == 15)
    for row in budget["budget_candidates"] + budget["construction_candidates"]:
        matrix = {key: row[key] for key in ("tn", "fp", "fn", "tp")}
        reconstructed = count_metrics(matrix)
        for metric in ("macro_f1", "mcc", "tpr", "fpr", "fnr", "accuracy"):
            check("candidate " + metric,
                  close(reconstructed[metric], row[metric]))
        check("candidate sample count",
              sum(matrix.values()) == row["n_test_rows"])
        feature_entry = budget["feature_lists"][
            row["dataset"] + "__" + row["candidate_id"]
        ]
        check("candidate realized k",
              len(feature_entry) == row["realized_k"])
    check("budget verification record",
          budget["verification"]["status"] == "PASS"
          and budget["verification"]["n_pass"] == budget["verification"]["n_total"])

    final = read("final_evaluation.json")
    calibration_export = read("calibration.json")
    latency_export = read("latency.json")
    data_sources = read("data_sources.json")
    required_split_names = {
        "train",
        "val_select",
        "val_calib",
        "test",
        "preprocess_metadata",
    }
    for dataset in ("main", "aux", "edge"):
        expected_hashes = data_sources["expected_split_hashes"][dataset]
        expected_names = {
            f"data/splits/{dataset}_{name}.csv"
            if name != "preprocess_metadata"
            else f"data/splits/{dataset}_preprocess_metadata.json"
            for name in required_split_names
        }
        check(dataset + " complete split hash index",
              set(expected_hashes) == expected_names)
        check(dataset + " split hash format",
              all(
                  isinstance(value, str)
                  and len(value) == 64
                  and all(char in "0123456789abcdef"
                          for char in value.lower())
                  for value in expected_hashes.values()
              ))
        final_record = final["datasets"][dataset]
        for path, expected_hash in expected_hashes.items():
            if path.endswith("_val_calib.csv"):
                observed_hash = calibration_export["datasets"][dataset][
                    "input_hashes"
                ][path]
            else:
                observed_hash = final_record["input_hashes"][path]
            check(dataset + " split hash binding " + path,
                  observed_hash == expected_hash)

    for dataset, record in final["datasets"].items():
        reconstructed = count_metrics(record["confusion_matrix"])
        for metric in (
            "accuracy",
            "precision_attack",
            "recall_attack",
            "f1_attack",
            "macro_f1",
            "mcc",
        ):
            check(dataset + " final " + metric,
                  close(reconstructed[metric],
                        record["test_metrics"][metric]))
        check(dataset + " final sample count",
              sum(record["confusion_matrix"].values())
              == record["n_test_samples"])
        check(dataset + " final feature count",
              len(record["selected_features"]) == record["k_star"])
        check(dataset + " terminal isolation",
              record["test_used_for_selection_or_fitting"] is False)

    for dataset, record in calibration_export["datasets"].items():
        metrics = record["test_metrics"]
        check(dataset + " calibration ECE arithmetic", close(
            metrics["ece_before"] - metrics["ece_after"],
            metrics["ece_improvement"],
        ))
        check(dataset + " calibration Brier arithmetic", close(
            metrics["brier_before"] - metrics["brier_after"],
            metrics["brier_improvement"],
        ))
        check(dataset + " calibration terminal count",
              metrics["n_test_samples"]
              == final["datasets"][dataset]["n_test_samples"])
        check(dataset + " calibration model binding",
              record["model_sha256"]
              == final["datasets"][dataset]["model_sha256"])
        check(dataset + " calibration interface binding",
              record["selected_features"]
              == final["datasets"][dataset]["selected_features"])
        check(dataset + " calibration isolation",
              record["test_used_for_method_selection_or_fitting"] is False)

    field = read("field_interventions.json")
    for dataset, interventions in field["interventions"].items():
        for name, record in interventions.items():
            reconstructed = count_metrics(record["confusion_matrix"])
            for metric in (
                "accuracy",
                "precision_attack",
                "recall_attack",
                "f1_attack",
                "macro_f1",
                "mcc",
            ):
                check(dataset + "/" + name + " " + metric,
                      close(reconstructed[metric],
                            record["metrics"][metric]))
            check(dataset + "/" + name + " k",
                  len(record["features"]) == record["k"])

    recurrence = read("representation_recurrence.json")["recurrence"]
    for dataset, spaces in recurrence.items():
        for space, record in spaces.items():
            check(dataset + "/" + space + " recurrence", close(
                record["matching_test_rows"] / record["total_test_rows"],
                record["fraction"]))

    paper = read("paper_results.json")
    figures = read("figure_data.json")
    check("paper title", paper["paper_title"] ==
          "Auditing Decision Authority in IoT/IIoT Intrusion-Detection Evaluation")
    check("paper final-evaluation binding",
          paper["partitions_and_final_models"] == final["datasets"])
    check("paper threshold binding",
          paper["threshold_operating_points"] == threshold["operating_points"])
    check("paper field-intervention binding",
          paper["field_interventions"] == field["interventions"])
    check("paper recurrence binding",
          paper["representation_recurrence"] == recurrence)
    for dataset, record in calibration_export["datasets"].items():
        paper_calibration = paper["calibration_replay"][dataset]
        source_metrics = record["test_metrics"]
        for metric in (
            "ece_before",
            "ece_after",
            "brier_before",
            "brier_after",
        ):
            check(dataset + " paper calibration " + metric,
                  close(paper_calibration[metric],
                        source_metrics[metric]))
        for method in ("platt", "isotonic"):
            source_oof = record["selection"]["oof_results"][method]
            check(dataset + " paper calibration " + method + " ECE",
                  close(paper_calibration["oof"][method]["ece"],
                        source_oof["oof_ece"]))
            check(dataset + " paper calibration " + method + " Brier",
                  close(paper_calibration["oof"][method]["brier"],
                        source_oof["oof_brier"]))

    matched = paper["matched_ton_iot"]
    final_main = final["datasets"]["main"]
    latency_main = latency_export["datasets"]["main"]
    compact_latency = latency_main["latency_summary"]["LXE-IDS"]
    full_latency = latency_main["latency_summary"]["lightgbm_full"]
    compact_model = latency_main["models"]["LXE-IDS"]
    full_model = latency_main["models"]["lightgbm_full"]
    full_budget = next(
        row for row in budget["budget_candidates"]
        if row["dataset"] == "main" and row["is_full_input"]
    )
    check("TON matched compact field count",
          matched["compact"]["fields"] == len(final_main["selected_features"]))
    for paper_name, source_name in (
        ("macro_f1", "macro_f1"),
        ("recall", "recall_attack"),
        ("average_precision", "pr_auc"),
        ("mcc", "mcc"),
    ):
        check("TON matched compact " + paper_name, close(
            matched["compact"][paper_name],
            final_main["test_metrics"][source_name],
        ))
    check("TON matched compact latency", close(
        matched["compact"]["p50_ms"], compact_latency["p50_ms"]))
    check("TON matched compact size", close(
        matched["compact"]["serialized_size_mib"],
        compact_model["serialized_size_mib"],
    ))
    check("TON matched compact model", compact_model["sha256"]
          == final_main["model_sha256"])
    check("TON matched full field count",
          matched["full"]["fields"] == len(full_model["features"])
          == full_budget["realized_k"])
    check("TON matched full Macro-F1", close(
        matched["full"]["macro_f1"], full_budget["macro_f1"]))
    check("TON matched full MCC", close(
        matched["full"]["mcc"], full_budget["mcc"]))
    check("TON matched full latency", close(
        matched["full"]["p50_ms"], full_latency["p50_ms"]))
    check("TON matched full size", close(
        matched["full"]["serialized_size_mib"],
        full_model["serialized_size_mib"],
    ))
    check("TON matched latency interval",
          matched["full_minus_compact_latency_interval_ms"]
          == latency_main["paired_equivalence"][
              "bootstrap_ci95_difference_ms"
          ])
    check("Fig2 binding", figures["Fig2"]["operating_points"] ==
          paper["threshold_operating_points"]["aux"])
    for partition in ("val_select", "test"):
        expected_curve = [
            {
                "threshold": row["threshold"],
                "macro_f1": row["macro_f1"],
            }
            for row in groups[("aux", partition)]
        ]
        check("Fig2 " + partition + " curve binding",
              figures["Fig2"]["curves"][partition] == expected_curve)

    selector_public = read("selector_decisions.json")
    for dataset in ("main", "aux", "edge"):
        budget_rows = [
            row for row in budget["budget_candidates"]
            if row["dataset"] == dataset and not row["is_full_input"]
        ]
        budget_rows.sort(key=lambda row: int(row["realized_k"]))
        full_row = next(
            row for row in budget["budget_candidates"]
            if row["dataset"] == dataset and row["is_full_input"]
        )
        figure_budget = figures["Fig3"][dataset]
        check(dataset + " Fig3 budget k binding",
              figure_budget["k"] == [
                  row["realized_k"] for row in budget_rows
              ])
        check(dataset + " Fig3 validation binding",
              figure_budget["validation"] == [
                  row["val_macro_f1"] for row in budget_rows
              ])
        check(dataset + " Fig3 held-out binding",
              figure_budget["test"] == [
                  row["macro_f1"] for row in budget_rows
              ])
        check(dataset + " Fig3 full-input binding",
              figure_budget["full_k"] == full_row["realized_k"]
              and figure_budget["full_test"] == full_row["macro_f1"])
        mi_selected = selector_public["datasets"][dataset][
            "route_results"
        ]["mi"]["selected_k"]
        check(dataset + " Fig3 MI-path selection binding",
              figure_budget["mi_selected_k"] == mi_selected)

    check("Fig3 binding", figures["Fig3"] == paper["budget_response"])
    edge = final["datasets"]["edge"]
    field_edge = field["interventions"]["edge"]
    selected_figure = figures["Fig4"]["selected"]
    check("Fig4 selected endpoint", selected_figure == {
        "features": edge["selected_features"],
        "macro_f1": edge["test_metrics"]["macro_f1"],
    })
    for name in ("single_mqtt_protoname", "remove_selected_mqtt_trio"):
        intervention = field_edge[name]
        expected_figure = {
            "features": intervention["features"],
            "macro_f1": intervention["metrics"]["macro_f1"],
            "confusion_matrix": intervention["confusion_matrix"],
        }
        check("Fig4 " + name + " binding",
              figures["Fig4"][name] == expected_figure)
    check("TON delta OP rounds to 0.0003", format(
        float(paper["threshold_operating_points"]["main"]["test_owned_test_macro_f1"])
        - float(paper["threshold_operating_points"]["main"]["canonical_test_macro_f1"]),
        ".4f") == "0.0003")

    sys.path.insert(0, str(ROOT / "scripts/audit"))
    from record_contract import check_trace
    cases = read("audit_cases.json")
    check("audit fixture scope",
          cases.get("record_kind") == "illustrative_static_checker_fixture"
          and cases.get("runtime_trace_recovered") is False
          and cases.get("covered_operations") == ["validation_threshold"])
    check("declared example record", not check_trace(cases["record_example"]))
    for expected_fault in cases["record_fault_examples"]:
        changed = copy.deepcopy(cases["record_example"])
        fault = expected_fault["injected_fault"]
        if fault == "test_label_threshold":
            changed["operations"][0]["observed_owner"] = "test"
            changed["operations"][0]["inputs"] = ["selection_scores", "test_labels"]
        elif fault == "test_derived_parent":
            changed["nodes"]["interface"]["parents"].append("test_labels")
        elif fault == "replaced_frozen_model":
            changed["nodes"]["model"]["sha256"] = "0" * 64
        elif fault == "changed_contract_version":
            changed["operations"][0]["contract_version"] = "unrecorded-contract"
        check("fault case " + fault,
              check_trace(changed) == expected_fault["failures"])
    print(f"PASS: {len(checks)} checks; 5,994 threshold rows and "
          "28 budget/construction candidates checked from public records")


if __name__ == "__main__":
    main()
