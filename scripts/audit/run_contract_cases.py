"""Run the canonical declared-record case and four synthetic fault cases."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from record_contract import check_trace

ROOT = Path(__file__).resolve().parents[2]
CASES = json.loads((ROOT / "results/audit_cases.json").read_text(encoding="utf-8"))


def main():
    canonical = CASES["record_example"]
    if check_trace(canonical):
        raise SystemExit("Canonical record did not pass")
    for expected in CASES["record_fault_examples"]:
        changed = copy.deepcopy(canonical)
        fault = expected["injected_fault"]
        if fault == "test_label_threshold":
            changed["operations"][0]["observed_owner"] = "test"
            changed["operations"][0]["inputs"] = ["selection_scores", "test_labels"]
        elif fault == "test_derived_parent":
            changed["nodes"]["interface"]["parents"].append("test_labels")
        elif fault == "replaced_frozen_model":
            changed["nodes"]["model"]["sha256"] = "0" * 64
        elif fault == "changed_contract_version":
            changed["operations"][0]["contract_version"] = "unrecorded-contract"
        else:
            raise SystemExit("Unknown fault: " + fault)
        actual = check_trace(changed)
        if actual != expected["failures"]:
            raise SystemExit(f"Unexpected result for {fault}: {actual}")
    print("PASS: declared example record and four synthetic fault cases")


if __name__ == "__main__":
    main()
