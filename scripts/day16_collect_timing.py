"""Collect training_time_sec across outputs/tables/*.json.

Aggregates per-dataset training time and Day-16 extra time, then writes
outputs/timing_log.json with a wall-clock estimate (in minutes).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import config


def walk_training_times(obj: Any, found: list[tuple[str, float]],
                         path: str = "") -> None:
    """Recursively pull every numeric ``training_time_sec`` from a JSON tree."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            sub_path = f"{path}.{k}" if path else k
            if k == "training_time_sec" and isinstance(v, (int, float)):
                found.append((sub_path, float(v)))
            else:
                walk_training_times(v, found, sub_path)
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            walk_training_times(item, found, f"{path}[{i}]")


def dataset_of(filename: str) -> str:
    """Map filename to dataset key (main / aux / edge / day16 / unknown)."""
    name = filename.lower()
    if name.startswith("day16_"):
        return "day16"
    for prefix in ("main_", "aux_", "edge_"):
        if name.startswith(prefix):
            return prefix.rstrip("_")
    return "unknown"


def run(dry_run: bool = False) -> dict:
    table_dir = config.OUTPUT_TABLE_DIR
    files = sorted(table_dir.glob("*.json"))
    breakdown: dict[str, list[dict]] = {
        "main": [], "aux": [], "edge": [], "day16": [], "unknown": [],
    }
    grand_total = 0.0
    for fp in files:
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        found: list[tuple[str, float]] = []
        walk_training_times(data, found)
        if not found:
            continue
        ds = dataset_of(fp.name)
        for path, val in found:
            breakdown[ds].append({
                "file": fp.name,
                "path": path,
                "training_time_sec": round(val, 2),
            })
            grand_total += val
    totals = {f"total_sec_{ds}": round(sum(e["training_time_sec"]
                                            for e in entries), 2)
              for ds, entries in breakdown.items()
              if ds in ("main", "aux", "edge")}
    totals["day16_extra_sec"] = round(
        sum(e["training_time_sec"] for e in breakdown["day16"]), 2,
    )
    totals["grand_total_sec"] = round(grand_total, 2)
    totals["wall_clock_estimate_min"] = round(grand_total / 60.0, 2)
    out = {
        "summary": totals,
        "breakdown": breakdown,
        "files_scanned": len(files),
    }
    out_path = ROOT / "outputs" / "timing_log.json"
    if dry_run:
        print(json.dumps(totals, indent=2))
        return out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(out, indent=2, ensure_ascii=False, sort_keys=False),
        encoding="utf-8",
    )
    print(f"[timing] Saved {out_path}")
    print(json.dumps(totals, indent=2))
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    run(dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
