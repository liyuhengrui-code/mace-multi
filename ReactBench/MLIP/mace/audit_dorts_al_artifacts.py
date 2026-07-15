#!/usr/bin/env python3
"""Fail-fast consistency checks for DORTS active-learning artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import h5py
import numpy as np


def rows(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        yield from csv.DictReader(handle)


def keys(path: Path) -> list[str]:
    return [(row.get("dorts_key") or row.get("key") or "") for row in rows(path)]


def audit_manifest(path: Path, expected: int | None) -> dict:
    all_rows = list(rows(path))
    all_keys = [(row.get("dorts_key") or row.get("key") or "") for row in all_rows]
    assert all(all_keys), "manifest contains empty keys"
    assert len(all_keys) == len(set(all_keys)), "manifest contains duplicate keys"
    if expected is not None:
        assert len(all_rows) == expected, f"manifest count {len(all_rows)} != {expected}"
    return {"count": len(all_rows), "unique_keys": len(set(all_keys)),
            "config_type_counts": dict(sorted(Counter(row.get("config_type", "") for row in all_rows).items())),
            "unique_parents": len({row.get("parent_id", "") for row in all_rows})}


def audit_scores(path: Path, expected: int | None) -> dict:
    count = 0; seen = set(); values = []
    for row in rows(path):
        key = row.get("dorts_key", "")
        assert key and key not in seen, f"empty or duplicate score key: {key}"
        seen.add(key)
        for field in ("force_std_mean", "force_std_max", "energy_std"):
            assert math.isfinite(float(row[field])), f"non-finite {field} for {key}"
        assert float(row["force_std_max"]) + 1e-15 >= float(row["force_std_mean"])
        values.append(float(row["force_std_mean"])); count += 1
    if expected is not None:
        assert count == expected, f"score count {count} != {expected}"
    quantiles = np.quantile(np.asarray(values), [0.5, 0.7, 0.99]).tolist()
    return {"count": count, "unique_keys": len(seen),
            "force_std_mean_quantiles": {"p50": quantiles[0], "p70": quantiles[1], "p99": quantiles[2]}}


def audit_selection(scores_path: Path, selected_path: Path, expected: int) -> dict:
    score_values = [float(row["force_std_mean"]) for row in rows(scores_path)]
    p50, p70, p99 = np.quantile(np.asarray(score_values), [0.5, 0.7, 0.99])
    selected = list(rows(selected_path)); selected_keys = [row["dorts_key"] for row in selected]
    assert len(selected) == expected and len(selected_keys) == len(set(selected_keys))
    buckets = Counter(row["selection_bucket"] for row in selected)
    target = {"top_below_p99": round(expected * 0.5),
              "mid_p50_p70": round(expected * 0.3),
              "coverage_reserve": expected - round(expected * 0.5) - round(expected * 0.3)}
    assert buckets == Counter(target), f"selection bucket mismatch: {buckets} != {target}"
    assert all(float(row["force_std_mean"]) < p99 for row in selected), "p99 extreme was selected"
    middle = [row for row in selected if row["selection_bucket"] == "mid_p50_p70"]
    assert all(p50 <= float(row["force_std_mean"]) <= p70 for row in middle)
    return {"count": len(selected), "bucket_counts": dict(sorted(buckets.items())),
            "p99_selected": 0, "unique_parents": len({row["parent_id"] for row in selected}),
            "config_type_counts": dict(sorted(Counter(row["config_type"] for row in selected).items()))}


def audit_h5(directory: Path, expected: int | None) -> dict:
    count = 0; seen = set(); types = Counter()
    for path in sorted(directory.glob("*.h5")):
        with h5py.File(path, "r") as handle:
            for batch in handle.values():
                for group in batch.values():
                    raw = group["dorts_key"][()]
                    key = raw.decode() if isinstance(raw, bytes) else str(raw)
                    assert key and key not in seen, f"empty or duplicate H5 key: {key}"
                    seen.add(key); count += 1
                    raw_type = group["config_type"][()]
                    types[raw_type.decode() if isinstance(raw_type, bytes) else str(raw_type)] += 1
                    assert np.isfinite(group["positions"][()]).all()
                    assert np.isfinite(group["energy"][()]).all()
                    assert np.isfinite(group["forces"][()]).all()
    if expected is not None:
        assert count == expected, f"H5 count {count} != {expected}"
    return {"count": count, "unique_keys": len(seen), "config_type_counts": dict(sorted(types.items()))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="kind", required=True)
    for name in ("manifest", "scores", "h5"):
        item = sub.add_parser(name); item.add_argument("path", type=Path); item.add_argument("--expected", type=int)
    item = sub.add_parser("selection"); item.add_argument("--scores", type=Path, required=True)
    item.add_argument("--selected", type=Path, required=True); item.add_argument("--expected", type=int, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.kind == "manifest": result = audit_manifest(args.path, args.expected)
    elif args.kind == "scores": result = audit_scores(args.path, args.expected)
    elif args.kind == "h5": result = audit_h5(args.path, args.expected)
    else: result = audit_selection(args.scores, args.selected, args.expected)
    result = {"status": "passed", "kind": args.kind, **result}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2)); return 0


if __name__ == "__main__": raise SystemExit(main())
