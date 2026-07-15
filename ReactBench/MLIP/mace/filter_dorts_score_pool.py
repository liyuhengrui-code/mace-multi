#!/usr/bin/env python3
"""Build an audited remaining DORTS score pool by excluding selected keys."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Sequence


SCORE_FIELDS = ("force_std_mean", "force_std_max", "energy_std")


def manifest_keys(paths: Sequence[Path]) -> set[str]:
    keys: set[str] = set()
    for path in paths:
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                key = row.get("dorts_key") or row.get("key") or ""
                if not key:
                    raise ValueError(f"empty key in exclusion manifest {path}")
                keys.add(key)
    return keys


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--exclude-manifest", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-input", type=int, required=True)
    parser.add_argument("--expected-output", type=int, required=True)
    args = parser.parse_args(argv)

    excluded = manifest_keys(args.exclude_manifest)
    seen: set[str] = set()
    matched: set[str] = set()
    input_count = 0
    output_count = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    try:
        with args.scores.open(newline="", encoding="utf-8") as source, temporary.open(
            "w", newline="", encoding="utf-8"
        ) as destination:
            reader = csv.DictReader(source)
            if not reader.fieldnames or "dorts_key" not in reader.fieldnames:
                raise ValueError("score CSV must contain dorts_key")
            writer = csv.DictWriter(destination, fieldnames=reader.fieldnames)
            writer.writeheader()
            for row in reader:
                key = row.get("dorts_key", "")
                if not key or key in seen:
                    raise ValueError(f"empty or duplicate score key: {key}")
                for field in SCORE_FIELDS:
                    if not math.isfinite(float(row[field])):
                        raise ValueError(f"non-finite {field} for {key}")
                seen.add(key)
                input_count += 1
                if key in excluded:
                    matched.add(key)
                    continue
                writer.writerow(row)
                output_count += 1

        if input_count != args.expected_input:
            raise ValueError(f"input count {input_count} != expected {args.expected_input}")
        missing = excluded - matched
        if missing:
            raise ValueError(f"{len(missing)} excluded keys were absent from the score pool")
        if output_count != args.expected_output:
            raise ValueError(f"output count {output_count} != expected {args.expected_output}")
        if output_count != input_count - len(excluded):
            raise ValueError("score difference count is inconsistent with exclusion key count")
        temporary.replace(args.output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise

    summary = {
        "status": "passed",
        "input": str(args.scores),
        "output": str(args.output),
        "input_count": input_count,
        "input_unique_keys": len(seen),
        "excluded_count": len(excluded),
        "matched_excluded_count": len(matched),
        "output_count": output_count,
        "output_unique_keys": output_count,
    }
    summary_path = args.output.with_suffix(".filter_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
