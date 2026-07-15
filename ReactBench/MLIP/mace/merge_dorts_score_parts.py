#!/usr/bin/env python3
"""Merge GPU-sharded DORTS committee score CSVs with strict coverage checks."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected", type=int, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set(); count = 0; fields = None; types: Counter = Counter(); files: Counter = Counter()
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = None
        for part in args.parts:
            with part.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                if fields is None:
                    fields = reader.fieldnames
                    writer = csv.DictWriter(output, fieldnames=fields)
                    writer.writeheader()
                elif reader.fieldnames != fields:
                    raise ValueError(f"field mismatch in {part}")
                for row in reader:
                    key = row.get("dorts_key", "")
                    if not key or key in seen:
                        raise ValueError(f"empty or duplicate dorts_key: {key}")
                    for name in ("force_std_mean", "force_std_max", "energy_std"):
                        if not math.isfinite(float(row[name])):
                            raise ValueError(f"non-finite {name} for {key}")
                    seen.add(key); count += 1
                    types[row.get("config_type", "")] += 1
                    files[row.get("h5_file", "")] += 1
                    writer.writerow(row)
    if count != args.expected:
        raise ValueError(f"merged count {count} != expected {args.expected}")
    summary = {"status": "passed", "parts": [str(path) for path in args.parts],
               "output": str(args.output), "count": count, "unique_keys": len(seen),
               "h5_file_count": len(files), "config_type_counts": dict(sorted(types.items()))}
    args.output.with_suffix(".merge_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2)); return 0


if __name__ == "__main__": raise SystemExit(main())
