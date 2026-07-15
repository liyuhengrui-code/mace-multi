#!/usr/bin/env python3
"""Create the authoritative AL manifest from the cleaned DORTS train H5."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import h5py

def numbered(path: Path | str) -> tuple[str, int]:
    stem = Path(path).stem
    prefix, _, tail = stem.rpartition("_")
    return prefix, int(tail) if tail.isdigit() else -1


def decode(group: h5py.Group, name: str) -> str:
    if name not in group:
        return ""
    value = group[name][()]
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    return "" if value is None or str(value) == "None" else str(value)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = sorted(args.train_dir.glob("*.h5"), key=numbered)
    if not files:
        raise FileNotFoundError(f"no H5 shards in {args.train_dir}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["index", "source_group", "source_subset", "key", "dorts_key", "parent_id",
              "config_type", "formula", "n_atoms", "split", "h5_file", "h5_batch", "h5_config"]
    count = 0; keys: set[str] = set(); types: Counter = Counter()
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields); writer.writeheader()
        for path in files:
            with h5py.File(path, "r") as handle:
                for batch_name in sorted(handle, key=lambda name: numbered(name)):
                    for config_name in sorted(handle[batch_name], key=lambda name: numbered(name)):
                        group = handle[batch_name][config_name]
                        key = decode(group, "dorts_key")
                        if not key:
                            raise ValueError(f"missing dorts_key in {path}:{batch_name}/{config_name}")
                        if key in keys:
                            raise ValueError(f"duplicate dorts_key: {key}")
                        keys.add(key); config_type = decode(group, "config_type"); types[config_type] += 1
                        writer.writerow({"index": count, "source_group": decode(group, "source_group") or "NMS",
                                         "source_subset": decode(group, "source_subset") or "NMS", "key": key,
                                         "dorts_key": key, "parent_id": decode(group, "parent_id"),
                                         "config_type": config_type, "formula": decode(group, "formula"),
                                         "n_atoms": int(group["atomic_numbers"].shape[0]), "split": "train_pool",
                                         "h5_file": path.name, "h5_batch": batch_name, "h5_config": config_name})
                        count += 1
    summary = {"train_dir": str(args.train_dir.resolve()), "count": count,
               "unique_keys": len(keys), "config_type_counts": dict(sorted(types.items()))}
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
