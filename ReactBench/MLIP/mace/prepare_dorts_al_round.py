#!/usr/bin/env python3
"""Merge DORTS AL manifests and prepare a reproducible round."""

from __future__ import annotations

import argparse
import csv
import json
import math
import shlex
import sys
from pathlib import Path
from typing import Sequence


def load(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def dump(path: Path, rows: Sequence[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    if not fields:
        fields = ["key"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def row_key(row: dict[str, str]) -> str:
    return row.get("key") or row.get("dorts_key") or ""


def next_batch_size(current: int, target: int, pool: int) -> int:
    return min(500 if current == 0 else current, target - current, pool)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-manifest", type=Path, required=True)
    parser.add_argument("--selected-next", type=Path, required=True)
    parser.add_argument("--previous-selected", type=Path)
    parser.add_argument("--previous-h5-dir", type=Path)
    parser.add_argument("--round-dir", type=Path, required=True)
    parser.add_argument("--target-fraction", type=float, default=0.20)
    parser.add_argument("--h5-shard-size", type=int, default=10000)
    parser.add_argument("--h5-workers", type=int, default=4)
    parser.add_argument("--fixed-e0-checkpoint", type=Path, required=True)
    parser.add_argument("--dorts-h5", type=Path, required=True)
    parser.add_argument("--prepare-script", type=Path, default=Path(__file__).with_name("prepare_dorts_dataset.py"))
    parser.add_argument(
        "--incremental-h5-script",
        type=Path,
        default=Path(__file__).with_name("prepare_dorts_incremental_h5.py"),
    )
    args = parser.parse_args(argv)
    if not 0 < args.target_fraction <= 1:
        raise ValueError("target-fraction must be in (0, 1]")
    if args.h5_shard_size <= 0 or args.h5_workers <= 0:
        raise ValueError("H5 shard size and worker count must be positive")
    if not args.fixed_e0_checkpoint.is_file():
        raise FileNotFoundError(f"fixed E0 checkpoint not found: {args.fixed_e0_checkpoint}")

    base = [row for row in load(args.base_manifest) if row.get("split") == "train_pool"]
    base_by_key = {row_key(row): row for row in base}
    selected_keys: list[str] = []
    new_selected_keys: list[str] = []
    selected_metadata: dict[str, dict[str, str]] = {}
    if args.previous_selected:
        for row in load(args.previous_selected):
            key = row_key(row); selected_keys.append(key); selected_metadata[key] = dict(row)
    for row in load(args.selected_next):
        key = row_key(row); selected_keys.append(key); new_selected_keys.append(key)
        selected_metadata[key] = {**row, "selection_round": args.round_dir.name}
    if not selected_keys or "" in selected_keys:
        raise ValueError("selected manifests must contain key or dorts_key")
    if len(selected_keys) != len(set(selected_keys)):
        raise ValueError("selected manifests contain duplicate keys")
    missing = set(selected_keys) - set(base_by_key)
    if missing:
        raise ValueError(f"{len(missing)} selected keys are absent from base manifest")
    selected_set = set(selected_keys)
    selected = [
        {**base_by_key[key], **selected_metadata[key], "key": key, "dorts_key": key, "split": "train_pool"}
        for key in selected_keys
    ]
    pool = [row for key, row in base_by_key.items() if key not in selected_set]
    args.round_dir.mkdir(parents=True, exist_ok=True)
    selected_path = args.round_dir / "selected_cumulative_manifest.csv"
    new_selected_path = args.round_dir / "selected_new_manifest.csv"
    new_selected_set = set(new_selected_keys)
    dump(selected_path, selected)
    dump(new_selected_path, [row for row in selected if row["dorts_key"] in new_selected_set])
    dump(args.round_dir / "pool_manifest.csv", pool)

    target = math.floor(len(base) * args.target_fraction)
    next_k = next_batch_size(len(selected), target, len(pool)) if len(selected) < target else 0
    if args.previous_h5_dir:
        if not args.previous_selected:
            raise ValueError("--previous-h5-dir requires --previous-selected")
        if not args.previous_h5_dir.is_dir():
            raise FileNotFoundError(f"previous H5 directory not found: {args.previous_h5_dir}")
        command = [
            sys.executable, str(args.incremental_h5_script),
            "--previous-h5-dir", str(args.previous_h5_dir),
            "--new-manifest", str(new_selected_path),
            "--cumulative-manifest", str(selected_path),
            "--dorts-h5", str(args.dorts_h5),
            "--output-datadir", str(args.round_dir / "data"),
            "--prepare-script", str(args.prepare_script),
            "--shard-size", str(args.h5_shard_size),
            "--workers", str(args.h5_workers),
        ]
        h5_build_mode = "incremental_hardlink"
    else:
        command = [sys.executable, str(args.prepare_script), "write-h5-from-manifest", "--dorts-h5", str(args.dorts_h5),
                   "--manifest", str(selected_path), "--output-datadir", str(args.round_dir / "data"),
                   "--splits", "train_pool", "--shard-size", str(args.h5_shard_size),
                   "--workers", str(args.h5_workers)]
        h5_build_mode = "full"
    summary = {"base_train_count": len(base), "selected_count": len(selected), "pool_count": len(pool),
               "target_fraction": args.target_fraction, "target_budget": target, "next_batch_size": next_k,
               "base_manifest": str(args.base_manifest.resolve()),
               "dorts_h5": str(args.dorts_h5.resolve()),
               "fixed_e0_checkpoint": str(args.fixed_e0_checkpoint.resolve()), "e0_refit_each_round": False,
               "primary_score": "force_std_mean", "h5_build_mode": h5_build_mode,
               "h5_shard_size": args.h5_shard_size, "h5_workers": args.h5_workers,
               "previous_h5_dir": str(args.previous_h5_dir.resolve()) if args.previous_h5_dir else None,
               "selected_new_manifest": str(new_selected_path.resolve()),
               "h5_build_command": shlex.join(command)}
    (args.round_dir / "round_metadata.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
