#!/usr/bin/env python3
"""Audit exact key-set relationships across one DORTS active-learning round."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Sequence

import h5py


def read_rows(path: Path, *, train_only: bool = False) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if train_only and rows and "split" in rows[0]:
        rows = [row for row in rows if row.get("split") == "train_pool"]
    return rows


def keyed(rows: Sequence[dict[str, str]], label: str) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    for row in rows:
        key = row.get("dorts_key") or row.get("key") or ""
        if not key:
            raise ValueError(f"{label} contains an empty key")
        if key in result:
            raise ValueError(f"{label} contains duplicate key {key}")
        result[key] = row
    return result


def h5_keys(directory: Path) -> set[str]:
    result: set[str] = set()
    files = sorted(directory.glob("*.h5"))
    if not files:
        raise FileNotFoundError(f"no H5 shards in {directory}")
    for path in files:
        with h5py.File(path, "r") as handle:
            for batch in handle.values():
                for group in batch.values():
                    raw = group["dorts_key"][()]
                    key = raw.decode() if isinstance(raw, bytes) else str(raw)
                    if not key or key in result:
                        raise ValueError(f"empty or duplicate H5 key {key}")
                    result.add(key)
    return result


def assert_metadata_matches(
    base: dict[str, dict[str, str]],
    candidate: dict[str, dict[str, str]],
    label: str,
) -> None:
    for key, row in candidate.items():
        base_row = base[key]
        for field in ("parent_id", "config_type", "formula", "n_atoms"):
            if field in row and row[field] and row[field] != base_row.get(field, ""):
                raise ValueError(f"{label} metadata mismatch for {key}: {field}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-manifest", type=Path, required=True)
    parser.add_argument("--previous-selected", type=Path)
    parser.add_argument("--remaining-scores", type=Path, required=True)
    parser.add_argument("--selected-next", type=Path, required=True)
    parser.add_argument("--cumulative-selected", type=Path, required=True)
    parser.add_argument("--pool-manifest", type=Path, required=True)
    parser.add_argument("--h5-dir", type=Path, required=True)
    parser.add_argument("--expected-base", type=int, default=689831)
    parser.add_argument("--expected-new", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    base = keyed(read_rows(args.base_manifest, train_only=True), "base")
    previous = keyed(
        read_rows(args.previous_selected) if args.previous_selected else [],
        "previous selected",
    )
    remaining = keyed(read_rows(args.remaining_scores), "remaining scores")
    selected_next = keyed(read_rows(args.selected_next), "selected next")
    cumulative = keyed(read_rows(args.cumulative_selected), "cumulative selected")
    pool = keyed(read_rows(args.pool_manifest), "pool")
    base_keys = set(base)
    previous_keys = set(previous)
    remaining_keys = set(remaining)
    next_keys = set(selected_next)
    cumulative_keys = set(cumulative)
    pool_keys = set(pool)

    if len(base) != args.expected_base:
        raise ValueError(f"base count {len(base)} != expected {args.expected_base}")
    if len(selected_next) != args.expected_new:
        raise ValueError(f"new selection count {len(selected_next)} != expected {args.expected_new}")
    if not previous_keys <= base_keys or not next_keys <= base_keys:
        raise ValueError("selected keys are not a subset of the base train pool")
    if previous_keys & next_keys:
        raise ValueError("previous and new selections overlap")
    if remaining_keys != base_keys - previous_keys:
        raise ValueError("remaining score keys do not equal base minus previous selected")
    if not next_keys <= remaining_keys:
        raise ValueError("new selection is not a subset of remaining scores")
    if cumulative_keys != previous_keys | next_keys:
        raise ValueError("cumulative selected keys do not equal previous union new")
    if pool_keys != base_keys - cumulative_keys:
        raise ValueError("round pool keys do not equal base minus cumulative selected")
    if pool_keys & cumulative_keys or pool_keys | cumulative_keys != base_keys:
        raise ValueError("pool and cumulative selected are not an exact base partition")
    exact_h5_keys = h5_keys(args.h5_dir)
    if exact_h5_keys != cumulative_keys:
        raise ValueError("round train H5 keys do not equal cumulative selected keys")
    assert_metadata_matches(base, remaining, "remaining scores")
    assert_metadata_matches(base, selected_next, "selected next")
    assert_metadata_matches(base, cumulative, "cumulative selected")
    assert_metadata_matches(base, pool, "pool")

    result = {
        "status": "passed",
        "base_count": len(base),
        "previous_selected_count": len(previous),
        "remaining_score_count": len(remaining),
        "selected_next_count": len(selected_next),
        "cumulative_selected_count": len(cumulative),
        "pool_count": len(pool),
        "h5_count": len(exact_h5_keys),
        "new_selection_bucket_counts": dict(sorted(Counter(
            row.get("selection_bucket", "") for row in selected_next.values()
        ).items())),
        "cumulative_config_type_counts": dict(sorted(Counter(
            row.get("config_type", "") for row in cumulative.values()
        ).items())),
        "cumulative_unique_parents": len({
            row.get("parent_id", "") for row in cumulative.values()
        }),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
