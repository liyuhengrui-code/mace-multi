#!/usr/bin/env python3
"""Select a balanced DORTS active-learning batch from committee scores."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

KEY = "dorts_key"
SCORE = "force_std_mean"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Sequence[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _finite_float(row: dict[str, str], field: str) -> float:
    value = float(row[field])
    if not math.isfinite(value):
        raise ValueError(f"non-finite {field} for {row.get(KEY, '<unknown>')}")
    return value


def _round_robin_ranked(
    rows: Iterable[dict[str, str]], *, count: int, already: set[str],
    parent_counts: Counter, parent_cap: int, rng: random.Random,
) -> list[dict[str, str]]:
    groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[(row.get("config_type", ""), row.get("parent_id", ""))].append(row)
    for values in groups.values():
        values.sort(key=lambda row: (_finite_float(row, SCORE), _finite_float(row, "force_std_max")), reverse=True)
    group_keys = list(groups)
    rng.shuffle(group_keys)
    group_keys.sort(key=lambda key: float(groups[key][0][SCORE]), reverse=True)
    selected: list[dict[str, str]] = []
    while group_keys and len(selected) < count:
        next_keys = []
        for group_key in group_keys:
            values = groups[group_key]
            while values:
                row = values.pop(0)
                key, parent = row[KEY], row.get("parent_id", "")
                if key in already or parent_counts[parent] >= parent_cap:
                    continue
                selected.append(row); already.add(key); parent_counts[parent] += 1
                break
            if values:
                next_keys.append(group_key)
            if len(selected) >= count:
                break
        group_keys = next_keys
    return selected


def _formula_elements(formula: str) -> tuple[str, ...]:
    return tuple(sorted(set(re.findall(r"[A-Z][a-z]?", formula or ""))))


def _coverage_ranked(
    rows: Iterable[dict[str, str]], *, count: int, already: set[str],
    parent_counts: Counter, parent_cap: int,
    current_selected: Sequence[dict[str, str]],
) -> list[dict[str, str]]:
    config_counts = Counter(row.get("config_type", "") for row in current_selected)
    element_counts = Counter(
        element for row in current_selected
        for element in _formula_elements(row.get("formula", ""))
    )
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[row.get("config_type", "")].append(row)
    for values in groups.values():
        values.sort(key=lambda row: (
            min((element_counts[element] for element in _formula_elements(row.get("formula", ""))), default=0),
            parent_counts[row.get("parent_id", "")],
            -_finite_float(row, SCORE),
        ))
    selected = []
    while groups and len(selected) < count:
        made_progress = False
        for config_type in sorted(groups, key=lambda value: (config_counts[value], value)):
            values = groups[config_type]
            while values:
                row = values.pop(0)
                key, parent = row[KEY], row.get("parent_id", "")
                if key in already or parent_counts[parent] >= parent_cap:
                    continue
                selected.append(row); already.add(key); parent_counts[parent] += 1
                config_counts[config_type] += 1
                element_counts.update(_formula_elements(row.get("formula", "")))
                made_progress = True
                break
            if not values:
                groups.pop(config_type, None)
            if len(selected) == count:
                break
        if not made_progress:
            break
    return selected


def select_rows(
    rows: Sequence[dict[str, str]], *, budget: int, seed: int = 20260711,
    top_fraction: float = 0.50, middle_fraction: float = 0.30,
    exclude_quantile: float = 0.99,
    parent_cap: int | None = None,
    current_selected: Sequence[dict[str, str]] = (),
) -> tuple[list[dict[str, str]], dict]:
    if not rows or budget <= 0 or budget > len(rows):
        raise ValueError("budget must be in [1, number of score rows]")
    required = {KEY, "parent_id", "config_type", SCORE, "force_std_max"}
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"score CSV is missing columns: {sorted(missing)}")
    if not 0 <= top_fraction <= 1 or not 0 <= middle_fraction <= 1 or top_fraction + middle_fraction > 1:
        raise ValueError("invalid selection fractions")
    keys = [row[KEY] for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("score CSV contains duplicate dorts_key values")

    scores = np.asarray([_finite_float(row, SCORE) for row in rows])
    exclude_threshold = float(np.quantile(scores, exclude_quantile))
    parent_cap = parent_cap or max(1, int(math.ceil(budget * 0.01)))
    rng = random.Random(seed)
    excluded_extreme = [row for row in rows if _finite_float(row, SCORE) >= exclude_threshold]
    eligible = [row for row in rows if _finite_float(row, SCORE) < exclude_threshold]
    if budget > len(eligible):
        raise ValueError("budget exceeds pool remaining below the exclusion quantile")
    selected: list[dict[str, str]] = []
    chosen: set[str] = set()
    parent_counts: Counter = Counter(
        row.get("parent_id", "") for row in current_selected
    )

    top_selected = _round_robin_ranked(eligible, count=round(budget * top_fraction), already=chosen,
                                       parent_counts=parent_counts, parent_cap=parent_cap, rng=rng)
    for row in top_selected:
        row["selection_bucket"] = "top_below_p99"
    selected.extend(top_selected)
    remaining = budget - len(selected)
    p50, p70 = np.quantile(scores, [0.50, 0.70])
    middle = [row for row in eligible if p50 <= _finite_float(row, SCORE) <= p70]
    middle_selected = _round_robin_ranked(middle, count=min(remaining, round(budget * middle_fraction)), already=chosen,
                                          parent_counts=parent_counts, parent_cap=parent_cap, rng=rng)
    for row in middle_selected:
        row["selection_bucket"] = "mid_p50_p70"
    selected.extend(middle_selected)

    remaining = budget - len(selected)
    reserve = (row for row in eligible if row[KEY] not in chosen)
    reserve_selected = _coverage_ranked(
        reserve, count=remaining, already=chosen, parent_counts=parent_counts,
        parent_cap=parent_cap, current_selected=[*current_selected, *selected],
    )
    for row in reserve_selected:
        row["selection_bucket"] = "coverage_reserve"
    selected.extend(reserve_selected)
    if len(selected) != budget:
        raise RuntimeError(f"could select only {len(selected)} of {budget}; increase --parent-cap")
    for rank, row in enumerate(selected, start=1):
        row["selection_rank"] = str(rank)
        row["selection_score"] = row[SCORE]
        row["is_extreme_uncertainty"] = "false"
    summary = {
        "budget": budget, "selected": len(selected), "score_key": SCORE,
        "secondary_score_key": "force_std_max", "seed": seed, "parent_cap": parent_cap,
        "excluded_quantile": exclude_quantile, "excluded_threshold": exclude_threshold,
        "excluded_extreme_count": len(excluded_extreme), "extreme_selected": 0,
        "middle_quantile_range": [0.50, 0.70],
        "selection_bucket_counts": dict(sorted(Counter(row["selection_bucket"] for row in selected).items())),
        "config_type_counts": dict(sorted(Counter(row.get("config_type", "") for row in selected).items())),
        "element_presence_counts": dict(sorted(Counter(
            element for row in selected for element in _formula_elements(row.get("formula", ""))
        ).items())),
        "unique_parent_count": len({row.get("parent_id", "") for row in selected}),
        "cumulative_selected_count_before_round": len(current_selected),
        "cumulative_unique_parent_count_after_round": len({
            row.get("parent_id", "") for row in [*current_selected, *selected]
        }),
    }
    return selected, summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--exclude-manifest", type=Path, action="append", default=[])
    parser.add_argument("--seed", type=int, default=20260711)
    parser.add_argument("--parent-cap", type=int)
    parser.add_argument("--exclude-quantile", type=float, default=0.99)
    args = parser.parse_args(argv)
    rows = read_csv(args.scores)
    previous_by_key = {}
    for path in args.exclude_manifest:
        for row in read_csv(path):
            key = row.get("dorts_key") or row.get("key")
            if not key:
                raise ValueError(f"empty key in exclude manifest {path}")
            previous_by_key[key] = row
    excluded = set(previous_by_key)
    rows = [row for row in rows if row.get("dorts_key") not in excluded]
    selected, summary = select_rows(rows, budget=args.budget, seed=args.seed,
                                    parent_cap=args.parent_cap, exclude_quantile=args.exclude_quantile,
                                    current_selected=list(previous_by_key.values()))
    summary["excluded_previous_count"] = len(excluded)
    write_csv(args.output_dir / "selected_next_manifest.csv", selected)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "selection_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
