#!/usr/bin/env python3
"""Rank step>=5000 committee checkpoints for active-learning screening."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path


ALIASES = {
    "force_mae": ("val/committee/MAE_F_meV_A", "val-committee-MAE_F_meV_A"),
    "energy_mae": ("val/committee/MAE_E_per_atom_meV", "val-committee-MAE_E_per_atom_meV"),
    "pearson_mean": ("val/committee/struct_force_pearson_mean", "val-committee-struct_force_pearson_mean"),
    "spearman_mean": ("val/committee/struct_force_spearman_mean", "val-committee-struct_force_spearman_mean"),
    "kendall_mean": ("val/committee/struct_force_kendall_mean", "val-committee-struct_force_kendall_mean"),
    "uncertainty_mean": ("val/Committee_F_STD_MEAN", "val-Committee_F_STD_MEAN"),
}


def get(row, metric):
    for key in ALIASES[metric]:
        raw = row.get(key, "")
        if raw not in ("", None): return float(raw)
    return None


def row_step(row):
    return int(float(row.get("trainer/global_step") or row.get("step") or 0))


def checkpoint_steps(directory: Path) -> dict[int, str]:
    result = {}
    for path in directory.glob("*.ckpt"):
        match = re.search(r"step[-=_]?(\d+)", path.name)
        if match: result[int(match.group(1))] = str(path.resolve())
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-step", type=int, default=5000)
    parser.add_argument("--correlation-tolerance", type=float, default=0.05)
    args = parser.parse_args()
    with args.metrics.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    by_step = {}
    for row in rows:
        current = {name: get(row, name) for name in ALIASES}
        if current["force_mae"] is None: continue
        current["step"] = row_step(row)
        if current["step"] >= args.min_step: by_step[current["step"]] = current
    checkpoints = checkpoint_steps(args.checkpoint_dir)
    candidates = []
    for step, metrics in sorted(by_step.items()):
        nearest = min(checkpoints, key=lambda item: abs(item-step)) if checkpoints else None
        if nearest is None or abs(nearest-step) > 2: continue
        if any(value is not None and not math.isfinite(value) for key, value in metrics.items() if key != "step"): continue
        if metrics["spearman_mean"] is None or metrics["kendall_mean"] is None: continue
        candidates.append({**metrics, "checkpoint_step": nearest, "checkpoint": checkpoints[nearest]})
    if not candidates: raise RuntimeError("no eligible checkpoint has complete MAE and correlation metrics")
    best_corr = max(item["spearman_mean"] for item in candidates)
    calibrated = [item for item in candidates if item["spearman_mean"] >= best_corr-args.correlation_tolerance]
    calibrated.sort(key=lambda item: (item["force_mae"], item["energy_mae"] if item["energy_mae"] is not None else math.inf,
                                      -item["spearman_mean"], -item["kendall_mean"]))
    recommended = calibrated[0]
    report = {"status":"passed", "selection_policy":"highest calibration band, then lowest force MAE",
              "min_step":args.min_step, "correlation_tolerance":args.correlation_tolerance,
              "best_spearman_mean":best_corr, "eligible_count":len(candidates),
              "recommended":recommended, "candidates":candidates}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2)); return 0


if __name__ == "__main__": raise SystemExit(main())
