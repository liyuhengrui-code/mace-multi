#!/usr/bin/env python3
"""Audit live DORTS committee metrics and recommend continue/stop decisions."""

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
    "uncertainty_max": ("val/Committee_F_STD_MAX", "val-Committee_F_STD_MAX"),
    "grad_norm": (
        "train/grad_norm",
        "train-grad_norm",
    ),
    "backbone_grad_norm": (
        "train/backbone/grad_norm",
        "train-backbone-grad_norm",
    ),
}

GRADIENT_METRICS = {"grad_norm", "backbone_grad_norm"}
HEAD_GRADIENT_PATTERN = re.compile(r"train(?:/|-)head_(\d+)(?:/|-)grad_norm$")


def value(row: dict[str, str], metric: str):
    for name in ALIASES[metric]:
        raw = row.get(name, "")
        if raw not in ("", None):
            return float(raw)
    return None


def step(row: dict[str, str]) -> int:
    raw = row.get("trainer/global_step") or row.get("step") or "0"
    return int(float(raw))


def head_gradient_values(row: dict[str, str]):
    for name, raw in row.items():
        match = HEAD_GRADIENT_PATTERN.fullmatch(name)
        if match is not None and raw not in ("", None):
            yield f"head_{int(match.group(1))}", float(raw)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--min-screening-step", type=int, default=5000)
    parser.add_argument("--mae-rebound-fraction", type=float, default=0.25)
    parser.add_argument("--correlation-drop", type=float, default=0.15)
    parser.add_argument("--max-grad-norm", type=float, default=1.0e4)
    args = parser.parse_args()
    with args.metrics.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    reasons = []; nonfinite = []; gradient_observations = []
    for index, row in enumerate(rows):
        for metric in ALIASES:
            current = value(row, metric)
            if current is not None and not math.isfinite(current):
                nonfinite.append({"row": index, "step": step(row), "metric": metric, "value": current})
            if metric in GRADIENT_METRICS and current is not None:
                gradient_observations.append((step(row), metric, current))
        for metric, current in head_gradient_values(row):
            gradient_observations.append((step(row), metric, current))
            if not math.isfinite(current):
                nonfinite.append({
                    "row": index,
                    "step": step(row),
                    "metric": f"{metric}_grad_norm",
                    "value": current,
                })
    if nonfinite:
        reasons.append("non-finite training/validation metrics")
    finite_gradients = [
        observation for observation in gradient_observations
        if math.isfinite(observation[2])
    ]
    if finite_gradients and max(item[2] for item in finite_gradients) > args.max_grad_norm:
        reasons.append("gradient norm exceeded hard threshold")
    gradient_diagnostics = {}
    for metric in sorted({item[1] for item in finite_gradients}):
        observations = [item for item in finite_gradients if item[1] == metric]
        latest = max(observations, key=lambda item: item[0])
        gradient_diagnostics[metric] = {
            "count": len(observations),
            "max": max(item[2] for item in observations),
            "latest_step": latest[0],
            "latest": latest[2],
        }
    validation = []
    for row in rows:
        force = value(row, "force_mae")
        if force is not None:
            validation.append({
                "step": step(row),
                **{
                    name: value(row, name)
                    for name in ALIASES
                    if name not in GRADIENT_METRICS
                },
            })
    if len(validation) >= 3:
        best_force = min(item["force_mae"] for item in validation)
        if all(item["force_mae"] > best_force * (1 + args.mae_rebound_fraction) for item in validation[-2:]):
            reasons.append("force MAE rebounded for two validations")
    eligible = [item for item in validation if item["step"] >= args.min_screening_step]
    if len(eligible) >= 3:
        corr = [item["spearman_mean"] for item in eligible if item["spearman_mean"] is not None]
        if len(corr) >= 3 and all(item < max(corr) - args.correlation_drop for item in corr[-2:]):
            reasons.append("uncertainty-error Spearman correlation degraded")
    if validation:
        uncertainty = [item["uncertainty_mean"] for item in validation if item["uncertainty_mean"] is not None]
        if uncertainty and max(uncertainty) <= 1e-12:
            reasons.append("committee uncertainty collapsed to zero")
    result = {"status": "stop_recommended" if reasons else "continue", "reasons": reasons,
              "metrics_path": str(args.metrics), "latest_step": max((step(row) for row in rows), default=0),
              "validation_count": len(validation), "nonfinite": nonfinite,
              "gradient_diagnostics": gradient_diagnostics,
              "latest_validation": validation[-1] if validation else None}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2)); return 2 if reasons else 0


if __name__ == "__main__": raise SystemExit(main())
