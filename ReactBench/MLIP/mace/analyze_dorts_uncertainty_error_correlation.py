#!/usr/bin/env python3
"""Analyze DORTS committee uncertainty against true structure-level errors."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, spearmanr


PAIRS = {
    "force_mean": ("force_std_mean", "committee_force_error_mean"),
    "force_max": ("force_std_max", "committee_force_error_max"),
    "energy_total": ("energy_std", "committee_energy_abs_error"),
    "energy_per_atom": (
        "energy_std_per_atom",
        "committee_energy_abs_error_per_atom",
    ),
}


def manifest_keys(path: Path) -> set[str]:
    with path.open(newline="", encoding="utf-8") as handle:
        keys = {
            row.get("dorts_key") or row.get("key") or ""
            for row in csv.DictReader(handle)
        }
    if "" in keys:
        raise ValueError(f"empty key in selected manifest {path}")
    return keys


def correlations(frame: pd.DataFrame, left: str, right: str) -> dict[str, float | int]:
    values = frame[[left, right]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(values) < 2:
        raise ValueError(f"fewer than two finite pairs for {left} versus {right}")
    x = values[left].to_numpy(dtype=np.float64)
    y = values[right].to_numpy(dtype=np.float64)
    result = {
        "count": int(len(values)),
        "pearson": float(pearsonr(x, y).statistic),
        "spearman": float(spearmanr(x, y).statistic),
        "kendall": float(kendalltau(x, y, variant="b", nan_policy="omit").statistic),
    }
    if not all(math.isfinite(value) for key, value in result.items() if key != "count"):
        raise ValueError(f"non-finite correlation for {left} versus {right}")
    return result


def mae_summary(frame: pd.DataFrame) -> dict[str, float | int]:
    numeric = frame[[
        "n_atoms",
        "committee_energy_abs_error",
        "committee_energy_abs_error_per_atom",
        "committee_force_error_mean",
    ]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(numeric) != len(frame):
        raise ValueError("MAE columns contain missing or non-finite values")
    atoms = numeric["n_atoms"].to_numpy(dtype=np.float64)
    if np.any(atoms <= 0.0):
        raise ValueError("n_atoms must be positive")
    energy_total = numeric["committee_energy_abs_error"].to_numpy(dtype=np.float64)
    energy_per_atom = numeric[
        "committee_energy_abs_error_per_atom"
    ].to_numpy(dtype=np.float64)
    force_structure_mean = numeric[
        "committee_force_error_mean"
    ].to_numpy(dtype=np.float64)
    force_component_mae = float(np.average(force_structure_mean, weights=atoms))
    return {
        "structure_count": int(len(numeric)),
        "atom_count": int(atoms.sum()),
        "energy_total_mae_eV": float(energy_total.mean()),
        "energy_per_atom_mae_eV": float(energy_per_atom.mean()),
        "energy_per_atom_mae_meV": float(energy_per_atom.mean() * 1000.0),
        "force_component_mae_eV_A": force_component_mae,
        "force_component_mae_meV_A": force_component_mae * 1000.0,
        "force_structure_mean_mae_eV_A": float(force_structure_mean.mean()),
    }


def analyze_scope(
    frame: pd.DataFrame,
    scope: str,
    rows: list[dict[str, object]],
) -> dict[str, dict[str, float | int]]:
    result = {}
    for metric, (uncertainty, error) in PAIRS.items():
        values = correlations(frame, uncertainty, error)
        result[metric] = values
        rows.append({"scope": scope, "config_type": "all", "metric": metric, **values})
    if "config_type" in frame:
        for config_type, group in frame.groupby("config_type", sort=True):
            if len(group) < 2:
                continue
            for metric, (uncertainty, error) in PAIRS.items():
                try:
                    values = correlations(group, uncertainty, error)
                except ValueError:
                    continue
                rows.append({
                    "scope": scope,
                    "config_type": str(config_type),
                    "metric": metric,
                    **values,
                })
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--selected-manifest", type=Path)
    parser.add_argument("--expected", type=int)
    args = parser.parse_args(argv)

    required = {
        "dorts_key",
        "config_type",
        "n_atoms",
        "energy_std",
        "force_std_mean",
        "force_std_max",
        "committee_energy_error",
        "committee_energy_abs_error_per_atom",
        "committee_force_error_mean",
        "committee_force_error_max",
    }
    frame = pd.read_csv(args.scores, usecols=lambda name: name in required)
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"score CSV is missing correlation columns: {sorted(missing)}")
    if args.expected is not None and len(frame) != args.expected:
        raise ValueError(f"score count {len(frame)} != expected {args.expected}")
    if frame["dorts_key"].isna().any() or not frame["dorts_key"].is_unique:
        raise ValueError("score CSV contains empty or duplicate keys")
    frame["committee_energy_abs_error"] = frame["committee_energy_error"].abs()
    frame["energy_std_per_atom"] = frame["energy_std"] / frame["n_atoms"]

    table_rows: list[dict[str, object]] = []
    scopes: dict[str, pd.DataFrame] = {"all_scores": frame}
    p99 = float(frame["force_std_mean"].quantile(0.99))
    scopes["below_p99"] = frame[frame["force_std_mean"] < p99]
    selected_count = None
    if args.selected_manifest:
        selected = manifest_keys(args.selected_manifest)
        available = set(frame["dorts_key"])
        missing_selected = selected - available
        if missing_selected:
            raise ValueError(f"{len(missing_selected)} selected keys are absent from scores")
        scopes["selected"] = frame[frame["dorts_key"].isin(selected)]
        selected_count = len(selected)

    summary = {
        "status": "passed",
        "score_count": len(frame),
        "selected_count": selected_count,
        "force_std_mean_p99": p99,
        "scopes": {},
    }
    for name, scope_frame in scopes.items():
        summary["scopes"][name] = {
            "count": len(scope_frame),
            "mae": mae_summary(scope_frame),
            "correlations": analyze_scope(scope_frame, name, table_rows),
        }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "correlations.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    pd.DataFrame(table_rows).to_csv(args.output_dir / "correlations.csv", index=False)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
