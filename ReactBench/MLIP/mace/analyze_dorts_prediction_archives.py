#!/usr/bin/env python3
"""Compute exact global metrics from one or more prediction-archive shards."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import h5py
import numpy as np

from analyze_dorts_prediction_archive import (
    correlation,
    decode_strings,
    graph_reduce,
    grouped_structure_metrics,
)


def load_archive(path: Path, chunk_size: int) -> dict:
    with h5py.File(path, "r") as handle:
        if not bool(handle.attrs.get("complete", False)):
            raise ValueError(f"archive is not marked complete: {path}")
        structures = handle["structures"]
        atoms = handle["atoms"]
        structure_count = len(structures["structure_index"])
        atom_count = len(atoms["structure_index"])
        if int(handle.attrs["written_structure_count"]) != structure_count:
            raise ValueError(f"written structure count mismatch: {path}")
        if int(handle.attrs["written_atom_count"]) != atom_count:
            raise ValueError(f"written atom count mismatch: {path}")

        structure_index = atoms["structure_index"][:].astype(np.int64)
        n_atoms = structures["n_atoms"][:].astype(np.int64)
        if structure_index.size != atom_count or np.any(np.diff(structure_index) < 0):
            raise ValueError(f"invalid atom structure indices: {path}")
        observed_counts = np.bincount(structure_index, minlength=structure_count)
        if not np.array_equal(observed_counts, n_atoms):
            raise ValueError(f"archive atom counts do not match n_atoms: {path}")
        expected_starts = np.concatenate((
            np.zeros(1, dtype=np.int64),
            np.cumsum(n_atoms[:-1], dtype=np.int64),
        ))
        if not np.array_equal(structures["atom_start"][:], expected_starts):
            raise ValueError(f"archive atom_start offsets are inconsistent: {path}")

        atom_uncertainty = atoms["committee_force_atom_std_mean"][:].astype(np.float64)
        atom_error = atoms["committee_force_atom_abs_error_mean"][:].astype(np.float64)
        atomic_number = atoms["atomic_number"][:].astype(np.int16)
        if not np.isfinite(atom_uncertainty).all() or not np.isfinite(atom_error).all():
            raise ValueError(f"atom uncertainty/error contains non-finite values: {path}")
        structure_uncertainty_mean, structure_uncertainty_max, _ = graph_reduce(
            atom_uncertainty, structure_index, structure_count
        )
        structure_error_mean, structure_error_max, _ = graph_reduce(
            atom_error, structure_index, structure_count
        )

        reference_energy = structures["reference_energy"][:].astype(np.float64)
        energy_mean = structures["committee_energy_mean"][:].astype(np.float64)
        energy_std = structures["committee_energy_std"][:].astype(np.float64)
        energy_heads = structures["committee_energy_heads"][:].astype(np.float64)
        energy_abs = np.abs(energy_mean - reference_energy)
        if not all(np.isfinite(values).all() for values in (
            reference_energy, energy_mean, energy_std, energy_heads, energy_abs
        )):
            raise ValueError(f"energy archive contains non-finite values: {path}")

        committee_size = int(handle.attrs["committee_size"])
        if energy_heads.shape != (structure_count, committee_size):
            raise ValueError(f"energy-head shape mismatch: {path}")
        head_force_abs_sum = np.zeros(committee_size, dtype=np.float64)
        head_force_sq_sum = np.zeros(committee_size, dtype=np.float64)
        force_abs_sum = 0.0
        force_sq_sum = 0.0
        original_force_abs_sum = 0.0
        has_original_forces = bool(handle.attrs.get("has_original_forces", False))
        for start in range(0, atom_count, chunk_size):
            stop = min(atom_count, start + chunk_size)
            reference_force = atoms["reference_force"][start:stop].astype(np.float64)
            force_error = atoms["committee_force_error"][start:stop].astype(np.float64)
            force_heads = atoms["committee_force_heads"][start:stop].astype(np.float64)
            if not all(np.isfinite(values).all() for values in (
                reference_force, force_error, force_heads
            )):
                raise ValueError(f"raw force archive contains non-finite values: {path}")
            force_abs_sum += float(np.abs(force_error).sum())
            force_sq_sum += float(np.square(force_error).sum())
            head_error = force_heads - reference_force[:, None, :]
            head_force_abs_sum += np.abs(head_error).sum(axis=(0, 2))
            head_force_sq_sum += np.square(head_error).sum(axis=(0, 2))
            if has_original_forces:
                original = atoms["original_force"][start:stop].astype(np.float64)
                if not np.isfinite(original).all():
                    raise ValueError(f"original force contains non-finite values: {path}")
                original_force_abs_sum += float(np.abs(original - reference_force).sum())

        return {
            "path": str(path.resolve()),
            "checkpoint": str(handle.attrs["checkpoint"]),
            "data_dir": str(handle.attrs["data_dir"]),
            "committee_size": committee_size,
            "has_original_forces": has_original_forces,
            "structure_count": structure_count,
            "atom_count": atom_count,
            "n_atoms": n_atoms,
            "atom_uncertainty": atom_uncertainty,
            "atom_error": atom_error,
            "atomic_number": atomic_number,
            "structure_uncertainty_mean": structure_uncertainty_mean,
            "structure_uncertainty_max": structure_uncertainty_max,
            "structure_error_mean": structure_error_mean,
            "structure_error_max": structure_error_max,
            "reference_energy": reference_energy,
            "energy_std": energy_std,
            "energy_heads": energy_heads,
            "energy_abs": energy_abs,
            "config_type": decode_strings(structures["config_type"]),
            "force_abs_sum": force_abs_sum,
            "force_sq_sum": force_sq_sum,
            "head_force_abs_sum": head_force_abs_sum,
            "head_force_sq_sum": head_force_sq_sum,
            "original_force_abs_sum": original_force_abs_sum,
        }


def concatenate(parts: list[dict], key: str) -> np.ndarray:
    return np.concatenate([part[key] for part in parts], axis=0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected", type=int)
    parser.add_argument("--chunk-size", type=int, default=200000)
    args = parser.parse_args()
    if args.chunk_size <= 0:
        raise ValueError("chunk-size must be positive")
    if len({path.resolve() for path in args.archive}) != len(args.archive):
        raise ValueError("duplicate archive paths are not allowed")

    parts = [load_archive(path, args.chunk_size) for path in args.archive]
    committee_sizes = {part["committee_size"] for part in parts}
    checkpoints = {part["checkpoint"] for part in parts}
    original_flags = {part["has_original_forces"] for part in parts}
    if len(committee_sizes) != 1:
        raise ValueError("archive committee sizes differ")
    if len(checkpoints) != 1:
        raise ValueError("archive checkpoints differ")
    if len(original_flags) != 1:
        raise ValueError("archive original-force schemas differ")

    structure_count = sum(part["structure_count"] for part in parts)
    atom_count = sum(part["atom_count"] for part in parts)
    if args.expected is not None and structure_count != args.expected:
        raise ValueError(f"structure count {structure_count} != {args.expected}")
    committee_size = committee_sizes.pop()
    has_original_forces = original_flags.pop()
    n_atoms = concatenate(parts, "n_atoms")
    atom_uncertainty = concatenate(parts, "atom_uncertainty")
    atom_error = concatenate(parts, "atom_error")
    atomic_number = concatenate(parts, "atomic_number")
    structure_uncertainty_mean = concatenate(parts, "structure_uncertainty_mean")
    structure_uncertainty_max = concatenate(parts, "structure_uncertainty_max")
    structure_error_mean = concatenate(parts, "structure_error_mean")
    structure_error_max = concatenate(parts, "structure_error_max")
    reference_energy = concatenate(parts, "reference_energy")
    energy_std = concatenate(parts, "energy_std")
    energy_heads = concatenate(parts, "energy_heads")
    energy_abs = concatenate(parts, "energy_abs")
    config_type = concatenate(parts, "config_type")
    energy_abs_per_atom = energy_abs / n_atoms

    force_abs_sum = sum(part["force_abs_sum"] for part in parts)
    force_sq_sum = sum(part["force_sq_sum"] for part in parts)
    head_force_abs_sum = sum(
        (part["head_force_abs_sum"] for part in parts),
        np.zeros(committee_size, dtype=np.float64),
    )
    head_force_sq_sum = sum(
        (part["head_force_sq_sum"] for part in parts),
        np.zeros(committee_size, dtype=np.float64),
    )
    original_force_abs_sum = sum(part["original_force_abs_sum"] for part in parts)
    component_count = atom_count * 3

    correlations = {
        "structure_force_mean": correlation(
            structure_uncertainty_mean, structure_error_mean
        ),
        "structure_force_max": correlation(
            structure_uncertainty_max, structure_error_max
        ),
        "atom_force": correlation(atom_uncertainty, atom_error),
        "structure_energy_per_atom": correlation(
            energy_std / n_atoms, energy_abs_per_atom
        ),
    }
    head_energy_error = energy_heads - reference_energy[:, None]
    per_head = {}
    for head in range(committee_size):
        per_head[str(head)] = {
            "energy_total_mae_eV": float(np.abs(head_energy_error[:, head]).mean()),
            "energy_per_atom_mae_eV": float(
                np.mean(np.abs(head_energy_error[:, head]) / n_atoms)
            ),
            "force_component_mae_eV_A": float(
                head_force_abs_sum[head] / component_count
            ),
            "force_component_rmse_eV_A": float(
                np.sqrt(head_force_sq_sum[head] / component_count)
            ),
        }

    element_metrics = {}
    for number in sorted(np.unique(atomic_number).tolist()):
        mask = atomic_number == number
        values = {
            "atom_count": int(mask.sum()),
            "atom_force_mae_eV_A": float(atom_error[mask].mean()),
        }
        if mask.sum() >= 2:
            values["correlation"] = correlation(
                atom_uncertainty[mask], atom_error[mask]
            )
        element_metrics[str(number)] = values

    result = {
        "status": "passed",
        "archives": [part["path"] for part in parts],
        "archive_parts": [
            {
                "archive": part["path"],
                "structure_count": part["structure_count"],
                "atom_count": part["atom_count"],
            }
            for part in parts
        ],
        "checkpoint": checkpoints.pop(),
        "structure_count": structure_count,
        "atom_count": atom_count,
        "committee_size": committee_size,
        "mae": {
            "energy_total_eV": float(energy_abs.mean()),
            "energy_per_atom_eV": float(energy_abs_per_atom.mean()),
            "energy_per_atom_meV": float(energy_abs_per_atom.mean() * 1000.0),
            "force_component_eV_A": force_abs_sum / component_count,
            "force_component_meV_A": force_abs_sum / component_count * 1000.0,
            "force_component_rmse_eV_A": math.sqrt(force_sq_sum / component_count),
            "original_force_component_eV_A": (
                original_force_abs_sum / component_count
                if has_original_forces else None
            ),
        },
        "correlations": correlations,
        "per_head": per_head,
        "per_config_type": grouped_structure_metrics(
            config_type, energy_abs, structure_error_mean
        ),
        "per_element_atomic_number": element_metrics,
        "definitions": {
            "structure_force_mean": (
                "force_std_mean versus mean per-atom committee-mean force MAE"
            ),
            "atom_force": (
                "mean xyz force std across 8 heads versus mean absolute xyz "
                "error of committee-mean force"
            ),
        },
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics_correlations.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    rows = [
        {"scope": "all", "metric": metric, **values}
        for metric, values in correlations.items()
    ]
    for number, values in element_metrics.items():
        if "correlation" in values:
            rows.append({
                "scope": f"element_Z{number}",
                "metric": "atom_force",
                **values["correlation"],
            })
    with (args.output_dir / "correlations.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("scope", "metric", "count", "pearson", "spearman", "kendall"),
        )
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
