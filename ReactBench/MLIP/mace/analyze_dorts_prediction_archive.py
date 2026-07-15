#!/usr/bin/env python3
"""Audit a complete DORTS prediction archive and compute reusable metrics."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import h5py
import numpy as np
from scipy.stats import kendalltau, pearsonr, spearmanr


def correlation(left: np.ndarray, right: np.ndarray) -> dict[str, float | int]:
    left = np.asarray(left, dtype=np.float64).reshape(-1)
    right = np.asarray(right, dtype=np.float64).reshape(-1)
    finite = np.isfinite(left) & np.isfinite(right)
    left = left[finite]
    right = right[finite]
    if len(left) < 2:
        raise ValueError("fewer than two finite correlation pairs")
    result = {
        "count": int(len(left)),
        "pearson": float(pearsonr(left, right).statistic),
        "spearman": float(spearmanr(left, right).statistic),
        "kendall": float(kendalltau(left, right, variant="b").statistic),
    }
    if not all(math.isfinite(value) for key, value in result.items() if key != "count"):
        raise ValueError("non-finite correlation result")
    return result


def graph_reduce(values: np.ndarray, structure_index: np.ndarray, count: int):
    counts = np.bincount(structure_index, minlength=count)
    sums = np.bincount(structure_index, weights=values, minlength=count)
    maxima = np.full(count, -np.inf, dtype=np.float64)
    np.maximum.at(maxima, structure_index, values)
    if np.any(counts <= 0) or not np.isfinite(maxima).all():
        raise ValueError("invalid structure-to-atom mapping")
    return sums / counts, maxima, counts


def decode_strings(dataset) -> np.ndarray:
    return np.asarray([
        value.decode("utf-8") if isinstance(value, bytes) else str(value)
        for value in dataset[:]
    ], dtype=object)


def grouped_structure_metrics(labels, energy_abs, force_mean):
    result = {}
    for label in sorted(set(labels.tolist())):
        mask = labels == label
        result[str(label)] = {
            "structure_count": int(mask.sum()),
            "energy_total_mae_eV": float(energy_abs[mask].mean()),
            "force_structure_mean_mae_eV_A": float(force_mean[mask].mean()),
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected", type=int)
    parser.add_argument("--chunk-size", type=int, default=200000)
    args = parser.parse_args()
    if args.chunk_size <= 0:
        raise ValueError("chunk-size must be positive")

    with h5py.File(args.archive, "r") as handle:
        if not bool(handle.attrs.get("complete", False)):
            raise ValueError("prediction archive is not marked complete")
        structures = handle["structures"]
        atoms = handle["atoms"]
        structure_count = len(structures["structure_index"])
        atom_count = len(atoms["structure_index"])
        if args.expected is not None and structure_count != args.expected:
            raise ValueError(f"structure count {structure_count} != {args.expected}")
        if int(handle.attrs["written_structure_count"]) != structure_count:
            raise ValueError("written structure count attribute mismatch")
        if int(handle.attrs["written_atom_count"]) != atom_count:
            raise ValueError("written atom count attribute mismatch")

        structure_index = atoms["structure_index"][:].astype(np.int64)
        n_atoms = structures["n_atoms"][:].astype(np.int64)
        if structure_index.size != atom_count or np.any(np.diff(structure_index) < 0):
            raise ValueError("atom structure indices are not monotonic")
        observed_counts = np.bincount(structure_index, minlength=structure_count)
        if not np.array_equal(observed_counts, n_atoms):
            raise ValueError("archive atom counts do not match structure n_atoms")
        expected_starts = np.concatenate((
            np.zeros(1, dtype=np.int64), np.cumsum(n_atoms[:-1], dtype=np.int64)
        ))
        if not np.array_equal(structures["atom_start"][:], expected_starts):
            raise ValueError("archive atom_start offsets are inconsistent")

        atom_uncertainty = atoms["committee_force_atom_std_mean"][:].astype(np.float64)
        atom_error = atoms["committee_force_atom_abs_error_mean"][:].astype(np.float64)
        atomic_number = atoms["atomic_number"][:].astype(np.int16)
        if not np.isfinite(atom_uncertainty).all() or not np.isfinite(atom_error).all():
            raise ValueError("atom uncertainty/error contains non-finite values")
        structure_uncertainty_mean, structure_uncertainty_max, _ = graph_reduce(
            atom_uncertainty, structure_index, structure_count
        )
        structure_error_mean, structure_error_max, _ = graph_reduce(
            atom_error, structure_index, structure_count
        )

        reference_energy = structures["reference_energy"][:].astype(np.float64)
        energy_mean = structures["committee_energy_mean"][:].astype(np.float64)
        energy_std = structures["committee_energy_std"][:].astype(np.float64)
        energy_error = energy_mean - reference_energy
        energy_abs = np.abs(energy_error)
        energy_abs_per_atom = energy_abs / n_atoms

        force_abs_sum = 0.0
        force_sq_sum = 0.0
        head_force_abs_sum = np.zeros(int(handle.attrs["committee_size"]), dtype=np.float64)
        head_force_sq_sum = np.zeros_like(head_force_abs_sum)
        original_force_abs_sum = 0.0
        has_original_forces = bool(handle.attrs.get("has_original_forces", False))
        for start in range(0, atom_count, args.chunk_size):
            stop = min(atom_count, start + args.chunk_size)
            reference_force = atoms["reference_force"][start:stop].astype(np.float64)
            force_error = atoms["committee_force_error"][start:stop].astype(np.float64)
            force_heads = atoms["committee_force_heads"][start:stop].astype(np.float64)
            if not all(np.isfinite(values).all() for values in (
                reference_force, force_error, force_heads
            )):
                raise ValueError("raw force archive contains non-finite values")
            force_abs_sum += float(np.abs(force_error).sum())
            force_sq_sum += float(np.square(force_error).sum())
            head_error = force_heads - reference_force[:, None, :]
            head_force_abs_sum += np.abs(head_error).sum(axis=(0, 2))
            head_force_sq_sum += np.square(head_error).sum(axis=(0, 2))
            if has_original_forces:
                original = atoms["original_force"][start:stop].astype(np.float64)
                original_force_abs_sum += float(np.abs(original - reference_force).sum())

        component_count = atom_count * 3
        energy_heads = structures["committee_energy_heads"][:].astype(np.float64)
        head_energy_error = energy_heads - reference_energy[:, None]
        per_head = {}
        for head in range(energy_heads.shape[1]):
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

        config_type = decode_strings(structures["config_type"])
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
            "archive": str(args.archive.resolve()),
            "checkpoint": str(handle.attrs["checkpoint"]),
            "structure_count": structure_count,
            "atom_count": atom_count,
            "committee_size": int(handle.attrs["committee_size"]),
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
    output = args.output_dir / "metrics_correlations.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    rows = []
    for layer, values in correlations.items():
        rows.append({"scope": "all", "metric": layer, **values})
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
