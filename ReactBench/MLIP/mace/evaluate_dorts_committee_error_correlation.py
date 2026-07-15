#!/usr/bin/env python3
"""Evaluate committee MAE and atom/structure uncertainty-error correlations."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from scipy.stats import kendalltau, pearsonr, spearmanr
from torch.utils.data import ConcatDataset

from mace.data.atomic_data import get_data_loader
from mace.data.hdf5_dataset import HDF5Dataset
from mace.mace_module import PotentialModule
from mace.tools.committee_uncertainty import committee_uncertainty_from_output
from mace.tools.utils import AtomicNumberTable


def numbered(path: Path) -> tuple[str, int]:
    stem = path.stem
    tail = stem.rsplit("_", 1)[-1]
    return stem.rsplit("_", 1)[0], int(tail) if tail.isdigit() else -1


def correlation(left: list[float], right: list[float]) -> dict[str, float | int]:
    x = np.asarray(left, dtype=np.float64)
    y = np.asarray(right, dtype=np.float64)
    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]
    if x.size < 2:
        raise ValueError("at least two finite values are required for correlation")
    result = {
        "count": int(x.size),
        "pearson": float(pearsonr(x, y).statistic),
        "spearman": float(spearmanr(x, y).statistic),
        "kendall": float(kendalltau(x, y, variant="b", nan_policy="omit").statistic),
    }
    if not all(math.isfinite(value) for key, value in result.items() if key != "count"):
        raise ValueError("correlation is non-finite")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--expected", type=int)
    parser.add_argument("--progress-interval", type=int, default=100)
    args = parser.parse_args(argv)
    if args.batch_size <= 0 or args.progress_interval <= 0:
        raise ValueError("batch size and progress interval must be positive")

    files = sorted(args.data_dir.glob("*.h5"), key=numbered)
    if not files:
        raise FileNotFoundError(f"no H5 files in {args.data_dir}")
    device = torch.device(args.device)
    module = PotentialModule.load_from_checkpoint(str(args.checkpoint), map_location=device)
    model = module.potential.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    z_table = AtomicNumberTable([int(value) for value in model.atomic_numbers.tolist()])
    dataset = ConcatDataset([
        HDF5Dataset(str(path), r_max=float(model.r_max), z_table=z_table, heads=None, head=None)
        for path in files
    ])
    if args.expected is not None and len(dataset) != args.expected:
        raise ValueError(f"dataset count {len(dataset)} != expected {args.expected}")
    loader = get_data_loader(dataset, batch_size=args.batch_size, shuffle=False, drop_last=False)

    structure_uncertainty_mean: list[float] = []
    structure_uncertainty_max: list[float] = []
    structure_error_mean: list[float] = []
    structure_error_max: list[float] = []
    atom_uncertainty: list[float] = []
    atom_error: list[float] = []
    energy_uncertainty: list[float] = []
    energy_abs_error_per_atom: list[float] = []
    energy_abs_error_sum = 0.0
    energy_abs_error_per_atom_sum = 0.0
    force_abs_error_sum = 0.0
    force_component_count = 0
    processed = 0
    started = time.monotonic()

    for batch in loader:
        batch = batch.to(device)
        with torch.enable_grad():
            output = model.forward(
                batch,
                training=False,
                compute_force=True,
                compute_original_force=False,
            )
        uncertainty = committee_uncertainty_from_output(output, batch)
        reference_energy = batch.energy.to(device)
        reference_forces = batch.forces.to(device)
        energy_error = uncertainty["energy_mean"] - reference_energy
        force_component_abs_error = torch.abs(
            uncertainty["forces_mean"] - reference_forces
        )
        atom_component_mae = force_component_abs_error.mean(dim=-1)
        atom_batch = batch.batch.to(device=device, dtype=torch.long)
        num_graphs = uncertainty["energy_mean"].numel()
        atom_counts = torch.bincount(atom_batch, minlength=num_graphs).to(
            uncertainty["energy_mean"].dtype
        )
        energy_per_atom = torch.abs(energy_error) / atom_counts

        for graph_index in range(num_graphs):
            mask = atom_batch == graph_index
            graph_atom_error = atom_component_mae[mask]
            structure_error_mean.append(float(graph_atom_error.mean().detach().cpu()))
            structure_error_max.append(float(graph_atom_error.max().detach().cpu()))
        structure_uncertainty_mean.extend(
            uncertainty["force_std_mean"].detach().cpu().tolist()
        )
        structure_uncertainty_max.extend(
            uncertainty["force_std_max"].detach().cpu().tolist()
        )
        atom_uncertainty.extend(uncertainty["force_atom_std"].detach().cpu().tolist())
        atom_error.extend(atom_component_mae.detach().cpu().tolist())
        energy_uncertainty.extend(
            (uncertainty["energy_std"] / atom_counts).detach().cpu().tolist()
        )
        energy_abs_error_per_atom.extend(energy_per_atom.detach().cpu().tolist())
        energy_abs_error_sum += float(torch.abs(energy_error).sum().detach().cpu())
        energy_abs_error_per_atom_sum += float(energy_per_atom.sum().detach().cpu())
        force_abs_error_sum += float(force_component_abs_error.sum().detach().cpu())
        force_component_count += force_component_abs_error.numel()
        processed += num_graphs
        if processed == len(dataset) or processed % args.progress_interval < num_graphs:
            print(json.dumps({
                "processed": processed,
                "total": len(dataset),
                "elapsed_seconds": time.monotonic() - started,
            }), flush=True)

    result = {
        "status": "passed",
        "checkpoint": str(args.checkpoint.resolve()),
        "data_dir": str(args.data_dir.resolve()),
        "structure_count": processed,
        "atom_count": len(atom_error),
        "mae": {
            "energy_eV": energy_abs_error_sum / processed,
            "energy_per_atom_eV": energy_abs_error_per_atom_sum / processed,
            "energy_per_atom_meV": energy_abs_error_per_atom_sum / processed * 1000.0,
            "force_eV_A": force_abs_error_sum / force_component_count,
            "force_meV_A": force_abs_error_sum / force_component_count * 1000.0,
        },
        "correlations": {
            "structure_force_mean": correlation(
                structure_uncertainty_mean, structure_error_mean
            ),
            "structure_force_max": correlation(
                structure_uncertainty_max, structure_error_max
            ),
            "atom_force": correlation(atom_uncertainty, atom_error),
            "structure_energy_per_atom": correlation(
                energy_uncertainty, energy_abs_error_per_atom
            ),
        },
        "definitions": {
            "atom_uncertainty": "mean component-wise force std across 8 heads per atom",
            "atom_error": "mean absolute xyz component error of committee-mean force per atom",
            "structure_mean": "mean of atom values within each structure",
            "structure_max": "max of atom values within each structure",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
