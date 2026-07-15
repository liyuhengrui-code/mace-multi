#!/usr/bin/env python3
"""Fit one fixed DORTS E0 correction from an existing committee checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from mace import data
from mace.data.atomic_data import get_data_loader
from mace.mace_module import PotentialModule
from mace.tools.utils import AtomicNumberTable


def graph_element_counts(batch, num_graphs: int, num_elements: int) -> torch.Tensor:
    counts = batch.node_attrs.new_zeros((num_graphs, num_elements))
    counts.index_add_(0, batch.batch.long(), batch.node_attrs)
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-checkpoint", type=Path, required=True)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--output-checkpoint", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--ridge", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    module = PotentialModule.load_from_checkpoint(str(args.source_checkpoint), map_location=device)
    model = module.potential.to(device).eval()
    committee = getattr(model, "committee_readouts", None)
    if not isinstance(committee, torch.nn.ModuleList) or len(committee) != 8:
        raise ValueError("source checkpoint must contain exactly 8 committee readouts")
    atomic_numbers = [int(z) for z in model.atomic_numbers.tolist()]
    z_table = AtomicNumberTable(atomic_numbers)
    dataset = data.dataset_from_sharded_hdf5(str(args.train_dir), r_max=float(model.r_max),
                                             z_table=z_table, heads=None, head=None)
    loader = get_data_loader(dataset, batch_size=args.batch_size, shuffle=False, drop_last=False)
    xtx = torch.zeros((len(atomic_numbers), len(atomic_numbers)), dtype=torch.float64, device=device)
    xty = torch.zeros(len(atomic_numbers), dtype=torch.float64, device=device)
    count = 0
    for batch in loader:
        batch = batch.to(device)
        with torch.no_grad():
            output = model.forward(batch, training=False, compute_force=False)
            prediction = output["committee"]["energy"].mean(dim=0)
        target = batch.energy.to(dtype=torch.float64)
        counts = graph_element_counts(batch, prediction.numel(), len(atomic_numbers)).to(dtype=torch.float64)
        residual = target - prediction.to(dtype=torch.float64)
        xtx += counts.T @ counts
        xty += counts.T @ residual
        count += prediction.numel()
        if args.limit is not None and count >= args.limit:
            break
        if count % 50000 < prediction.numel():
            print(json.dumps({"processed": count}), flush=True)
    if args.ridge:
        xtx += args.ridge * torch.eye(len(atomic_numbers), dtype=torch.float64, device=device)
    delta = torch.linalg.lstsq(xtx, xty.unsqueeze(1)).solution.squeeze(1)
    e0_before = model.atomic_energies_fn.atomic_energies.detach().to(dtype=torch.float64)
    e0_after = e0_before + delta

    checkpoint = torch.load(args.source_checkpoint, map_location="cpu")
    state_key = "potential.atomic_energies_fn.atomic_energies"
    checkpoint["state_dict"][state_key] = e0_after.cpu().to(checkpoint["state_dict"][state_key].dtype)
    args.output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.output_checkpoint)
    summary = {
        "source_checkpoint": str(args.source_checkpoint.resolve()),
        "output_checkpoint": str(args.output_checkpoint.resolve()),
        "train_dir": str(args.train_dir.resolve()),
        "total_configs": count,
        "committee_size": 8,
        "fit_target": "committee_mean_energy_residual",
        "atomic_numbers": atomic_numbers,
        "e0_before": dict(zip(map(str, atomic_numbers), e0_before.cpu().tolist())),
        "e0_delta": dict(zip(map(str, atomic_numbers), delta.cpu().tolist())),
        "e0_after": dict(zip(map(str, atomic_numbers), e0_after.cpu().tolist())),
        "reuse_for_all_active_learning_rounds": True,
    }
    args.output_checkpoint.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
