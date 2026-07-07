#!/usr/bin/env python3
"""Probe initial committee force uncertainty for noisy copied readouts."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterable, Optional, Sequence

import h5py
import numpy as np
import torch

from mace.data.atomic_data import AtomicData, get_data_loader
from mace.tools.utils import AtomicNumberTable

from build_force_mae_candidate_pool import (
    H5Record,
    config_from_h5_record,
    h5_record_from_group,
    infer_committee_head,
    natural_sort_key,
    sorted_h5_child_names,
)
from train_committee_readouts import build_configs, parse_args as parse_train_args
from mace.mace_module import PotentialModule


DEFAULT_H5 = Path(
    "/home/workspace/rlyh/model_ini/active_learning/transition1x_committee_al/"
    "final_60k_bootstrap_8heads_lr1e-4_s30000/data/val/val_0.h5"
)
DEFAULT_SOURCE_CHECKPOINT = Path(
    "/home/workspace/rlyh/model_ini/ReactBench/ckpt/mace (1).ckpt"
)
DEFAULT_OUTPUT_DIR = Path(
    "/home/workspace/rlyh/model_ini/active_learning/transition1x_committee_al/"
    "noisy_readout_probe/final60k_val500_large_noise_b64"
)
DEFAULT_NOISE_STDS = (3.0e-3, 5.0e-3, 7.0e-3, 1.0e-2, 2.0e-2)
DEFAULT_DEVICES = "0,1"
DEFAULT_BATCH_SIZE = 64
DEFAULT_MAX_CONFIGS = 500
SUMMARY_COLUMNS = [
    "noise_std",
    "n_configs",
    "n_atoms",
    "n_force_components",
    "original_force_mae_mev_A",
    "committee_mean_force_mae_mev_A",
    "committee_vs_original_force_mae_mev_A",
    "force_std_component_mean_mev_A",
    "force_std_component_p50_mev_A",
    "force_std_component_p90_mev_A",
    "force_std_component_p95_mev_A",
    "force_std_component_p99_mev_A",
    "force_std_component_max_mev_A",
    "atom_force_std_mean_component_mean_mev_A",
    "atom_force_std_mean_component_p50_mev_A",
    "atom_force_std_mean_component_p90_mev_A",
    "atom_force_std_mean_component_p95_mev_A",
    "atom_force_std_mean_component_p99_mev_A",
    "atom_force_std_mean_component_max_mev_A",
    "struct_force_std_max_atom_mean_component_mean_mev_A",
    "struct_force_std_max_atom_mean_component_p50_mev_A",
    "struct_force_std_max_atom_mean_component_p90_mev_A",
    "struct_force_std_max_atom_mean_component_p95_mev_A",
    "struct_force_std_max_atom_mean_component_p99_mev_A",
    "struct_force_std_max_atom_mean_component_max_mev_A",
]


def parse_float_list(values: Sequence[str]) -> list[float]:
    return [float(value) for value in values]


def parse_devices(value: str) -> list[str]:
    devices = [item.strip() for item in value.split(",") if item.strip()]
    if not devices:
        raise ValueError("at least one device is required")
    normalized = []
    for device in devices:
        if device == "cpu" or device.startswith("cuda:"):
            normalized.append(device)
        else:
            normalized.append(f"cuda:{device}")
    return normalized


def iter_h5_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    files = sorted(path.glob("*.h5"), key=natural_sort_key)
    if not files:
        raise FileNotFoundError(f"no HDF5 files found at {path}")
    return files


def iter_records_from_h5(paths: Sequence[Path], max_configs: Optional[int]) -> Iterable[H5Record]:
    yielded = 0
    source_index = 0
    for h5_path in paths:
        with h5py.File(h5_path, "r") as h5_file:
            for batch_name in sorted_h5_child_names(h5_file, "config_batch_"):
                batch_group = h5_file[batch_name]
                for config_name in sorted_h5_child_names(batch_group, "config_"):
                    if max_configs is not None and yielded >= max_configs:
                        return
                    config_group = batch_group[config_name]
                    yield h5_record_from_group(
                        h5_path,
                        batch_name,
                        config_name,
                        config_group,
                        committee_head=infer_committee_head(h5_path, config_group),
                        h5_local_index=yielded,
                        source_index=source_index,
                    )
                    yielded += 1
                    source_index += 1


def batched(records: Sequence[H5Record], batch_size: int) -> Iterable[Sequence[H5Record]]:
    for start in range(0, len(records), batch_size):
        yield records[start : start + batch_size]


def percentile(values: np.ndarray, q: float) -> float:
    if values.size == 0:
        return float("nan")
    return float(np.percentile(values, q))


def summarize_distribution(prefix: str, values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.size == 0:
        return {
            f"{prefix}_mean_mev_A": float("nan"),
            f"{prefix}_p50_mev_A": float("nan"),
            f"{prefix}_p90_mev_A": float("nan"),
            f"{prefix}_p95_mev_A": float("nan"),
            f"{prefix}_p99_mev_A": float("nan"),
            f"{prefix}_max_mev_A": float("nan"),
        }
    mev_values = values * 1000.0
    return {
        f"{prefix}_mean_mev_A": float(np.mean(mev_values)),
        f"{prefix}_p50_mev_A": percentile(mev_values, 50),
        f"{prefix}_p90_mev_A": percentile(mev_values, 90),
        f"{prefix}_p95_mev_A": percentile(mev_values, 95),
        f"{prefix}_p99_mev_A": percentile(mev_values, 99),
        f"{prefix}_max_mev_A": float(np.max(mev_values)),
    }


def build_probe_model(args: argparse.Namespace, noise_std: float, device: torch.device) -> torch.nn.Module:
    train_args = parse_train_args(
        [
            "--source-checkpoint-path",
            str(args.source_checkpoint_path),
            "--committee-size",
            str(args.committee_size),
            "--committee-seed",
            str(args.committee_seed),
            "--committee-readout-init",
            "copy_original_noise",
            "--committee-readout-noise-std",
            str(noise_std),
            "--accelerator",
            "cpu",
            "--devices",
            "1",
            "--precision",
            args.precision,
        ]
    )
    model_config, optimizer_config, training_config = build_configs(train_args)
    module = PotentialModule(
        model_config=model_config,
        optimizer_config=optimizer_config,
        training_config=training_config,
    )
    model = module.potential.to(device)
    model.eval()
    return model


def split_atom_values(values: np.ndarray, ptr: torch.Tensor) -> list[np.ndarray]:
    boundaries = ptr.detach().cpu().numpy().astype(np.int64)
    return list(np.split(values, boundaries[1:-1], axis=0))


def evaluate_noise_std(args: argparse.Namespace, noise_std: float, device: torch.device) -> dict[str, float]:
    torch.set_default_dtype(torch.float64 if args.precision.startswith("64") else torch.float32)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    model = build_probe_model(args, noise_std, device)
    z_table = AtomicNumberTable([int(z) for z in model.atomic_numbers.tolist()])
    records = list(iter_records_from_h5(iter_h5_files(args.h5), args.max_configs))
    if not records:
        raise RuntimeError("no records selected for probing")

    original_force_abs_sum = 0.0
    committee_force_abs_sum = 0.0
    committee_original_force_abs_sum = 0.0
    force_components = 0
    n_atoms = 0
    component_std_values = []
    atom_mean_component_std_values = []
    struct_max_atom_mean_component_std_values = []

    for record_batch in batched(records, args.batch_size):
        configs = [config_from_h5_record(record) for record in record_batch]
        dataset = [
            AtomicData.from_config(
                config,
                z_table=z_table,
                cutoff=float(model.r_max),
                heads=["Default"],
            )
            for config in configs
        ]
        loader = get_data_loader(
            dataset,
            batch_size=len(dataset),
            shuffle=False,
            drop_last=False,
        )
        batch = next(iter(loader)).to(device)
        with torch.enable_grad():
            output = model.forward(batch, training=False, compute_force=True)

        original_forces = output["forces"].detach()
        committee_forces = output["committee"]["forces"].detach()
        committee_mean_forces = committee_forces.mean(dim=0)
        ref_forces = batch.forces.detach()
        force_std_component = torch.std(committee_forces, dim=0, unbiased=False)
        atom_mean_component_std = force_std_component.mean(dim=-1)

        original_force_abs_sum += float(torch.sum(torch.abs(original_forces - ref_forces)).cpu().item())
        committee_force_abs_sum += float(torch.sum(torch.abs(committee_mean_forces - ref_forces)).cpu().item())
        committee_original_force_abs_sum += float(torch.sum(torch.abs(committee_mean_forces - original_forces)).cpu().item())
        force_components += int(ref_forces.numel())
        n_atoms += int(ref_forces.shape[0])

        component_std_values.append(force_std_component.detach().cpu().numpy().reshape(-1))
        atom_std_np = atom_mean_component_std.detach().cpu().numpy().reshape(-1)
        atom_mean_component_std_values.append(atom_std_np)
        for atom_values in split_atom_values(atom_std_np, batch.ptr):
            if atom_values.size:
                struct_max_atom_mean_component_std_values.append(float(np.max(atom_values)))

        del batch, output, committee_forces, committee_mean_forces, original_forces, ref_forces
        if device.type == "cuda":
            torch.cuda.empty_cache()

    n_force_components = max(force_components, 1)
    result = {
        "noise_std": float(noise_std),
        "n_configs": int(len(records)),
        "n_atoms": int(n_atoms),
        "n_force_components": int(force_components),
        "original_force_mae_mev_A": original_force_abs_sum / n_force_components * 1000.0,
        "committee_mean_force_mae_mev_A": committee_force_abs_sum / n_force_components * 1000.0,
        "committee_vs_original_force_mae_mev_A": committee_original_force_abs_sum / n_force_components * 1000.0,
    }
    result.update(
        summarize_distribution(
            "force_std_component",
            np.concatenate(component_std_values) if component_std_values else np.array([]),
        )
    )
    result.update(
        summarize_distribution(
            "atom_force_std_mean_component",
            np.concatenate(atom_mean_component_std_values)
            if atom_mean_component_std_values
            else np.array([]),
        )
    )
    result.update(
        summarize_distribution(
            "struct_force_std_max_atom_mean_component",
            np.asarray(struct_max_atom_mean_component_std_values, dtype=np.float64),
        )
    )
    return result


def write_summary(output_dir: Path, results: Sequence[dict[str, float]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    sorted_results = sorted(results, key=lambda item: item["noise_std"])
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sorted_results)
    (output_dir / "summary.json").write_text(
        json.dumps(sorted_results, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


def print_summary(results: Sequence[dict[str, float]]) -> None:
    header = (
        "noise_std | F_MAE mean/orig meV/A | "
        "atom_std_p95 meV/A | struct_max_p95 meV/A | struct_max_max meV/A"
    )
    print(header)
    print("-" * len(header))
    for result in sorted(results, key=lambda item: item["noise_std"]):
        print(
            f"{result['noise_std']:.3g} | "
            f"{result['committee_mean_force_mae_mev_A']:.3f}/"
            f"{result['original_force_mae_mev_A']:.3f} | "
            f"{result['atom_force_std_mean_component_p95_mev_A']:.3f} | "
            f"{result['struct_force_std_max_atom_mean_component_p95_mev_A']:.3f} | "
            f"{result['struct_force_std_max_atom_mean_component_max_mev_A']:.3f}"
        )


def run_worker(args: argparse.Namespace) -> int:
    device = torch.device(args.worker_device)
    result = evaluate_noise_std(args, args.worker_noise_std, device)
    args.worker_output.parent.mkdir(parents=True, exist_ok=True)
    args.worker_output.write_text(
        json.dumps(result, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, ensure_ascii=True), flush=True)
    return 0


def run_parent(args: argparse.Namespace) -> int:
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    devices = parse_devices(args.devices)
    pending = list(args.noise_stds)
    available_devices = list(devices)
    running: list[tuple[subprocess.Popen, Path, float, str]] = []
    results = []

    def launch(noise_std: float, device: str) -> None:
        worker_output = output_dir / "workers" / f"noise_{noise_std:.12g}.json"
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--worker-noise-std",
            str(noise_std),
            "--worker-device",
            device,
            "--worker-output",
            str(worker_output),
            "--h5",
            str(args.h5),
            "--source-checkpoint-path",
            str(args.source_checkpoint_path),
            "--committee-size",
            str(args.committee_size),
            "--committee-seed",
            str(args.committee_seed),
            "--batch-size",
            str(args.batch_size),
            "--precision",
            args.precision,
        ]
        if args.max_configs is not None:
            command.extend(["--max-configs", str(args.max_configs)])
        print(f"Starting noise_std={noise_std:g} on {device}", flush=True)
        running.append((subprocess.Popen(command), worker_output, noise_std, device))

    while pending and available_devices:
        launch(pending.pop(0), available_devices.pop(0))

    while running:
        still_running = []
        for process, worker_output, noise_std, device in running:
            returncode = process.poll()
            if returncode is None:
                still_running.append((process, worker_output, noise_std, device))
                continue
            available_devices.append(device)
            if returncode != 0:
                raise RuntimeError(
                    f"worker failed for noise_std={noise_std:g} on {device}: {returncode}"
                )
            results.append(json.loads(worker_output.read_text(encoding="utf-8")))
        running = still_running
        while pending and available_devices:
            launch(pending.pop(0), available_devices.pop(0))
        if running:
            time.sleep(2.0)

    write_summary(output_dir, results)
    print_summary(results)
    print(f"Wrote {output_dir / 'summary.csv'}")
    print(f"Wrote {output_dir / 'summary.json'}")
    return 0

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5", type=Path, default=DEFAULT_H5)
    parser.add_argument("--source-checkpoint-path", type=Path, default=DEFAULT_SOURCE_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--noise-stds", nargs="+", type=float, default=list(DEFAULT_NOISE_STDS))
    parser.add_argument("--committee-size", type=int, default=8)
    parser.add_argument("--committee-seed", type=int, default=20260701)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-configs", type=int, default=DEFAULT_MAX_CONFIGS)
    parser.add_argument("--devices", default=DEFAULT_DEVICES)
    parser.add_argument("--precision", default="64-true")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--worker-noise-std", type=float, default=None)
    parser.add_argument("--worker-device", default="cuda:0")
    parser.add_argument("--worker-output", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.max_configs is not None and args.max_configs <= 0:
        parser.error("--max-configs must be positive")
    if args.committee_size <= 1:
        parser.error("--committee-size must be greater than 1")
    if args.worker and (args.worker_noise_std is None or args.worker_output is None):
        parser.error("worker mode requires --worker-noise-std and --worker-output")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.worker:
        return run_worker(args)
    return run_parent(args)


if __name__ == "__main__":
    raise SystemExit(main())
