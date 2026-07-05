#!/usr/bin/env python3
"""Evaluate original and committee heads on a sharded HDF5 test set."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

import h5py
import numpy as np
import torch

from mace import data
from mace.data.atomic_data import AtomicData, get_data_loader
from mace.mace_module import PotentialModule
from mace.tools.utils import AtomicNumberTable

from build_force_mae_candidate_pool import (
    H5Record,
    batched,
    config_from_h5_record,
    h5_record_from_group,
    infer_committee_head,
    natural_sort_key,
    sorted_h5_child_names,
)


DEFAULT_H5_ROOT = Path(
    "/home/workspace/rlyh/ReactBench/data_rxn_splits/"
    "transition1x_full_dedup_committee_fullshared_8heads_hdf5_p4/test"
)
DEFAULT_CHECKPOINT_ROOT = Path(
    "/home/workspace/rlyh/model_ini/active_learning/transition1x_committee_al/"
    "final_30k_partition_8heads_lr1e-4_s30000/train_run/checkpoints"
)
DEFAULT_OUTPUT_DIR = Path(
    "/home/workspace/rlyh/model_ini/active_learning/transition1x_committee_al/"
    "final_30k_partition_8heads_lr1e-4_s30000/test_eval_fullshared_8heads"
)
PREDICTOR_ORDER = ["original", *[f"head_{idx}" for idx in range(8)], "committee_mean"]


@dataclass
class MetricAccumulator:
    n_configs: int = 0
    n_atoms: int = 0
    n_force_components: int = 0
    energy_abs_error_sum: float = 0.0
    energy_per_atom_abs_error_sum: float = 0.0
    energy_per_atom_sq_error_sum: float = 0.0
    force_abs_error_sum: float = 0.0
    force_sq_error_sum: float = 0.0
    force_max_abs_error: float = 0.0

    def update(
        self,
        *,
        pred_energy: np.ndarray,
        pred_forces: np.ndarray,
        ref_energy: np.ndarray,
        ref_forces: np.ndarray,
        num_atoms: np.ndarray,
    ) -> None:
        energy_error = np.asarray(pred_energy, dtype=np.float64) - np.asarray(
            ref_energy,
            dtype=np.float64,
        )
        per_atom_error = energy_error / np.maximum(num_atoms.astype(np.float64), 1.0)
        force_error = np.asarray(pred_forces, dtype=np.float64) - np.asarray(
            ref_forces,
            dtype=np.float64,
        )

        self.n_configs += int(ref_energy.shape[0])
        self.n_atoms += int(np.sum(num_atoms))
        self.n_force_components += int(force_error.size)
        self.energy_abs_error_sum += float(np.sum(np.abs(energy_error)))
        self.energy_per_atom_abs_error_sum += float(np.sum(np.abs(per_atom_error)))
        self.energy_per_atom_sq_error_sum += float(np.sum(per_atom_error * per_atom_error))
        self.force_abs_error_sum += float(np.sum(np.abs(force_error)))
        self.force_sq_error_sum += float(np.sum(force_error * force_error))
        if force_error.size:
            self.force_max_abs_error = max(
                self.force_max_abs_error,
                float(np.max(np.abs(force_error))),
            )

    def merge(self, other: "MetricAccumulator") -> None:
        self.n_configs += other.n_configs
        self.n_atoms += other.n_atoms
        self.n_force_components += other.n_force_components
        self.energy_abs_error_sum += other.energy_abs_error_sum
        self.energy_per_atom_abs_error_sum += other.energy_per_atom_abs_error_sum
        self.energy_per_atom_sq_error_sum += other.energy_per_atom_sq_error_sum
        self.force_abs_error_sum += other.force_abs_error_sum
        self.force_sq_error_sum += other.force_sq_error_sum
        self.force_max_abs_error = max(self.force_max_abs_error, other.force_max_abs_error)

    def to_dict(self) -> dict:
        n_configs = max(self.n_configs, 1)
        n_force_components = max(self.n_force_components, 1)
        return {
            "n_configs": self.n_configs,
            "n_atoms": self.n_atoms,
            "n_force_components": self.n_force_components,
            "energy_mae_mev": self.energy_abs_error_sum / n_configs * 1000.0,
            "energy_mae_per_atom_mev": (
                self.energy_per_atom_abs_error_sum / n_configs * 1000.0
            ),
            "energy_rmse_per_atom_mev": (
                self.energy_per_atom_sq_error_sum / n_configs
            )
            ** 0.5
            * 1000.0,
            "force_mae_mev_A": self.force_abs_error_sum / n_force_components * 1000.0,
            "force_rmse_mev_A": (self.force_sq_error_sum / n_force_components)
            ** 0.5
            * 1000.0,
            "force_max_abs_mev_A": self.force_max_abs_error * 1000.0,
        }


@dataclass
class EvaluationStats:
    predictors: dict[str, MetricAccumulator] = field(default_factory=dict)
    config_type_counts: Counter = field(default_factory=Counter)

    def accumulator(self, predictor: str) -> MetricAccumulator:
        return self.predictors.setdefault(predictor, MetricAccumulator())

    def merge(self, other: "EvaluationStats") -> None:
        self.config_type_counts.update(other.config_type_counts)
        for predictor, accumulator in other.predictors.items():
            self.accumulator(predictor).merge(accumulator)

    def to_dict(self) -> dict:
        return {
            "predictors": {
                predictor: accumulator.to_dict()
                for predictor, accumulator in sorted(
                    self.predictors.items(),
                    key=lambda item: PREDICTOR_ORDER.index(item[0])
                    if item[0] in PREDICTOR_ORDER
                    else len(PREDICTOR_ORDER),
                )
            },
            "config_type_counts": dict(self.config_type_counts),
        }


def iter_h5_files(root: Path) -> list[Path]:
    return sorted(Path(root).glob("*.h5"), key=natural_sort_key)


def iter_records_from_files(paths: Sequence[Path]) -> Iterable[H5Record]:
    local_counts: Counter[str] = Counter()
    source_index = 0
    for h5_path in paths:
        with h5py.File(h5_path, "r") as h5_file:
            for batch_name in sorted_h5_child_names(h5_file, "config_batch_"):
                batch_group = h5_file[batch_name]
                for config_name in sorted_h5_child_names(batch_group, "config_"):
                    config_group = batch_group[config_name]
                    committee_head = infer_committee_head(h5_path, config_group)
                    h5_local_index = local_counts[committee_head]
                    local_counts[committee_head] += 1
                    yield h5_record_from_group(
                        h5_path,
                        batch_name,
                        config_name,
                        config_group,
                        committee_head=committee_head,
                        h5_local_index=h5_local_index,
                        source_index=source_index,
                    )
                    source_index += 1


def split_atom_values(values: np.ndarray, ptr: torch.Tensor) -> list[np.ndarray]:
    boundaries = ptr.detach().cpu().numpy().astype(np.int64)
    return list(np.split(values, boundaries[1:-1], axis=0))


def evaluate_batch(
    model: torch.nn.Module,
    z_table: AtomicNumberTable,
    records: Sequence[H5Record],
    *,
    device: torch.device,
    stats: EvaluationStats,
) -> None:
    configs = [config_from_h5_record(record) for record in records]
    dataset = [
        AtomicData.from_config(
            config,
            z_table=z_table,
            cutoff=float(model.r_max),
            heads=["Default"],
        )
        for config in configs
    ]
    loader = get_data_loader(dataset, batch_size=len(dataset), shuffle=False, drop_last=False)
    batch = next(iter(loader)).to(device)

    with torch.enable_grad():
        output = model.forward(batch, training=False, compute_force=True)

    ref_energy = batch.energy.detach().cpu().numpy().reshape(-1).astype(np.float64)
    ref_forces = batch.forces.detach().cpu().numpy().astype(np.float64)
    ptr = batch.ptr
    num_atoms = (ptr[1:] - ptr[:-1]).detach().cpu().numpy().astype(np.int64)
    for record in records:
        stats.config_type_counts.update([record.config_type])

    original_energy = output["energy"].detach().cpu().numpy().reshape(-1)
    original_forces = output["forces"].detach().cpu().numpy()
    stats.accumulator("original").update(
        pred_energy=original_energy,
        pred_forces=original_forces,
        ref_energy=ref_energy,
        ref_forces=ref_forces,
        num_atoms=num_atoms,
    )

    committee = output.get("committee")
    if not isinstance(committee, dict) or committee.get("energy") is None:
        raise RuntimeError("checkpoint does not contain committee outputs")
    committee_energy = committee["energy"].detach().cpu().numpy()
    committee_forces = committee["forces"].detach().cpu().numpy()
    head_indices = committee["head_indices"].detach().cpu().numpy().astype(int).tolist()

    for local_head_index, head_idx in enumerate(head_indices):
        stats.accumulator(f"head_{head_idx}").update(
            pred_energy=committee_energy[local_head_index].reshape(-1),
            pred_forces=committee_forces[local_head_index],
            ref_energy=ref_energy,
            ref_forces=ref_forces,
            num_atoms=num_atoms,
        )

    stats.accumulator("committee_mean").update(
        pred_energy=committee_energy.mean(axis=0).reshape(-1),
        pred_forces=committee_forces.mean(axis=0),
        ref_energy=ref_energy,
        ref_forces=ref_forces,
        num_atoms=num_atoms,
    )


def evaluate_worker(args: argparse.Namespace) -> int:
    if args.torch_num_threads is not None:
        torch.set_num_threads(args.torch_num_threads)
    device = torch.device(args.device)
    module = PotentialModule.load_from_checkpoint(str(args.checkpoint), map_location=args.device)
    model = module.potential.to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    z_table = AtomicNumberTable([int(z) for z in model.atomic_numbers.tolist()])

    stats = EvaluationStats()
    processed = 0
    for record_batch in batched(iter_records_from_files(args.h5_file), args.batch_size):
        if args.max_configs_per_worker is not None:
            remaining = args.max_configs_per_worker - processed
            if remaining <= 0:
                break
            record_batch = record_batch[:remaining]
        evaluate_batch(model, z_table, record_batch, device=device, stats=stats)
        processed += len(record_batch)
        if args.progress_interval and processed % args.progress_interval < len(record_batch):
            print(
                f"checkpoint={args.checkpoint_label} worker={args.worker_index} "
                f"processed={processed}",
                flush=True,
            )

    payload = {
        "checkpoint_label": args.checkpoint_label,
        "checkpoint": str(args.checkpoint),
        "worker_index": args.worker_index,
        "h5_files": [str(path) for path in args.h5_file],
        "processed_count": processed,
        **stats.to_dict(),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return 0


def split_files_for_workers(files: Sequence[Path], worker_count: int) -> list[list[Path]]:
    groups = [[] for _ in range(worker_count)]
    for index, path in enumerate(files):
        groups[index % worker_count].append(path)
    return groups


def parse_checkpoint_specs(values: Sequence[str]) -> list[tuple[str, Path]]:
    specs = []
    for value in values:
        if "=" in value:
            label, path = value.split("=", 1)
        else:
            path_obj = Path(value)
            label = path_obj.stem
            path = value
        specs.append((label, Path(path)))
    return specs


def load_worker_stats(path: Path) -> EvaluationStats:
    data_obj = json.loads(path.read_text(encoding="utf-8"))
    stats = EvaluationStats()
    stats.config_type_counts.update(data_obj.get("config_type_counts", {}))
    for predictor, values in data_obj.get("predictors", {}).items():
        accumulator = MetricAccumulator()
        accumulator.n_configs = int(values["n_configs"])
        accumulator.n_atoms = int(values["n_atoms"])
        accumulator.n_force_components = int(values["n_force_components"])
        accumulator.energy_abs_error_sum = (
            float(values["energy_mae_mev"]) / 1000.0 * accumulator.n_configs
        )
        accumulator.energy_per_atom_abs_error_sum = (
            float(values["energy_mae_per_atom_mev"]) / 1000.0 * accumulator.n_configs
        )
        accumulator.energy_per_atom_sq_error_sum = (
            (float(values["energy_rmse_per_atom_mev"]) / 1000.0) ** 2
            * accumulator.n_configs
        )
        accumulator.force_abs_error_sum = (
            float(values["force_mae_mev_A"]) / 1000.0 * accumulator.n_force_components
        )
        accumulator.force_sq_error_sum = (
            (float(values["force_rmse_mev_A"]) / 1000.0) ** 2
            * accumulator.n_force_components
        )
        accumulator.force_max_abs_error = float(values["force_max_abs_mev_A"]) / 1000.0
        stats.predictors[predictor] = accumulator
    return stats


def write_summary_csv(path: Path, summary_rows: list[dict]) -> None:
    fieldnames = [
        "checkpoint",
        "predictor",
        "n_configs",
        "n_atoms",
        "n_force_components",
        "energy_mae_mev",
        "energy_mae_per_atom_mev",
        "energy_rmse_per_atom_mev",
        "force_mae_mev_A",
        "force_rmse_mev_A",
        "force_max_abs_mev_A",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)


def run_parent(args: argparse.Namespace) -> int:
    checkpoints = parse_checkpoint_specs(args.checkpoint)
    devices = [device.strip() for device in args.devices.split(",") if device.strip()]
    h5_files = iter_h5_files(args.h5_root)
    if not h5_files:
        raise FileNotFoundError(f"no HDF5 files found under {args.h5_root}")
    file_groups = split_files_for_workers(h5_files, len(devices))

    all_summary_rows = []
    checkpoint_summaries = {}
    for checkpoint_label, checkpoint_path in checkpoints:
        part_dir = args.output_dir / checkpoint_label / "parts"
        part_dir.mkdir(parents=True, exist_ok=True)
        processes = []
        for worker_index, (device_id, worker_files) in enumerate(zip(devices, file_groups)):
            if not worker_files:
                continue
            output_json = part_dir / f"worker_{worker_index}.json"
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "worker",
                "--checkpoint-label",
                checkpoint_label,
                "--checkpoint",
                str(checkpoint_path),
                "--worker-index",
                str(worker_index),
                "--output-json",
                str(output_json),
                "--batch-size",
                str(args.batch_size),
                "--device",
                "cuda",
                "--progress-interval",
                str(args.progress_interval),
            ]
            if args.max_configs_per_worker is not None:
                command.extend(["--max-configs-per-worker", str(args.max_configs_per_worker)])
            if args.torch_num_threads is not None:
                command.extend(["--torch-num-threads", str(args.torch_num_threads)])
            for h5_file in worker_files:
                command.extend(["--h5-file", str(h5_file)])
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = device_id
            print(
                f"start checkpoint={checkpoint_label} worker={worker_index} "
                f"gpu={device_id} files={len(worker_files)}",
                flush=True,
            )
            processes.append((subprocess.Popen(command, env=env), command))

        failed = []
        for process, command in processes:
            returncode = process.wait()
            if returncode != 0:
                failed.append((returncode, command))
        if failed:
            for returncode, command in failed:
                print(
                    f"FAILED returncode={returncode}: {shlex.join(command)}",
                    file=sys.stderr,
                )
            return 1

        merged = EvaluationStats()
        for part_json in sorted(part_dir.glob("worker_*.json"), key=natural_sort_key):
            merged.merge(load_worker_stats(part_json))
        checkpoint_summary = merged.to_dict()
        checkpoint_summary.update({
            "checkpoint_label": checkpoint_label,
            "checkpoint": str(checkpoint_path),
            "h5_root": str(args.h5_root),
            "h5_file_count": len(h5_files),
        })
        summary_json = args.output_dir / checkpoint_label / "summary.json"
        summary_json.write_text(
            json.dumps(checkpoint_summary, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        checkpoint_summaries[checkpoint_label] = checkpoint_summary
        for predictor, values in checkpoint_summary["predictors"].items():
            all_summary_rows.append({
                "checkpoint": checkpoint_label,
                "predictor": predictor,
                **values,
            })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_summary_csv(args.output_dir / "summary.csv", all_summary_rows)
    (args.output_dir / "summary.json").write_text(
        json.dumps(checkpoint_summaries, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote summary: {args.output_dir / 'summary.csv'}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command")

    parent = subparsers.add_parser("run", help="Run 4-GPU checkpoint evaluation.")
    parent.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parent.add_argument(
        "--checkpoint",
        action="append",
        default=[
            f"best={DEFAULT_CHECKPOINT_ROOT / 'best.ckpt'}",
            f"last={DEFAULT_CHECKPOINT_ROOT / 'last.ckpt'}",
        ],
    )
    parent.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parent.add_argument("--devices", default="0,1,2,3")
    parent.add_argument("--batch-size", type=int, default=64)
    parent.add_argument("--progress-interval", type=int, default=10000)
    parent.add_argument("--max-configs-per-worker", type=int, default=None)
    parent.add_argument("--torch-num-threads", type=int, default=1)
    parent.set_defaults(func=run_parent)

    worker = subparsers.add_parser("worker", help=argparse.SUPPRESS)
    worker.add_argument("--checkpoint-label", required=True)
    worker.add_argument("--checkpoint", type=Path, required=True)
    worker.add_argument("--worker-index", type=int, required=True)
    worker.add_argument("--h5-file", type=Path, action="append", required=True)
    worker.add_argument("--output-json", type=Path, required=True)
    worker.add_argument("--batch-size", type=int, default=64)
    worker.add_argument("--device", default="cuda")
    worker.add_argument("--progress-interval", type=int, default=10000)
    worker.add_argument("--max-configs-per-worker", type=int, default=None)
    worker.add_argument("--torch-num-threads", type=int, default=1)
    worker.set_defaults(func=evaluate_worker)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        args = parser.parse_args(["run", *(argv or [])])
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
