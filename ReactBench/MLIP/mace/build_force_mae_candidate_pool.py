#!/usr/bin/env python3
"""Build a force-MAE prefiltered candidate pool for active learning."""

from __future__ import annotations

import argparse
import csv
import heapq
import json
import math
import os
import random
import re
import shutil
import shlex
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Optional, Sequence

import h5py
import numpy as np
import torch
from ase import Atoms

from mace import data
from mace.data.atomic_data import AtomicData, get_data_loader
from mace.mace_module import PotentialModule
from mace.tools.committee_uncertainty import committee_uncertainty_from_output
from mace.tools.utils import AtomicNumberTable

DEFAULT_CONFIGS = Path(
    "/home/workspace/rlyh/ReactBench/data_rxn_splits/transition1x_full_dedup/train.extxyz"
)
DEFAULT_CHECKPOINT = Path(
    "/home/workspace/rlyh/model_ini/ReactBench/ckpt/mace (1).ckpt"
)
DEFAULT_OUTPUT_ROOT = Path(
    "/home/workspace/rlyh/model_ini/active_learning/transition1x_committee_al/"
    "candidate_pool_force_mae"
)
DEFAULT_EXCLUDE_INDICES = Path(
    "/home/workspace/rlyh/model_ini/active_learning/transition1x_committee_al/"
    "round_000/selected_indices.npy"
)
DEFAULT_HDF5_TRAIN_ROOT = Path(
    "/home/workspace/rlyh/ReactBench/data_rxn_splits/"
    "transition1x_full_dedup_committee_0share_8heads_hdf5_private_only_p4/train"
)
DEFAULT_SPLIT_EXTXYZ_ROOT = Path(
    "/home/workspace/rlyh/ReactBench/data_rxn_splits/"
    "transition1x_full_dedup_committee_0share_8heads_frame_balanced"
)
DEFAULT_EXCLUDE_CONFIGS = Path(
    "/home/workspace/rlyh/model_ini/data/"
    "transition1x_full_dedup_sample500_seed20260701/sample500.extxyz"
)
SCORE_FIELDNAMES = [
    "index",
    "source_id",
    "committee_head",
    "h5_file",
    "h5_batch",
    "h5_config",
    "h5_local_index",
    "rxn",
    "rxn_id",
    "reaction_key",
    "config_type",
    "type",
    "formula",
    "frame_index",
    "num_frames",
    "num_atoms",
    "energy_ref",
    "energy_pred",
    "energy_abs_error",
    "energy_abs_error_per_atom",
    "force_mae",
    "force_rmse",
    "force_max_abs_error",
    "ref_force_rms",
    "ref_force_max_norm",
]

COMMITTEE_SCORE_EXTRA_FIELDNAMES = [
    "energy_mean",
    "energy_std",
    "force_std_mean",
    "force_std_max",
    "uncertainty_score",
    "original_energy",
    "original_committee_energy_delta",
    "original_committee_force_mae",
    "original_committee_force_max_abs",
]
COMMITTEE_SCORE_FIELDNAMES = [*SCORE_FIELDNAMES, *COMMITTEE_SCORE_EXTRA_FIELDNAMES]
MANIFEST_COMMITTEE_EXTRA_FIELDNAMES = [
    "committee_energy_mean",
    "committee_energy_abs_error",
    "committee_energy_abs_error_per_atom",
    "committee_force_mae",
    "committee_force_rmse",
    "committee_force_max_abs_error",
    "energy_std",
    "force_std_mean",
    "force_std_max",
    "uncertainty_score",
    "original_energy",
    "original_committee_energy_delta",
    "original_committee_force_mae",
    "original_committee_force_max_abs",
]


METADATA_FIELDNAMES = [
    "index",
    "source_id",
    "committee_head",
    "h5_local_index",
    "rxn",
    "rxn_id",
    "reaction_key",
    "config_type",
    "type",
    "formula",
    "frame_index",
    "num_frames",
    "num_atoms",
]
METADATA_MERGE_FIELDS = [
    "rxn",
    "rxn_id",
    "reaction_key",
    "config_type",
    "type",
    "formula",
    "frame_index",
    "num_frames",
    "num_atoms",
]


@dataclass(frozen=True)
class PropertySpec:
    name: str
    dtype: str
    count: int


@dataclass(frozen=True)
class H5Record:
    source_index: int
    source_id: str
    committee_head: str
    h5_file: str
    h5_batch: str
    h5_config: str
    h5_local_index: int
    atomic_numbers: np.ndarray
    positions: np.ndarray
    energy: float
    forces: np.ndarray
    cell: np.ndarray
    pbc: tuple[bool, bool, bool]
    config_type: str


def parse_properties(spec: str) -> list[PropertySpec]:
    parts = spec.split(":")
    if len(parts) % 3 != 0:
        raise ValueError(f"invalid Properties specification: {spec}")
    parsed = []
    for index in range(0, len(parts), 3):
        parsed.append(PropertySpec(parts[index], parts[index + 1], int(parts[index + 2])))
    return parsed


def coerce_info_value(value: str):
    if value in {"T", "True", "true"}:
        return True
    if value in {"F", "False", "false"}:
        return False
    if " " in value:
        parts = value.split()
        if all(part in {"T", "F", "True", "False", "true", "false"} for part in parts):
            return tuple(part in {"T", "True", "true"} for part in parts)
        return value
    try:
        if any(char in value for char in (".", "e", "E")):
            return float(value)
        return int(value)
    except ValueError:
        return value


def parse_info_line(line: str) -> dict:
    info = {}
    for token in shlex.split(line.strip()):
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        info[key] = coerce_info_value(value)
    return info


def _extract_atom_payload(
    tokens: list[str],
    specs: Sequence[PropertySpec],
    forces_key: str,
) -> tuple[str, list[float], list[float]]:
    offset = 0
    symbol = None
    position = None
    forces = None
    for spec in specs:
        values = tokens[offset : offset + spec.count]
        offset += spec.count
        if spec.name == "species":
            symbol = values[0]
        elif spec.name == "pos":
            position = [float(value) for value in values]
        elif spec.name == forces_key:
            forces = [float(value) for value in values]
    if symbol is None or position is None or forces is None:
        raise ValueError(
            "extxyz frame must contain species, pos, and " f"{forces_key} columns"
        )
    return symbol, position, forces


def stream_extxyz(
    path: Path,
    *,
    forces_key: str = "REF_forces",
    include_indices: Optional[set[int]] = None,
    exclude_indices: Optional[set[int]] = None,
    max_configs: Optional[int] = None,
) -> Iterator[tuple[int, Atoms]]:
    exclude_indices = exclude_indices or set()
    yielded = 0
    frame_index = 0
    with Path(path).open("r", encoding="utf-8") as handle:
        while True:
            if max_configs is not None and yielded >= max_configs:
                break
            if include_indices is not None and yielded >= len(include_indices):
                break
            natoms_line = handle.readline()
            if not natoms_line:
                break
            natoms_line = natoms_line.strip()
            if not natoms_line:
                continue
            natoms = int(natoms_line)
            info_line = handle.readline()
            if not info_line:
                raise ValueError("unexpected EOF after atom count")
            should_parse = (
                (include_indices is None or frame_index in include_indices)
                and frame_index not in exclude_indices
                and (max_configs is None or yielded < max_configs)
            )
            if not should_parse:
                for _ in range(natoms):
                    handle.readline()
                frame_index += 1
                continue

            info = parse_info_line(info_line)
            properties = parse_properties(str(info.get("Properties", "")))
            symbols = []
            positions = []
            forces = []
            for _ in range(natoms):
                atom_line = handle.readline()
                if not atom_line:
                    raise ValueError("unexpected EOF inside atom block")
                symbol, position, force = _extract_atom_payload(
                    atom_line.split(),
                    properties,
                    forces_key,
                )
                symbols.append(symbol)
                positions.append(position)
                forces.append(force)

            atoms = Atoms(
                symbols=symbols,
                positions=np.asarray(positions, dtype=np.float64),
                cell=np.zeros((3, 3), dtype=np.float64),
                pbc=tuple(info.get("pbc", (False, False, False))),
            )
            atoms.info.update(info)
            atoms.arrays[forces_key] = np.asarray(forces, dtype=np.float64)
            yielded += 1
            yield frame_index, atoms
            frame_index += 1


def load_index_set(path: Optional[Path]) -> set[int]:
    if path is None:
        return set()
    path = Path(path)
    if not path.exists():
        return set()
    if path.suffix == ".npy":
        return {int(value) for value in np.load(path)}
    if path.suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames and "index" in reader.fieldnames:
                return {int(float(row["index"])) for row in reader if row.get("index")}
    with path.open("r", encoding="utf-8") as handle:
        return {int(line.strip()) for line in handle if line.strip()}


def natural_sort_key(path: Path) -> tuple:
    return tuple(
        int(part) if part.isdigit() else part
        for part in re.split(r"(\d+)", str(path))
    )


def decode_h5_value(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8")
    if isinstance(value, np.ndarray) and value.shape == ():
        return decode_h5_value(value.item())
    if str(value) == "None":
        return None
    return value


def read_h5_value(group: h5py.Group, name: str, default=None):
    if name in group and isinstance(group[name], h5py.Dataset):
        return decode_h5_value(group[name][()])
    if "properties" in group and name in group["properties"]:
        return decode_h5_value(group["properties"][name][()])
    return default


def read_h5_weight(group: h5py.Group, name: str, default: float) -> float:
    flat_name = f"{name}_weight"
    if flat_name in group:
        return float(decode_h5_value(group[flat_name][()]))
    if "property_weights" in group and name in group["property_weights"]:
        return float(decode_h5_value(group["property_weights"][name][()]))
    return default


def structure_fingerprint(
    atomic_numbers: np.ndarray,
    positions: np.ndarray,
    energy: float,
    *,
    decimals: int = 8,
) -> tuple[tuple[int, ...], tuple[float, ...], float]:
    return (
        tuple(int(value) for value in np.asarray(atomic_numbers, dtype=np.int64)),
        tuple(float(value) for value in np.round(np.asarray(positions, dtype=np.float64).reshape(-1), decimals)),
        round(float(energy), decimals),
    )


def load_fingerprint_set_from_extxyz(
    path: Optional[Path],
    *,
    energy_key: str = "REF_energy",
    forces_key: str = "REF_forces",
    decimals: int = 8,
) -> set[tuple[tuple[int, ...], tuple[float, ...], float]]:
    if path is None:
        return set()
    path = Path(path)
    if not path.exists():
        return set()
    fingerprints = set()
    for _index, atoms in stream_extxyz(path, forces_key=forces_key):
        fingerprints.add(
            structure_fingerprint(
                atoms.get_atomic_numbers(),
                atoms.get_positions(),
                float(atoms.info[energy_key]),
                decimals=decimals,
            )
        )
    return fingerprints


def iter_h5_files(root: Path) -> list[Path]:
    root = Path(root)
    if root.is_file():
        return [root]
    return sorted(root.rglob("*.h5"), key=natural_sort_key)


def parse_name_list(value: Optional[str]) -> Optional[tuple[str, ...]]:
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in {"", "all", "none"}:
        return None
    names = tuple(part.strip() for part in str(value).split(",") if part.strip())
    return names or None


def path_committee_head(path: Path) -> Optional[str]:
    for part in reversed(Path(path).parts):
        if re.match(r"committee_\d+$", part):
            return part
    return None


def sort_committee_heads(heads: Iterable[str]) -> list[str]:
    return sorted(
        set(heads),
        key=lambda head: (
            committee_head_index(head) is None,
            committee_head_index(head) if committee_head_index(head) is not None else head,
        ),
    )


def discover_h5_heads(root: Path) -> list[str]:
    heads = [head for path in iter_h5_files(root) if (head := path_committee_head(path))]
    return sort_committee_heads(heads)


def split_contiguous(items: Sequence[str], parts: int) -> list[list[str]]:
    if parts <= 0:
        raise ValueError("parts must be positive")
    quotient, remainder = divmod(len(items), parts)
    groups = []
    start = 0
    for part_index in range(parts):
        stop = start + quotient + (1 if part_index < remainder else 0)
        groups.append(list(items[start:stop]))
        start = stop
    return groups


def numeric_suffix(name: str) -> int:
    match = re.search(r"_(\d+)$", name)
    return int(match.group(1)) if match else -1


def sorted_h5_child_names(group: h5py.Group, prefix: str) -> list[str]:
    return sorted(
        [name for name in group.keys() if name.startswith(prefix)],
        key=lambda name: (numeric_suffix(name), name),
    )


def infer_committee_head(path: Path, group: h5py.Group) -> str:
    head = read_h5_value(group, "head")
    if head not in (None, "None", ""):
        return str(head)
    for part in reversed(path.parts):
        if re.match(r"committee_\d+$", part):
            return part
    return "Default"


def committee_head_index(head: str) -> Optional[int]:
    match = re.match(r"committee_(\d+)$", str(head))
    return int(match.group(1)) if match else None


def h5_record_from_group(
    path: Path,
    batch_name: str,
    config_name: str,
    group: h5py.Group,
    *,
    committee_head: str,
    h5_local_index: int,
    source_index: int,
) -> H5Record:
    atomic_numbers = np.asarray(read_h5_value(group, "atomic_numbers"), dtype=np.int64)
    positions = np.asarray(read_h5_value(group, "positions"), dtype=np.float64)
    energy = float(read_h5_value(group, "energy"))
    forces = np.asarray(read_h5_value(group, "forces"), dtype=np.float64)
    cell = np.asarray(read_h5_value(group, "cell", np.zeros((3, 3))), dtype=np.float64)
    pbc_value = read_h5_value(group, "pbc", np.array([False, False, False]))
    pbc_array = np.asarray(pbc_value, dtype=bool).reshape(-1)
    config_type = read_h5_value(group, "config_type", "Default") or "Default"
    return H5Record(
        source_index=source_index,
        source_id=f"{committee_head}:{h5_local_index}",
        committee_head=committee_head,
        h5_file=str(path),
        h5_batch=batch_name,
        h5_config=config_name,
        h5_local_index=h5_local_index,
        atomic_numbers=atomic_numbers,
        positions=positions,
        energy=energy,
        forces=forces,
        cell=cell,
        pbc=(bool(pbc_array[0]), bool(pbc_array[1]), bool(pbc_array[2])),
        config_type=str(config_type),
    )


def iter_h5_records(
    root: Path,
    *,
    exclude_fingerprints: Optional[set[tuple[tuple[int, ...], tuple[float, ...], float]]] = None,
    fingerprint_decimals: int = 8,
    max_configs: Optional[int] = None,
    head_index_stride: int = 1_000_000_000,
    include_heads: Optional[set[str]] = None,
    include_indices: Optional[set[int]] = None,
) -> Iterator[H5Record]:
    exclude_fingerprints = exclude_fingerprints or set()
    local_counts: Counter[str] = Counter()
    head_ordinals: dict[str, int] = {}
    yielded = 0
    for h5_path in iter_h5_files(root):
        if max_configs is not None and yielded >= max_configs:
            break
        path_head = path_committee_head(h5_path)
        if include_heads is not None and path_head is not None and path_head not in include_heads:
            continue
        with h5py.File(h5_path, "r") as h5_file:
            for batch_name in sorted_h5_child_names(h5_file, "config_batch_"):
                batch_group = h5_file[batch_name]
                for config_name in sorted_h5_child_names(batch_group, "config_"):
                    config_group = batch_group[config_name]
                    committee_head = infer_committee_head(h5_path, config_group)
                    if include_heads is not None and committee_head not in include_heads:
                        continue
                    head_index = committee_head_index(committee_head)
                    if head_index is None:
                        if committee_head not in head_ordinals:
                            head_ordinals[committee_head] = len(head_ordinals)
                        head_index = head_ordinals[committee_head]
                    h5_local_index = local_counts[committee_head]
                    local_counts[committee_head] += 1
                    source_index = head_index * head_index_stride + h5_local_index
                    if include_indices is not None and source_index not in include_indices:
                        continue
                    record = h5_record_from_group(
                        h5_path,
                        batch_name,
                        config_name,
                        config_group,
                        committee_head=committee_head,
                        h5_local_index=h5_local_index,
                        source_index=source_index,
                    )
                    if exclude_fingerprints and structure_fingerprint(
                        record.atomic_numbers,
                        record.positions,
                        record.energy,
                        decimals=fingerprint_decimals,
                    ) in exclude_fingerprints:
                        continue
                    yielded += 1
                    yield record
                    if max_configs is not None and yielded >= max_configs:
                        return


def config_from_h5_record(record: H5Record) -> data.Configuration:
    return data.Configuration(
        atomic_numbers=record.atomic_numbers,
        positions=record.positions,
        energy=record.energy,
        forces=record.forces,
        stress=np.zeros(6),
        virials=np.zeros((3, 3)),
        dipole=np.zeros(3),
        charges=np.zeros(len(record.atomic_numbers)),
        cell=record.cell,
        pbc=record.pbc,
        weight=1.0,
        energy_weight=1.0,
        forces_weight=1.0,
        stress_weight=0.0,
        virials_weight=0.0,
        config_type=record.config_type,
        head="Default",
    )


def batched(iterator: Iterable, batch_size: int):
    batch = []
    for item in iterator:
        batch.append(item)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def split_by_ptr(array: np.ndarray, ptr: torch.Tensor) -> list[np.ndarray]:
    boundaries = ptr.detach().cpu().numpy().astype(np.int64)
    return [chunk for chunk in np.split(array, boundaries[1:-1], axis=0) if chunk.size]


def ref_force_stats(ref_forces: np.ndarray) -> dict[str, float]:
    norms = np.linalg.norm(ref_forces, axis=1)
    return {
        "ref_force_rms": float(np.sqrt(np.mean(ref_forces * ref_forces))),
        "ref_force_max_norm": float(np.max(norms)),
    }


def score_batch(
    model: torch.nn.Module,
    z_table: AtomicNumberTable,
    indexed_atoms: Sequence[tuple[int, Atoms]],
    *,
    device: torch.device,
    energy_key: str,
    forces_key: str,
) -> list[dict]:
    configs = [
        data.config_from_atoms(atoms, energy_key=energy_key, forces_key=forces_key)
        for _index, atoms in indexed_atoms
    ]
    dataset = [
        AtomicData.from_config(config, z_table=z_table, cutoff=float(model.r_max), heads=["Default"])
        for config in configs
    ]
    loader = get_data_loader(dataset, batch_size=len(dataset), shuffle=False, drop_last=False)
    batch = next(iter(loader)).to(device)
    with torch.enable_grad():
        output = model.forward(batch, training=False, compute_force=True)
    pred_energy = output["energy"].detach().cpu().numpy().reshape(-1)
    pred_forces = split_by_ptr(output["forces"].detach().cpu().numpy(), batch.ptr)

    rows = []
    for local_index, (source_index, atoms) in enumerate(indexed_atoms):
        ref_energy = float(atoms.info[energy_key])
        ref_forces = np.asarray(atoms.arrays[forces_key], dtype=np.float64)
        force_diff = pred_forces[local_index] - ref_forces
        energy_abs_error = abs(float(pred_energy[local_index]) - ref_energy)
        force_stats = ref_force_stats(ref_forces)
        rows.append({
            "index": int(source_index),
            "rxn": atoms.info.get("rxn"),
            "rxn_id": atoms.info.get("rxn_id"),
            "reaction_key": atoms.info.get("reaction_key"),
            "config_type": atoms.info.get("config_type"),
            "type": atoms.info.get("type"),
            "formula": atoms.info.get("formula"),
            "frame_index": atoms.info.get("frame_index"),
            "num_frames": atoms.info.get("num_frames"),
            "num_atoms": len(atoms),
            "energy_ref": ref_energy,
            "energy_pred": float(pred_energy[local_index]),
            "energy_abs_error": energy_abs_error,
            "energy_abs_error_per_atom": energy_abs_error / max(len(atoms), 1),
            "force_mae": float(np.mean(np.abs(force_diff))),
            "force_rmse": float(np.sqrt(np.mean(force_diff * force_diff))),
            "force_max_abs_error": float(np.max(np.abs(force_diff))),
            **force_stats,
        })
    return rows


def score_h5_batch(
    model: torch.nn.Module,
    z_table: AtomicNumberTable,
    records: Sequence[H5Record],
    *,
    device: torch.device,
) -> list[dict]:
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
    pred_energy = output["energy"].detach().cpu().numpy().reshape(-1)
    pred_forces = split_by_ptr(output["forces"].detach().cpu().numpy(), batch.ptr)

    rows = []
    for local_index, record in enumerate(records):
        ref_forces = np.asarray(record.forces, dtype=np.float64)
        force_diff = pred_forces[local_index] - ref_forces
        energy_abs_error = abs(float(pred_energy[local_index]) - record.energy)
        force_stats = ref_force_stats(ref_forces)
        rows.append({
            "index": int(record.source_index),
            "source_id": record.source_id,
            "committee_head": record.committee_head,
            "h5_file": record.h5_file,
            "h5_batch": record.h5_batch,
            "h5_config": record.h5_config,
            "h5_local_index": record.h5_local_index,
            "rxn": None,
            "rxn_id": None,
            "reaction_key": None,
            "config_type": record.config_type,
            "type": record.config_type,
            "formula": None,
            "frame_index": None,
            "num_frames": None,
            "num_atoms": len(record.atomic_numbers),
            "energy_ref": record.energy,
            "energy_pred": float(pred_energy[local_index]),
            "energy_abs_error": energy_abs_error,
            "energy_abs_error_per_atom": energy_abs_error / max(len(record.atomic_numbers), 1),
            "force_mae": float(np.mean(np.abs(force_diff))),
            "force_rmse": float(np.sqrt(np.mean(force_diff * force_diff))),
            "force_max_abs_error": float(np.max(np.abs(force_diff))),
            **force_stats,
        })
    return rows


def _tensor_array(value: torch.Tensor) -> np.ndarray:
    return value.detach().cpu().numpy()


def _maybe_graph_values(values: dict[str, torch.Tensor], key: str, graph_idx: int):
    if key not in values:
        return None
    return float(values[key][graph_idx].detach().cpu())


def _original_head_comparison_arrays(output: dict, uncertainty: dict[str, torch.Tensor], batch) -> dict[str, torch.Tensor]:
    original_energy = output.get("energy")
    original_forces = output.get("forces")
    if original_energy is None or original_forces is None:
        return {}
    if original_energy.shape != uncertainty["energy_mean"].shape:
        return {}
    if original_forces.shape != uncertainty["forces_mean"].shape:
        return {}
    ptr = batch.ptr.to(device=original_forces.device, dtype=torch.long)
    force_delta = torch.abs(original_forces - uncertainty["forces_mean"])
    force_mae = []
    force_max_abs = []
    for graph_idx in range(uncertainty["energy_mean"].numel()):
        graph_delta = force_delta[int(ptr[graph_idx]): int(ptr[graph_idx + 1])]
        force_mae.append(graph_delta.mean())
        force_max_abs.append(graph_delta.max())
    return {
        "original_energy": original_energy,
        "original_committee_energy_delta": original_energy - uncertainty["energy_mean"],
        "original_committee_force_mae": torch.stack(force_mae),
        "original_committee_force_max_abs": torch.stack(force_max_abs),
    }


def score_committee_h5_batch(
    model: torch.nn.Module,
    z_table: AtomicNumberTable,
    records: Sequence[H5Record],
    *,
    device: torch.device,
) -> list[dict]:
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
    uncertainty = committee_uncertainty_from_output(output, batch=batch)
    original_comparison = _original_head_comparison_arrays(output, uncertainty, batch)
    pred_energy = _tensor_array(uncertainty["energy_mean"]).reshape(-1)
    pred_forces = split_by_ptr(_tensor_array(uncertainty["forces_mean"]), batch.ptr)

    rows = []
    for local_index, record in enumerate(records):
        ref_forces = np.asarray(record.forces, dtype=np.float64)
        force_diff = pred_forces[local_index] - ref_forces
        energy_abs_error = abs(float(pred_energy[local_index]) - record.energy)
        force_stats = ref_force_stats(ref_forces)
        row = {
            "index": int(record.source_index),
            "source_id": record.source_id,
            "committee_head": record.committee_head,
            "h5_file": record.h5_file,
            "h5_batch": record.h5_batch,
            "h5_config": record.h5_config,
            "h5_local_index": record.h5_local_index,
            "rxn": None,
            "rxn_id": None,
            "reaction_key": None,
            "config_type": record.config_type,
            "type": record.config_type,
            "formula": None,
            "frame_index": None,
            "num_frames": None,
            "num_atoms": len(record.atomic_numbers),
            "energy_ref": record.energy,
            "energy_pred": float(pred_energy[local_index]),
            "energy_abs_error": energy_abs_error,
            "energy_abs_error_per_atom": energy_abs_error / max(len(record.atomic_numbers), 1),
            "force_mae": float(np.mean(np.abs(force_diff))),
            "force_rmse": float(np.sqrt(np.mean(force_diff * force_diff))),
            "force_max_abs_error": float(np.max(np.abs(force_diff))),
            "energy_mean": float(pred_energy[local_index]),
            "energy_std": _maybe_graph_values(uncertainty, "energy_std", local_index),
            "force_std_mean": _maybe_graph_values(uncertainty, "force_std_mean", local_index),
            "force_std_max": _maybe_graph_values(uncertainty, "force_std_max", local_index),
            "uncertainty_score": _maybe_graph_values(uncertainty, "uncertainty_score", local_index),
            **force_stats,
        }
        for key in COMMITTEE_SCORE_EXTRA_FIELDNAMES:
            if key in original_comparison:
                row[key] = _maybe_graph_values(original_comparison, key, local_index)
        rows.append(row)
    return rows


def append_unique_fieldnames(fieldnames: Sequence[str], extras: Sequence[str]) -> list[str]:
    merged = list(fieldnames)
    for field in extras:
        if field not in merged:
            merged.append(field)
    return merged


def read_csv_fieldnames(path: Path) -> list[str]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        return next(reader)


def read_manifest_rows(path: Path, max_configs: Optional[int] = None) -> list[dict]:
    rows = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(row)
            if max_configs is not None and len(rows) >= max_configs:
                break
    return rows


def count_manifest_rows(path: Path) -> int:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        return sum(1 for _row in reader)


def format_candidate_count(count: int) -> str:
    if count >= 1000 and count % 1000 == 0:
        return f"{count // 1000}k"
    return str(count)


def committee_manifest_candidate_label(
    manifest: Path,
    *,
    max_configs: Optional[int] = None,
    max_configs_per_worker: Optional[int] = None,
) -> str:
    if max_configs is not None:
        return f"candidate_smoke{max_configs}"
    if max_configs_per_worker is not None:
        return f"candidate_smoke{max_configs_per_worker}perworker"
    return f"candidate{format_candidate_count(count_manifest_rows(manifest))}"


def checkpoint_run_dir(checkpoint: Path) -> Path:
    checkpoint = Path(checkpoint)
    if checkpoint.parent.name == "checkpoints":
        return checkpoint.parent.parent
    return checkpoint.parent


def default_committee_manifest_inference_dir(
    checkpoint: Path,
    manifest: Path,
    *,
    max_configs: Optional[int] = None,
    max_configs_per_worker: Optional[int] = None,
) -> Path:
    label = committee_manifest_candidate_label(
        manifest,
        max_configs=max_configs,
        max_configs_per_worker=max_configs_per_worker,
    )
    return checkpoint_run_dir(checkpoint) / "inference" / f"{Path(checkpoint).stem}_{label}"


def resolve_committee_manifest_outputs(
    args: argparse.Namespace,
    *,
    parallel: bool,
) -> tuple[Path, Path, Optional[Path], Path]:
    inference_dir = default_committee_manifest_inference_dir(
        args.checkpoint,
        args.manifest,
        max_configs=getattr(args, "max_configs", None),
        max_configs_per_worker=getattr(args, "max_configs_per_worker", None),
    )
    output_csv = Path(args.output_csv) if args.output_csv else inference_dir / "committee_scores.csv"
    summary_output = (
        Path(args.summary_output)
        if args.summary_output
        else inference_dir / "committee_scores_summary.json"
    )
    parts_dir = None
    if parallel:
        parts_dir = (
            Path(args.parts_dir)
            if args.parts_dir
            else inference_dir / "committee_scores_parts"
        )
    return output_csv, summary_output, parts_dir, inference_dir


def group_manifest_rows_by_h5_file(rows: Sequence[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        h5_file = row.get("h5_file")
        h5_batch = row.get("h5_batch")
        h5_config = row.get("h5_config")
        if not h5_file or not h5_batch or not h5_config:
            raise ValueError(
                "manifest rows must contain h5_file, h5_batch, and h5_config"
            )
        grouped[str(h5_file)].append(row)
    return grouped


def h5_record_from_manifest_row(h5_file: h5py.File, manifest_row: dict) -> H5Record:
    path = Path(str(manifest_row["h5_file"]))
    group = h5_file[str(manifest_row["h5_batch"])][str(manifest_row["h5_config"])]
    return h5_record_from_group(
        path,
        str(manifest_row["h5_batch"]),
        str(manifest_row["h5_config"]),
        group,
        committee_head=str(manifest_row.get("committee_head") or infer_committee_head(path, group)),
        h5_local_index=int(float(manifest_row.get("h5_local_index") or 0)),
        source_index=int(float(manifest_row["index"])),
    )


def iter_manifest_h5_record_batches(
    manifest_rows: Sequence[dict],
    *,
    batch_size: int,
) -> Iterator[tuple[list[dict], list[H5Record]]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    for h5_path, rows in group_manifest_rows_by_h5_file(manifest_rows).items():
        with h5py.File(h5_path, "r") as h5_file:
            for row_batch in batched(rows, batch_size):
                record_batch = [
                    h5_record_from_manifest_row(h5_file, row)
                    for row in row_batch
                ]
                yield list(row_batch), record_batch


def score_committee_manifest_h5_batch(
    model: torch.nn.Module,
    z_table: AtomicNumberTable,
    manifest_rows: Sequence[dict],
    records: Sequence[H5Record],
    *,
    device: torch.device,
) -> list[dict]:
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
    uncertainty = committee_uncertainty_from_output(output, batch=batch)
    original_comparison = _original_head_comparison_arrays(output, uncertainty, batch)
    pred_energy = _tensor_array(uncertainty["energy_mean"]).reshape(-1)
    pred_forces = split_by_ptr(_tensor_array(uncertainty["forces_mean"]), batch.ptr)

    rows = []
    for local_index, (manifest_row, record) in enumerate(zip(manifest_rows, records)):
        ref_forces = np.asarray(record.forces, dtype=np.float64)
        force_diff = pred_forces[local_index] - ref_forces
        energy_abs_error = abs(float(pred_energy[local_index]) - record.energy)
        row = dict(manifest_row)
        row.update({
            "committee_energy_mean": float(pred_energy[local_index]),
            "committee_energy_abs_error": energy_abs_error,
            "committee_energy_abs_error_per_atom": energy_abs_error / max(len(record.atomic_numbers), 1),
            "committee_force_mae": float(np.mean(np.abs(force_diff))),
            "committee_force_rmse": float(np.sqrt(np.mean(force_diff * force_diff))),
            "committee_force_max_abs_error": float(np.max(np.abs(force_diff))),
            "energy_std": _maybe_graph_values(uncertainty, "energy_std", local_index),
            "force_std_mean": _maybe_graph_values(uncertainty, "force_std_mean", local_index),
            "force_std_max": _maybe_graph_values(uncertainty, "force_std_max", local_index),
            "uncertainty_score": _maybe_graph_values(uncertainty, "uncertainty_score", local_index),
        })
        for key in (
            "original_energy",
            "original_committee_energy_delta",
            "original_committee_force_mae",
            "original_committee_force_max_abs",
        ):
            if key in original_comparison:
                row[key] = _maybe_graph_values(original_comparison, key, local_index)
        rows.append(row)
    return rows


def write_csv_header(path: Path, fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()


def append_csv_rows(path: Path, rows: Sequence[dict], fieldnames: Sequence[str]) -> None:
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        for row in rows:
            writer.writerow({field: row.get(field) for field in fieldnames})


def score_configs(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    module = PotentialModule.load_from_checkpoint(str(args.checkpoint), map_location=args.device)
    model = module.potential.to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    z_table = AtomicNumberTable([int(z) for z in model.atomic_numbers.tolist()])

    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    write_csv_header(output_csv, SCORE_FIELDNAMES)
    exclude_indices = load_index_set(args.exclude_indices)
    processed = 0
    for indexed_atoms_batch in batched(
        stream_extxyz(
            Path(args.configs),
            forces_key=args.forces_key,
            exclude_indices=exclude_indices,
            max_configs=args.max_configs,
        ),
        args.batch_size,
    ):
        rows = score_batch(
            model,
            z_table,
            indexed_atoms_batch,
            device=device,
            energy_key=args.energy_key,
            forces_key=args.forces_key,
        )
        append_csv_rows(output_csv, rows, SCORE_FIELDNAMES)
        processed += len(rows)
        if args.progress_interval and processed % args.progress_interval < len(rows):
            print(f"processed={processed}", flush=True)
    summary = {
        "configs": str(args.configs),
        "checkpoint": str(args.checkpoint),
        "output_csv": str(output_csv),
        "processed_count": processed,
        "excluded_count": len(exclude_indices),
        "energy_key": args.energy_key,
        "forces_key": args.forces_key,
    }
    summary_output = Path(args.summary_output)
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.write_text(json.dumps(summary, indent=2, ensure_ascii=True) + '\n', encoding='utf-8')
    print(f"Wrote scores: {output_csv}")


def score_h5_configs(args: argparse.Namespace) -> None:
    if getattr(args, "torch_num_threads", None):
        torch.set_num_threads(args.torch_num_threads)
    device = torch.device(args.device)
    module = PotentialModule.load_from_checkpoint(str(args.checkpoint), map_location=args.device)
    model = module.potential.to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    z_table = AtomicNumberTable([int(z) for z in model.atomic_numbers.tolist()])

    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    write_csv_header(output_csv, SCORE_FIELDNAMES)
    include_heads = parse_name_list(getattr(args, "include_heads", None))
    include_indices = load_index_set(getattr(args, "include_manifest", None)) or None
    exclude_fingerprints = load_fingerprint_set_from_extxyz(
        args.exclude_configs,
        energy_key=args.energy_key,
        forces_key=args.forces_key,
        decimals=args.fingerprint_decimals,
    )
    processed = 0
    for record_batch in batched(
        iter_h5_records(
            args.h5_root,
            exclude_fingerprints=exclude_fingerprints,
            fingerprint_decimals=args.fingerprint_decimals,
            max_configs=args.max_configs,
            head_index_stride=args.head_index_stride,
            include_heads=set(include_heads) if include_heads else None,
            include_indices=include_indices,
        ),
        args.batch_size,
    ):
        rows = score_h5_batch(
            model,
            z_table,
            record_batch,
            device=device,
        )
        append_csv_rows(output_csv, rows, SCORE_FIELDNAMES)
        processed += len(rows)
        if args.progress_interval and processed % args.progress_interval < len(rows):
            print(f"processed={processed}", flush=True)
    summary = {
        "h5_root": str(args.h5_root),
        "checkpoint": str(args.checkpoint),
        "output_csv": str(output_csv),
        "processed_count": processed,
        "exclude_configs": str(args.exclude_configs) if args.exclude_configs else None,
        "exclude_fingerprint_count": len(exclude_fingerprints),
        "fingerprint_decimals": args.fingerprint_decimals,
        "head_index_stride": args.head_index_stride,
        "include_heads": list(include_heads) if include_heads else None,
        "include_manifest": str(args.include_manifest) if getattr(args, "include_manifest", None) else None,
        "include_index_count": len(include_indices) if include_indices else 0,
    }
    summary_output = Path(args.summary_output)
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"Wrote H5 scores: {output_csv}")


def score_committee_h5_configs(args: argparse.Namespace) -> None:
    if getattr(args, "torch_num_threads", None):
        torch.set_num_threads(args.torch_num_threads)
    device = torch.device(args.device)
    module = PotentialModule.load_from_checkpoint(str(args.checkpoint), map_location=args.device)
    model = module.potential.to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    z_table = AtomicNumberTable([int(z) for z in model.atomic_numbers.tolist()])

    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    write_csv_header(output_csv, COMMITTEE_SCORE_FIELDNAMES)
    include_heads = parse_name_list(getattr(args, "include_heads", None))
    include_indices = load_index_set(getattr(args, "include_manifest", None)) or None
    exclude_fingerprints = load_fingerprint_set_from_extxyz(
        args.exclude_configs,
        energy_key=args.energy_key,
        forces_key=args.forces_key,
        decimals=args.fingerprint_decimals,
    )
    processed = 0
    for record_batch in batched(
        iter_h5_records(
            args.h5_root,
            exclude_fingerprints=exclude_fingerprints,
            fingerprint_decimals=args.fingerprint_decimals,
            max_configs=args.max_configs,
            head_index_stride=args.head_index_stride,
            include_heads=set(include_heads) if include_heads else None,
            include_indices=include_indices,
        ),
        args.batch_size,
    ):
        rows = score_committee_h5_batch(
            model,
            z_table,
            record_batch,
            device=device,
        )
        append_csv_rows(output_csv, rows, COMMITTEE_SCORE_FIELDNAMES)
        processed += len(rows)
        if args.progress_interval and processed % args.progress_interval < len(rows):
            print(f"processed={processed}", flush=True)
    summary = {
        "h5_root": str(args.h5_root),
        "checkpoint": str(args.checkpoint),
        "output_csv": str(output_csv),
        "processed_count": processed,
        "exclude_configs": str(args.exclude_configs) if args.exclude_configs else None,
        "exclude_fingerprint_count": len(exclude_fingerprints),
        "fingerprint_decimals": args.fingerprint_decimals,
        "head_index_stride": args.head_index_stride,
        "include_heads": list(include_heads) if include_heads else None,
        "include_manifest": str(args.include_manifest) if getattr(args, "include_manifest", None) else None,
        "include_index_count": len(include_indices) if include_indices else 0,
        "score_column": "force_std_max",
    }
    summary_output = Path(args.summary_output)
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"Wrote committee H5 scores: {output_csv}")


def _float_or_none(value) -> Optional[float]:
    if value in (None, ""):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _distribution_stats(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {}
    array = np.asarray(values, dtype=np.float64)
    return {
        "min": float(np.min(array)),
        "max": float(np.max(array)),
        "mean": float(np.mean(array)),
        "p50": float(np.percentile(array, 50)),
        "p80": float(np.percentile(array, 80)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
    }


def summarize_committee_manifest_score_csv(path: Path) -> dict:
    metric_keys = (
        "force_mae",
        "committee_force_mae",
        "committee_force_max_abs_error",
        "force_std_mean",
        "force_std_max",
        "uncertainty_score",
        "energy_std",
    )
    values = {key: [] for key in metric_keys}
    config_type_counts = Counter()
    bucket_counts = Counter()
    rxn_counts = Counter()
    row_count = 0
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            row_count += 1
            config_type_counts[str(row.get("config_type") or "UNKNOWN")] += 1
            bucket_counts[str(row.get("selection_bucket") or "UNKNOWN")] += 1
            rxn_counts[str(row.get("rxn_id") or "UNKNOWN")] += 1
            for key in metric_keys:
                value = _float_or_none(row.get(key))
                if value is not None:
                    values[key].append(value)
    return {
        "count": row_count,
        "metrics": {
            key: _distribution_stats(metric_values)
            for key, metric_values in values.items()
            if metric_values
        },
        "config_type_counts": dict(config_type_counts),
        "bucket_counts": dict(bucket_counts),
        "top_rxn_ids": [
            {"value": value, "count": count, "fraction": count / max(row_count, 1)}
            for value, count in rxn_counts.most_common(20)
        ],
    }


def score_committee_manifest_configs(args: argparse.Namespace) -> None:
    if getattr(args, "torch_num_threads", None):
        torch.set_num_threads(args.torch_num_threads)
    output_csv, summary_output, _parts_dir, inference_dir = resolve_committee_manifest_outputs(
        args,
        parallel=False,
    )
    device = torch.device(args.device)
    module = PotentialModule.load_from_checkpoint(str(args.checkpoint), map_location=args.device)
    model = module.potential.to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    z_table = AtomicNumberTable([int(z) for z in model.atomic_numbers.tolist()])

    manifest_rows = read_manifest_rows(args.manifest, max_configs=args.max_configs)
    if not manifest_rows:
        raise ValueError(f"no manifest rows found in {args.manifest}")
    fieldnames = append_unique_fieldnames(
        read_csv_fieldnames(args.manifest),
        MANIFEST_COMMITTEE_EXTRA_FIELDNAMES,
    )
    write_csv_header(output_csv, fieldnames)
    processed = 0
    for manifest_batch, record_batch in iter_manifest_h5_record_batches(
        manifest_rows,
        batch_size=args.batch_size,
    ):
        rows = score_committee_manifest_h5_batch(
            model,
            z_table,
            manifest_batch,
            record_batch,
            device=device,
        )
        append_csv_rows(output_csv, rows, fieldnames)
        processed += len(rows)
        if args.progress_interval and processed % args.progress_interval < len(rows):
            print(f"processed={processed}", flush=True)
    summary = {
        "manifest": str(args.manifest),
        "checkpoint": str(args.checkpoint),
        "inference_dir": str(inference_dir),
        "output_csv": str(output_csv),
        "processed_count": processed,
        "batch_size": args.batch_size,
        "device": args.device,
        "score_column": "force_std_max",
        "input_score_column": "force_mae",
        "max_configs": args.max_configs,
    }
    summary.update(summarize_committee_manifest_score_csv(output_csv))
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"Wrote committee manifest scores: {output_csv}")


def merge_csv_parts(part_paths: Sequence[Path], output_csv: Path, fieldnames: Sequence[str]) -> int:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with output_csv.open("w", encoding="utf-8", newline="") as output_handle:
        writer = csv.DictWriter(output_handle, fieldnames=fieldnames)
        writer.writeheader()
        for part_path in part_paths:
            with Path(part_path).open("r", encoding="utf-8", newline="") as part_handle:
                reader = csv.DictReader(part_handle)
                for row in reader:
                    writer.writerow({field: row.get(field) for field in fieldnames})
                    written += 1
    return written


def score_h5_parallel(args: argparse.Namespace) -> None:
    devices = parse_name_list(args.devices) or ("0", "1")
    include_heads = parse_name_list(args.include_heads)
    heads = sort_committee_heads(include_heads) if include_heads else discover_h5_heads(args.h5_root)
    if not heads:
        raise ValueError(f"no committee heads found under {args.h5_root}")
    head_groups = [group for group in split_contiguous(heads, len(devices)) if group]
    active_devices = list(devices[: len(head_groups)])
    output_csv = Path(args.output_csv)
    parts_dir = Path(args.parts_dir) if args.parts_dir else output_csv.parent / f"{output_csv.stem}_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    processes = []
    part_paths = []
    for worker_index, (device_id, head_group) in enumerate(zip(active_devices, head_groups)):
        part_csv = parts_dir / f"scores_worker_{worker_index}_{head_group[0]}_to_{head_group[-1]}.csv"
        part_summary = parts_dir / f"scores_worker_{worker_index}_{head_group[0]}_to_{head_group[-1]}.json"
        part_paths.append(part_csv)
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "score-h5",
            "--h5-root",
            str(args.h5_root),
            "--checkpoint",
            str(args.checkpoint),
            "--output-csv",
            str(part_csv),
            "--summary-output",
            str(part_summary),
            "--exclude-configs",
            str(args.exclude_configs),
            "--energy-key",
            args.energy_key,
            "--forces-key",
            args.forces_key,
            "--fingerprint-decimals",
            str(args.fingerprint_decimals),
            "--head-index-stride",
            str(args.head_index_stride),
            "--batch-size",
            str(args.batch_size),
            "--device",
            args.worker_device,
            "--include-heads",
            ",".join(head_group),
            "--progress-interval",
            str(args.progress_interval),
        ]
        if args.max_configs_per_worker is not None:
            command.extend(["--max-configs", str(args.max_configs_per_worker)])
        if args.torch_num_threads is not None:
            command.extend(["--torch-num-threads", str(args.torch_num_threads)])
        env = os.environ.copy()
        if args.worker_device == "cuda":
            env["CUDA_VISIBLE_DEVICES"] = str(device_id)
        print(
            f"worker={worker_index} device={device_id} heads={','.join(head_group)} output={part_csv}",
            flush=True,
        )
        processes.append((worker_index, command, subprocess.Popen(command, env=env)))

    failed = []
    for worker_index, command, process in processes:
        return_code = process.wait()
        if return_code != 0:
            failed.append({
                "worker": worker_index,
                "return_code": return_code,
                "command": command,
            })
    if failed:
        raise RuntimeError(f"score-h5-parallel failed: {failed}")

    written = merge_csv_parts(part_paths, output_csv, SCORE_FIELDNAMES)
    summary = {
        "h5_root": str(args.h5_root),
        "checkpoint": str(args.checkpoint),
        "output_csv": str(output_csv),
        "parts_dir": str(parts_dir),
        "written_count": written,
        "devices": list(active_devices),
        "heads": heads,
        "head_groups": head_groups,
        "batch_size": args.batch_size,
        "worker_device": args.worker_device,
        "max_configs_per_worker": args.max_configs_per_worker,
        "torch_num_threads": args.torch_num_threads,
    }
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"Wrote merged parallel H5 scores: {output_csv}")


def score_committee_h5_parallel(args: argparse.Namespace) -> None:
    devices = parse_name_list(args.devices) or ("0", "1")
    include_heads = parse_name_list(args.include_heads)
    heads = sort_committee_heads(include_heads) if include_heads else discover_h5_heads(args.h5_root)
    if not heads:
        raise ValueError(f"no committee heads found under {args.h5_root}")
    head_groups = [group for group in split_contiguous(heads, len(devices)) if group]
    active_devices = list(devices[: len(head_groups)])
    output_csv = Path(args.output_csv)
    parts_dir = Path(args.parts_dir) if args.parts_dir else output_csv.parent / f"{output_csv.stem}_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    processes = []
    part_paths = []
    for worker_index, (device_id, head_group) in enumerate(zip(active_devices, head_groups)):
        part_csv = parts_dir / f"committee_scores_worker_{worker_index}_{head_group[0]}_to_{head_group[-1]}.csv"
        part_summary = parts_dir / f"committee_scores_worker_{worker_index}_{head_group[0]}_to_{head_group[-1]}.json"
        part_paths.append(part_csv)
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "score-committee-h5",
            "--h5-root",
            str(args.h5_root),
            "--checkpoint",
            str(args.checkpoint),
            "--output-csv",
            str(part_csv),
            "--summary-output",
            str(part_summary),
            "--exclude-configs",
            str(args.exclude_configs),
            "--energy-key",
            args.energy_key,
            "--forces-key",
            args.forces_key,
            "--fingerprint-decimals",
            str(args.fingerprint_decimals),
            "--head-index-stride",
            str(args.head_index_stride),
            "--batch-size",
            str(args.batch_size),
            "--device",
            args.worker_device,
            "--include-heads",
            ",".join(head_group),
            "--progress-interval",
            str(args.progress_interval),
        ]
        if args.include_manifest is not None:
            command.extend(["--include-manifest", str(args.include_manifest)])
        if args.max_configs_per_worker is not None:
            command.extend(["--max-configs", str(args.max_configs_per_worker)])
        if args.torch_num_threads is not None:
            command.extend(["--torch-num-threads", str(args.torch_num_threads)])
        env = os.environ.copy()
        if args.worker_device == "cuda":
            env["CUDA_VISIBLE_DEVICES"] = str(device_id)
        print(
            f"worker={worker_index} device={device_id} heads={','.join(head_group)} output={part_csv}",
            flush=True,
        )
        processes.append((worker_index, command, subprocess.Popen(command, env=env)))

    failed = []
    for worker_index, command, process in processes:
        return_code = process.wait()
        if return_code != 0:
            failed.append({
                "worker": worker_index,
                "return_code": return_code,
                "command": command,
            })
    if failed:
        raise RuntimeError(f"score-committee-h5-parallel failed: {failed}")

    written = merge_csv_parts(part_paths, output_csv, COMMITTEE_SCORE_FIELDNAMES)
    summary = {
        "h5_root": str(args.h5_root),
        "checkpoint": str(args.checkpoint),
        "output_csv": str(output_csv),
        "parts_dir": str(parts_dir),
        "written_count": written,
        "devices": list(active_devices),
        "heads": heads,
        "head_groups": head_groups,
        "batch_size": args.batch_size,
        "worker_device": args.worker_device,
        "max_configs_per_worker": args.max_configs_per_worker,
        "torch_num_threads": args.torch_num_threads,
        "include_manifest": str(args.include_manifest) if args.include_manifest else None,
        "score_column": "force_std_max",
    }
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"Wrote merged parallel committee H5 scores: {output_csv}")


def manifest_committee_heads(manifest_path: Path) -> list[str]:
    heads = []
    with Path(manifest_path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            head = row.get("committee_head")
            if head:
                heads.append(str(head))
    return sort_committee_heads(heads)


def split_manifest_by_head_groups(
    manifest_path: Path,
    head_groups: Sequence[Sequence[str]],
    parts_dir: Path,
) -> list[Path]:
    parts_dir.mkdir(parents=True, exist_ok=True)
    with Path(manifest_path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        group_by_head = {
            head: group_index
            for group_index, group in enumerate(head_groups)
            for head in group
        }
        part_paths = [
            parts_dir / f"manifest_worker_{index}_{group[0]}_to_{group[-1]}.csv"
            for index, group in enumerate(head_groups)
        ]
        handles = [path.open("w", encoding="utf-8", newline="") for path in part_paths]
        try:
            writers = [csv.DictWriter(output, fieldnames=fieldnames) for output in handles]
            for writer in writers:
                writer.writeheader()
            for row in reader:
                head = str(row.get("committee_head") or "")
                group_index = group_by_head.get(head)
                if group_index is not None:
                    writers[group_index].writerow({field: row.get(field) for field in fieldnames})
        finally:
            for output in handles:
                output.close()
    return part_paths


def score_committee_manifest_parallel(args: argparse.Namespace) -> None:
    devices = parse_name_list(args.devices) or ("0", "1")
    include_heads = parse_name_list(args.include_heads)
    heads = sort_committee_heads(include_heads) if include_heads else manifest_committee_heads(args.manifest)
    if not heads:
        raise ValueError(f"no committee_head values found in {args.manifest}")
    head_groups = [group for group in split_contiguous(heads, len(devices)) if group]
    active_devices = list(devices[: len(head_groups)])
    output_csv, summary_output, parts_dir, inference_dir = resolve_committee_manifest_outputs(
        args,
        parallel=True,
    )
    if parts_dir is None:
        raise RuntimeError("parts_dir must be resolved for parallel committee manifest scoring")
    parts_dir.mkdir(parents=True, exist_ok=True)
    part_manifests = split_manifest_by_head_groups(args.manifest, head_groups, parts_dir)
    manifest_fieldnames = read_csv_fieldnames(args.manifest)
    output_fieldnames = append_unique_fieldnames(
        manifest_fieldnames,
        MANIFEST_COMMITTEE_EXTRA_FIELDNAMES,
    )

    processes = []
    part_outputs = []
    for worker_index, (device_id, head_group, part_manifest) in enumerate(
        zip(active_devices, head_groups, part_manifests)
    ):
        part_csv = parts_dir / f"committee_manifest_scores_worker_{worker_index}_{head_group[0]}_to_{head_group[-1]}.csv"
        part_summary = parts_dir / f"committee_manifest_scores_worker_{worker_index}_{head_group[0]}_to_{head_group[-1]}.json"
        part_outputs.append(part_csv)
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "score-committee-manifest",
            "--manifest",
            str(part_manifest),
            "--checkpoint",
            str(args.checkpoint),
            "--output-csv",
            str(part_csv),
            "--summary-output",
            str(part_summary),
            "--batch-size",
            str(args.batch_size),
            "--device",
            args.worker_device,
            "--progress-interval",
            str(args.progress_interval),
        ]
        if args.max_configs_per_worker is not None:
            command.extend(["--max-configs", str(args.max_configs_per_worker)])
        if args.torch_num_threads is not None:
            command.extend(["--torch-num-threads", str(args.torch_num_threads)])
        env = os.environ.copy()
        if args.worker_device == "cuda":
            env["CUDA_VISIBLE_DEVICES"] = str(device_id)
        print(
            f"worker={worker_index} device={device_id} heads={','.join(head_group)} manifest={part_manifest} output={part_csv}",
            flush=True,
        )
        processes.append((worker_index, command, subprocess.Popen(command, env=env)))

    failed = []
    for worker_index, command, process in processes:
        return_code = process.wait()
        if return_code != 0:
            failed.append({
                "worker": worker_index,
                "return_code": return_code,
                "command": command,
            })
    if failed:
        raise RuntimeError(f"score-committee-manifest-parallel failed: {failed}")

    written = merge_csv_parts(part_outputs, output_csv, output_fieldnames)
    summary = {
        "manifest": str(args.manifest),
        "checkpoint": str(args.checkpoint),
        "inference_dir": str(inference_dir),
        "output_csv": str(output_csv),
        "parts_dir": str(parts_dir),
        "written_count": written,
        "devices": list(active_devices),
        "heads": heads,
        "head_groups": head_groups,
        "batch_size": args.batch_size,
        "worker_device": args.worker_device,
        "max_configs_per_worker": args.max_configs_per_worker,
        "torch_num_threads": args.torch_num_threads,
        "score_column": "force_std_max",
        "input_score_column": "force_mae",
    }
    summary.update(summarize_committee_manifest_score_csv(output_csv))
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"Wrote merged parallel committee manifest scores: {output_csv}")


def coerce_row(row: dict[str, str]) -> dict:
    parsed = dict(row)
    for key in [
        "index",
        "h5_local_index",
        "rxn",
        "frame_index",
        "num_frames",
        "num_atoms",
    ]:
        if parsed.get(key) not in (None, ""):
            parsed[key] = int(float(parsed[key]))
    for key in [
        "energy_ref",
        "energy_pred",
        "energy_abs_error",
        "energy_abs_error_per_atom",
        "force_mae",
        "force_rmse",
        "force_max_abs_error",
        "ref_force_rms",
        "ref_force_max_norm",
    ]:
        if parsed.get(key) not in (None, ""):
            parsed[key] = float(parsed[key])
    return parsed


def iter_score_rows(path: Path) -> Iterator[dict]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if not row.get("force_mae"):
                continue
            yield coerce_row(row)


def group_key(row: dict, keys: Sequence[str]) -> tuple[str, ...]:
    return tuple(str(row.get(key) or "UNKNOWN") for key in keys)


def numeric_stats(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"min": 0.0, "max": 0.0, "mean": 0.0, "p50": 0.0, "p80": 0.0, "p95": 0.0, "p99": 0.0}
    array = np.asarray(values, dtype=np.float64)
    return {
        "min": float(np.min(array)),
        "max": float(np.max(array)),
        "mean": float(np.mean(array)),
        "p50": float(np.percentile(array, 50)),
        "p80": float(np.percentile(array, 80)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
    }


def allocate_proportional_quotas(counts: Counter, total: int) -> dict[tuple[str, ...], int]:
    if total <= 0 or not counts:
        return {}
    total_available = sum(counts.values())
    exact = {group: total * count / total_available for group, count in counts.items()}
    quotas = {group: min(int(math.floor(value)), counts[group]) for group, value in exact.items()}
    leftover = total - sum(quotas.values())
    for group in sorted(counts, key=lambda g: (exact[g] - quotas[g], counts[g]), reverse=True):
        if leftover <= 0:
            break
        if quotas[group] < counts[group]:
            quotas[group] += 1
            leftover -= 1
    return quotas


def allocate_low_frequency_quotas(counts: Counter, total: int) -> dict[tuple[str, ...], int]:
    if total <= 0 or not counts:
        return {}
    weights = {group: 1.0 / math.sqrt(max(count, 1)) for group, count in counts.items()}
    weight_sum = sum(weights.values())
    exact = {group: total * weights[group] / weight_sum for group in counts}
    quotas = {group: min(int(math.floor(exact[group])), counts[group]) for group in counts}
    leftover = min(total, sum(counts.values())) - sum(quotas.values())
    while leftover > 0:
        progressed = False
        for group in sorted(
            counts,
            key=lambda g: (exact[g] - quotas[g], -counts[g]),
            reverse=True,
        ):
            if leftover <= 0:
                break
            if quotas[group] < counts[group]:
                quotas[group] += 1
                leftover -= 1
                progressed = True
        if not progressed:
            break
    return quotas


def resolve_selection_size(
    *,
    current_train_size: Optional[int],
    target_train_size: int,
    max_add_size: Optional[int],
    explicit_size: Optional[int],
) -> int:
    if explicit_size is not None:
        if explicit_size < 0:
            raise ValueError("selection size must be non-negative")
        return explicit_size
    if current_train_size is None:
        raise ValueError(
            "pass --current-train-size or explicit --top-size/--mid-size/--reserve-size"
        )
    if current_train_size < 0:
        raise ValueError("--current-train-size must be non-negative")
    if target_train_size < 0:
        raise ValueError("--target-train-size must be non-negative")
    remaining_to_target = max(target_train_size - current_train_size, 0)
    selection_size = min(current_train_size, remaining_to_target)
    if max_add_size is not None:
        if max_add_size < 0:
            raise ValueError("--max-add-size must be non-negative")
        selection_size = min(selection_size, max_add_size)
    return selection_size


def allocate_bucket_sizes(
    total: int,
    *,
    top_fraction: float,
    mid_fraction: float,
    reserve_fraction: float,
) -> tuple[int, int, int]:
    if total < 0:
        raise ValueError("total selection size must be non-negative")
    fractions = [top_fraction, mid_fraction, reserve_fraction]
    if any(fraction < 0.0 for fraction in fractions):
        raise ValueError("selection fractions must be non-negative")
    fraction_sum = sum(fractions)
    if fraction_sum <= 0.0:
        raise ValueError("at least one selection fraction must be positive")
    normalized = [fraction / fraction_sum for fraction in fractions]
    exact = [total * fraction for fraction in normalized]
    sizes = [int(math.floor(value)) for value in exact]
    leftover = total - sum(sizes)
    order = sorted(
        range(len(exact)),
        key=lambda index: (exact[index] - sizes[index], -index),
        reverse=True,
    )
    for index in order[:leftover]:
        sizes[index] += 1
    return sizes[0], sizes[1], sizes[2]


def parse_fraction_map(spec: str) -> dict[str, float]:
    parsed: dict[str, float] = {}
    for chunk in str(spec).split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if ":" not in chunk:
            raise ValueError(f"invalid fraction entry: {chunk}")
        key, value = chunk.split(":", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"invalid empty fraction key in: {chunk}")
        fraction = float(value)
        if fraction < 0.0:
            raise ValueError("type fractions must be non-negative")
        parsed[key] = fraction
    if not parsed or sum(parsed.values()) <= 0.0:
        raise ValueError("at least one type fraction must be positive")
    return parsed


def allocate_fractional_quotas(
    capacities: dict[str, int],
    total: int,
    fractions: dict[str, float],
) -> dict[str, int]:
    positive_capacities = {
        key: int(value)
        for key, value in capacities.items()
        if int(value) > 0
    }
    if total <= 0 or not positive_capacities:
        return {key: 0 for key in capacities}
    target = min(total, sum(positive_capacities.values()))
    weights = {key: float(fractions.get(key, 0.0)) for key in positive_capacities}
    if sum(weights.values()) <= 0.0:
        weights = {key: float(value) for key, value in positive_capacities.items()}
    weight_sum = sum(weights.values())
    exact = {
        key: target * weights[key] / weight_sum
        for key in positive_capacities
    }
    quotas = {
        key: min(int(math.floor(exact[key])), positive_capacities[key])
        for key in positive_capacities
    }
    leftover = target - sum(quotas.values())
    while leftover > 0:
        candidates = [
            key for key in positive_capacities
            if quotas[key] < positive_capacities[key]
        ]
        if not candidates:
            break
        candidates.sort(
            key=lambda key: (
                exact.get(key, 0.0) - quotas[key],
                weights.get(key, 0.0),
                positive_capacities[key] - quotas[key],
                key,
            ),
            reverse=True,
        )
        progressed = False
        for key in candidates:
            if leftover <= 0:
                break
            quotas[key] += 1
            leftover -= 1
            progressed = True
        if not progressed:
            break
    for key in capacities:
        quotas.setdefault(key, 0)
    return quotas


def score_value(row: dict, score_column: str) -> float:
    value = row.get(score_column)
    if value in (None, ""):
        raise ValueError(f"row {row.get('index')} has no score column {score_column}")
    return float(value)


def row_group(row: dict, keys: Sequence[str]) -> tuple[str, ...]:
    return tuple(str(row.get(key) or "UNKNOWN") for key in keys)


def select_balanced_top_rows(
    rows: Iterable[dict],
    size: int,
    score_column: str,
    balance_keys: Sequence[str],
    max_per_group: int,
    existing_counts: Optional[Counter] = None,
) -> list[dict]:
    if size <= 0:
        return []
    cap = max_per_group if max_per_group > 0 else size
    grouped: dict[tuple[str, ...], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row_group(row, balance_keys)].append(row)
    for group_rows in grouped.values():
        group_rows.sort(key=lambda row: (-score_value(row, score_column), int(row["index"])))
    positions = {group: 0 for group in grouped}
    counts = Counter(existing_counts or {})
    selected: list[dict] = []
    while len(selected) < size:
        candidates = []
        for group, group_rows in grouped.items():
            if counts[group] >= cap:
                continue
            position = positions[group]
            if position < len(group_rows):
                row = group_rows[position]
                candidates.append((score_value(row, score_column), int(row["index"]), group, row))
        if not candidates:
            break
        candidates.sort(key=lambda item: (item[0], -item[1]), reverse=True)
        for _score, _index, group, row in candidates:
            if len(selected) >= size:
                break
            if counts[group] >= cap:
                continue
            selected.append(row)
            positions[group] += 1
            counts[group] += 1
    return selected


def select_balanced_low_frequency_rows(
    rows: Iterable[dict],
    size: int,
    balance_keys: Sequence[str],
    seed: int,
    max_per_group: int,
    existing_counts: Optional[Counter] = None,
) -> list[dict]:
    if size <= 0:
        return []
    cap = max_per_group if max_per_group > 0 else size
    rng = random.Random(seed)
    grouped: dict[tuple[str, ...], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row_group(row, balance_keys)].append(row)
    for group_rows in grouped.values():
        rng.shuffle(group_rows)
    groups = sorted(grouped, key=lambda group: (len(grouped[group]), rng.random()))
    positions = {group: 0 for group in groups}
    counts = Counter(existing_counts or {})
    selected: list[dict] = []
    while len(selected) < size:
        progressed = False
        for group in groups:
            if len(selected) >= size:
                break
            if counts[group] >= cap:
                continue
            position = positions[group]
            if position >= len(grouped[group]):
                continue
            selected.append(grouped[group][position])
            positions[group] += 1
            counts[group] += 1
            progressed = True
        if not progressed:
            break
    return selected


def reservoir_by_group(
    rows: Iterable[dict],
    quotas: dict[tuple[str, ...], int],
    keys: Sequence[str],
    seed: int,
) -> list[dict]:
    rng = random.Random(seed)
    seen = Counter()
    selected: dict[tuple[str, ...], list[dict]] = defaultdict(list)
    for row in rows:
        group = group_key(row, keys)
        quota = quotas.get(group, 0)
        if quota <= 0:
            continue
        seen[group] += 1
        bucket = selected[group]
        if len(bucket) < quota:
            bucket.append(row)
            continue
        replacement_index = rng.randrange(seen[group])
        if replacement_index < quota:
            bucket[replacement_index] = row
    merged = []
    for group_rows in selected.values():
        merged.extend(group_rows)
    return merged


def select_top_rows(rows: Iterable[dict], size: int, score_column: str) -> list[dict]:
    if size <= 0:
        return []
    heap: list[tuple[float, int, dict]] = []
    for row in rows:
        score = float(row[score_column])
        index = int(row["index"])
        item = (score, -index, row)
        if len(heap) < size:
            heapq.heappush(heap, item)
        elif item > heap[0]:
            heapq.heapreplace(heap, item)
    return [item[2] for item in sorted(heap, reverse=True)]


def rows_not_selected(path: Path, selected_indices: set[int]) -> Iterator[dict]:
    for row in iter_score_rows(path):
        if int(row["index"]) not in selected_indices:
            yield row


def add_bucket(rows: list[dict], bucket: str, start_rank: int) -> list[dict]:
    for offset, row in enumerate(rows):
        row["selection_bucket"] = bucket
        row["selection_rank"] = start_rank + offset
    return rows


def top_counts(rows: Sequence[dict], key: str, limit: int = 20) -> list[dict]:
    counter = Counter(str(row.get(key) or "UNKNOWN") for row in rows)
    total = len(rows) or 1
    return [
        {"value": value, "count": count, "fraction": count / total}
        for value, count in counter.most_common(limit)
    ]


def summarize_selection(
    all_scores: Sequence[float],
    selected: Sequence[dict],
    group_keys: Sequence[str],
    score_column: str,
) -> dict:
    bucket_counts = Counter(str(row.get("selection_bucket")) for row in selected)
    type_bucket_counts = Counter(
        f"{row.get('selection_type_quota') or row.get('config_type') or 'UNKNOWN'}:{row.get('selection_bucket')}"
        for row in selected
    )
    rxn_type_counts = Counter(
        (str(row.get("rxn_id") or "UNKNOWN"), str(row.get("config_type") or "UNKNOWN"))
        for row in selected
    )
    return {
        "selected_count": len(selected),
        "bucket_counts": dict(sorted(bucket_counts.items())),
        "type_bucket_counts": dict(sorted(type_bucket_counts.items())),
        "score_stats_all": numeric_stats(list(all_scores)),
        "score_stats_selected": numeric_stats([score_value(row, score_column) for row in selected]),
        "top_reactions": top_counts(selected, "rxn_id"),
        "top_reaction_keys": top_counts(selected, "reaction_key"),
        "top_config_types": top_counts(selected, "config_type"),
        "top_formulas": top_counts(selected, "formula"),
        "rxn_config_type_selected_count_max": max(rxn_type_counts.values(), default=0),
        "rxn_config_type_selected_count_mean": (
            sum(rxn_type_counts.values()) / len(rxn_type_counts)
            if rxn_type_counts
            else 0.0
        ),
        "group_keys": list(group_keys),
    }


def manifest_fieldnames(source_fieldnames: Optional[Sequence[str]] = None) -> list[str]:
    fieldnames = ["selection_rank", "selection_bucket", "selection_type_quota"]
    for field in list(source_fieldnames or SCORE_FIELDNAMES):
        if field not in fieldnames:
            fieldnames.append(field)
    return fieldnames


def write_manifest(
    path: Path,
    rows: Sequence[dict],
    source_fieldnames: Optional[Sequence[str]] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = manifest_fieldnames(source_fieldnames)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fieldnames})


def select_config_type_rxn_balanced_rows(
    rows: Sequence[dict],
    *,
    target_size: int,
    score_column: str,
    type_key: str,
    rxn_key: str,
    type_fractions: dict[str, float],
    top_fraction: float,
    mid_fraction: float,
    reserve_fraction: float,
    mid_low_quantile: float,
    mid_high_quantile: float,
    max_per_rxn_type: int,
    seed: int,
) -> tuple[list[dict], dict]:
    rows_by_type: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        rows_by_type[str(row.get(type_key) or "UNKNOWN")].append(row)
    capacities = {type_name: len(type_rows) for type_name, type_rows in rows_by_type.items()}
    type_quotas = allocate_fractional_quotas(capacities, target_size, type_fractions)
    type_order = [type_name for type_name in type_fractions if type_name in rows_by_type]
    type_order.extend(sorted(type_name for type_name in rows_by_type if type_name not in type_order))
    selected: list[dict] = []
    selected_indices: set[int] = set()
    type_bucket_targets: dict[str, dict[str, int]] = {}
    type_score_windows: dict[str, dict[str, float]] = {}

    for type_name in type_order:
        type_target = type_quotas.get(type_name, 0)
        if type_target <= 0:
            continue
        type_rows = rows_by_type[type_name]
        scores = [score_value(row, score_column) for row in type_rows]
        p_low = float(np.percentile(scores, 100.0 * mid_low_quantile))
        p_high = float(np.percentile(scores, 100.0 * mid_high_quantile))
        type_score_windows[type_name] = {
            "mid_low_score": p_low,
            "mid_high_score": p_high,
        }
        top_size, mid_size, reserve_size = allocate_bucket_sizes(
            type_target,
            top_fraction=top_fraction,
            mid_fraction=mid_fraction,
            reserve_fraction=reserve_fraction,
        )
        type_bucket_targets[type_name] = {
            "top_uncertainty": top_size,
            "mid_quantile_diverse": mid_size,
            "low_frequency_reserve": reserve_size,
        }

        type_group_counts = Counter()
        balance_keys = (rxn_key,)
        available = [row for row in type_rows if int(row["index"]) not in selected_indices]
        top_rows = select_balanced_top_rows(
            available,
            top_size,
            score_column,
            balance_keys,
            max_per_rxn_type,
            type_group_counts,
        )
        selected_indices.update(int(row["index"]) for row in top_rows)
        type_group_counts.update(row_group(row, balance_keys) for row in top_rows)

        mid_candidates = [
            row for row in type_rows
            if int(row["index"]) not in selected_indices
            and (max_per_rxn_type <= 0 or type_group_counts[row_group(row, balance_keys)] < max_per_rxn_type)
            and p_low <= score_value(row, score_column) < p_high
        ]
        mid_rows = select_balanced_top_rows(
            mid_candidates,
            mid_size,
            score_column,
            balance_keys,
            max_per_rxn_type,
            type_group_counts,
        )
        selected_indices.update(int(row["index"]) for row in mid_rows)
        type_group_counts.update(row_group(row, balance_keys) for row in mid_rows)

        reserve_candidates = [
            row for row in type_rows
            if int(row["index"]) not in selected_indices
            and (max_per_rxn_type <= 0 or type_group_counts[row_group(row, balance_keys)] < max_per_rxn_type)
        ]
        reserve_rows = select_balanced_low_frequency_rows(
            reserve_candidates,
            reserve_size,
            balance_keys,
            seed + len(selected_indices),
            max_per_rxn_type,
            type_group_counts,
        )
        selected_indices.update(int(row["index"]) for row in reserve_rows)
        type_group_counts.update(row_group(row, balance_keys) for row in reserve_rows)

        type_selected: list[dict] = []
        for bucket_name, bucket_rows in (
            ("top_uncertainty", top_rows),
            ("mid_quantile_diverse", mid_rows),
            ("low_frequency_reserve", reserve_rows),
        ):
            for row in bucket_rows:
                row["selection_bucket"] = bucket_name
                row["selection_type_quota"] = type_name
            type_selected.extend(bucket_rows)

        if len(type_selected) < type_target:
            fill_rows = select_balanced_top_rows(
                (
                    row for row in type_rows
                    if int(row["index"]) not in selected_indices
                    and (max_per_rxn_type <= 0 or type_group_counts[row_group(row, balance_keys)] < max_per_rxn_type)
                ),
                type_target - len(type_selected),
                score_column,
                balance_keys,
                max_per_rxn_type,
                type_group_counts,
            )
            for row in fill_rows:
                row["selection_bucket"] = "fill_high_uncertainty"
                row["selection_type_quota"] = type_name
            selected_indices.update(int(row["index"]) for row in fill_rows)
            type_selected.extend(fill_rows)

        selected.extend(type_selected[:type_target])

    if len(selected) < min(target_size, len(rows)):
        fill_rows = select_balanced_top_rows(
            (
                row for row in rows
                if int(row["index"]) not in selected_indices
            ),
            min(target_size, len(rows)) - len(selected),
            score_column,
            (type_key, rxn_key),
            max_per_rxn_type,
        )
        for row in fill_rows:
            row["selection_bucket"] = "fill_cross_type_high_uncertainty"
            row["selection_type_quota"] = str(row.get(type_key) or "UNKNOWN")
        selected_indices.update(int(row["index"]) for row in fill_rows)
        selected.extend(fill_rows)

    selected = selected[:target_size]
    for rank, row in enumerate(selected, start=1):
        row["selection_rank"] = rank

    actual_type_counts = Counter(str(row.get(type_key) or "UNKNOWN") for row in selected)
    return selected, {
        "type_key": type_key,
        "rxn_key": rxn_key,
        "type_fractions": type_fractions,
        "type_counts_available": dict(sorted(capacities.items())),
        "type_quotas": dict(sorted(type_quotas.items())),
        "type_counts_selected": dict(sorted(actual_type_counts.items())),
        "type_bucket_targets": type_bucket_targets,
        "type_score_windows": type_score_windows,
        "max_per_rxn_type": max_per_rxn_type,
    }


def select_candidates(args: argparse.Namespace) -> None:
    source_fieldnames = read_csv_fieldnames(args.scores_csv)
    score_values = [score_value(row, args.score_column) for row in iter_score_rows(args.scores_csv)]
    if not score_values:
        raise ValueError(f"no score rows found in {args.scores_csv}")
    p_low = float(np.percentile(score_values, 100.0 * args.mid_low_quantile))
    p_high = float(np.percentile(score_values, 100.0 * args.mid_high_quantile))
    group_keys = tuple(args.group_keys.split(","))
    selection_strategy = getattr(args, "selection_strategy", "strategy_b_top_then_mid_then_reserve")

    explicit_bucket_sizes = [
        getattr(args, "top_size", None),
        getattr(args, "mid_size", None),
        getattr(args, "reserve_size", None),
    ]
    has_explicit_bucket_size = any(size is not None for size in explicit_bucket_sizes)
    if has_explicit_bucket_size:
        if not all(size is not None for size in explicit_bucket_sizes):
            raise ValueError(
                "pass all of --top-size/--mid-size/--reserve-size, or none of them"
            )
        if getattr(args, "selection_size", None) is not None:
            raise ValueError("do not mix --selection-size with explicit bucket sizes")
        top_size, mid_size, reserve_size = (int(size) for size in explicit_bucket_sizes)
        if min(top_size, mid_size, reserve_size) < 0:
            raise ValueError("bucket sizes must be non-negative")
        target_size = top_size + mid_size + reserve_size
    else:
        target_size = resolve_selection_size(
            current_train_size=getattr(args, "current_train_size", None),
            target_train_size=getattr(args, "target_train_size", 30_000),
            max_add_size=getattr(args, "max_add_size", None),
            explicit_size=getattr(args, "selection_size", None),
        )
        top_size, mid_size, reserve_size = allocate_bucket_sizes(
            target_size,
            top_fraction=getattr(args, "top_fraction", 0.50),
            mid_fraction=getattr(args, "mid_fraction", 0.30),
            reserve_fraction=getattr(args, "reserve_fraction", 0.20),
        )

    if target_size <= 0:
        selected = []
        strategy_summary = {}
    elif selection_strategy == "config_type_rxn_balanced":
        bucket_total = max(top_size + mid_size + reserve_size, 1)
        rows = list(iter_score_rows(args.scores_csv))
        selected, strategy_summary = select_config_type_rxn_balanced_rows(
            rows,
            target_size=target_size,
            score_column=args.score_column,
            type_key=getattr(args, "type_key", "config_type"),
            rxn_key=getattr(args, "rxn_key", "rxn_id"),
            type_fractions=parse_fraction_map(getattr(args, "type_fractions")),
            top_fraction=top_size / bucket_total,
            mid_fraction=mid_size / bucket_total,
            reserve_fraction=reserve_size / bucket_total,
            mid_low_quantile=args.mid_low_quantile,
            mid_high_quantile=args.mid_high_quantile,
            max_per_rxn_type=getattr(args, "max_per_rxn_type", 3),
            seed=args.seed,
        )
        write_manifest(args.output_manifest, selected, source_fieldnames)
        summary = summarize_selection(score_values, selected, group_keys, args.score_column)
        current_train_size = getattr(args, "current_train_size", None)
        summary.update({
            "selection_strategy": selection_strategy,
            "scores_csv": str(args.scores_csv),
            "output_manifest": str(args.output_manifest),
            "target_size": target_size,
            "top_size": top_size,
            "mid_size": mid_size,
            "reserve_size": reserve_size,
            "top_fraction": getattr(args, "top_fraction", None),
            "mid_fraction": getattr(args, "mid_fraction", None),
            "reserve_fraction": getattr(args, "reserve_fraction", None),
            "current_train_size": current_train_size,
            "target_train_size": getattr(args, "target_train_size", None),
            "max_add_size": getattr(args, "max_add_size", None),
            "next_train_size": (
                current_train_size + len(selected)
                if current_train_size is not None
                else None
            ),
            "score_column": args.score_column,
            "top_low_quantile": args.mid_high_quantile,
            "mid_low_quantile": args.mid_low_quantile,
            "mid_high_quantile": args.mid_high_quantile,
            "mid_low_score": p_low,
            "mid_high_score": p_high,
            "seed": args.seed,
        })
        summary.update(strategy_summary)
        args.summary_output.parent.mkdir(parents=True, exist_ok=True)
        args.summary_output.write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
        print(f"Wrote selected manifest: {args.output_manifest}")
        print(f"Wrote selection summary: {args.summary_output}")
        return
    elif selection_strategy != "strategy_b_top_then_mid_then_reserve":
        raise ValueError(f"unknown selection strategy: {selection_strategy}")

    selected_indices: set[int] = set()
    top_rows = select_top_rows(iter_score_rows(args.scores_csv), top_size, args.score_column)
    selected_indices.update(int(row["index"]) for row in top_rows)

    mid_counts = Counter()
    for row in rows_not_selected(args.scores_csv, selected_indices):
        score = score_value(row, args.score_column)
        if p_low <= score < p_high:
            mid_counts[group_key(row, group_keys)] += 1
    mid_quotas = allocate_proportional_quotas(mid_counts, mid_size)
    mid_rows = reservoir_by_group(
        (
            row
            for row in rows_not_selected(args.scores_csv, selected_indices)
            if p_low <= score_value(row, args.score_column) < p_high
        ),
        mid_quotas,
        group_keys,
        args.seed,
    )
    selected_indices.update(int(row["index"]) for row in mid_rows)

    reserve_counts = Counter()
    for row in rows_not_selected(args.scores_csv, selected_indices):
        reserve_counts[group_key(row, group_keys)] += 1
    reserve_quotas = allocate_low_frequency_quotas(reserve_counts, reserve_size)
    reserve_rows = reservoir_by_group(
        rows_not_selected(args.scores_csv, selected_indices),
        reserve_quotas,
        group_keys,
        args.seed + 1,
    )
    selected_indices.update(int(row["index"]) for row in reserve_rows)

    selected = []
    selected.extend(add_bucket(top_rows, "top_uncertainty", 1))
    selected.extend(add_bucket(mid_rows, "mid_quantile_diverse", len(selected) + 1))
    selected.extend(add_bucket(reserve_rows, "low_frequency_reserve", len(selected) + 1))

    if len(selected) < target_size:
        fill_needed = target_size - len(selected)
        fill_rows = select_top_rows(
            rows_not_selected(args.scores_csv, selected_indices),
            fill_needed,
            args.score_column,
        )
        selected.extend(add_bucket(fill_rows, "fill_high_uncertainty", len(selected) + 1))
        selected_indices.update(int(row["index"]) for row in fill_rows)

    selected = selected[:target_size]
    write_manifest(args.output_manifest, selected, source_fieldnames)
    summary = summarize_selection(score_values, selected, group_keys, args.score_column)
    current_train_size = getattr(args, "current_train_size", None)
    summary.update({
        "selection_strategy": selection_strategy,
        "scores_csv": str(args.scores_csv),
        "output_manifest": str(args.output_manifest),
        "target_size": target_size,
        "top_size": top_size,
        "mid_size": mid_size,
        "reserve_size": reserve_size,
        "top_fraction": getattr(args, "top_fraction", None),
        "mid_fraction": getattr(args, "mid_fraction", None),
        "reserve_fraction": getattr(args, "reserve_fraction", None),
        "current_train_size": current_train_size,
        "target_train_size": getattr(args, "target_train_size", None),
        "max_add_size": getattr(args, "max_add_size", None),
        "next_train_size": (
            current_train_size + len(selected)
            if current_train_size is not None
            else None
        ),
        "score_column": args.score_column,
        "top_low_quantile": args.mid_high_quantile,
        "mid_low_quantile": args.mid_low_quantile,
        "mid_high_quantile": args.mid_high_quantile,
        "mid_low_score": p_low,
        "mid_high_score": p_high,
        "seed": args.seed,
    })
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"Wrote selected manifest: {args.output_manifest}")
    print(f"Wrote selection summary: {args.summary_output}")

def sanitize_output_label(value: str) -> str:
    label = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value).strip())
    return label.strip("._-") or "score"


def read_manifest_index_set(path: Path) -> set[int]:
    indices: set[int] = set()
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            indices.add(int(float(row["index"])))
    return indices


def summarize_manifest_distribution(path: Path, score_column: str) -> dict:
    rows = list(iter_score_rows(path))
    rxn_counts = Counter(str(row.get("rxn_id") or "UNKNOWN") for row in rows)
    return {
        "selected_count": len(rows),
        "config_type_counts": dict(Counter(str(row.get("config_type") or "UNKNOWN") for row in rows)),
        "bucket_counts": dict(Counter(str(row.get("selection_bucket") or "UNKNOWN") for row in rows)),
        "rxn_id_count": len(rxn_counts),
        "top_rxn_ids": [
            {"value": value, "count": count, "fraction": count / max(len(rows), 1)}
            for value, count in rxn_counts.most_common(20)
        ],
        "score_stats": numeric_stats([score_value(row, score_column) for row in rows]),
    }


def average_ranks(values: Sequence[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    order = np.argsort(array, kind="mergesort")
    ranks = np.empty(len(array), dtype=np.float64)
    start = 0
    while start < len(array):
        end = start + 1
        while end < len(array) and array[order[end]] == array[order[start]]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1) + 1.0
        start = end
    return ranks


def pearson_correlation(x_values: Sequence[float], y_values: Sequence[float]) -> Optional[float]:
    if len(x_values) < 2 or len(y_values) < 2:
        return None
    x_array = np.asarray(x_values, dtype=np.float64)
    y_array = np.asarray(y_values, dtype=np.float64)
    x_centered = x_array - np.mean(x_array)
    y_centered = y_array - np.mean(y_array)
    denominator = float(np.sqrt(np.sum(x_centered * x_centered) * np.sum(y_centered * y_centered)))
    if denominator == 0.0:
        return None
    return float(np.sum(x_centered * y_centered) / denominator)


def spearman_correlation(x_values: Sequence[float], y_values: Sequence[float]) -> Optional[float]:
    if len(x_values) < 2 or len(y_values) < 2:
        return None
    return pearson_correlation(average_ranks(x_values), average_ranks(y_values))


def collect_numeric_pairs(
    path: Path,
    x_column: str,
    y_column: str,
    index_filter: Optional[set[int]] = None,
) -> tuple[list[float], list[float]]:
    x_values: list[float] = []
    y_values: list[float] = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if index_filter is not None and int(float(row["index"])) not in index_filter:
                continue
            x_value = _float_or_none(row.get(x_column))
            y_value = _float_or_none(row.get(y_column))
            if x_value is None or y_value is None:
                continue
            x_values.append(x_value)
            y_values.append(y_value)
    return x_values, y_values


def score_error_correlations(
    scores_csv: Path,
    score_columns: Sequence[str],
    error_columns: Sequence[str],
    index_filter: Optional[set[int]] = None,
) -> dict:
    correlations = {}
    for score_column in score_columns:
        for error_column in error_columns:
            x_values, y_values = collect_numeric_pairs(
                scores_csv,
                score_column,
                error_column,
                index_filter=index_filter,
            )
            if not x_values:
                continue
            correlations[f"{score_column}__vs__{error_column}"] = {
                "count": len(x_values),
                "pearson": pearson_correlation(x_values, y_values),
                "spearman": spearman_correlation(x_values, y_values),
            }
    return correlations


def pairwise_overlap(selection_indices: dict[str, set[int]]) -> list[dict]:
    labels = list(selection_indices)
    overlaps = []
    for left_index, left_label in enumerate(labels):
        for right_label in labels[left_index + 1:]:
            left = selection_indices[left_label]
            right = selection_indices[right_label]
            intersection = left & right
            union = left | right
            overlaps.append({
                "left": left_label,
                "right": right_label,
                "left_count": len(left),
                "right_count": len(right),
                "overlap_count": len(intersection),
                "overlap_fraction_left": len(intersection) / max(len(left), 1),
                "overlap_fraction_right": len(intersection) / max(len(right), 1),
                "jaccard": len(intersection) / max(len(union), 1),
            })
    return overlaps


def compare_score_selections(args: argparse.Namespace) -> None:
    score_columns = parse_name_list(args.score_columns)
    error_columns = parse_name_list(args.error_columns)
    if not score_columns:
        raise ValueError("pass at least one score column")
    output_dir = Path(args.output_dir) if args.output_dir else Path(args.scores_csv).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    output_prefix = sanitize_output_label(args.output_prefix)
    comparison_output = (
        Path(args.comparison_output)
        if args.comparison_output
        else output_dir / f"{output_prefix}_comparison.json"
    )

    selections = {}
    selection_indices = {}
    for score_column in score_columns:
        label = sanitize_output_label(score_column)
        manifest = output_dir / f"{output_prefix}_{label}_manifest.csv"
        summary_output = output_dir / f"{output_prefix}_{label}_summary.json"
        selection_args = argparse.Namespace(**vars(args))
        selection_args.output_manifest = manifest
        selection_args.summary_output = summary_output
        selection_args.score_column = score_column
        select_candidates(selection_args)
        indices = read_manifest_index_set(manifest)
        selection_indices[score_column] = indices
        summary = json.loads(summary_output.read_text(encoding="utf-8"))
        selections[score_column] = {
            "manifest": str(manifest),
            "summary_output": str(summary_output),
            "summary": summary,
            "distribution": summarize_manifest_distribution(manifest, score_column),
            "selected_error_correlations": score_error_correlations(
                args.scores_csv,
                [score_column],
                error_columns,
                index_filter=indices,
            ),
        }

    comparison = {
        "scores_csv": str(args.scores_csv),
        "output_dir": str(output_dir),
        "output_prefix": output_prefix,
        "score_columns": list(score_columns),
        "selection_strategy": args.selection_strategy,
        "type_fractions": args.type_fractions,
        "max_per_rxn_type": args.max_per_rxn_type,
        "all_candidate_error_correlations": score_error_correlations(
            args.scores_csv,
            score_columns,
            error_columns,
        ),
        "pairwise_overlap": pairwise_overlap(selection_indices),
        "selections": selections,
    }
    comparison_output.parent.mkdir(parents=True, exist_ok=True)
    comparison_output.write_text(json.dumps(comparison, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"Wrote selection comparison: {comparison_output}")


def split_extxyz_head(path: Path) -> str:
    match = re.match(r"head_(\d+)_train\.extxyz$", path.name)
    if not match:
        raise ValueError(f"cannot infer committee head from {path}")
    return f"committee_{int(match.group(1))}"


def iter_split_extxyz_files(root: Path) -> list[Path]:
    root = Path(root)
    if root.is_file():
        return [root]
    return sorted(root.glob("head_*_train.extxyz"), key=natural_sort_key)


def stream_extxyz_metadata(
    path: Path,
    *,
    committee_head: str,
    head_index_stride: int = 1_000_000_000,
    max_configs: Optional[int] = None,
) -> Iterator[dict]:
    head_index = committee_head_index(committee_head)
    if head_index is None:
        raise ValueError(f"metadata requires numeric committee head, got {committee_head}")
    local_index = 0
    with Path(path).open("r", encoding="utf-8") as handle:
        while True:
            if max_configs is not None and local_index >= max_configs:
                break
            natoms_line = handle.readline()
            if not natoms_line:
                break
            natoms_line = natoms_line.strip()
            if not natoms_line:
                continue
            natoms = int(natoms_line)
            info_line = handle.readline()
            if not info_line:
                raise ValueError("unexpected EOF after atom count")
            info = parse_info_line(info_line)
            for _ in range(natoms):
                handle.readline()
            source_index = head_index * head_index_stride + local_index
            yield {
                "index": source_index,
                "source_id": f"{committee_head}:{local_index}",
                "committee_head": committee_head,
                "h5_local_index": local_index,
                "rxn": info.get("rxn"),
                "rxn_id": info.get("rxn_id"),
                "reaction_key": info.get("reaction_key"),
                "config_type": info.get("config_type"),
                "type": info.get("type"),
                "formula": info.get("formula"),
                "frame_index": info.get("frame_index"),
                "num_frames": info.get("num_frames"),
                "num_atoms": natoms,
            }
            local_index += 1


def extract_extxyz_metadata(args: argparse.Namespace) -> None:
    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    processed = 0
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=METADATA_FIELDNAMES)
        writer.writeheader()
        for extxyz_path in iter_split_extxyz_files(args.extxyz_root):
            if args.max_configs is not None and processed >= args.max_configs:
                break
            committee_head = split_extxyz_head(extxyz_path)
            remaining = None if args.max_configs is None else args.max_configs - processed
            for row in stream_extxyz_metadata(
                extxyz_path,
                committee_head=committee_head,
                head_index_stride=args.head_index_stride,
                max_configs=remaining,
            ):
                writer.writerow({field: row.get(field) for field in METADATA_FIELDNAMES})
                processed += 1
                if args.progress_interval and processed % args.progress_interval == 0:
                    print(f"processed_metadata={processed}", flush=True)
    summary = {
        "extxyz_root": str(args.extxyz_root),
        "output_csv": str(output_csv),
        "processed_count": processed,
        "head_index_stride": args.head_index_stride,
    }
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"Wrote metadata: {output_csv}")


def merge_score_metadata(args: argparse.Namespace) -> None:
    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    matched = 0
    written = 0
    with Path(args.scores_csv).open("r", encoding="utf-8", newline="") as scores_handle, Path(args.metadata_csv).open("r", encoding="utf-8", newline="") as metadata_handle, output_csv.open("w", encoding="utf-8", newline="") as output_handle:
        scores = csv.DictReader(scores_handle)
        metadata = csv.DictReader(metadata_handle)
        fieldnames = list(scores.fieldnames or SCORE_FIELDNAMES)
        writer = csv.DictWriter(output_handle, fieldnames=fieldnames)
        writer.writeheader()
        current_meta = next(metadata, None)
        for score_row in scores:
            score_index = int(float(score_row["index"]))
            while current_meta is not None and int(float(current_meta["index"])) < score_index:
                current_meta = next(metadata, None)
            if current_meta is not None and int(float(current_meta["index"])) == score_index:
                for field in METADATA_MERGE_FIELDS:
                    if current_meta.get(field) not in (None, ""):
                        score_row[field] = current_meta[field]
                matched += 1
            writer.writerow({field: score_row.get(field) for field in fieldnames})
            written += 1
    summary = {
        "scores_csv": str(args.scores_csv),
        "metadata_csv": str(args.metadata_csv),
        "output_csv": str(output_csv),
        "written_count": written,
        "matched_count": matched,
    }
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"Wrote merged scores: {output_csv}")


def scalar_string(value: object) -> np.bytes_:
    return np.bytes_("None" if value is None else str(value))


def write_h5_config(group: h5py.Group, index: int, atoms: Atoms, *, energy_key: str, forces_key: str, head: str) -> None:
    config = group.create_group(f"config_{index}")
    config["atomic_numbers"] = atoms.get_atomic_numbers().astype(np.int64)
    config["positions"] = atoms.get_positions().astype(np.float64)
    config["energy"] = np.float64(atoms.info[energy_key])
    config["forces"] = np.asarray(atoms.arrays[forces_key], dtype=np.float64)
    config["stress"] = np.zeros(6, dtype=np.float64)
    config["virials"] = np.zeros((3, 3), dtype=np.float64)
    config["head"] = scalar_string(head)
    config["dipole"] = np.zeros(3, dtype=np.float64)
    config["charges"] = np.zeros(len(atoms), dtype=np.float64)
    config["cell"] = np.asarray(atoms.cell.array, dtype=np.float64)
    config["pbc"] = np.asarray(atoms.pbc, dtype=bool)
    config["weight"] = np.float64(atoms.info.get("weight", 1.0))
    config["energy_weight"] = np.float64(atoms.info.get("energy_weight", 1.0))
    config["forces_weight"] = np.float64(atoms.info.get("forces_weight", 1.0))
    config["stress_weight"] = np.float64(atoms.info.get("stress_weight", 0.0))
    config["virials_weight"] = np.float64(atoms.info.get("virials_weight", 0.0))
    config["config_type"] = scalar_string(atoms.info.get("config_type", "Default"))
    config["rxn_id"] = scalar_string(atoms.info.get("rxn_id"))
    config["reaction_key"] = scalar_string(atoms.info.get("reaction_key"))
    config["formula"] = scalar_string(atoms.info.get("formula"))


def read_manifest_indices(path: Path) -> set[int]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return {int(row["index"]) for row in csv.DictReader(handle)}



def filter_manifest(args: argparse.Namespace) -> None:
    exclude_indices: set[int] = set()
    for exclude_manifest in args.exclude_manifest:
        exclude_indices.update(read_manifest_indices(exclude_manifest))

    output_manifest = Path(args.output_manifest)
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    read_count = 0
    written_count = 0
    with Path(args.manifest).open("r", encoding="utf-8", newline="") as input_handle:
        reader = csv.DictReader(input_handle)
        fieldnames = list(reader.fieldnames or [])
        if "index" not in fieldnames:
            raise ValueError(f"manifest missing index column: {args.manifest}")
        with output_manifest.open("w", encoding="utf-8", newline="") as output_handle:
            writer = csv.DictWriter(output_handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in reader:
                read_count += 1
                if int(float(row["index"])) in exclude_indices:
                    continue
                writer.writerow({field: row.get(field) for field in fieldnames})
                written_count += 1

    summary = {
        "manifest": str(args.manifest),
        "exclude_manifest": [str(path) for path in args.exclude_manifest],
        "output_manifest": str(output_manifest),
        "read_count": read_count,
        "exclude_index_count": len(exclude_indices),
        "written_count": written_count,
        "removed_count": read_count - written_count,
    }
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"Wrote filtered manifest: {output_manifest}")


def iter_records_from_h5_file(path: Path) -> Iterator[H5Record]:
    local_index = 0
    with h5py.File(path, "r") as h5_file:
        for batch_name in sorted_h5_child_names(h5_file, "config_batch_"):
            batch_group = h5_file[batch_name]
            for config_name in sorted_h5_child_names(batch_group, "config_"):
                group = batch_group[config_name]
                yield h5_record_from_group(
                    path,
                    batch_name,
                    config_name,
                    group,
                    committee_head=infer_committee_head(path, group),
                    h5_local_index=local_index,
                    source_index=local_index,
                )
                local_index += 1


def write_h5_record_config(
    group: h5py.Group,
    index: int,
    record: H5Record,
    *,
    head: str,
) -> None:
    config = group.create_group(f"config_{index}")
    config["atomic_numbers"] = np.asarray(record.atomic_numbers, dtype=np.int64)
    config["positions"] = np.asarray(record.positions, dtype=np.float64)
    config["energy"] = np.float64(record.energy)
    config["forces"] = np.asarray(record.forces, dtype=np.float64)
    config["stress"] = scalar_string(None)
    config["virials"] = scalar_string(None)
    config["head"] = scalar_string(head)
    config["dipole"] = scalar_string(None)
    config["charges"] = scalar_string(None)
    config["cell"] = np.asarray(record.cell, dtype=np.float64)
    config["pbc"] = np.asarray(record.pbc, dtype=bool)
    config["weight"] = np.float64(1.0)
    config["energy_weight"] = np.float64(1.0)
    config["forces_weight"] = np.float64(1.0)
    config["stress_weight"] = np.float64(0.0)
    config["virials_weight"] = np.float64(0.0)
    config["config_type"] = scalar_string(record.config_type)


def extend_train_h5(args: argparse.Namespace) -> None:
    output_datadir = Path(args.output_datadir)
    output_train_h5 = output_datadir / "train" / "train_0.h5"
    output_val_h5 = output_datadir / "val" / "val_0.h5"
    if output_train_h5.exists() and not args.overwrite:
        raise FileExistsError(f"output train H5 already exists: {output_train_h5}")
    if args.base_val_h5 and output_val_h5.exists() and not args.overwrite:
        raise FileExistsError(f"output val H5 already exists: {output_val_h5}")

    output_train_h5.parent.mkdir(parents=True, exist_ok=True)
    written_count = 0
    base_count = 0
    selected_count = 0
    selected_rows = read_manifest_rows(args.selected_manifest)
    selected_config_type_counts = Counter(row.get("config_type") or "UNKNOWN" for row in selected_rows)
    selected_rxn_ids = {row.get("rxn_id") for row in selected_rows if row.get("rxn_id")}
    selected_indices = {int(float(row["index"])) for row in selected_rows if row.get("index")}

    with h5py.File(output_train_h5, "w") as h5_file:
        h5_file.attrs["drop_last"] = False
        batch_group = h5_file.create_group("config_batch_0")
        for base_train_h5 in args.base_train_h5:
            for record in iter_records_from_h5_file(base_train_h5):
                write_h5_record_config(batch_group, written_count, record, head=args.head)
                written_count += 1
                base_count += 1
        for _manifest_batch, record_batch in iter_manifest_h5_record_batches(
            selected_rows,
            batch_size=args.batch_size,
        ):
            for record in record_batch:
                write_h5_record_config(batch_group, written_count, record, head=args.head)
                written_count += 1
                selected_count += 1

    if args.base_val_h5:
        output_val_h5.parent.mkdir(parents=True, exist_ok=True)
        if output_val_h5.exists() and args.overwrite:
            output_val_h5.unlink()
        shutil.copyfile(args.base_val_h5, output_val_h5)

    summary = {
        "schema_version": "v2_optional_fields_none",
        "output_datadir": str(output_datadir),
        "train_h5": str(output_train_h5),
        "val_h5": str(output_val_h5) if args.base_val_h5 else None,
        "base_train_h5": [str(path) for path in args.base_train_h5],
        "base_val_h5": str(args.base_val_h5) if args.base_val_h5 else None,
        "selected_manifest": str(args.selected_manifest),
        "base_count": base_count,
        "selected_count": selected_count,
        "total_train_count": written_count,
        "selected_unique_index_count": len(selected_indices),
        "selected_config_type_counts": dict(selected_config_type_counts),
        "selected_rxn_id_count": len(selected_rxn_ids),
    }
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"Wrote extended train H5: {output_train_h5}")

def write_h5_shard(output_dir: Path, prefix: str, shard_index: int, atoms_batch: Sequence[Atoms], *, energy_key: str, forces_key: str, head: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{prefix}_{shard_index}.h5"
    with h5py.File(output_path, "w") as h5_file:
        h5_file.attrs["drop_last"] = False
        group = h5_file.create_group("config_batch_0")
        for index, atoms in enumerate(atoms_batch):
            write_h5_config(group, index, atoms, energy_key=energy_key, forces_key=forces_key, head=head)
    return output_path


def write_h5(args: argparse.Namespace) -> None:
    selected_indices = read_manifest_indices(args.manifest)
    shard = []
    shard_index = 0
    written = 0
    for _index, atoms in stream_extxyz(
        args.configs,
        forces_key=args.forces_key,
        include_indices=selected_indices,
    ):
        shard.append(atoms)
        if len(shard) >= args.shard_size:
            write_h5_shard(
                args.output_dir,
                args.prefix,
                shard_index,
                shard,
                energy_key=args.energy_key,
                forces_key=args.forces_key,
                head=args.head,
            )
            written += len(shard)
            shard_index += 1
            shard = []
            print(f"written={written} shards={shard_index}", flush=True)
    if shard:
        write_h5_shard(
            args.output_dir,
            args.prefix,
            shard_index,
            shard,
            energy_key=args.energy_key,
            forces_key=args.forces_key,
            head=args.head,
        )
        written += len(shard)
        shard_index += 1
    summary = {
        "configs": str(args.configs),
        "manifest": str(args.manifest),
        "output_dir": str(args.output_dir),
        "prefix": args.prefix,
        "selected_count": len(selected_indices),
        "written_count": written,
        "shard_count": shard_index,
        "h5_schema": "mace.data.HDF5Dataset config_batch_0/config_i top-level fields",
    }
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"Wrote {written} selected structures to {args.output_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    score = subparsers.add_parser("score", help="Score extxyz structures by single-head force MAE.")
    score.add_argument("--configs", type=Path, default=DEFAULT_CONFIGS)
    score.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    score.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_ROOT / "scores.csv")
    score.add_argument("--summary-output", type=Path, default=DEFAULT_OUTPUT_ROOT / "scores_summary.json")
    score.add_argument("--exclude-indices", type=Path, default=DEFAULT_EXCLUDE_INDICES)
    score.add_argument("--energy-key", default="REF_energy")
    score.add_argument("--forces-key", default="REF_forces")
    score.add_argument("--batch-size", type=int, default=128)
    score.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    score.add_argument("--max-configs", type=int, default=None)
    score.add_argument("--progress-interval", type=int, default=1000)
    score.set_defaults(func=score_configs)

    score_h5 = subparsers.add_parser("score-h5", help="Score existing HDF5 shards by single-head force MAE.")
    score_h5.add_argument("--h5-root", type=Path, default=DEFAULT_HDF5_TRAIN_ROOT)
    score_h5.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    score_h5.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_ROOT / "scores_h5.csv")
    score_h5.add_argument("--summary-output", type=Path, default=DEFAULT_OUTPUT_ROOT / "scores_h5_summary.json")
    score_h5.add_argument("--exclude-configs", type=Path, default=DEFAULT_EXCLUDE_CONFIGS)
    score_h5.add_argument("--energy-key", default="REF_energy")
    score_h5.add_argument("--forces-key", default="REF_forces")
    score_h5.add_argument("--fingerprint-decimals", type=int, default=8)
    score_h5.add_argument("--head-index-stride", type=int, default=1_000_000_000)
    score_h5.add_argument("--include-heads", default=None)
    score_h5.add_argument("--include-manifest", type=Path, default=None)
    score_h5.add_argument("--torch-num-threads", type=int, default=None)
    score_h5.add_argument("--batch-size", type=int, default=256)
    score_h5.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    score_h5.add_argument("--max-configs", type=int, default=None)
    score_h5.add_argument("--progress-interval", type=int, default=1000)
    score_h5.set_defaults(func=score_h5_configs)

    score_h5_parallel_parser = subparsers.add_parser("score-h5-parallel", help="Score HDF5 shards in parallel across GPUs by committee head.")
    score_h5_parallel_parser.add_argument("--h5-root", type=Path, default=DEFAULT_HDF5_TRAIN_ROOT)
    score_h5_parallel_parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    score_h5_parallel_parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_ROOT / "scores_h5.csv")
    score_h5_parallel_parser.add_argument("--summary-output", type=Path, default=DEFAULT_OUTPUT_ROOT / "scores_h5_parallel_summary.json")
    score_h5_parallel_parser.add_argument("--parts-dir", type=Path, default=None)
    score_h5_parallel_parser.add_argument("--exclude-configs", type=Path, default=DEFAULT_EXCLUDE_CONFIGS)
    score_h5_parallel_parser.add_argument("--energy-key", default="REF_energy")
    score_h5_parallel_parser.add_argument("--forces-key", default="REF_forces")
    score_h5_parallel_parser.add_argument("--fingerprint-decimals", type=int, default=8)
    score_h5_parallel_parser.add_argument("--head-index-stride", type=int, default=1_000_000_000)
    score_h5_parallel_parser.add_argument("--include-heads", default=None)
    score_h5_parallel_parser.add_argument("--devices", default="0,1")
    score_h5_parallel_parser.add_argument("--worker-device", choices=("cpu", "cuda"), default="cuda")
    score_h5_parallel_parser.add_argument("--batch-size", type=int, default=512)
    score_h5_parallel_parser.add_argument("--max-configs-per-worker", type=int, default=None)
    score_h5_parallel_parser.add_argument("--torch-num-threads", type=int, default=None)
    score_h5_parallel_parser.add_argument("--progress-interval", type=int, default=1000)
    score_h5_parallel_parser.set_defaults(func=score_h5_parallel)

    score_committee_h5 = subparsers.add_parser("score-committee-h5", help="Score HDF5 shards by committee force uncertainty.")
    score_committee_h5.add_argument("--h5-root", type=Path, default=DEFAULT_HDF5_TRAIN_ROOT)
    score_committee_h5.add_argument("--checkpoint", type=Path, required=True)
    score_committee_h5.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_ROOT / "committee_scores_h5.csv")
    score_committee_h5.add_argument("--summary-output", type=Path, default=DEFAULT_OUTPUT_ROOT / "committee_scores_h5_summary.json")
    score_committee_h5.add_argument("--parts-dir", type=Path, default=None)
    score_committee_h5.add_argument("--exclude-configs", type=Path, default=DEFAULT_EXCLUDE_CONFIGS)
    score_committee_h5.add_argument("--energy-key", default="REF_energy")
    score_committee_h5.add_argument("--forces-key", default="REF_forces")
    score_committee_h5.add_argument("--fingerprint-decimals", type=int, default=8)
    score_committee_h5.add_argument("--head-index-stride", type=int, default=1_000_000_000)
    score_committee_h5.add_argument("--include-heads", default=None)
    score_committee_h5.add_argument("--include-manifest", type=Path, default=None)
    score_committee_h5.add_argument("--torch-num-threads", type=int, default=None)
    score_committee_h5.add_argument("--batch-size", type=int, default=64)
    score_committee_h5.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    score_committee_h5.add_argument("--max-configs", type=int, default=None)
    score_committee_h5.add_argument("--progress-interval", type=int, default=1000)
    score_committee_h5.set_defaults(func=score_committee_h5_configs)

    score_committee_parallel = subparsers.add_parser("score-committee-h5-parallel", help="Score HDF5 shards by committee uncertainty in parallel across GPUs.")
    score_committee_parallel.add_argument("--h5-root", type=Path, default=DEFAULT_HDF5_TRAIN_ROOT)
    score_committee_parallel.add_argument("--checkpoint", type=Path, required=True)
    score_committee_parallel.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_ROOT / "committee_scores_h5.csv")
    score_committee_parallel.add_argument("--summary-output", type=Path, default=DEFAULT_OUTPUT_ROOT / "committee_scores_h5_parallel_summary.json")
    score_committee_parallel.add_argument("--parts-dir", type=Path, default=None)
    score_committee_parallel.add_argument("--exclude-configs", type=Path, default=DEFAULT_EXCLUDE_CONFIGS)
    score_committee_parallel.add_argument("--energy-key", default="REF_energy")
    score_committee_parallel.add_argument("--forces-key", default="REF_forces")
    score_committee_parallel.add_argument("--fingerprint-decimals", type=int, default=8)
    score_committee_parallel.add_argument("--head-index-stride", type=int, default=1_000_000_000)
    score_committee_parallel.add_argument("--include-heads", default=None)
    score_committee_parallel.add_argument("--include-manifest", type=Path, default=None)
    score_committee_parallel.add_argument("--devices", default="0,1")
    score_committee_parallel.add_argument("--worker-device", choices=("cpu", "cuda"), default="cuda")
    score_committee_parallel.add_argument("--batch-size", type=int, default=64)
    score_committee_parallel.add_argument("--max-configs-per-worker", type=int, default=None)
    score_committee_parallel.add_argument("--torch-num-threads", type=int, default=None)
    score_committee_parallel.add_argument("--progress-interval", type=int, default=1000)
    score_committee_parallel.set_defaults(func=score_committee_h5_parallel)

    score_committee_manifest = subparsers.add_parser("score-committee-manifest", help="Score manifest-listed HDF5 configs by committee force uncertainty.")
    score_committee_manifest.add_argument("--manifest", type=Path, required=True)
    score_committee_manifest.add_argument("--checkpoint", type=Path, required=True)
    score_committee_manifest.add_argument("--output-csv", type=Path, default=None)
    score_committee_manifest.add_argument("--summary-output", type=Path, default=None)
    score_committee_manifest.add_argument("--batch-size", type=int, default=64)
    score_committee_manifest.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    score_committee_manifest.add_argument("--max-configs", type=int, default=None)
    score_committee_manifest.add_argument("--torch-num-threads", type=int, default=None)
    score_committee_manifest.add_argument("--progress-interval", type=int, default=1000)
    score_committee_manifest.set_defaults(func=score_committee_manifest_configs)

    score_committee_manifest_parallel_parser = subparsers.add_parser("score-committee-manifest-parallel", help="Score manifest-listed HDF5 configs by committee uncertainty across GPUs.")
    score_committee_manifest_parallel_parser.add_argument("--manifest", type=Path, required=True)
    score_committee_manifest_parallel_parser.add_argument("--checkpoint", type=Path, required=True)
    score_committee_manifest_parallel_parser.add_argument("--output-csv", type=Path, default=None)
    score_committee_manifest_parallel_parser.add_argument("--summary-output", type=Path, default=None)
    score_committee_manifest_parallel_parser.add_argument("--parts-dir", type=Path, default=None)
    score_committee_manifest_parallel_parser.add_argument("--include-heads", default=None)
    score_committee_manifest_parallel_parser.add_argument("--devices", default="0,1")
    score_committee_manifest_parallel_parser.add_argument("--worker-device", choices=("cpu", "cuda"), default="cuda")
    score_committee_manifest_parallel_parser.add_argument("--batch-size", type=int, default=64)
    score_committee_manifest_parallel_parser.add_argument("--max-configs-per-worker", type=int, default=None)
    score_committee_manifest_parallel_parser.add_argument("--torch-num-threads", type=int, default=None)
    score_committee_manifest_parallel_parser.add_argument("--progress-interval", type=int, default=1000)
    score_committee_manifest_parallel_parser.set_defaults(func=score_committee_manifest_parallel)

    metadata = subparsers.add_parser("metadata-extxyz", help="Extract source metadata from split extxyz headers.")
    metadata.add_argument("--extxyz-root", type=Path, default=DEFAULT_SPLIT_EXTXYZ_ROOT)
    metadata.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_ROOT / "metadata.csv")
    metadata.add_argument("--summary-output", type=Path, default=DEFAULT_OUTPUT_ROOT / "metadata_summary.json")
    metadata.add_argument("--head-index-stride", type=int, default=1_000_000_000)
    metadata.add_argument("--max-configs", type=int, default=None)
    metadata.add_argument("--progress-interval", type=int, default=100_000)
    metadata.set_defaults(func=extract_extxyz_metadata)

    merge = subparsers.add_parser("merge-metadata", help="Merge HDF5 score rows with split extxyz metadata.")
    merge.add_argument("--scores-csv", type=Path, default=DEFAULT_OUTPUT_ROOT / "scores_h5.csv")
    merge.add_argument("--metadata-csv", type=Path, default=DEFAULT_OUTPUT_ROOT / "metadata.csv")
    merge.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_ROOT / "scores_h5_with_metadata.csv")
    merge.add_argument("--summary-output", type=Path, default=DEFAULT_OUTPUT_ROOT / "metadata_merge_summary.json")
    merge.set_defaults(func=merge_score_metadata)

    select = subparsers.add_parser("select", help="Select a mixed force-MAE candidate pool.")
    select.add_argument("--scores-csv", type=Path, default=DEFAULT_OUTPUT_ROOT / "scores_h5_with_metadata.csv")
    select.add_argument("--output-manifest", type=Path, default=DEFAULT_OUTPUT_ROOT / "selected_manifest.csv")
    select.add_argument("--summary-output", type=Path, default=DEFAULT_OUTPUT_ROOT / "selection_summary.json")
    select.add_argument("--selection-size", type=int, default=None)
    select.add_argument("--current-train-size", type=int, default=None)
    select.add_argument("--target-train-size", type=int, default=30_000)
    select.add_argument("--max-add-size", type=int, default=None)
    select.add_argument("--top-size", type=int, default=None)
    select.add_argument("--mid-size", type=int, default=None)
    select.add_argument("--reserve-size", type=int, default=None)
    select.add_argument("--top-fraction", type=float, default=0.50)
    select.add_argument("--mid-fraction", type=float, default=0.30)
    select.add_argument("--reserve-fraction", type=float, default=0.20)
    select.add_argument("--mid-low-quantile", type=float, default=0.80)
    select.add_argument("--mid-high-quantile", type=float, default=0.95)
    select.add_argument("--score-column", default="force_mae")
    select.add_argument("--group-keys", default="rxn_id,config_type")
    select.add_argument(
        "--selection-strategy",
        choices=("strategy_b_top_then_mid_then_reserve", "config_type_rxn_balanced"),
        default="strategy_b_top_then_mid_then_reserve",
    )
    select.add_argument(
        "--type-fractions",
        default="reactant:0.15,product:0.15,transition_state:0.30,intermediate:0.40",
    )
    select.add_argument("--type-key", default="config_type")
    select.add_argument("--rxn-key", default="rxn_id")
    select.add_argument("--max-per-rxn-type", type=int, default=3)
    select.add_argument("--seed", type=int, default=20260701)
    select.set_defaults(func=select_candidates)

    select_compare = subparsers.add_parser("select-compare", help="Run balanced selections for multiple score columns and compare them.")
    select_compare.add_argument("--scores-csv", type=Path, required=True)
    select_compare.add_argument("--output-dir", type=Path, default=None)
    select_compare.add_argument("--output-prefix", default="selected_next")
    select_compare.add_argument("--comparison-output", type=Path, default=None)
    select_compare.add_argument("--score-columns", default="force_std_max,force_std_mean")
    select_compare.add_argument("--error-columns", default="committee_force_max_abs_error,committee_force_mae")
    select_compare.add_argument("--selection-size", type=int, default=None)
    select_compare.add_argument("--current-train-size", type=int, default=None)
    select_compare.add_argument("--target-train-size", type=int, default=30_000)
    select_compare.add_argument("--max-add-size", type=int, default=None)
    select_compare.add_argument("--top-size", type=int, default=None)
    select_compare.add_argument("--mid-size", type=int, default=None)
    select_compare.add_argument("--reserve-size", type=int, default=None)
    select_compare.add_argument("--top-fraction", type=float, default=0.50)
    select_compare.add_argument("--mid-fraction", type=float, default=0.30)
    select_compare.add_argument("--reserve-fraction", type=float, default=0.20)
    select_compare.add_argument("--mid-low-quantile", type=float, default=0.80)
    select_compare.add_argument("--mid-high-quantile", type=float, default=0.95)
    select_compare.add_argument("--group-keys", default="rxn_id,config_type")
    select_compare.add_argument(
        "--selection-strategy",
        choices=("strategy_b_top_then_mid_then_reserve", "config_type_rxn_balanced"),
        default="config_type_rxn_balanced",
    )
    select_compare.add_argument(
        "--type-fractions",
        default="reactant:0.15,product:0.15,transition_state:0.30,intermediate:0.40",
    )
    select_compare.add_argument("--type-key", default="config_type")
    select_compare.add_argument("--rxn-key", default="rxn_id")
    select_compare.add_argument("--max-per-rxn-type", type=int, default=3)
    select_compare.add_argument("--seed", type=int, default=20260701)
    select_compare.set_defaults(func=compare_score_selections)


    filter_manifest_parser = subparsers.add_parser("filter-manifest", help="Remove already selected manifest indices from a candidate manifest.")
    filter_manifest_parser.add_argument("--manifest", type=Path, required=True)
    filter_manifest_parser.add_argument("--exclude-manifest", type=Path, action="append", required=True)
    filter_manifest_parser.add_argument("--output-manifest", type=Path, required=True)
    filter_manifest_parser.add_argument("--summary-output", type=Path, required=True)
    filter_manifest_parser.set_defaults(func=filter_manifest)

    extend_h5 = subparsers.add_parser("extend-train-h5", help="Build the next round train/val HDF5 data directory from a base train H5 and selected manifest.")
    extend_h5.add_argument("--base-train-h5", type=Path, action="append", required=True)
    extend_h5.add_argument("--selected-manifest", type=Path, required=True)
    extend_h5.add_argument("--output-datadir", type=Path, required=True)
    extend_h5.add_argument("--summary-output", type=Path, required=True)
    extend_h5.add_argument("--base-val-h5", type=Path, default=None)
    extend_h5.add_argument("--head", default="Default")
    extend_h5.add_argument("--batch-size", type=int, default=256)
    extend_h5.add_argument("--overwrite", action="store_true")
    extend_h5.set_defaults(func=extend_train_h5)

    h5 = subparsers.add_parser("write-h5", help="Write selected manifest rows as sharded HDF5.")
    h5.add_argument("--configs", type=Path, default=DEFAULT_CONFIGS)
    h5.add_argument("--manifest", type=Path, default=DEFAULT_OUTPUT_ROOT / "selected_manifest.csv")
    h5.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT / "data" / "candidates")
    h5.add_argument("--summary-output", type=Path, default=DEFAULT_OUTPUT_ROOT / "h5_summary.json")
    h5.add_argument("--prefix", default="candidates")
    h5.add_argument("--head", default="Default")
    h5.add_argument("--shard-size", type=int, default=1000)
    h5.add_argument("--energy-key", default="REF_energy")
    h5.add_argument("--forces-key", default="REF_forces")
    h5.set_defaults(func=write_h5)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
