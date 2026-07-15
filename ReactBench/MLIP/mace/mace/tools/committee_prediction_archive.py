"""Streaming archive for complete committee predictions and reference labels."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import h5py
import numpy as np
import torch


def _batch_value(batch, key: str):
    if isinstance(batch, Mapping):
        return batch.get(key)
    return getattr(batch, key, None)


def _cpu(value: torch.Tensor, dtype=None) -> np.ndarray:
    array = value.detach().cpu().numpy()
    return array.astype(dtype, copy=False) if dtype is not None else array


class CommitteePredictionArchive:
    """Append complete batched predictions to an atomic, compressed HDF5 file."""

    STRUCTURE_STRINGS = (
        "dorts_key",
        "parent_id",
        "config_type",
        "formula",
        "h5_file",
        "h5_batch",
        "h5_config",
    )

    def __init__(
        self,
        path: Path,
        metadata: Sequence[Mapping[str, object]],
        atomic_numbers: Sequence[int],
        checkpoint: Path,
        data_dir: Path,
        force_dtype: str = "float32",
    ) -> None:
        self.path = Path(path)
        self.partial_path = self.path.with_suffix(self.path.suffix + ".partial")
        self.temporary_path = self.path.with_suffix(self.path.suffix + ".tmp")
        for candidate in (self.path, self.partial_path, self.temporary_path):
            if candidate.exists():
                raise FileExistsError(f"prediction archive already exists: {candidate}")
        if force_dtype not in {"float32", "float64"}:
            raise ValueError("force_dtype must be float32 or float64")
        self.force_dtype = np.dtype(force_dtype)
        self.metadata = list(metadata)
        self.atomic_numbers = np.asarray(list(atomic_numbers), dtype=np.int16)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = h5py.File(self.temporary_path, "w")
        self.handle.attrs.update({
            "format": "dorts_committee_prediction_archive_v1",
            "complete": False,
            "checkpoint": str(Path(checkpoint).resolve()),
            "data_dir": str(Path(data_dir).resolve()),
            "force_dtype": force_dtype,
            "expected_structure_count": len(self.metadata),
        })
        self.structures = self.handle.create_group("structures")
        self.atoms = self.handle.create_group("atoms")
        self.structure_count = 0
        self.atom_count = 0
        self.last_flush_structure_count = 0
        self.committee_size = None
        self.has_original_forces = None
        self._initialize_scalar_datasets()

    @staticmethod
    def _create(group, name, tail, dtype, chunk_rows, compress=True):
        kwargs = {
            "shape": (0, *tail),
            "maxshape": (None, *tail),
            "dtype": dtype,
            "chunks": (chunk_rows, *tail),
        }
        if compress:
            kwargs.update({"compression": "lzf", "shuffle": True})
        return group.create_dataset(name, **kwargs)

    def _initialize_scalar_datasets(self) -> None:
        string_dtype = h5py.string_dtype(encoding="utf-8")
        for name in self.STRUCTURE_STRINGS:
            self._create(self.structures, name, (), string_dtype, 4096, compress=False)
        for name, dtype in (
            ("structure_index", np.int64),
            ("n_atoms", np.int32),
            ("atom_start", np.int64),
        ):
            self._create(self.structures, name, (), dtype, 4096)
        for name in (
            "reference_energy",
            "original_energy",
            "committee_energy_mean",
            "committee_energy_std",
            "committee_energy_error",
            "committee_energy_abs_error",
            "committee_energy_error_per_atom",
            "committee_energy_abs_error_per_atom",
        ):
            self._create(self.structures, name, (), np.float64, 4096)

        for name, dtype in (
            ("structure_index", np.int64),
            ("atom_index", np.int32),
            ("atomic_number", np.int16),
        ):
            self._create(self.atoms, name, (), dtype, 16384)
        for name in (
            "positions",
            "reference_force",
            "committee_force_mean",
            "committee_force_component_std",
            "committee_force_error",
            "committee_force_abs_error",
        ):
            self._create(self.atoms, name, (3,), self.force_dtype, 16384)
        for name in (
            "committee_force_atom_std_mean",
            "committee_force_atom_abs_error_mean",
        ):
            self._create(self.atoms, name, (), self.force_dtype, 16384)

    @staticmethod
    def _append(dataset, values) -> None:
        if h5py.check_string_dtype(dataset.dtype) is not None:
            values = np.asarray(values, dtype=object)
        else:
            values = np.asarray(values)
        start = dataset.shape[0]
        dataset.resize(start + values.shape[0], axis=0)
        dataset[start:] = values

    def _initialize_head_datasets(self, committee_size: int, has_original_forces: bool) -> None:
        self.committee_size = int(committee_size)
        self.has_original_forces = bool(has_original_forces)
        self.handle.attrs["committee_size"] = self.committee_size
        self.handle.attrs["has_original_forces"] = self.has_original_forces
        self._create(
            self.structures,
            "committee_energy_heads",
            (self.committee_size,),
            np.float64,
            2048,
        )
        self._create(
            self.atoms,
            "committee_force_heads",
            (self.committee_size, 3),
            self.force_dtype,
            2048,
        )
        if self.has_original_forces:
            self._create(self.atoms, "original_force", (3,), self.force_dtype, 16384)

    def append_batch(self, output: Mapping, batch, start_index: int) -> None:
        committee = output.get("committee")
        if not isinstance(committee, Mapping):
            raise RuntimeError("committee output is required for prediction archive")
        energy_heads = committee.get("energy")
        force_heads = committee.get("forces")
        if energy_heads is None or force_heads is None:
            raise RuntimeError("committee energy and forces are required")
        n_heads, n_graphs = energy_heads.shape
        n_atoms = force_heads.shape[1]
        original_forces = output.get("forces")
        has_original_forces = original_forces is not None
        if self.committee_size is None:
            self._initialize_head_datasets(n_heads, has_original_forces)
        if n_heads != self.committee_size or has_original_forces != self.has_original_forces:
            raise RuntimeError("committee/original-force archive schema changed between batches")

        atom_batch = _batch_value(batch, "batch")
        node_attrs = _batch_value(batch, "node_attrs")
        positions = _batch_value(batch, "positions")
        reference_energy = _batch_value(batch, "energy")
        reference_forces = _batch_value(batch, "forces")
        if any(value is None for value in (
            atom_batch, node_attrs, positions, reference_energy, reference_forces
        )):
            raise RuntimeError("batch lacks graph, element, position, energy, or force labels")

        atom_batch_np = _cpu(atom_batch, np.int64)
        graph_counts = np.bincount(atom_batch_np, minlength=n_graphs).astype(np.int32)
        if len(graph_counts) != n_graphs or np.any(graph_counts <= 0):
            raise RuntimeError("invalid atom-to-structure mapping")
        metadata = self.metadata[start_index:start_index + n_graphs]
        if len(metadata) != n_graphs:
            raise RuntimeError("prediction archive metadata slice is incomplete")

        energy_heads_np = _cpu(energy_heads.transpose(0, 1), np.float64)
        energy_mean = energy_heads_np.mean(axis=1)
        energy_std = energy_heads_np.std(axis=1)
        reference_energy_np = _cpu(reference_energy, np.float64).reshape(-1)
        energy_error = energy_mean - reference_energy_np
        original_energy = output.get("energy")
        if original_energy is None:
            original_energy_np = np.full(n_graphs, np.nan, dtype=np.float64)
        else:
            original_energy_np = _cpu(original_energy, np.float64).reshape(-1)

        structure_indices = np.arange(
            start_index, start_index + n_graphs, dtype=np.int64
        )
        atom_starts = self.atom_count + np.concatenate((
            np.zeros(1, dtype=np.int64),
            np.cumsum(graph_counts[:-1], dtype=np.int64),
        ))
        for name in self.STRUCTURE_STRINGS:
            self._append(self.structures[name], [str(row.get(name, "")) for row in metadata])
        for name, values in (
            ("structure_index", structure_indices),
            ("n_atoms", graph_counts),
            ("atom_start", atom_starts),
            ("reference_energy", reference_energy_np),
            ("original_energy", original_energy_np),
            ("committee_energy_heads", energy_heads_np),
            ("committee_energy_mean", energy_mean),
            ("committee_energy_std", energy_std),
            ("committee_energy_error", energy_error),
            ("committee_energy_abs_error", np.abs(energy_error)),
            ("committee_energy_error_per_atom", energy_error / graph_counts),
            ("committee_energy_abs_error_per_atom", np.abs(energy_error) / graph_counts),
        ):
            self._append(self.structures[name], values)

        force_heads_np = _cpu(force_heads.permute(1, 0, 2), self.force_dtype)
        force_mean = force_heads_np.mean(axis=1, dtype=np.float64).astype(self.force_dtype)
        force_std = force_heads_np.std(axis=1, dtype=np.float64).astype(self.force_dtype)
        reference_force_np = _cpu(reference_forces, self.force_dtype)
        force_error = force_mean - reference_force_np
        atomic_number_indices = _cpu(node_attrs.argmax(dim=-1), np.int64)
        atomic_numbers = self.atomic_numbers[atomic_number_indices]
        atom_structure_indices = structure_indices[atom_batch_np]
        atom_indices = np.concatenate([
            np.arange(count, dtype=np.int32) for count in graph_counts
        ])
        for name, values in (
            ("structure_index", atom_structure_indices),
            ("atom_index", atom_indices),
            ("atomic_number", atomic_numbers),
            ("positions", _cpu(positions, self.force_dtype)),
            ("reference_force", reference_force_np),
            ("committee_force_heads", force_heads_np),
            ("committee_force_mean", force_mean),
            ("committee_force_component_std", force_std),
            ("committee_force_error", force_error),
            ("committee_force_abs_error", np.abs(force_error)),
            ("committee_force_atom_std_mean", force_std.mean(axis=1)),
            ("committee_force_atom_abs_error_mean", np.abs(force_error).mean(axis=1)),
        ):
            self._append(self.atoms[name], values)
        if self.has_original_forces:
            self._append(
                self.atoms["original_force"],
                _cpu(original_forces, self.force_dtype),
            )

        self.structure_count += n_graphs
        self.atom_count += n_atoms
        self.handle.attrs["written_structure_count"] = self.structure_count
        self.handle.attrs["written_atom_count"] = self.atom_count
        if self.structure_count - self.last_flush_structure_count >= 5000:
            self.handle.flush()
            self.last_flush_structure_count = self.structure_count

    def finalize(self) -> Path:
        if self.structure_count != len(self.metadata):
            raise RuntimeError(
                f"archive structure count {self.structure_count} != {len(self.metadata)}"
            )
        self.handle.attrs["complete"] = True
        self.handle.flush()
        self.handle.close()
        self.temporary_path.replace(self.path)
        return self.path

    def abort(self) -> Path:
        if self.handle:
            self.handle.attrs["complete"] = False
            self.handle.flush()
            self.handle.close()
        if self.temporary_path.exists():
            self.temporary_path.replace(self.partial_path)
        return self.partial_path
