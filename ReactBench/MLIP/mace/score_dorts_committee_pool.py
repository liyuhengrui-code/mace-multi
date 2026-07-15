#!/usr/bin/env python3
"""Score DORTS H5 pool shards with an 8-head committee.

Run one ``--shard-index`` per GPU, then concatenate the CSV parts.  The output
keeps H5 identity metadata and defines uncertainty_score as force_std_mean.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path
from typing import Iterator, Sequence

import h5py
import torch
from torch.utils.data import ConcatDataset

from mace.data.atomic_data import get_data_loader
from mace.data.hdf5_dataset import HDF5Dataset
from mace.mace_module import PotentialModule
from mace.tools.committee_prediction_archive import CommitteePredictionArchive
from mace.tools.committee_uncertainty import score_committee_uncertainty, summarize_uncertainty_records
from mace.tools.utils import AtomicNumberTable


def _numbered(name: str) -> tuple[str, int]:
    stem = Path(name).stem
    tail = stem.rsplit("_", 1)[-1]
    return stem.rsplit("_", 1)[0], int(tail) if tail.isdigit() else -1


def selected_files(data_dir: Path, shard_index: int, num_shards: int) -> list[Path]:
    files = sorted(data_dir.glob("*.h5"), key=lambda path: _numbered(path.name))
    if not files:
        raise FileNotFoundError(f"no .h5 files in {data_dir}")
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError("shard-index must be in [0, num-shards)")
    return files[shard_index::num_shards]


def _decode(group: h5py.Group, key: str, default: str = "") -> str:
    if key not in group:
        return default
    value = group[key][()]
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    return default if value is None or str(value) == "None" else str(value)


def iter_metadata(files: Sequence[Path]) -> Iterator[dict[str, str | int]]:
    for path in files:
        with h5py.File(path, "r") as handle:
            for batch_name in sorted(handle, key=_numbered):
                batch = handle[batch_name]
                for config_name in sorted(batch, key=_numbered):
                    group = batch[config_name]
                    yield {
                        "h5_file": path.name, "h5_batch": batch_name, "h5_config": config_name,
                        "dorts_key": _decode(group, "dorts_key"),
                        "parent_id": _decode(group, "parent_id"),
                        "config_type": _decode(group, "config_type"),
                        "formula": _decode(group, "formula"),
                        "n_atoms": int(group["atomic_numbers"].shape[0]),
                    }


METADATA_FIELDS = (
    "h5_file",
    "h5_batch",
    "h5_config",
    "dorts_key",
    "parent_id",
    "config_type",
    "formula",
    "n_atoms",
)


def metadata_from_manifest(
    manifest: Path,
    files: Sequence[Path],
) -> list[dict[str, str | int]]:
    """Load immutable pool metadata without reopening every H5 configuration."""
    selected_names = [path.name for path in files]
    selected_name_set = set(selected_names)
    rows_by_file: dict[str, list[dict[str, str | int]]] = {
        name: [] for name in selected_names
    }
    with manifest.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = set(METADATA_FIELDS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(
                f"metadata manifest is missing fields: {sorted(missing)}"
            )
        for raw in reader:
            file_name = raw["h5_file"]
            if file_name not in selected_name_set:
                continue
            row = {field: raw[field] for field in METADATA_FIELDS}
            try:
                row["n_atoms"] = int(row["n_atoms"])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"invalid n_atoms for {row.get('dorts_key', '')}: "
                    f"{row.get('n_atoms')!r}"
                ) from exc
            rows_by_file[file_name].append(row)
    missing_files = [name for name, rows in rows_by_file.items() if not rows]
    if missing_files:
        raise ValueError(
            "metadata manifest has no rows for selected H5 files: "
            f"{missing_files}"
        )
    return [row for name in selected_names for row in rows_by_file[name]]


def manifest_keys(paths: Sequence[Path]) -> set[str]:
    keys: set[str] = set()
    for path in paths:
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                key = row.get("dorts_key") or row.get("key") or ""
                if not key:
                    raise ValueError(f"empty key in exclusion manifest {path}")
                keys.add(key)
    return keys


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--limit-selection",
        choices=("first", "largest-atoms"),
        default="first",
        help="Subset strategy used only when --limit is set.",
    )
    parser.add_argument("--progress-interval", type=int, default=10000)
    parser.add_argument("--exclude-manifest", type=Path, action="append", default=[])
    parser.add_argument(
        "--metadata-manifest",
        type=Path,
        help=(
            "Authoritative H5 metadata CSV, such as base/all_train_manifest.csv. "
            "Avoids rescanning every H5 group at the start of each pool inference."
        ),
    )
    parser.add_argument("--prediction-archive", type=Path)
    parser.add_argument(
        "--archive-force-dtype",
        choices=("float32", "float64"),
        default="float32",
    )
    parser.add_argument(
        "--skip-original-force",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip the original head force derivative; committee forces are still computed.",
    )
    args = parser.parse_args(argv)

    files = selected_files(args.data_dir, args.shard_index, args.num_shards)
    module = PotentialModule.load_from_checkpoint(str(args.checkpoint), map_location=args.device)
    model = module.potential.to(torch.device(args.device)).eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    z_table = AtomicNumberTable([int(z) for z in model.atomic_numbers.tolist()])
    datasets = [HDF5Dataset(str(path), r_max=float(model.r_max), z_table=z_table, heads=None, head=None)
                for path in files]
    dataset = ConcatDataset(datasets)
    metadata = (
        metadata_from_manifest(args.metadata_manifest, files)
        if args.metadata_manifest is not None
        else list(iter_metadata(files))
    )
    if len(metadata) != len(dataset):
        raise RuntimeError("H5 metadata and dataset structure counts differ")
    if any(not row["dorts_key"] for row in metadata):
        raise ValueError("pool H5 is missing dorts_key metadata")
    if len({row["dorts_key"] for row in metadata}) != len(metadata):
        raise ValueError("duplicate dorts_key values in H5 metadata")
    excluded_keys = manifest_keys(args.exclude_manifest)
    keep_indices = [index for index, row in enumerate(metadata) if row["dorts_key"] not in excluded_keys]
    matched_excluded = len(metadata) - len(keep_indices)
    if excluded_keys:
        dataset = torch.utils.data.Subset(dataset, keep_indices)
        metadata = [metadata[index] for index in keep_indices]
    if args.limit is not None:
        limit = min(args.limit, len(dataset))
        if args.limit_selection == "largest-atoms":
            limited_indices = sorted(
                range(len(metadata)),
                key=lambda index: (int(metadata[index]["n_atoms"]), -index),
                reverse=True,
            )[:limit]
        else:
            limited_indices = list(range(limit))
        dataset = torch.utils.data.Subset(dataset, limited_indices)
        metadata = [metadata[index] for index in limited_indices]
    loader = get_data_loader(dataset, batch_size=args.batch_size, shuffle=False, drop_last=False)
    if args.progress_interval <= 0:
        raise ValueError("progress-interval must be positive")
    total = len(dataset)
    total_atoms = sum(int(row["n_atoms"]) for row in metadata)
    inference_device = torch.device(args.device)
    if inference_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(inference_device)
    started = time.monotonic()
    last_report = 0
    progress_path = args.output.with_suffix(".progress.json")

    def write_progress(processed: int) -> None:
        nonlocal last_report
        if processed < total and processed - last_report < args.progress_interval:
            return
        elapsed = time.monotonic() - started
        rate = processed / elapsed if elapsed > 0 else 0.0
        progress = {
            "status": "complete" if processed == total else "running",
            "processed": processed,
            "total": total,
            "fraction": processed / total if total else 1.0,
            "elapsed_seconds": elapsed,
            "structures_per_second": rate,
            "eta_seconds": (total - processed) / rate if rate > 0 else None,
            "shard_index": args.shard_index,
            "num_shards": args.num_shards,
        }
        progress_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = progress_path.with_suffix(progress_path.suffix + ".tmp")
        temporary.write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
        temporary.replace(progress_path)
        print(json.dumps(progress), flush=True)
        last_report = processed

    archive = None
    if args.prediction_archive is not None:
        archive = CommitteePredictionArchive(
            path=args.prediction_archive,
            metadata=metadata,
            atomic_numbers=[int(z) for z in model.atomic_numbers.tolist()],
            checkpoint=args.checkpoint,
            data_dir=args.data_dir,
            force_dtype=args.archive_force_dtype,
        )
    try:
        scores = score_committee_uncertainty(
            model,
            loader,
            device=inference_device,
            progress_callback=write_progress,
            forward_kwargs={"compute_original_force": not args.skip_original_force},
            batch_callback=archive.append_batch if archive is not None else None,
        )
    except BaseException:
        if archive is not None:
            archive.abort()
        raise
    else:
        if archive is not None:
            archive.finalize()
    if inference_device.type == "cuda":
        torch.cuda.synchronize(inference_device)
    elapsed_seconds = time.monotonic() - started
    structures_per_second = total / elapsed_seconds if elapsed_seconds else 0.0
    atoms_per_second = total_atoms / elapsed_seconds if elapsed_seconds else 0.0
    cuda_peak_allocated_bytes = (
        int(torch.cuda.max_memory_allocated(inference_device))
        if inference_device.type == "cuda"
        else None
    )
    cuda_peak_reserved_bytes = (
        int(torch.cuda.max_memory_reserved(inference_device))
        if inference_device.type == "cuda"
        else None
    )
    if len(metadata) != len(scores):
        raise RuntimeError("H5 metadata and scored structure counts differ")
    rows = []
    for meta, score in zip(metadata, scores):
        row = {**meta, **score}
        row["uncertainty_score"] = row["force_std_mean"]
        rows.append(row)
    if any(not row["dorts_key"] for row in rows):
        raise ValueError("pool H5 is missing dorts_key metadata")
    if len({row["dorts_key"] for row in rows}) != len(rows):
        raise ValueError("duplicate dorts_key values in scored shards")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
        if rows:
            writer.writeheader(); writer.writerows(rows)
    summary = summarize_uncertainty_records(rows, score_key="force_std_mean")
    summary.update({"checkpoint": str(args.checkpoint.resolve()), "data_dir": str(args.data_dir.resolve()),
                    "files": [path.name for path in files], "shard_index": args.shard_index,
                    "num_shards": args.num_shards, "primary_score": "force_std_mean",
                    "batch_size": args.batch_size, "total_atoms": total_atoms,
                    "limit": args.limit, "limit_selection": args.limit_selection,
                    "elapsed_seconds": elapsed_seconds,
                    "structures_per_second": structures_per_second,
                    "atoms_per_second": atoms_per_second,
                    "cuda_peak_allocated_bytes": cuda_peak_allocated_bytes,
                    "cuda_peak_reserved_bytes": cuda_peak_reserved_bytes,
                    "skip_original_force": args.skip_original_force,
                    "prediction_archive": (
                        str(args.prediction_archive.resolve())
                        if args.prediction_archive is not None else None
                    ),
                    "archive_force_dtype": (
                        args.archive_force_dtype
                        if args.prediction_archive is not None else None
                    ),
                    "metadata_manifest": (
                        str(args.metadata_manifest.resolve())
                        if args.metadata_manifest is not None else None
                    ),
                    "exclude_manifests": [str(path.resolve()) for path in args.exclude_manifest],
                    "excluded_key_count_global": len(excluded_keys),
                    "matched_excluded_count_shard": matched_excluded,
                    "config_type_counts": dict(sorted(Counter(str(row["config_type"]) for row in rows).items()))})
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "count": len(rows), "primary_score": "force_std_mean"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
