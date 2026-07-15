#!/usr/bin/env python
"""Prepare DORTS HDF5 metadata and split manifests for MACE training."""

from __future__ import annotations

import argparse
import csv
import json
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Optional

import h5py
import numpy as np
from ase.data import atomic_numbers
from ase.io import iread


DEFAULT_DORTS_H5 = Path("/home/workspace/rlyh/model_ini/data/DORTS-9K.h5")
DEFAULT_TEST_XYZ = Path(
    "/home/workspace/rlyh/model_ini_dorts/data/DORTS-9K_deltaML_test.xyz"
)
DEFAULT_OUTPUT_DIR = Path(
    "/home/workspace/rlyh/model_ini_dorts/active_learning/dorts/splits/"
    "provided_test_frame_seed20260711"
)
DEFAULT_HOLDOUT_OUTPUT_DIR = Path(
    "/home/workspace/rlyh/model_ini_dorts/active_learning/dorts/splits/"
    "reaction_holdout_seed20260711"
)
DEFAULT_NMS_OUTPUT_DIR = Path(
    "/home/workspace/rlyh/model_ini_dorts/active_learning/dorts/splits/"
    "nms_provided_test_random_val_seed20260711"
)
DEFAULT_NMS_H5_DATADIR = Path(
    "/home/workspace/rlyh/model_ini_dorts/active_learning/dorts/h5/"
    "nms_provided_test_random_val_seed20260711"
)
DEFAULT_SEED = 20260711


def parse_dorts_key(name: str) -> dict[str, object]:
    if "_opt-irc_" in name:
        parent_id, rest = name.split("_opt-irc_", maxsplit=1)
    else:
        parent_id, rest = name, ""

    qnms_index: Optional[int] = None
    if "_qnms" in rest:
        config_type, qnms_text = rest.rsplit("_qnms", maxsplit=1)
        try:
            qnms_index = int(qnms_text)
        except ValueError:
            qnms_index = None
    else:
        config_type = rest

    if config_type.startswith("TS"):
        config_type = "ts"

    return {
        "parent_id": parent_id,
        "config_type": config_type,
        "qnms_index": qnms_index,
    }


def iter_test_mol_names(test_xyz: Path) -> Iterable[str]:
    for atoms in iread(str(test_xyz), index=":"):
        mol_name = atoms.info.get("mol_name")
        if mol_name is None:
            raise ValueError(f"missing mol_name in {test_xyz}")
        yield str(mol_name)


def load_test_mol_names(test_xyz: Path) -> set[str]:
    return set(iter_test_mol_names(test_xyz))


def iter_h5_rows(h5_path: Path, test_mol_names: set[str]):
    row_index = 0
    with h5py.File(h5_path, "r") as handle:
        if "IRC" not in handle or "NMS" not in handle:
            raise ValueError(f"{h5_path} must contain IRC and NMS groups")

        for subset in sorted(handle["IRC"].keys()):
            group = handle["IRC"][subset]
            for key in group.keys():
                parsed = parse_dorts_key(key)
                yield {
                    "index": row_index,
                    "source_group": f"IRC/{subset}",
                    "source_subset": subset,
                    "key": key,
                    "parent_id": parsed["parent_id"],
                    "config_type": subset,
                    "is_nms": 0,
                    "qnms_index": "",
                    "provided_test": 0,
                    "split": "pool",
                }
                row_index += 1

        for key in handle["NMS"].keys():
            parsed = parse_dorts_key(key)
            provided_test = key in test_mol_names
            yield {
                "index": row_index,
                "source_group": "NMS",
                "source_subset": "NMS",
                "key": key,
                "parent_id": parsed["parent_id"],
                "config_type": parsed["config_type"],
                "is_nms": 1,
                "qnms_index": parsed["qnms_index"] if parsed["qnms_index"] is not None else "",
                "provided_test": int(provided_test),
                "split": "test" if provided_test else "pool",
            }
            row_index += 1


def iter_h5_rows_without_test(h5_path: Path):
    yield from iter_h5_rows(h5_path, test_mol_names=set())


def iter_h5_nms_rows(h5_path: Path, test_mol_names: set[str]):
    with h5py.File(h5_path, "r") as handle:
        if "NMS" not in handle:
            raise ValueError(f"{h5_path} must contain an NMS group")
        for row_index, key in enumerate(handle["NMS"].keys()):
            parsed = parse_dorts_key(key)
            provided_test = key in test_mol_names
            yield {
                "index": row_index,
                "source_group": "NMS",
                "source_subset": "NMS",
                "key": key,
                "parent_id": parsed["parent_id"],
                "config_type": parsed["config_type"],
                "is_nms": 1,
                "qnms_index": parsed["qnms_index"] if parsed["qnms_index"] is not None else "",
                "provided_test": int(provided_test),
                "split": "test" if provided_test else "pool",
            }


def choose_validation_parents(rows: list[dict], val_parent_fraction: float, seed: int) -> set[str]:
    if val_parent_fraction <= 0.0:
        return set()
    if val_parent_fraction >= 1.0:
        raise ValueError("val_parent_fraction must be < 1.0")

    pool_parents = sorted({row["parent_id"] for row in rows if row["split"] == "pool"})
    rng = random.Random(seed)
    rng.shuffle(pool_parents)
    val_count = max(1, int(round(len(pool_parents) * val_parent_fraction)))
    return set(pool_parents[:val_count])


def apply_val_split(rows: list[dict], val_parents: set[str]) -> None:
    for row in rows:
        if row["split"] == "pool" and row["parent_id"] in val_parents:
            row["split"] = "val"
        elif row["split"] == "pool":
            row["split"] = "train_pool"


def apply_random_val_split(
    rows: list[dict],
    *,
    val_fraction: float,
    seed: int,
) -> int:
    if val_fraction <= 0.0 or val_fraction >= 1.0:
        raise ValueError("val_fraction must be in (0, 1)")
    total_count = len(rows)
    target_val_count = max(1, int(round(total_count * val_fraction)))
    pool_indices = [index for index, row in enumerate(rows) if row["split"] == "pool"]
    if target_val_count > len(pool_indices):
        raise ValueError(
            "requested validation count exceeds non-test pool size: "
            f"target_val_count={target_val_count}, pool={len(pool_indices)}"
        )
    rng = random.Random(seed)
    rng.shuffle(pool_indices)
    val_indices = set(pool_indices[:target_val_count])
    for index, row in enumerate(rows):
        if row["split"] == "pool" and index in val_indices:
            row["split"] = "val"
        elif row["split"] == "pool":
            row["split"] = "train_pool"
    return len(val_indices)


def apply_reaction_holdout_split(
    rows: list[dict],
    *,
    train_fraction: float,
    val_fraction: float,
    test_fraction: float,
    seed: int,
) -> dict[str, int]:
    total_fraction = train_fraction + val_fraction + test_fraction
    if abs(total_fraction - 1.0) > 1.0e-8:
        raise ValueError("train_fraction + val_fraction + test_fraction must equal 1")
    if min(train_fraction, val_fraction, test_fraction) <= 0.0:
        raise ValueError("split fractions must be positive")

    parents = sorted({str(row["parent_id"]) for row in rows})
    rng = random.Random(seed)
    rng.shuffle(parents)

    n_parents = len(parents)
    test_count = max(1, int(round(n_parents * test_fraction)))
    val_count = max(1, int(round(n_parents * val_fraction)))
    if test_count + val_count >= n_parents:
        raise ValueError("validation and test parent counts leave no training parents")

    test_parents = set(parents[:test_count])
    val_parents = set(parents[test_count:test_count + val_count])
    train_parents = set(parents[test_count + val_count:])

    for row in rows:
        parent_id = str(row["parent_id"])
        row["provided_test"] = 0
        if parent_id in test_parents:
            row["split"] = "test"
        elif parent_id in val_parents:
            row["split"] = "val"
        elif parent_id in train_parents:
            row["split"] = "train_pool"
        else:
            raise RuntimeError(f"parent was not assigned to a split: {parent_id}")

    return {
        "train_parent_count": len(train_parents),
        "val_parent_count": len(val_parents),
        "test_parent_count": len(test_parents),
    }


def write_manifest(path: Path, rows: list[dict]) -> None:
    fieldnames = [
        "index",
        "source_group",
        "source_subset",
        "key",
        "parent_id",
        "config_type",
        "is_nms",
        "qnms_index",
        "provided_test",
        "split",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def split_counts(rows: list[dict], key: str) -> dict[str, int]:
    return dict(sorted(Counter(str(row[key]) for row in rows).items()))


def overlap_summary(rows: list[dict]) -> dict[str, object]:
    parents_by_split: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        parents_by_split[str(row["split"])].add(str(row["parent_id"]))

    train_parents = parents_by_split.get("train_pool", set())
    val_parents = parents_by_split.get("val", set())
    test_parents = parents_by_split.get("test", set())
    return {
        "train_parent_count": len(train_parents),
        "val_parent_count": len(val_parents),
        "test_parent_count": len(test_parents),
        "test_train_parent_overlap_count": len(test_parents & train_parents),
        "test_val_parent_overlap_count": len(test_parents & val_parents),
        "val_train_parent_overlap_count": len(val_parents & train_parents),
        "test_train_parent_overlap_fraction": (
            len(test_parents & train_parents) / len(test_parents)
            if test_parents
            else None
        ),
    }


def build_summary(
    *,
    h5_path: Path,
    test_xyz: Path,
    output_manifest: Path,
    rows: list[dict],
    val_parents: set[str],
    seed: int,
    val_parent_fraction: float,
) -> dict[str, object]:
    return {
        "dorts_h5": str(h5_path),
        "test_xyz": str(test_xyz),
        "manifest": str(output_manifest),
        "seed": seed,
        "val_parent_fraction": val_parent_fraction,
        "row_count": len(rows),
        "selected_val_parent_count": len(val_parents),
        "split_counts": split_counts(rows, "split"),
        "source_group_counts": split_counts(rows, "source_group"),
        "split_source_group_counts": dict(
            sorted(
                Counter(
                    f"{row['split']}|{row['source_group']}" for row in rows
                ).items()
            )
        ),
        "split_config_type_counts": dict(
            sorted(
                Counter(
                    f"{row['split']}|{row['config_type']}" for row in rows
                ).items()
            )
        ),
        "parent_overlap": overlap_summary(rows),
        "notes": [
            "The provided deltaML xyz test split is frame-level, not reaction-parent holdout.",
            "The xyz mol_name field is used only to identify test keys; labels must come from DORTS HDF5.",
            "All non-test rows from validation parents are assigned to val; remaining pool rows are train_pool.",
        ],
    }


def split_manifest(args: argparse.Namespace) -> None:
    test_mol_names = load_test_mol_names(args.test_xyz)
    rows = list(iter_h5_rows(args.dorts_h5, test_mol_names))

    h5_nms_test_keys = {row["key"] for row in rows if row["provided_test"]}
    missing_test_names = sorted(test_mol_names - h5_nms_test_keys)
    if missing_test_names:
        raise ValueError(
            f"{len(missing_test_names)} test mol_name values were not found in HDF5 NMS; "
            f"first missing={missing_test_names[:5]}"
        )

    val_parents = choose_validation_parents(
        rows,
        val_parent_fraction=args.val_parent_fraction,
        seed=args.seed,
    )
    apply_val_split(rows, val_parents)

    manifest_path = args.output_dir / "manifest.csv"
    summary_path = args.output_dir / "summary.json"
    write_manifest(manifest_path, rows)
    summary = build_summary(
        h5_path=args.dorts_h5,
        test_xyz=args.test_xyz,
        output_manifest=manifest_path,
        rows=rows,
        val_parents=val_parents,
        seed=args.seed,
        val_parent_fraction=args.val_parent_fraction,
    )
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=True))


def nms_provided_test_manifest(args: argparse.Namespace) -> None:
    test_mol_names = load_test_mol_names(args.test_xyz)
    rows = list(iter_h5_nms_rows(args.dorts_h5, test_mol_names))

    h5_test_keys = {row["key"] for row in rows if row["provided_test"]}
    missing_test_names = sorted(test_mol_names - h5_test_keys)
    if missing_test_names:
        raise ValueError(
            f"{len(missing_test_names)} test mol_name values were not found in HDF5 NMS; "
            f"first missing={missing_test_names[:5]}"
        )

    selected_val_count = apply_random_val_split(
        rows,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )

    manifest_path = args.output_dir / "manifest.csv"
    summary_path = args.output_dir / "summary.json"
    write_manifest(manifest_path, rows)
    summary = build_summary(
        h5_path=args.dorts_h5,
        test_xyz=args.test_xyz,
        output_manifest=manifest_path,
        rows=rows,
        val_parents=set(),
        seed=args.seed,
        val_parent_fraction=args.val_fraction,
    )
    summary.update(
        {
            "split_mode": "nms_provided_test_random_val",
            "train_fraction_target": args.train_fraction,
            "val_fraction_target": args.val_fraction,
            "test_fraction_reference": len(h5_test_keys) / len(rows),
            "selected_val_count": selected_val_count,
            "notes": [
                "This split contains only HDF5/NMS conformations.",
                "The provided deltaML xyz mol_name set fixes the test split.",
                "Validation rows are randomly sampled from the remaining non-test NMS rows to match the paper's conformation-level random split as closely as possible.",
                "Labels must come from DORTS HDF5, not from the deltaML xyz file.",
            ],
        }
    )
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=True))


def reaction_holdout_manifest(args: argparse.Namespace) -> None:
    rows = list(iter_h5_rows_without_test(args.dorts_h5))
    parent_counts = apply_reaction_holdout_split(
        rows,
        train_fraction=args.train_fraction,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
    )

    manifest_path = args.output_dir / "manifest.csv"
    summary_path = args.output_dir / "summary.json"
    write_manifest(manifest_path, rows)
    summary = build_summary(
        h5_path=args.dorts_h5,
        test_xyz=Path(""),
        output_manifest=manifest_path,
        rows=rows,
        val_parents=set(),
        seed=args.seed,
        val_parent_fraction=args.val_fraction,
    )
    summary.update(
        {
            "split_mode": "reaction_holdout",
            "train_fraction": args.train_fraction,
            "val_fraction": args.val_fraction,
            "test_fraction": args.test_fraction,
            "assigned_parent_counts": parent_counts,
            "notes": [
                "This split is parent-level reaction holdout.",
                "No parent_id is shared between train_pool, val, and test.",
                "Labels must come from DORTS HDF5.",
            ],
        }
    )
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=True))


def decode_symbols(raw_symbols) -> list[str]:
    return [
        symbol.decode("utf-8") if isinstance(symbol, bytes) else str(symbol)
        for symbol in raw_symbols
    ]


def formula_from_symbols(symbols: list[str]) -> str:
    counts = Counter(symbols)
    return "".join(
        f"{symbol}{count if count > 1 else ''}"
        for symbol, count in sorted(counts.items(), key=lambda item: atomic_numbers[item[0]])
    )


def h5_string(value: object) -> np.bytes_:
    return np.bytes_("None" if value is None else str(value))


def write_mace_config(
    batch_group,
    config_index: int,
    *,
    source_group,
    manifest_row: dict[str, str],
    head: str,
) -> None:
    symbols = decode_symbols(source_group["symbols"][()])
    numbers = np.asarray([atomic_numbers[symbol] for symbol in symbols], dtype=np.int64)
    positions = np.asarray(source_group["coords"][()], dtype=np.float64)
    forces = np.asarray(source_group["forces"][()], dtype=np.float64)
    energy = np.asarray(source_group["energy"][()], dtype=np.float64)

    group = batch_group.create_group(f"config_{config_index}")
    group["atomic_numbers"] = numbers
    group["positions"] = positions
    group["energy"] = energy
    group["forces"] = forces
    group["stress"] = h5_string(None)
    group["virials"] = h5_string(None)
    group["head"] = h5_string(head)
    group["dipole"] = h5_string(None)
    group["charges"] = h5_string(None)
    group["cell"] = np.zeros((3, 3), dtype=np.float64)
    group["pbc"] = np.zeros(3, dtype=bool)
    group["weight"] = np.asarray(1.0, dtype=np.float64)
    group["energy_weight"] = np.asarray(1.0, dtype=np.float64)
    group["forces_weight"] = np.asarray(1.0, dtype=np.float64)
    group["stress_weight"] = np.asarray(0.0, dtype=np.float64)
    group["virials_weight"] = np.asarray(0.0, dtype=np.float64)
    group["config_type"] = h5_string(manifest_row["config_type"])

    group["dorts_key"] = h5_string(manifest_row["key"])
    group["parent_id"] = h5_string(manifest_row["parent_id"])
    group["source_group"] = h5_string(manifest_row["source_group"])
    group["source_subset"] = h5_string(manifest_row["source_subset"])
    group["formula"] = h5_string(formula_from_symbols(symbols))


class SplitShardWriter:
    def __init__(self, output_dir: Path, prefix: str, shard_size: int):
        self.output_dir = output_dir
        self.prefix = prefix
        self.shard_size = shard_size
        self.shard_index = -1
        self.config_index = 0
        self.file_handle = None
        self.batch_group = None
        self.count = 0
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _open_next_shard(self) -> None:
        self.close()
        self.shard_index += 1
        self.config_index = 0
        path = self.output_dir / f"{self.prefix}_{self.shard_index}.h5"
        self.file_handle = h5py.File(path, "w")
        self.batch_group = self.file_handle.create_group("config_batch_0")

    def write(self, *, source_group, manifest_row: dict[str, str], head: str) -> None:
        if self.file_handle is None or self.config_index >= self.shard_size:
            self._open_next_shard()
        write_mace_config(
            self.batch_group,
            self.config_index,
            source_group=source_group,
            manifest_row=manifest_row,
            head=head,
        )
        self.config_index += 1
        self.count += 1

    def close(self) -> None:
        if self.file_handle is not None:
            self.file_handle.close()
            self.file_handle = None
            self.batch_group = None

    @property
    def shard_count(self) -> int:
        return self.shard_index + 1 if self.count else 0


def source_group_for_row(root, row: dict[str, str]):
    if row["source_group"] == "NMS":
        return root["NMS"][row["key"]]
    return root[row["source_group"]][row["key"]]


def chunk_rows(rows: list[dict[str, str]], chunk_size: int):
    for start in range(0, len(rows), chunk_size):
        yield start // chunk_size, rows[start:start + chunk_size]


def write_h5_shard_task(task: dict[str, object]) -> dict[str, object]:
    output_dir = Path(str(task["output_dir"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    shard_index = int(task["shard_index"])
    prefix = str(task["prefix"])
    output_path = output_dir / f"{prefix}_{shard_index}.h5"
    if output_path.exists():
        raise FileExistsError(f"shard already exists: {output_path}")

    rows = task["rows"]
    with h5py.File(str(task["dorts_h5"]), "r") as source_handle, h5py.File(
        output_path, "w"
    ) as output_handle:
        batch_group = output_handle.create_group("config_batch_0")
        for config_index, row in enumerate(rows):
            source_group = source_group_for_row(source_handle, row)
            write_mace_config(
                batch_group,
                config_index,
                source_group=source_group,
                manifest_row=row,
                head=str(task["head"]),
            )

    return {
        "split": str(task["split"]),
        "path": str(output_path),
        "count": len(rows),
        "shard_index": shard_index,
    }


def write_h5_from_manifest_parallel(
    *,
    args: argparse.Namespace,
    split_to_dir: dict[str, str],
    requested_splits: set[str],
) -> dict[str, object]:
    rows_by_split: dict[str, list[dict[str, str]]] = {
        split: [] for split in requested_splits
    }
    with args.manifest.open("r", newline="", encoding="utf-8") as manifest_handle:
        reader = csv.DictReader(manifest_handle)
        for row in reader:
            split = row["split"]
            if split in rows_by_split:
                rows_by_split[split].append(dict(row))

    tasks = []
    for split, rows in rows_by_split.items():
        split_dir = split_to_dir[split]
        for shard_index, shard_rows in chunk_rows(rows, args.shard_size):
            tasks.append(
                {
                    "split": split,
                    "rows": shard_rows,
                    "shard_index": shard_index,
                    "prefix": split_dir,
                    "output_dir": str(args.output_datadir / split_dir),
                    "dorts_h5": str(args.dorts_h5),
                    "head": args.head,
                }
            )

    counts = Counter()
    shard_counts = Counter()
    completed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(write_h5_shard_task, task) for task in tasks]
        for future in as_completed(futures):
            result = future.result()
            split = str(result["split"])
            counts[split] += int(result["count"])
            shard_counts[split] += 1
            completed += 1
            print(
                json.dumps(
                    {
                        "completed_shards": completed,
                        "total_shards": len(tasks),
                        "last_split": split,
                        "last_shard_index": result["shard_index"],
                        "split_counts": dict(sorted(counts.items())),
                    },
                    ensure_ascii=True,
                ),
                flush=True,
            )

    config_counts = Counter()
    parent_counts: dict[str, set[str]] = defaultdict(set)
    source_counts = Counter()
    for split, rows in rows_by_split.items():
        for row in rows:
            config_counts[f"{split}|{row['config_type']}"] += 1
            parent_counts[split].add(row["parent_id"])
            source_counts[f"{split}|{row['source_group']}"] += 1

    return {
        "split_counts": dict(sorted(counts.items())),
        "shard_counts": {
            split: shard_counts[split] for split in sorted(requested_splits)
        },
        "split_parent_counts": {
            split: len(parent_counts[split]) for split in sorted(requested_splits)
        },
        "split_config_type_counts": dict(sorted(config_counts.items())),
        "split_source_group_counts": dict(sorted(source_counts.items())),
    }


def write_h5_from_manifest(args: argparse.Namespace) -> None:
    if args.shard_size <= 0:
        raise ValueError("shard_size must be positive")
    if args.output_datadir.exists() and any(args.output_datadir.iterdir()):
        raise FileExistsError(
            f"output datadir already exists and is not empty: {args.output_datadir}"
        )

    split_to_dir = {"train_pool": "train", "val": "val", "test": "test"}
    requested_splits = set(args.splits)
    invalid_splits = requested_splits - set(split_to_dir)
    if invalid_splits:
        raise ValueError(f"invalid splits: {sorted(invalid_splits)}")

    if args.workers > 1:
        parallel_summary = write_h5_from_manifest_parallel(
            args=args,
            split_to_dir=split_to_dir,
            requested_splits=requested_splits,
        )
        counts = Counter(parallel_summary["split_counts"])
        shard_counts = parallel_summary["shard_counts"]
        parent_counts_summary = parallel_summary["split_parent_counts"]
        config_counts_summary = parallel_summary["split_config_type_counts"]
        source_counts_summary = parallel_summary["split_source_group_counts"]
    else:
        writers = {
            split: SplitShardWriter(
                args.output_datadir / split_to_dir[split],
                split_to_dir[split],
                args.shard_size,
            )
            for split in requested_splits
        }
        counts = Counter()
        config_counts = Counter()
        parent_counts: dict[str, set[str]] = defaultdict(set)
        source_counts = Counter()

        with args.manifest.open("r", newline="", encoding="utf-8") as manifest_handle, h5py.File(
            args.dorts_h5, "r"
        ) as source_handle:
            reader = csv.DictReader(manifest_handle)
            for row_number, row in enumerate(reader, start=1):
                split = row["split"]
                if split not in requested_splits:
                    continue
                source_group = source_group_for_row(source_handle, row)
                writers[split].write(
                    source_group=source_group,
                    manifest_row=row,
                    head=args.head,
                )
                counts[split] += 1
                config_counts[f"{split}|{row['config_type']}"] += 1
                parent_counts[split].add(row["parent_id"])
                source_counts[f"{split}|{row['source_group']}"] += 1
                if args.progress_interval and sum(counts.values()) % args.progress_interval == 0:
                    print(
                        json.dumps(
                            {
                                "written": sum(counts.values()),
                                "last_manifest_row": row_number,
                                "split_counts": dict(sorted(counts.items())),
                            },
                            ensure_ascii=True,
                        ),
                        flush=True,
                    )

        for writer in writers.values():
            writer.close()
        shard_counts = {
            split: writers[split].shard_count for split in sorted(requested_splits)
        }
        parent_counts_summary = {
            split: len(parent_counts[split]) for split in sorted(requested_splits)
        }
        config_counts_summary = dict(sorted(config_counts.items()))
        source_counts_summary = dict(sorted(source_counts.items()))

    summary = {
        "dorts_h5": str(args.dorts_h5),
        "manifest": str(args.manifest),
        "output_datadir": str(args.output_datadir),
        "head": args.head,
        "shard_size": args.shard_size,
        "split_counts": dict(sorted(counts.items())),
        "split_dirs": {split: split_to_dir[split] for split in sorted(requested_splits)},
        "shard_counts": shard_counts,
        "split_parent_counts": parent_counts_summary,
        "split_config_type_counts": config_counts_summary,
        "split_source_group_counts": source_counts_summary,
        "workers": args.workers,
        "notes": [
            "train_pool rows are written to the train/ directory expected by the training scripts.",
            "The provided test xyz is used only through the manifest; labels are read from DORTS HDF5.",
            "Stress, virials, dipole, and charges are unset because this dataset provides energy and forces only.",
        ],
    }
    args.output_datadir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_datadir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=True))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    split = subparsers.add_parser(
        "split-manifest",
        help="Create a DORTS split manifest using the provided deltaML test xyz keys.",
    )
    split.add_argument("--dorts-h5", type=Path, default=DEFAULT_DORTS_H5)
    split.add_argument("--test-xyz", type=Path, default=DEFAULT_TEST_XYZ)
    split.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    split.add_argument("--val-parent-fraction", type=float, default=0.1)
    split.add_argument("--seed", type=int, default=DEFAULT_SEED)
    split.set_defaults(func=split_manifest)

    nms_split = subparsers.add_parser(
        "nms-provided-test-manifest",
        help="Create a NMS-only split using the provided deltaML test xyz keys and random validation rows.",
    )
    nms_split.add_argument("--dorts-h5", type=Path, default=DEFAULT_DORTS_H5)
    nms_split.add_argument("--test-xyz", type=Path, default=DEFAULT_TEST_XYZ)
    nms_split.add_argument("--output-dir", type=Path, default=DEFAULT_NMS_OUTPUT_DIR)
    nms_split.add_argument("--train-fraction", type=float, default=0.8)
    nms_split.add_argument("--val-fraction", type=float, default=0.1)
    nms_split.add_argument("--seed", type=int, default=DEFAULT_SEED)
    nms_split.set_defaults(func=nms_provided_test_manifest)

    holdout = subparsers.add_parser(
        "reaction-holdout-manifest",
        help="Create a parent_id-level reaction holdout split manifest.",
    )
    holdout.add_argument("--dorts-h5", type=Path, default=DEFAULT_DORTS_H5)
    holdout.add_argument("--output-dir", type=Path, default=DEFAULT_HOLDOUT_OUTPUT_DIR)
    holdout.add_argument("--train-fraction", type=float, default=0.8)
    holdout.add_argument("--val-fraction", type=float, default=0.1)
    holdout.add_argument("--test-fraction", type=float, default=0.1)
    holdout.add_argument("--seed", type=int, default=DEFAULT_SEED)
    holdout.set_defaults(func=reaction_holdout_manifest)

    h5_writer = subparsers.add_parser(
        "write-h5-from-manifest",
        help="Write MACE-compatible sharded HDF5 files from a DORTS split manifest.",
    )
    h5_writer.add_argument("--dorts-h5", type=Path, default=DEFAULT_DORTS_H5)
    h5_writer.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_NMS_OUTPUT_DIR / "manifest.csv",
    )
    h5_writer.add_argument("--output-datadir", type=Path, default=DEFAULT_NMS_H5_DATADIR)
    h5_writer.add_argument("--shard-size", type=int, default=10000)
    h5_writer.add_argument("--head", default="Default")
    h5_writer.add_argument(
        "--splits",
        nargs="+",
        default=["train_pool", "val", "test"],
        help="Manifest split names to write. train_pool is written under train/.",
    )
    h5_writer.add_argument("--progress-interval", type=int, default=50000)
    h5_writer.add_argument("--workers", type=int, default=1)
    h5_writer.set_defaults(func=write_h5_from_manifest)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
