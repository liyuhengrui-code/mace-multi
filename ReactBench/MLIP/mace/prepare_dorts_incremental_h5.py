#!/usr/bin/env python3
"""Build cumulative DORTS training H5 by hard-linking old shards and writing only new rows."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Sequence

import h5py


def manifest_keys(path: Path) -> set[str]:
    with path.open(newline="", encoding="utf-8") as handle:
        keys = {
            row.get("dorts_key") or row.get("key") or ""
            for row in csv.DictReader(handle)
        }
    if "" in keys:
        raise ValueError(f"empty key in manifest {path}")
    return keys


def h5_keys(paths: Sequence[Path]) -> set[str]:
    keys: set[str] = set()
    for path in paths:
        with h5py.File(path, "r") as handle:
            for batch in handle.values():
                for group in batch.values():
                    raw = group["dorts_key"][()]
                    key = raw.decode() if isinstance(raw, bytes) else str(raw)
                    if not key or key in keys:
                        raise ValueError(f"empty or duplicate H5 key {key}")
                    keys.add(key)
    return keys


def numbered(path: Path) -> tuple[str, int]:
    stem = path.stem
    tail = stem.rsplit("_", 1)[-1]
    return stem.rsplit("_", 1)[0], int(tail) if tail.isdigit() else -1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous-h5-dir", type=Path, required=True)
    parser.add_argument("--new-manifest", type=Path, required=True)
    parser.add_argument("--cumulative-manifest", type=Path, required=True)
    parser.add_argument("--dorts-h5", type=Path, required=True)
    parser.add_argument("--output-datadir", type=Path, required=True)
    parser.add_argument(
        "--prepare-script",
        type=Path,
        default=Path(__file__).with_name("prepare_dorts_dataset.py"),
    )
    parser.add_argument("--shard-size", type=int, default=10000)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.shard_size <= 0 or args.workers <= 0:
        raise ValueError("shard size and worker count must be positive")

    previous_files = sorted(args.previous_h5_dir.glob("*.h5"), key=numbered)
    if not previous_files:
        raise FileNotFoundError(f"no previous H5 shards in {args.previous_h5_dir}")
    previous_val_dir = args.previous_h5_dir.parent / "val"
    if not previous_val_dir.is_dir():
        raise FileNotFoundError(
            f"fixed validation directory is missing beside previous train H5: {previous_val_dir}"
        )
    if args.output_datadir.exists():
        raise FileExistsError(f"output datadir already exists: {args.output_datadir}")
    previous_keys = h5_keys(previous_files)
    new_keys = manifest_keys(args.new_manifest)
    cumulative_keys = manifest_keys(args.cumulative_manifest)
    if previous_keys & new_keys:
        raise ValueError("previous H5 and new manifest keys overlap")
    if previous_keys | new_keys != cumulative_keys:
        raise ValueError("previous H5 union new manifest does not equal cumulative manifest")

    args.output_datadir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{args.output_datadir.name}_delta_",
        dir=args.output_datadir.parent,
    ) as temporary_directory:
        delta_datadir = Path(temporary_directory) / "data"
        command = [
            sys.executable,
            str(args.prepare_script),
            "write-h5-from-manifest",
            "--dorts-h5",
            str(args.dorts_h5),
            "--manifest",
            str(args.new_manifest),
            "--output-datadir",
            str(delta_datadir),
            "--splits",
            "train_pool",
            "--shard-size",
            str(args.shard_size),
            "--workers",
            str(args.workers),
        ]
        subprocess.run(command, check=True)
        delta_files = sorted((delta_datadir / "train").glob("*.h5"), key=numbered)
        delta_keys = h5_keys(delta_files)
        if delta_keys != new_keys:
            raise ValueError("newly written H5 keys do not equal new manifest keys")

        staged_output = Path(temporary_directory) / "assembled"
        output_train = staged_output / "train"
        output_train.mkdir(parents=True, exist_ok=False)
        validation_target = previous_val_dir.resolve(strict=True)
        os.symlink(validation_target, staged_output / "val", target_is_directory=True)
        reused_bytes = 0
        all_sources = [*previous_files, *delta_files]
        for index, source in enumerate(all_sources):
            destination = output_train / f"train_{index}.h5"
            os.link(source, destination, follow_symlinks=True)
            if index < len(previous_files):
                reused_bytes += source.stat().st_size
                if source.stat().st_ino != destination.stat().st_ino:
                    raise RuntimeError(f"reused shard is not a hard link: {destination}")

        output_files = sorted(output_train.glob("*.h5"), key=numbered)
        output_keys = h5_keys(output_files)
        if output_keys != cumulative_keys:
            raise ValueError("incremental output H5 keys do not equal cumulative manifest keys")
        staged_output.replace(args.output_datadir)

    summary = {
        "status": "passed",
        "mode": "incremental_hardlink",
        "previous_h5_dir": str(args.previous_h5_dir.resolve()),
        "new_manifest": str(args.new_manifest.resolve()),
        "cumulative_manifest": str(args.cumulative_manifest.resolve()),
        "previous_count": len(previous_keys),
        "new_count": len(new_keys),
        "cumulative_count": len(cumulative_keys),
        "reused_shard_count": len(previous_files),
        "new_shard_count": len(delta_files),
        "output_shard_count": len(output_files),
        "reused_apparent_bytes": reused_bytes,
        "hardlink_reuse_verified": True,
        "validation_dir": str(validation_target),
        "validation_symlink_reused": True,
    }
    (args.output_datadir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
