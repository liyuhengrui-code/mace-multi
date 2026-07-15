#!/usr/bin/env python3
"""Benchmark safe batch sizes for complete DORTS committee pool scoring."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence


SCRIPT_DIR = Path(__file__).resolve().parent


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def gpu_total_memory_bytes(gpu: str) -> int:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=memory.total",
            "--format=csv,noheader,nounits",
            "-i",
            gpu,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return int(float(result.stdout.strip().splitlines()[0])) * 1024 * 1024


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--metadata-manifest", type=Path, required=True)
    parser.add_argument("--exclude-manifest", type=Path, action="append", default=[])
    parser.add_argument("--batch-sizes", default="20,24,32")
    parser.add_argument("--limit", type=int, default=512)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--memory-headroom-fraction", type=float, default=0.90)
    parser.add_argument("--archive-force-dtype", choices=("float32", "float64"), default="float64")
    args = parser.parse_args(argv)

    batch_sizes = [int(value) for value in args.batch_sizes.split(",") if value.strip()]
    if not batch_sizes or len(batch_sizes) != len(set(batch_sizes)) or min(batch_sizes) <= 0:
        raise ValueError("batch sizes must be unique positive integers")
    if args.limit <= 0:
        raise ValueError("limit must be positive")
    if not 0 < args.memory_headroom_fraction < 1:
        raise ValueError("memory-headroom-fraction must be in (0, 1)")
    for path, kind in (
        (args.checkpoint, "checkpoint"),
        (args.metadata_manifest, "metadata manifest"),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{kind} not found: {path}")
    if not args.data_dir.is_dir():
        raise FileNotFoundError(f"data directory not found: {args.data_dir}")
    for path in args.exclude_manifest:
        if not path.is_file():
            raise FileNotFoundError(f"exclusion manifest not found: {path}")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    total_memory = gpu_total_memory_bytes(args.gpu)
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = args.gpu
    results = []
    for batch_size in batch_sizes:
        batch_dir = args.output_dir / f"batch_{batch_size}"
        batch_dir.mkdir()
        score_path = batch_dir / "structure_scores.csv"
        log_path = batch_dir / "benchmark.log"
        command = [
            sys.executable,
            str(SCRIPT_DIR / "score_dorts_committee_pool.py"),
            "--checkpoint", str(args.checkpoint),
            "--data-dir", str(args.data_dir),
            "--output", str(score_path),
            "--prediction-archive", str(batch_dir / "predictions.h5"),
            "--archive-force-dtype", args.archive_force_dtype,
            "--no-skip-original-force",
            "--metadata-manifest", str(args.metadata_manifest),
            "--batch-size", str(batch_size),
            "--device", "cuda",
            "--limit", str(args.limit),
            "--limit-selection", "largest-atoms",
            "--progress-interval", str(args.limit),
        ]
        for manifest in args.exclude_manifest:
            command.extend(("--exclude-manifest", str(manifest)))
        started = time.monotonic()
        with log_path.open("w", encoding="utf-8") as log:
            completed = subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=environment,
            )
        wall_seconds = time.monotonic() - started
        record = {
            "batch_size": batch_size,
            "status": "passed" if completed.returncode == 0 else "failed",
            "return_code": completed.returncode,
            "wall_seconds": wall_seconds,
            "command": shlex.join(command),
            "log": str(log_path.resolve()),
        }
        summary_path = score_path.with_suffix(".summary.json")
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            record.update({
                key: summary.get(key)
                for key in (
                    "elapsed_seconds",
                    "structures_per_second",
                    "atoms_per_second",
                    "cuda_peak_allocated_bytes",
                    "cuda_peak_reserved_bytes",
                )
            })
            peak = record.get("cuda_peak_reserved_bytes")
            record["peak_reserved_fraction"] = peak / total_memory if peak else None
        results.append(record)
        write_json(args.output_dir / "benchmark_summary.json", {
            "status": "running",
            "checkpoint": str(args.checkpoint.resolve()),
            "gpu": args.gpu,
            "gpu_total_memory_bytes": total_memory,
            "memory_headroom_fraction": args.memory_headroom_fraction,
            "limit": args.limit,
            "results": results,
        })

    safe = [
        result for result in results
        if result["status"] == "passed"
        and result.get("peak_reserved_fraction") is not None
        and result["peak_reserved_fraction"] <= args.memory_headroom_fraction
    ]
    if not safe:
        final = {
            "status": "failed",
            "reason": "no tested batch size passed with required memory headroom",
            "checkpoint": str(args.checkpoint.resolve()),
            "gpu": args.gpu,
            "gpu_total_memory_bytes": total_memory,
            "memory_headroom_fraction": args.memory_headroom_fraction,
            "limit": args.limit,
            "results": results,
        }
        write_json(args.output_dir / "benchmark_summary.json", final)
        print(json.dumps(final, indent=2))
        return 2
    recommended = max(safe, key=lambda result: result["structures_per_second"])
    final = {
        "status": "passed",
        "checkpoint": str(args.checkpoint.resolve()),
        "gpu": args.gpu,
        "gpu_total_memory_bytes": total_memory,
        "memory_headroom_fraction": args.memory_headroom_fraction,
        "limit": args.limit,
        "recommended_batch_size": recommended["batch_size"],
        "recommended_structures_per_second": recommended["structures_per_second"],
        "results": results,
    }
    write_json(args.output_dir / "benchmark_summary.json", final)
    print(json.dumps(final, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
