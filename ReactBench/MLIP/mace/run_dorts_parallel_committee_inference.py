#!/usr/bin/env python3
"""Run complete DORTS committee inference concurrently on GPU file shards."""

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
DEFAULT_METADATA = Path(
    "/home/workspace/rlyh/model_ini_dorts/active_learning/dorts/committee_al/"
    "base/all_train_manifest.csv"
)


def command_text(command: Sequence[str]) -> str:
    return shlex.join([str(value) for value in command])


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected", type=int, required=True)
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--metadata-manifest", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--exclude-manifest", type=Path, action="append", default=[])
    parser.add_argument("--archive-force-dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--progress-interval", type=int, default=5000)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    gpus = [value.strip() for value in args.gpus.split(",") if value.strip()]
    if not gpus or len(set(gpus)) != len(gpus):
        raise ValueError("--gpus must contain one or more unique GPU identifiers")
    if args.expected <= 0 or args.batch_size <= 0 or args.progress_interval <= 0:
        raise ValueError("expected, batch-size, and progress-interval must be positive")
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

    output_dir = args.output_dir
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    num_shards = len(gpus)
    commands = []
    score_parts = []
    archives = []
    logs = []
    for shard_index, gpu in enumerate(gpus):
        score = output_dir / f"structure_scores_part{shard_index}.csv"
        archive = output_dir / f"predictions_part{shard_index}.h5"
        log = output_dir / f"inference_part{shard_index}.log"
        command = [
            sys.executable,
            str(SCRIPT_DIR / "score_dorts_committee_pool.py"),
            "--checkpoint", str(args.checkpoint),
            "--data-dir", str(args.data_dir),
            "--output", str(score),
            "--prediction-archive", str(archive),
            "--archive-force-dtype", args.archive_force_dtype,
            "--no-skip-original-force",
            "--metadata-manifest", str(args.metadata_manifest),
            "--batch-size", str(args.batch_size),
            "--device", "cuda",
            "--shard-index", str(shard_index),
            "--num-shards", str(num_shards),
            "--progress-interval", str(args.progress_interval),
        ]
        for manifest in args.exclude_manifest:
            command.extend(("--exclude-manifest", str(manifest)))
        commands.append((gpu, command))
        score_parts.append(score)
        archives.append(archive)
        logs.append(log)

    merged_scores = output_dir / "structure_scores.csv"
    metrics_dir = output_dir / "analysis"
    merge_command = [
        sys.executable,
        str(SCRIPT_DIR / "merge_dorts_score_parts.py"),
        "--parts", *[str(path) for path in score_parts],
        "--output", str(merged_scores),
        "--expected", str(args.expected),
    ]
    audit_command = [
        sys.executable,
        str(SCRIPT_DIR / "audit_dorts_al_artifacts.py"),
        "--output", str(output_dir / "audit_scores.json"),
        "scores", str(merged_scores),
        "--expected", str(args.expected),
    ]
    analysis_command = [
        sys.executable,
        str(SCRIPT_DIR / "analyze_dorts_prediction_archives.py"),
    ]
    for archive in archives:
        analysis_command.extend(("--archive", str(archive)))
    analysis_command.extend((
        "--output-dir", str(metrics_dir),
        "--expected", str(args.expected),
    ))

    launch = {
        "status": "dry_run" if args.dry_run else "prepared",
        "checkpoint": str(args.checkpoint.resolve()),
        "data_dir": str(args.data_dir.resolve()),
        "metadata_manifest": str(args.metadata_manifest.resolve()),
        "exclude_manifests": [str(path.resolve()) for path in args.exclude_manifest],
        "expected": args.expected,
        "gpus": gpus,
        "num_shards": num_shards,
        "batch_size": args.batch_size,
        "archive_force_dtype": args.archive_force_dtype,
        "inference_commands": [
            {"gpu": gpu, "command": command_text(command), "log": str(log)}
            for (gpu, command), log in zip(commands, logs)
        ],
        "merge_command": command_text(merge_command),
        "audit_command": command_text(audit_command),
        "analysis_command": command_text(analysis_command),
    }
    write_json(output_dir / "launch.json", launch)
    if args.dry_run:
        print(json.dumps(launch, indent=2))
        return 0

    started = time.time()
    processes = []
    handles = []
    try:
        for (gpu, command), log in zip(commands, logs):
            handle = log.open("w", encoding="utf-8")
            environment = os.environ.copy()
            environment["CUDA_VISIBLE_DEVICES"] = gpu
            process = subprocess.Popen(
                command,
                stdout=handle,
                stderr=subprocess.STDOUT,
                env=environment,
            )
            handles.append(handle)
            processes.append(process)
        launch["status"] = "running"
        launch["started_unix"] = started
        launch["pids"] = [process.pid for process in processes]
        write_json(output_dir / "launch.json", launch)

        while True:
            return_codes = [process.poll() for process in processes]
            if any(code is not None and code != 0 for code in return_codes):
                raise RuntimeError(
                    f"inference shard failure: return_codes={return_codes}"
                )
            if all(code == 0 for code in return_codes):
                break
            time.sleep(2.0)
    except BaseException:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            if process.poll() is None:
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        launch["status"] = "failed"
        launch["return_codes"] = [process.poll() for process in processes]
        launch["finished_unix"] = time.time()
        write_json(output_dir / "launch.json", launch)
        raise
    finally:
        for handle in handles:
            handle.close()

    for command in (merge_command, audit_command, analysis_command):
        subprocess.run(command, check=True)
    launch["status"] = "complete"
    launch["return_codes"] = [process.returncode for process in processes]
    launch["finished_unix"] = time.time()
    launch["elapsed_seconds"] = launch["finished_unix"] - started
    write_json(output_dir / "launch.json", launch)
    print(json.dumps({
        "status": "complete",
        "output_dir": str(output_dir),
        "structure_count": args.expected,
        "elapsed_seconds": launch["elapsed_seconds"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
