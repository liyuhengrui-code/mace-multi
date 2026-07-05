#!/usr/bin/env python3
"""Build the final 60k data directory and run bootstrapped committee training."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Optional, Sequence


SCRIPT_DIR = Path(__file__).resolve().parent
TRAIN_SCRIPT = SCRIPT_DIR / "train_committee_readouts.py"
DATA_BUILDER = SCRIPT_DIR / "build_force_mae_candidate_pool.py"
EXPERIMENT_ROOT = Path(
    "/home/workspace/rlyh/model_ini/active_learning/transition1x_committee_al/"
    "final_60k_bootstrap_8heads_lr1e-4_s30000"
)
DATADIR = EXPERIMENT_ROOT / "data"
OUTPUT_DIR = EXPERIMENT_ROOT / "train_run"
DATA_SUMMARY = EXPERIMENT_ROOT / "data_build_summary.json"
SOURCE_CHECKPOINT = Path(
    "/home/workspace/rlyh/model_ini/ReactBench/ckpt/mace (1).ckpt"
)
BASE_TRAIN_H5 = Path(
    "/home/workspace/rlyh/model_ini/active_learning/transition1x_committee_al/"
    "final_30k_partition_8heads_lr1e-4_s30000/data/train/train_0.h5"
)
BASE_VAL_H5 = Path(
    "/home/workspace/rlyh/model_ini/active_learning/transition1x_committee_al/"
    "final_30k_partition_8heads_lr1e-4_s30000/data/val/val_0.h5"
)
SELECTED_MANIFEST = Path(
    "/home/workspace/rlyh/model_ini/active_learning/transition1x_committee_al/"
    "round_006_force_std_mean_v2/train_run_E1_F25_10k_DDP2/inference/"
    "step-0001000_candidate300k_minus_current_train/"
    "selected_next_30000_force_std_mean_manifest.csv"
)
RUN_NAME = "final-60k-bootstrap-8heads-lr1e-4-s30000"
SEED = 20260701


def build_data_command(args: argparse.Namespace) -> list[str]:
    command = [
        args.python,
        str(DATA_BUILDER),
        "extend-train-h5",
        "--base-train-h5",
        str(BASE_TRAIN_H5),
        "--selected-manifest",
        str(SELECTED_MANIFEST),
        "--output-datadir",
        str(DATADIR),
        "--summary-output",
        str(DATA_SUMMARY),
        "--base-val-h5",
        str(BASE_VAL_H5),
        "--head",
        "Default",
        "--batch-size",
        "256",
    ]
    if args.overwrite_data:
        command.append("--overwrite")
    return command


def build_train_command(args: argparse.Namespace) -> list[str]:
    command = [
        args.python,
        str(TRAIN_SCRIPT),
        "--datadir",
        str(DATADIR),
        "--source-checkpoint-path",
        str(SOURCE_CHECKPOINT),
        "--output-dir",
        str(OUTPUT_DIR),
        "--run-name",
        RUN_NAME,
        "--wandb-name",
        RUN_NAME,
        "--committee-size",
        "8",
        "--committee-data-strategy",
        "bootstrap",
        "--committee-bootstrap-sample-fraction",
        "0.8",
        "--committee-validation-sample-fraction",
        "0.8",
        "--committee-batch-schedule",
        "round_robin",
        "--batch-size",
        "128",
        "--committee-eval-batch-size",
        "16",
        "--lr",
        "1e-4",
        "--min-lr",
        "1e-5",
        "--warmup-steps",
        "500",
        "--max-steps",
        "30000",
        "--val-check-interval",
        "1.0",
        "--check-val-every-n-epoch",
        "16",
        "--checkpoint-every-n-steps",
        "1000",
        "--energy-weight",
        "1.0",
        "--forces-weight",
        "25.0",
        "--weight-decay",
        "1e-8",
        "--clip-grad",
        "--devices",
        "4",
        "--precision",
        "64-true",
        "--committee-seed",
        str(SEED),
        "--committee-bootstrap-seed",
        str(SEED),
        "--seed",
        str(SEED),
        "--wandb",
    ]
    if args.wandb_offline:
        command.append("--wandb-offline")
    return command


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--wandb-offline", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-data-build", action="store_true")
    parser.add_argument("--overwrite-data", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    data_command = build_data_command(args)
    train_command = build_train_command(args)

    if not args.skip_data_build:
        print(shlex.join(data_command), flush=True)
    print(shlex.join(train_command), flush=True)

    if args.dry_run:
        return 0
    if not args.skip_data_build:
        subprocess.run(data_command, check=True)
    completed = subprocess.run(train_command, check=True)
    return int(completed.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
