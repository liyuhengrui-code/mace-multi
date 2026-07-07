#!/usr/bin/env python3
"""Run final 60k committee training with noise_std=0.03 copied readouts."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Optional, Sequence


SCRIPT_DIR = Path(__file__).resolve().parent
TRAIN_SCRIPT = SCRIPT_DIR / "train_committee_readouts.py"
EXPERIMENT_ROOT = Path(
    "/home/workspace/rlyh/model_ini/active_learning/transition1x_committee_al/"
    "final_60k_noisy_copy0p03_bootstrap0p5_8heads_lr3e-5_s30000_DDP2"
)
DATADIR = Path(
    "/home/workspace/rlyh/model_ini/active_learning/transition1x_committee_al/"
    "final_60k_bootstrap_8heads_lr1e-4_s30000/data"
)
OUTPUT_DIR = EXPERIMENT_ROOT / "train_run"
SOURCE_CHECKPOINT = Path(
    "/home/workspace/rlyh/model_ini/ReactBench/ckpt/mace (1).ckpt"
)
RUN_NAME = "final-60k-noisy-copy0p03-bootstrap0p5-8heads-lr3e-5-s30000-DDP2"
SEED = 20260701


def build_command(args: argparse.Namespace) -> list[str]:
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
        "--committee-readout-init",
        "copy_original_noise",
        "--committee-readout-noise-std",
        "0.03",
        "--committee-data-strategy",
        "bootstrap",
        "--committee-bootstrap-sample-fraction",
        "0.5",
        "--committee-validation-sample-fraction",
        "0.5",
        "--committee-batch-schedule",
        "round_robin",
        "--batch-size",
        "128",
        "--committee-eval-batch-size",
        "16",
        "--lr",
        "3e-5",
        "--min-lr",
        "3e-6",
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
        "2",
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
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    command = build_command(args)
    print(shlex.join(command), flush=True)
    if args.dry_run:
        return 0
    completed = subprocess.run(command, check=True)
    return int(completed.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
