#!/usr/bin/env python3
"""Run the training step for the current active learning round."""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Optional, Sequence


DEFAULT_ACTIVE_LEARNING_ROOT = Path(
    "/home/workspace/rlyh/model_ini/active_learning/transition1x_committee_al"
)
DEFAULT_SOURCE_CHECKPOINT = Path(
    "/home/workspace/rlyh/model_ini/ReactBench/ckpt/mace (1).ckpt"
)
DEFAULT_TRAIN_SCRIPT = Path(__file__).with_name("train_committee_readouts.py")
ROUND_DIR_RE = re.compile(r"^round_(\d{3,})$")


def round_dir_name(round_idx: int) -> str:
    return f"round_{round_idx:03d}"


def latest_round_idx(active_learning_root: Path) -> int:
    if not active_learning_root.exists():
        raise FileNotFoundError(f"active learning root not found: {active_learning_root}")

    round_indices = []
    for path in active_learning_root.iterdir():
        if not path.is_dir():
            continue
        match = ROUND_DIR_RE.match(path.name)
        if match is not None:
            round_indices.append(int(match.group(1)))

    if not round_indices:
        raise FileNotFoundError(
            f"no round_XXX directories found in {active_learning_root}"
        )
    return max(round_indices)


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def datadir_from_h5_path(h5_path: Path) -> Path:
    return h5_path.expanduser().resolve().parent.parent


def _metadata_datadir(metadata: dict) -> Optional[Path]:
    for key in ("datadir", "train_datadir"):
        value = metadata.get(key)
        if value:
            return Path(value)

    for key in ("train_h5", "train_h5_path", "training_h5", "training_h5_path"):
        value = metadata.get(key)
        if value:
            return datadir_from_h5_path(Path(value))
    return None


def resolve_datadir(args: argparse.Namespace, round_idx: int) -> Path:
    if args.datadir is not None:
        return Path(args.datadir)

    active_learning_root = Path(args.active_learning_root)
    round_metadata_path = active_learning_root / round_dir_name(round_idx) / "metadata.json"
    if round_metadata_path.exists():
        datadir = _metadata_datadir(load_json(round_metadata_path))
        if datadir is not None:
            return datadir

    config_path = active_learning_root / "config.json"
    if config_path.exists():
        config = load_json(config_path)
        datadir = _metadata_datadir(config)
        if datadir is not None:
            return datadir
        initial_h5 = config.get("initial_train_h5")
        if initial_h5:
            return datadir_from_h5_path(Path(initial_h5))

    raise FileNotFoundError(
        "could not resolve datadir; pass --datadir or add train_h5/datadir "
        f"to {round_metadata_path}"
    )


def resolve_round_idx(args: argparse.Namespace) -> int:
    if args.round_idx is not None:
        if args.round_idx < 0:
            raise ValueError("--round-idx must be non-negative")
        return int(args.round_idx)
    return latest_round_idx(Path(args.active_learning_root))


def default_output_dir(active_learning_root: Path, round_idx: int) -> Path:
    return active_learning_root / round_dir_name(round_idx) / "train_run_E1_F25_10k"


def default_run_name(round_idx: int) -> str:
    return f"round{round_idx:03d}-E1-F25-lr1e-4-10k"


def build_train_command(args: argparse.Namespace, round_idx: int) -> list[str]:
    active_learning_root = Path(args.active_learning_root)
    output_dir = Path(args.output_dir) if args.output_dir else default_output_dir(
        active_learning_root,
        round_idx,
    )
    run_name = args.run_name or default_run_name(round_idx)
    wandb_name = args.wandb_name or run_name

    command = [
        args.python,
        str(Path(args.train_script)),
        "--datadir",
        str(resolve_datadir(args, round_idx)),
        "--source-checkpoint-path",
        str(Path(args.source_checkpoint_path)),
        "--output-dir",
        str(output_dir),
        "--run-name",
        run_name,
        "--round-idx",
        str(round_idx),
        "--committee-size",
        str(args.committee_size),
        "--committee-data-strategy",
        args.committee_data_strategy,
        "--committee-bootstrap-sample-fraction",
        str(args.committee_bootstrap_sample_fraction),
        "--committee-validation-sample-fraction",
        str(args.committee_validation_sample_fraction),
        "--committee-batch-schedule",
        args.committee_batch_schedule,
        "--batch-size",
        str(args.batch_size),
        "--committee-eval-batch-size",
        str(args.committee_eval_batch_size),
        "--lr",
        str(args.lr),
        "--energy-weight",
        str(args.energy_weight),
        "--forces-weight",
        str(args.forces_weight),
        "--lr-schedule-type",
        args.lr_schedule_type,
        "--warmup-steps",
        str(args.warmup_steps),
        "--min-lr",
        str(args.min_lr),
        "--max-steps",
        str(args.max_steps),
        "--max-epochs",
        str(args.max_epochs),
        "--val-check-interval",
        str(args.val_check_interval),
        "--check-val-every-n-epoch",
        str(args.check_val_every_n_epoch),
        "--checkpoint-every-n-steps",
        str(args.checkpoint_every_n_steps),
        "--devices",
        str(args.devices),
        "--precision",
        args.precision,
        "--wandb-project",
        args.wandb_project,
        "--wandb-name",
        wandb_name,
    ]

    if args.train_backbone:
        command.append("--train-backbone")
    if args.committee_train_drop_last:
        command.append("--committee-train-drop-last")
    if args.wandb:
        command.append("--wandb")
    if args.wandb_offline:
        command.append("--wandb-offline")
    if args.no_wandb_gradients:
        command.append("--no-wandb-log-gradients")
    if args.extra_train_arg:
        for extra_arg in args.extra_train_arg:
            command.extend(shlex.split(extra_arg))
    return command


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--active-learning-root", default=str(DEFAULT_ACTIVE_LEARNING_ROOT))
    parser.add_argument("--round-idx", type=int, default=None)
    parser.add_argument("--datadir", default=None)
    parser.add_argument("--source-checkpoint-path", default=str(DEFAULT_SOURCE_CHECKPOINT))
    parser.add_argument("--train-script", default=str(DEFAULT_TRAIN_SCRIPT))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--run-name", default=None)

    parser.add_argument("--committee-size", type=int, default=8)
    parser.add_argument(
        "--committee-data-strategy",
        choices=("bootstrap", "partition"),
        default="bootstrap",
    )
    parser.add_argument("--committee-bootstrap-sample-fraction", type=float, default=0.9)
    parser.add_argument("--committee-validation-sample-fraction", type=float, default=0.2)
    parser.add_argument(
        "--committee-batch-schedule",
        choices=("round_robin", "shuffle"),
        default="round_robin",
    )
    parser.add_argument(
        "--committee-train-drop-last",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Forward --committee-train-drop-last to the training script. "
            "The default covers all samples and pads incomplete distributed batches."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--committee-eval-batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--energy-weight", type=float, default=1.0)
    parser.add_argument("--forces-weight", type=float, default=25.0)
    parser.add_argument(
        "--lr-schedule-type",
        choices=("none", "linear_warmup_cosine", "cos", "step"),
        default="linear_warmup_cosine",
    )
    parser.add_argument("--warmup-steps", type=int, default=300)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--max-steps", type=int, default=10000)
    parser.add_argument("--max-epochs", type=int, default=-1)
    parser.add_argument("--val-check-interval", type=float, default=1.0)
    parser.add_argument("--check-val-every-n-epoch", type=int, default=125)
    parser.add_argument("--checkpoint-every-n-steps", type=int, default=1000)
    parser.add_argument("--devices", type=int, default=4)
    parser.add_argument("--precision", default="64-true")
    parser.add_argument("--train-backbone", action="store_true")

    parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--wandb-project", default="reactbench-mace")
    parser.add_argument("--wandb-name", default=None)
    parser.add_argument("--wandb-offline", action="store_true")
    parser.add_argument("--no-wandb-gradients", action="store_true")
    parser.add_argument(
        "--extra-train-arg",
        action="append",
        default=None,
        help="Additional argument string forwarded to train_committee_readouts.py.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    round_idx = resolve_round_idx(args)
    command = build_train_command(args, round_idx)

    print(f"active_learning_root: {args.active_learning_root}")
    print(f"round_idx: {round_idx}")
    print(f"command: {shlex.join(command)}")

    if args.dry_run:
        return 0
    completed = subprocess.run(command, check=True)
    return int(completed.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
