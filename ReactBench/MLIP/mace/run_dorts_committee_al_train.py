#!/usr/bin/env python3
"""Launch one DORTS AL committee training round with the fixed full-pool E0."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Sequence

DEFAULT_E0 = Path("/home/workspace/rlyh/model_ini_dorts/active_learning/dorts/e0_fit/nms_provided_test_random_val_seed20260711_mp_light_fmax60_mindist0p65/committee_estimated_e0_all_elements.ckpt")
DEFAULT_VAL = Path("/home/workspace/rlyh/model_ini_dorts/active_learning/dorts/h5/nms_provided_test_random_val_seed20260711_mp_light_fmax60_mindist0p65/val")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-dir", type=Path, required=True)
    parser.add_argument("--round-idx", type=int, required=True)
    parser.add_argument("--fixed-e0-checkpoint", type=Path, default=DEFAULT_E0)
    parser.add_argument("--fixed-val-dir", type=Path, default=DEFAULT_VAL)
    parser.add_argument("--train-script", type=Path, default=Path(__file__).with_name("train_committee_readouts.py"))
    parser.add_argument("--devices", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-steps", type=int, default=10000)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--readout-lr", type=float, default=3e-5)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--gradient-monitor-interval", type=int, default=50)
    parser.add_argument("--bootstrap-fraction", type=float, default=0.8)
    parser.add_argument("--validation-max-samples", type=int, default=2000)
    parser.add_argument("--validation-subsample-seed", type=int, default=20260711)
    parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--wandb-project", default="reactbench-mace")
    parser.add_argument("--wandb-name", default=None)
    parser.add_argument("--wandb-offline", action="store_true")
    parser.add_argument("--clip-grad", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--extra-train-arg", action="append", default=[])
    args = parser.parse_args(argv)
    metadata_path = args.round_dir / "round_metadata.json"
    selected_count = 0
    if metadata_path.is_file():
        selected_count = int(json.loads(metadata_path.read_text())["selected_count"])
    datadir = args.round_dir / "data"
    if not (datadir / "train").is_dir():
        raise FileNotFoundError(f"round train H5 directory not found: {datadir / 'train'}")
    if not args.fixed_e0_checkpoint.is_file():
        raise FileNotFoundError(f"fixed E0 checkpoint not found: {args.fixed_e0_checkpoint}")
    if not args.fixed_val_dir.is_dir():
        raise FileNotFoundError(f"fixed validation directory not found: {args.fixed_val_dir}")
    val_link = datadir / "val"
    if not val_link.exists():
        val_link.symlink_to(args.fixed_val_dir.resolve(), target_is_directory=True)
    output = args.round_dir / "train_run"
    run_name = f"dorts-al-round-{args.round_idx:03d}"
    wandb_name = args.wandb_name or run_name
    command = [sys.executable, str(args.train_script), "--datadir", str(datadir),
               "--source-checkpoint-path", str(args.fixed_e0_checkpoint), "--output-dir", str(output),
               "--run-name", run_name, "--round-idx", str(args.round_idx),
               "--committee-size", "8", "--reuse-source-committee", "--train-backbone",
               "--committee-data-strategy", "bootstrap",
               "--committee-bootstrap-sample-fraction", str(args.bootstrap_fraction),
               "--committee-validation-sample-fraction", str(args.bootstrap_fraction),
               "--validation-max-samples", str(args.validation_max_samples),
               "--validation-subsample-seed", str(args.validation_subsample_seed),
               "--batch-size", str(args.batch_size), "--committee-eval-batch-size", "16",
               "--lr", str(args.readout_lr), "--backbone-lr", str(args.backbone_lr),
               "--readout-lr", str(args.readout_lr), "--warmup-steps", str(args.warmup_steps),
               "--gradient-monitor-interval", str(args.gradient_monitor_interval),
               "--min-lr", "1e-6",
               "--energy-weight", "1", "--forces-weight", "25",
               "--weight-decay", "1e-8",
               "--max-steps", str(args.max_steps), "--max-epochs", "-1", "--val-check-interval", "1000",
               "--checkpoint-every-n-steps", "1000", "--devices", str(args.devices), "--precision", "64-true",
               "--wandb-project", args.wandb_project, "--wandb-name", wandb_name,
               "--wandb-dir", str(output / "wandb")]
    if args.clip_grad:
        command.append("--clip-grad")
    if args.wandb:
        command.append("--wandb")
    if args.wandb_offline:
        command.append("--wandb-offline")
    for extra in args.extra_train_arg:
        command.extend(shlex.split(extra))
    launch = {"command": shlex.join(command), "fixed_e0_checkpoint": str(args.fixed_e0_checkpoint.resolve()),
              "e0_refit_each_round": False, "committee_size": 8, "reuse_source_committee": True,
              "original_head_frozen": True, "train_backbone": True,
              "selected_count": selected_count, "backbone_lr": args.backbone_lr, "readout_lr": args.readout_lr,
              "warmup_steps": args.warmup_steps,
              "gradient_monitor_interval": args.gradient_monitor_interval,
              "weight_decay": 1e-8, "clip_grad": args.clip_grad,
              "wandb": args.wandb, "wandb_project": args.wandb_project,
              "wandb_name": wandb_name, "wandb_offline": args.wandb_offline,
              "train_bootstrap_fraction": args.bootstrap_fraction,
              "validation_bootstrap_fraction": args.bootstrap_fraction}
    launch["validation_max_samples"] = args.validation_max_samples
    launch["validation_subsample_seed"] = args.validation_subsample_seed
    output.mkdir(parents=True, exist_ok=True)
    (output / "launch.json").write_text(json.dumps(launch, indent=2) + "\n", encoding="utf-8")
    print(launch["command"])
    if args.dry_run:
        return 0
    return subprocess.run(command, check=True).returncode


if __name__ == "__main__":
    raise SystemExit(main())
