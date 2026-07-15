#!/usr/bin/env python3
"""Train committee readout heads from a fine-tuned MACE checkpoint."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Optional, Sequence

from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import Callback, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.strategies import DDPStrategy

from mace.mace_module import PotentialModule


DEFAULT_DATADIR = Path(
    "/home/workspace/rlyh/model_ini/data/"
    "transition1x_full_dedup_sample500_seed20260701"
)
DEFAULT_SOURCE_CHECKPOINT = Path(
    "/home/workspace/rlyh/model_ini/ReactBench/ckpt/mace (1).ckpt"
)
DEFAULT_OUTPUT_DIR = Path(
    "/home/workspace/rlyh/model_ini/ReactBench/MLIP/mace/results/"
    "committee_readouts_sample500_seed20260701"
)
DEFAULT_SEED_BASE = 20260701
ROUND_SEED_STRIDE = 100
BOOTSTRAP_SEED_OFFSET = 10
GLOBAL_SEED_OFFSET = 20


class MinStepMetricEarlyStopping(Callback):
    def __init__(
        self,
        monitor: str,
        mode: str = "max",
        min_delta: float = 0.0,
        patience: int = 2,
        min_steps: int = 0,
    ) -> None:
        super().__init__()
        if mode not in {"min", "max"}:
            raise ValueError("mode must be 'min' or 'max'")
        if patience < 0:
            raise ValueError("patience must be non-negative")
        self.monitor = monitor
        self.mode = mode
        self.min_delta = float(min_delta)
        self.patience = int(patience)
        self.min_steps = int(min_steps)
        self.best_score = None
        self.wait_count = 0

    def _to_float(self, value):
        if hasattr(value, "detach"):
            value = value.detach().cpu().item()
        return float(value)

    def _improved(self, current: float) -> bool:
        if self.best_score is None:
            return True
        if self.mode == "max":
            return current > self.best_score + self.min_delta
        return current < self.best_score - self.min_delta

    def on_validation_end(self, trainer, pl_module) -> None:
        if trainer.global_step < self.min_steps:
            return
        metrics = trainer.callback_metrics
        if self.monitor not in metrics:
            return
        current = self._to_float(metrics[self.monitor])
        if not math.isfinite(current):
            return
        if self._improved(current):
            self.best_score = current
            self.wait_count = 0
            return
        self.wait_count += 1
        if self.wait_count >= self.patience:
            trainer.should_stop = True
            if trainer.is_global_zero:
                print(
                    "Stopping early on "
                    f"{self.monitor}={current:.6f}; "
                    f"best={self.best_score:.6f}; "
                    f"patience={self.patience}; "
                    f"global_step={trainer.global_step}"
                )


def _flag_was_provided(argv: Sequence[str], flag: str) -> bool:
    return any(arg == flag or arg.startswith(f"{flag}=") for arg in argv)


def _round_seed(seed_base: int, round_idx: int, offset: int = 0) -> int:
    return int(seed_base) + int(round_idx) * ROUND_SEED_STRIDE + int(offset)


def _apply_round_seed_defaults(
    args: argparse.Namespace,
    argv: Sequence[str],
    parser: argparse.ArgumentParser,
) -> argparse.Namespace:
    if args.round_idx is None:
        return args
    if args.round_idx < 0:
        parser.error("--round-idx must be non-negative")

    if not _flag_was_provided(argv, "--committee-seed"):
        args.committee_seed = _round_seed(args.seed_base, args.round_idx)
    if not _flag_was_provided(argv, "--committee-bootstrap-seed"):
        args.committee_bootstrap_seed = _round_seed(
            args.seed_base,
            args.round_idx,
            BOOTSTRAP_SEED_OFFSET,
        )
    if not _flag_was_provided(argv, "--seed"):
        args.seed = _round_seed(args.seed_base, args.round_idx, GLOBAL_SEED_OFFSET)
    return args


def _optional_int(value: str) -> Optional[int]:
    if value.lower() in {"none", "null"}:
        return None
    return int(value)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datadir", default=str(DEFAULT_DATADIR))
    parser.add_argument("--source-checkpoint-path", default=str(DEFAULT_SOURCE_CHECKPOINT))
    parser.add_argument("--resume-checkpoint", default=None)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--run-name", default="committee-readouts-sample500")
    parser.add_argument("--round-idx", type=int, default=None)
    parser.add_argument("--seed-base", type=int, default=DEFAULT_SEED_BASE)

    parser.add_argument("--committee-size", type=int, default=8)
    parser.add_argument("--committee-seed", type=int, default=20260701)
    parser.add_argument("--committee-init-std", type=float, default=None)
    parser.add_argument(
        "--committee-readout-init",
        choices=("default", "copy_original_noise"),
        default="default",
        help=(
            "Committee readout initialization. 'default' preserves the existing "
            "randomly initialized committee behavior; 'copy_original_noise' "
            "deep-copies the source readouts and adds Gaussian parameter noise."
        ),
    )
    parser.add_argument("--committee-readout-noise-std", type=float, default=1.0e-3)
    parser.add_argument("--reuse-source-committee", action="store_true",
                        help="Keep the 8 committee readouts stored in the source checkpoint.")
    parser.add_argument("--train-backbone", action="store_true")

    parser.add_argument("--committee-data-strategy", choices=("bootstrap", "partition"), default="bootstrap")
    parser.add_argument("--committee-bootstrap-sample-fraction", type=float, default=0.9)
    parser.add_argument("--committee-validation-sample-fraction", type=float, default=0.2)
    parser.add_argument("--validation-max-samples", type=int, default=None)
    parser.add_argument("--validation-subsample-seed", type=int, default=20260711)
    parser.add_argument("--committee-batch-schedule", choices=("round_robin", "shuffle"), default="round_robin")
    parser.add_argument(
        "--committee-train-drop-last",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Drop incomplete committee training global batches. By default, "
            "all routed samples are covered and the final distributed batch is padded."
        ),
    )
    parser.add_argument("--committee-bootstrap-seed", type=int, default=20260701)
    parser.add_argument("--committee-eval-batch-size", type=int, default=None)

    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--backbone-lr", type=float, default=None)
    parser.add_argument("--readout-lr", type=float, default=None)
    parser.add_argument("--energy-weight", type=float, default=1.0)
    parser.add_argument("--forces-weight", type=float, default=25.0)
    parser.add_argument("--weight-decay", type=float, default=1e-8)
    parser.add_argument(
        "--lr-schedule-type",
        choices=("none", "linear_warmup_cosine", "cos", "step"),
        default="linear_warmup_cosine",
    )
    parser.add_argument("--warmup-steps", type=int, default=300)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--clip-grad", action="store_true")
    parser.add_argument(
        "--gradient-monitor-interval",
        type=int,
        default=50,
        help=(
            "Persist total and optimizer-group gradient L2 norms every N "
            "optimizer steps; use 0 to disable. Non-finite monitored norms "
            "fail fast."
        ),
    )

    parser.add_argument("--accelerator", default="gpu")
    parser.add_argument("--devices", type=int, default=4)
    parser.add_argument("--precision", default="64-true")
    parser.add_argument("--max-steps", type=int, default=10000)
    parser.add_argument("--max-epochs", type=int, default=-1)
    parser.add_argument("--val-check-interval", type=float, default=1000)
    parser.add_argument("--check-val-every-n-epoch", type=_optional_int, default=1)
    parser.add_argument("--limit-val-batches", type=int, default=None)
    parser.add_argument("--log-every-n-steps", type=int, default=1)
    parser.add_argument("--num-sanity-val-steps", type=int, default=0)
    parser.add_argument("--checkpoint-every-n-steps", type=int, default=1000)
    parser.add_argument("--checkpoint-monitor", default="val-committee-MAE_F_meV_A")
    parser.add_argument("--checkpoint-mode", choices=("min", "max"), default="min")
    parser.add_argument("--checkpoint-every-n-epochs", type=int, default=1)
    parser.add_argument(
        "--committee-correlation-kendall",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Compute Kendall tau-b for structure-level uncertainty calibration.",
    )
    parser.add_argument(
        "--committee-correlation-early-stop",
        action="store_true",
        help="Enable early stopping based on structure-level uncertainty correlation.",
    )
    parser.add_argument(
        "--committee-correlation-monitor",
        default="val-committee-struct_force_spearman_max",
    )
    parser.add_argument("--committee-correlation-min-steps", type=int, default=2000)
    parser.add_argument("--committee-correlation-patience", type=int, default=2)
    parser.add_argument("--committee-correlation-min-delta", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=20260701)

    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", default="reactbench-mace")
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-name", default=None)
    parser.add_argument("--wandb-dir", default=None)
    parser.add_argument("--wandb-offline", action="store_true")
    parser.add_argument("--wandb-log-gradients", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--wandb-gradient-log-freq", type=int, default=100)

    parser.add_argument("--smoke", action="store_true", help="Run a 20-epoch 4-GPU smoke test.")
    parser.add_argument("--smoke-epochs", type=int, default=20)

    args = parser.parse_args(raw_argv)
    if args.committee_readout_noise_std < 0.0:
        parser.error("--committee-readout-noise-std must be non-negative")
    if (
        args.committee_readout_init == "copy_original_noise"
        and args.committee_init_std is not None
    ):
        parser.error(
            "--committee-init-std cannot be used with "
            "--committee-readout-init copy_original_noise"
        )
    args = _apply_round_seed_defaults(args, raw_argv, parser)
    if args.smoke:
        args.max_steps = -1
        args.max_epochs = args.smoke_epochs
        args.batch_size = 128
        args.committee_eval_batch_size = 16
        args.lr = 1e-4
        args.lr_schedule_type = "none"
        args.wandb = True
        args.limit_val_batches = 10
        args.val_check_interval = 1.0
    return args


def build_configs(args: argparse.Namespace):
    model_config = {
        "source_checkpoint_path": args.source_checkpoint_path,
        "map_location": "cpu",
        "committee_size": args.committee_size,
        "committee_seed": args.committee_seed,
        "committee_readout_init": args.committee_readout_init,
        "committee_readout_noise_std": args.committee_readout_noise_std,
        "committee_train_backbone": args.train_backbone,
        "reuse_source_committee": args.reuse_source_committee,
    }
    if args.committee_init_std is not None:
        model_config["committee_init_std"] = args.committee_init_std

    optimizer_config = {
        "lr": args.lr,
        "weight_decay": args.weight_decay,
    }
    if args.backbone_lr is not None:
        optimizer_config["backbone_lr"] = args.backbone_lr
    if args.readout_lr is not None:
        optimizer_config["readout_lr"] = args.readout_lr

    lr_schedule_type = None if args.lr_schedule_type == "none" else args.lr_schedule_type
    lr_schedule_config = {}
    if lr_schedule_type == "linear_warmup_cosine":
        lr_schedule_config = {
            "warmup_steps": args.warmup_steps,
            "max_steps": args.max_steps,
            "min_lr": args.min_lr,
        }

    training_config = {
        "datadir": args.datadir,
        "bz": args.batch_size,
        "clip_grad": args.clip_grad,
        "lr_schedule_type": lr_schedule_type,
        "lr_schedule_config": lr_schedule_config,
        "committee_bootstrap": True,
        "committee_size": args.committee_size,
        "committee_data_strategy": args.committee_data_strategy,
        "committee_bootstrap_sample_fraction": args.committee_bootstrap_sample_fraction,
        "committee_validation_sample_fraction": args.committee_validation_sample_fraction,
        "validation_max_samples": args.validation_max_samples,
        "validation_subsample_seed": args.validation_subsample_seed,
        "committee_batch_schedule": args.committee_batch_schedule,
        "committee_train_drop_last": args.committee_train_drop_last,
        "committee_bootstrap_seed": args.committee_bootstrap_seed,
        "energy_weight": args.energy_weight,
        "forces_weight": args.forces_weight,
        "committee_correlation_compute_kendall": args.committee_correlation_kendall,
    }
    if args.committee_eval_batch_size is not None:
        training_config["committee_eval_bz"] = args.committee_eval_batch_size
    if args.gradient_monitor_interval < 0:
        raise ValueError("--gradient-monitor-interval must be non-negative")
    training_config["gradient_monitor_interval"] = args.gradient_monitor_interval
    return model_config, optimizer_config, training_config


def normalize_val_check_interval(value):
    if isinstance(value, float) and value > 1.0 and value.is_integer():
        return int(value)
    return value


def build_logger(args: argparse.Namespace):
    output_dir = Path(args.output_dir)
    if not args.wandb:
        return CSVLogger(save_dir=str(output_dir / "logs"), name=args.run_name)

    try:
        from pytorch_lightning.loggers import WandbLogger
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "WandB logging was requested, but wandb is not installed in this "
            "environment. Install wandb or run without --wandb."
        ) from exc

    return WandbLogger(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=args.wandb_name or args.run_name,
        save_dir=str(Path(args.wandb_dir) if args.wandb_dir else output_dir / "wandb"),
        offline=args.wandb_offline,
    )


def build_trainer(args: argparse.Namespace) -> Trainer:
    output_dir = Path(args.output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    logger = build_logger(args)
    callbacks = [
        ModelCheckpoint(
            dirpath=str(checkpoint_dir),
            filename="best",
            monitor=args.checkpoint_monitor,
            mode=args.checkpoint_mode,
            every_n_epochs=args.checkpoint_every_n_epochs,
            save_on_train_epoch_end=False,
            save_last=True,
            save_top_k=1,
            enable_version_counter=False,
        ),
    ]
    if args.checkpoint_every_n_steps and args.checkpoint_every_n_steps > 0:
        callbacks.append(
            ModelCheckpoint(
                dirpath=str(checkpoint_dir),
                filename="step-{step:07d}",
                every_n_train_steps=args.checkpoint_every_n_steps,
                save_on_train_epoch_end=False,
                save_last=False,
                save_top_k=-1,
                auto_insert_metric_name=False,
                enable_version_counter=False,
            )
        )
    if args.committee_correlation_early_stop:
        callbacks.append(
            MinStepMetricEarlyStopping(
                monitor=args.committee_correlation_monitor,
                mode="max",
                min_delta=args.committee_correlation_min_delta,
                patience=args.committee_correlation_patience,
                min_steps=args.committee_correlation_min_steps,
            )
        )
    callbacks.append(LearningRateMonitor(logging_interval="step"))
    strategy = "auto"
    if args.accelerator == "gpu" and args.devices and args.devices > 1:
        strategy = DDPStrategy(find_unused_parameters=True)

    val_check_interval = normalize_val_check_interval(args.val_check_interval)
    check_val_every_n_epoch = args.check_val_every_n_epoch
    # Lightning interprets an integer val_check_interval within each epoch
    # unless check_val_every_n_epoch is None. Active-learning rounds can have
    # very few batches per epoch, so integer intervals must be global steps.
    if isinstance(val_check_interval, int):
        check_val_every_n_epoch = None

    trainer_kwargs = {
        "accelerator": args.accelerator,
        "devices": args.devices,
        "strategy": strategy,
        "max_steps": args.max_steps,
        "max_epochs": args.max_epochs,
        "precision": args.precision,
        "val_check_interval": val_check_interval,
        "check_val_every_n_epoch": check_val_every_n_epoch,
        "log_every_n_steps": args.log_every_n_steps,
        "num_sanity_val_steps": args.num_sanity_val_steps,
        "default_root_dir": str(output_dir),
        "logger": logger,
        "callbacks": callbacks,
        "use_distributed_sampler": False,
    }
    if args.limit_val_batches is not None:
        trainer_kwargs["limit_val_batches"] = args.limit_val_batches
    return Trainer(**trainer_kwargs)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    seed_everything(args.seed, workers=True)
    model_config, optimizer_config, training_config = build_configs(args)

    print("Committee readout training")
    print(f"datadir: {training_config['datadir']}")
    print(f"source_checkpoint_path: {model_config['source_checkpoint_path']}")
    print(f"committee_size: {model_config['committee_size']}")
    print(f"committee_readout_init: {model_config['committee_readout_init']}")
    print(f"committee_readout_noise_std: {model_config['committee_readout_noise_std']}")
    print(f"train_backbone: {model_config['committee_train_backbone']}")
    print(f"reuse_source_committee: {model_config['reuse_source_committee']}")
    print(f"max_steps: {args.max_steps}")
    print(f"max_epochs: {args.max_epochs}")
    print(f"check_val_every_n_epoch: {args.check_val_every_n_epoch}")
    print(f"batch_size_per_device: {args.batch_size}")
    print(f"committee_eval_batch_size: {args.committee_eval_batch_size}")
    print(f"lr: {args.lr}")
    print(f"backbone_lr: {args.backbone_lr}")
    print(f"readout_lr: {args.readout_lr}")
    print(f"energy_weight: {args.energy_weight}")
    print(f"forces_weight: {args.forces_weight}")
    print(f"lr_schedule_type: {args.lr_schedule_type}")
    print(f"warmup_steps: {args.warmup_steps}")
    print(f"min_lr: {args.min_lr}")
    print(f"gradient_monitor_interval: {args.gradient_monitor_interval}")
    print(f"devices: {args.devices}")
    print(f"wandb: {args.wandb}")
    print(f"committee_correlation_early_stop: {args.committee_correlation_early_stop}")
    print(f"committee_correlation_monitor: {args.committee_correlation_monitor}")
    print(f"output_dir: {args.output_dir}")

    module = PotentialModule(
        model_config=model_config,
        optimizer_config=optimizer_config,
        training_config=training_config,
    )
    trainer = build_trainer(args)
    if args.wandb and args.wandb_log_gradients and hasattr(trainer.logger, "watch"):
        trainer.logger.watch(
            module,
            log="gradients",
            log_freq=args.wandb_gradient_log_freq,
            log_graph=False,
        )
    trainer.fit(module, ckpt_path=args.resume_checkpoint)


if __name__ == "__main__":
    main()
