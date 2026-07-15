#!/usr/bin/env python3
"""Fine-tune the Transition1x MACE checkpoint on full DORTS NMS splits."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

import torch
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import Callback, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.strategies import DDPStrategy
from torch.optim.swa_utils import AveragedModel

from mace.mace_module import PotentialModule

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_dorts_full_single_head_finetune import (  # noqa: E402
    EMAExportCallback,
    EMAWeightCallback,
    _normalize_val_check_interval,
    _optional_int,
    _resolve_resume_checkpoint,
    _resolve_wandb_run_id,
)


DEFAULT_DATADIR = Path(
    "/home/workspace/rlyh/model_ini_dorts/active_learning/dorts/h5/"
    "nms_provided_test_random_val_seed20260711_mp"
)
DEFAULT_SOURCE_CHECKPOINT = Path(
    "/home/workspace/rlyh/model_ini/ReactBench/ckpt/mace (1).ckpt"
)
DEFAULT_OUTPUT_DIR = Path(
    "/home/workspace/rlyh/model_ini_dorts/active_learning/dorts/full_finetune/"
    "ts1x_mace1_full_dorts_E10_F10_bs128_blr1e-4_rlr5e-4_s270000_stage2s68000_swa_ema0p99_DDP8"
)
DEFAULT_RUN_NAME = "ts1x-mace1-full-dorts-E10-F10-bs128-blr1e-4-rlr5e-4-s270000-stage2s68000-swa-ema0p99-DDP8"


class StageTwoSWACallback(Callback):
    """Switch loss/lr for stage two and export SWA averaged checkpoints."""

    def __init__(
        self,
        start_epoch: Optional[int],
        start_step: Optional[int],
        energy_weight: float,
        forces_weight: float,
        stage_two_lr: Optional[float],
        checkpoint_dir: Path,
        checkpoint_every_n_epochs: int,
    ) -> None:
        super().__init__()
        self.start_epoch = None if start_epoch is None else int(start_epoch)
        self.start_step = None if start_step is None else int(start_step)
        self.energy_weight = float(energy_weight)
        self.forces_weight = float(forces_weight)
        self.stage_two_lr = None if stage_two_lr is None else float(stage_two_lr)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_every_n_epochs = int(checkpoint_every_n_epochs)
        self.swa_model: Optional[AveragedModel] = None
        self._loaded_swa_state = None
        self._active = False
        self._num_updates = 0

    @property
    def state_key(self) -> str:
        return "StageTwoSWACallback"

    def _set_stage_two_config(self, pl_module) -> None:
        pl_module.training_config["energy_weight"] = self.energy_weight
        pl_module.training_config["forces_weight"] = self.forces_weight

    def _set_stage_two_lr(self, trainer) -> None:
        if self.stage_two_lr is None:
            return
        for optimizer in trainer.optimizers:
            for group in optimizer.param_groups:
                group["lr"] = self.stage_two_lr

    def _ensure_swa_model(self, pl_module) -> None:
        if self.swa_model is not None:
            return
        try:
            self.swa_model = AveragedModel(pl_module.potential, use_buffers=True)
        except TypeError:
            self.swa_model = AveragedModel(pl_module.potential)
        if self._loaded_swa_state is not None:
            self.swa_model.load_state_dict(self._loaded_swa_state)
            self._loaded_swa_state = None

    def _activate(self, trainer, pl_module) -> None:
        if self._active:
            return
        self._ensure_swa_model(pl_module)
        self._set_stage_two_config(pl_module)
        self._set_stage_two_lr(trainer)
        self._active = True
        if trainer.is_global_zero:
            print(
                "stage_two_swa: enabled "
                f"start_epoch={self.start_epoch}, "
                f"start_step={self.start_step}, "
                f"energy_weight={self.energy_weight}, "
                f"forces_weight={self.forces_weight}, "
                f"stage_two_lr={self.stage_two_lr}"
            )

    def setup(self, trainer, pl_module, stage=None) -> None:
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def _should_activate(self, trainer) -> bool:
        if self.start_step is not None and trainer.global_step >= self.start_step:
            return True
        if self.start_epoch is not None and trainer.current_epoch >= self.start_epoch:
            return True
        return False

    def on_fit_start(self, trainer, pl_module) -> None:
        if self._should_activate(trainer):
            self._activate(trainer, pl_module)

    def on_train_epoch_start(self, trainer, pl_module) -> None:
        if self._should_activate(trainer):
            self._activate(trainer, pl_module)

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx) -> None:
        if not self._active and self._should_activate(trainer):
            self._activate(trainer, pl_module)
        if not self._active:
            return
        self._set_stage_two_config(pl_module)
        self._set_stage_two_lr(trainer)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        if not self._active:
            return
        self._ensure_swa_model(pl_module)
        assert self.swa_model is not None
        self.swa_model.update_parameters(pl_module.potential)
        self._num_updates += 1

    def _save_swa_checkpoint(self, trainer, pl_module, path: Path) -> None:
        if self.swa_model is None or self._num_updates <= 0:
            return
        raw_state = {
            key: value.detach().clone()
            for key, value in pl_module.potential.state_dict().items()
        }
        try:
            pl_module.potential.load_state_dict(
                self.swa_model.module.state_dict(),
                strict=True,
            )
            trainer.save_checkpoint(str(path), weights_only=False)
        finally:
            pl_module.potential.load_state_dict(raw_state, strict=True)
        if trainer.is_global_zero:
            print(f"saved swa checkpoint: {path}")

    def on_validation_end(self, trainer, pl_module) -> None:
        if getattr(trainer, "sanity_checking", False):
            return
        if not self._active:
            return
        self._save_swa_checkpoint(
            trainer,
            pl_module,
            self.checkpoint_dir / "last_swa.ckpt",
        )
        if (
            self.checkpoint_every_n_epochs > 0
            and (trainer.current_epoch + 1) % self.checkpoint_every_n_epochs == 0
        ):
            self._save_swa_checkpoint(
                trainer,
                pl_module,
                self.checkpoint_dir / f"epoch-{trainer.current_epoch + 1:04d}_swa.ckpt",
            )

    def on_fit_end(self, trainer, pl_module) -> None:
        if self._active:
            self._save_swa_checkpoint(
                trainer,
                pl_module,
                self.checkpoint_dir / "last_swa.ckpt",
            )

    def state_dict(self) -> dict:
        return {
            "active": self._active,
            "num_updates": self._num_updates,
            "swa_state": None if self.swa_model is None else self.swa_model.state_dict(),
        }

    def load_state_dict(self, state_dict: dict) -> None:
        self._active = bool(state_dict.get("active", self._active))
        self._num_updates = int(state_dict.get("num_updates", self._num_updates))
        self._loaded_swa_state = state_dict.get("swa_state")


def _optional_float(value: str) -> Optional[float]:
    if value.lower() in {"none", "null"}:
        return None
    return float(value)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datadir", type=Path, default=DEFAULT_DATADIR)
    parser.add_argument("--source-checkpoint-path", type=Path, default=DEFAULT_SOURCE_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--run-name", default=DEFAULT_RUN_NAME)
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--backbone-lr", type=float, default=1.0e-4)
    parser.add_argument("--readout-lr", type=float, default=5.0e-4)
    parser.add_argument("--min-lr", type=float, default=1.0e-6)
    parser.add_argument("--warmup-steps", type=int, default=3000)
    parser.add_argument("--max-steps", type=int, default=270000)
    parser.add_argument("--max-epochs", type=int, default=-1)
    parser.add_argument("--energy-weight", type=float, default=10.0)
    parser.add_argument("--forces-weight", type=float, default=10.0)
    parser.add_argument("--weight-decay", type=float, default=5.0e-7)
    parser.add_argument("--clip-grad", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--clip-grad-mode", choices=("fixed", "adaptive"), default="fixed")
    parser.add_argument("--clip-grad-max-norm", type=float, default=10.0)

    parser.add_argument("--stage-two", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--stage-two-start-epoch", type=_optional_int, default=None)
    parser.add_argument("--stage-two-start-step", type=_optional_int, default=68000)
    parser.add_argument("--stage-two-energy-weight", type=float, default=10.0)
    parser.add_argument("--stage-two-forces-weight", type=float, default=10.0)
    parser.add_argument("--stage-two-lr", type=_optional_float, default=None)

    parser.add_argument("--accelerator", default="gpu")
    parser.add_argument("--devices", type=int, default=8)
    parser.add_argument("--precision", default="64-true")
    parser.add_argument(
        "--strategy-find-unused-parameters",
        action=argparse.BooleanOptionalAction,
        default=False,
    )

    parser.add_argument("--val-check-interval", type=float, default=1.0)
    parser.add_argument("--check-val-every-n-epoch", type=_optional_int, default=2)
    parser.add_argument("--limit-val-batches", type=int, default=None)
    parser.add_argument("--num-sanity-val-steps", type=int, default=0)
    parser.add_argument("--log-every-n-steps", type=int, default=20)
    parser.add_argument("--train-log-ema-beta", type=float, default=0.98)
    parser.add_argument("--ema", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ema-decay", type=float, default=0.99)
    parser.add_argument("--ema-validate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--checkpoint-every-n-steps", type=int, default=5000)
    parser.add_argument("--checkpoint-every-n-epochs", type=int, default=0)
    parser.add_argument("--checkpoint-monitor", default="val-MAE_F_meV_A")
    parser.add_argument("--checkpoint-mode", choices=("min", "max"), default="min")

    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", default="reactbench-mace")
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-name", default=DEFAULT_RUN_NAME)
    parser.add_argument("--wandb-dir", default=None)
    parser.add_argument("--wandb-offline", action="store_true")
    parser.add_argument("--wandb-run-id", default=None)
    parser.add_argument("--wandb-resume", choices=("allow", "must", "never"), default="allow")
    parser.add_argument("--wandb-log-gradients", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--wandb-gradient-log-freq", type=int, default=200)
    return parser.parse_args(sys.argv[1:] if argv is None else argv)


def build_logger(args: argparse.Namespace):
    if not args.wandb:
        return CSVLogger(save_dir=str(args.output_dir / "logs"), name=args.run_name)

    try:
        from pytorch_lightning.loggers import WandbLogger
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "WandB logging was requested, but wandb is not installed."
        ) from exc

    wandb_run_id = _resolve_wandb_run_id(args)
    wandb_kwargs = {}
    if wandb_run_id is not None:
        wandb_kwargs["id"] = wandb_run_id
        wandb_kwargs["resume"] = args.wandb_resume

    return WandbLogger(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=args.wandb_name or args.run_name,
        save_dir=str(Path(args.wandb_dir) if args.wandb_dir else args.output_dir / "wandb"),
        offline=args.wandb_offline,
        **wandb_kwargs,
    )


def build_module(args: argparse.Namespace) -> PotentialModule:
    return PotentialModule(
        model_config={
            "source_checkpoint_path": str(args.source_checkpoint_path),
            "load_source_potential_only": True,
            "map_location": "cpu",
        },
        optimizer_config={
            "lr": args.lr,
            "backbone_lr": args.backbone_lr,
            "readout_lr": args.readout_lr,
            "weight_decay": args.weight_decay,
        },
        training_config={
            "datadir": str(args.datadir),
            "bz": args.batch_size,
            "committee_eval_bz": args.eval_batch_size,
            "clip_grad": args.clip_grad,
            "clip_grad_mode": args.clip_grad_mode,
            "clip_grad_max_norm": args.clip_grad_max_norm,
            "lr_schedule_type": "linear_warmup_cosine",
            "lr_schedule_config": {
                "warmup_steps": args.warmup_steps,
                "max_steps": args.max_steps,
                "min_lr": args.min_lr,
            },
            "committee_bootstrap": False,
            "energy_weight": args.energy_weight,
            "forces_weight": args.forces_weight,
            "num_workers": args.num_workers,
            "pin_memory": args.pin_memory,
            "persistent_workers": args.num_workers > 0,
            "train_log_ema_beta": args.train_log_ema_beta,
        },
    )


def build_trainer(args: argparse.Namespace) -> Trainer:
    checkpoint_dir = args.output_dir / "checkpoints"
    ModelCheckpoint.CHECKPOINT_NAME_LAST = "last_raw"
    best_raw_checkpoint = ModelCheckpoint(
        dirpath=str(checkpoint_dir),
        filename="best_raw",
        monitor=args.checkpoint_monitor,
        mode=args.checkpoint_mode,
        save_on_train_epoch_end=False,
        save_last=True,
        save_top_k=1,
        save_weights_only=False,
        auto_insert_metric_name=False,
        enable_version_counter=False,
    )

    callbacks = []
    ema_callback = None
    if args.ema:
        ema_callback = EMAWeightCallback(
            decay=args.ema_decay,
            validate=args.ema_validate,
        )
        callbacks.append(ema_callback)
    callbacks.append(best_raw_checkpoint)
    if args.checkpoint_every_n_steps > 0:
        callbacks.append(
            ModelCheckpoint(
                dirpath=str(checkpoint_dir),
                filename="step-{step:07d}_raw",
                every_n_train_steps=args.checkpoint_every_n_steps,
                save_on_train_epoch_end=False,
                save_last=False,
                save_top_k=-1,
                save_weights_only=False,
                auto_insert_metric_name=False,
                enable_version_counter=False,
            )
        )
    if args.checkpoint_every_n_epochs > 0:
        callbacks.append(
            ModelCheckpoint(
                dirpath=str(checkpoint_dir),
                filename="epoch-{epoch:04d}_raw",
                every_n_epochs=args.checkpoint_every_n_epochs,
                save_on_train_epoch_end=True,
                save_last=False,
                save_top_k=-1,
                save_weights_only=False,
                auto_insert_metric_name=False,
                enable_version_counter=False,
            )
        )
    if ema_callback is not None:
        callbacks.append(
            EMAExportCallback(
                dirpath=checkpoint_dir,
                every_n_train_steps=args.checkpoint_every_n_steps,
                ema_callback=ema_callback,
                best_checkpoint=best_raw_checkpoint,
            )
        )
    if args.stage_two:
        callbacks.append(
            StageTwoSWACallback(
                start_epoch=args.stage_two_start_epoch,
                start_step=args.stage_two_start_step,
                energy_weight=args.stage_two_energy_weight,
                forces_weight=args.stage_two_forces_weight,
                stage_two_lr=args.stage_two_lr,
                checkpoint_dir=checkpoint_dir,
                checkpoint_every_n_epochs=args.checkpoint_every_n_epochs,
            )
        )
    callbacks.append(LearningRateMonitor(logging_interval="step"))

    strategy = "auto"
    if args.accelerator == "gpu" and args.devices > 1:
        strategy = DDPStrategy(
            find_unused_parameters=args.strategy_find_unused_parameters
        )

    trainer_kwargs = {
        "accelerator": args.accelerator,
        "devices": args.devices,
        "strategy": strategy,
        "max_steps": args.max_steps,
        "max_epochs": args.max_epochs,
        "precision": args.precision,
        "val_check_interval": _normalize_val_check_interval(args.val_check_interval),
        "check_val_every_n_epoch": args.check_val_every_n_epoch,
        "log_every_n_steps": args.log_every_n_steps,
        "num_sanity_val_steps": args.num_sanity_val_steps,
        "default_root_dir": str(args.output_dir),
        "logger": build_logger(args),
        "callbacks": callbacks,
        "use_distributed_sampler": True,
    }
    if args.limit_val_batches is not None:
        trainer_kwargs["limit_val_batches"] = args.limit_val_batches
    return Trainer(**trainer_kwargs)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    seed_everything(args.seed, workers=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    resume_checkpoint = _resolve_resume_checkpoint(
        args.resume_from_checkpoint,
        args.output_dir,
    )
    wandb_run_id = _resolve_wandb_run_id(args) if args.wandb else None

    print("DORTS Transition1x-checkpoint fine-tuning")
    print(f"datadir: {args.datadir}")
    print(f"source_checkpoint_path: {args.source_checkpoint_path}")
    print(f"output_dir: {args.output_dir}")
    print(f"devices: {args.devices}")
    print(f"batch_size_per_device: {args.batch_size}")
    print(f"eval_batch_size_per_device: {args.eval_batch_size}")
    print(f"num_workers_per_process: {args.num_workers}")
    print(f"lr: {args.lr}")
    print(f"backbone_lr: {args.backbone_lr}")
    print(f"readout_lr: {args.readout_lr}")
    print(f"min_lr: {args.min_lr}")
    print(f"warmup_steps: {args.warmup_steps}")
    print(f"max_steps: {args.max_steps}")
    print(f"max_epochs: {args.max_epochs}")
    print(f"energy_weight: {args.energy_weight}")
    print(f"forces_weight: {args.forces_weight}")
    print(f"stage_two: {args.stage_two}")
    print(f"stage_two_start_epoch: {args.stage_two_start_epoch}")
    print(f"stage_two_start_step: {args.stage_two_start_step}")
    print(f"stage_two_energy_weight: {args.stage_two_energy_weight}")
    print(f"stage_two_forces_weight: {args.stage_two_forces_weight}")
    print(f"stage_two_lr: {args.stage_two_lr}")
    print(f"clip_grad: {args.clip_grad}")
    print(f"clip_grad_mode: {args.clip_grad_mode}")
    print(f"clip_grad_max_norm: {args.clip_grad_max_norm}")
    print(f"val_check_interval: {args.val_check_interval}")
    print(f"check_val_every_n_epoch: {args.check_val_every_n_epoch}")
    print(f"checkpoint_every_n_steps: {args.checkpoint_every_n_steps}")
    print(f"checkpoint_every_n_epochs: {args.checkpoint_every_n_epochs}")
    print("checkpoint_names: best_raw/best_ema, last_raw/last_ema, epoch-xxxx_raw/epoch-xxxx_swa")
    print(f"ema: {args.ema}")
    print(f"ema_decay: {args.ema_decay}")
    print(f"ema_validate: {args.ema_validate}")
    print(f"resume_from_checkpoint: {resume_checkpoint}")
    print(f"wandb: {args.wandb}")
    print(f"wandb_run_id: {wandb_run_id}")
    print(f"wandb_resume: {args.wandb_resume}")
    print(f"wandb_log_gradients: {args.wandb_log_gradients}")

    module = build_module(args)
    trainer = build_trainer(args)
    if args.wandb and args.wandb_log_gradients and hasattr(trainer.logger, "watch"):
        trainer.logger.watch(
            module,
            log="gradients",
            log_freq=args.wandb_gradient_log_freq,
            log_graph=False,
        )
    trainer.fit(module, ckpt_path=resume_checkpoint)


if __name__ == "__main__":
    main()
