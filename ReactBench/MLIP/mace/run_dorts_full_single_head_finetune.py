#!/usr/bin/env python3
"""Run full-parameter single-head fine-tuning on the DORTS NMS split."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import Callback, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.strategies import DDPStrategy

from mace.mace_module import PotentialModule


DEFAULT_DATADIR = Path(
    "/home/workspace/rlyh/model_ini_dorts/active_learning/dorts/h5/"
    "nms_provided_test_random_val_seed20260711_mp_light_fmax60_mindist0p65"
)
DEFAULT_SOURCE_CHECKPOINT = Path(
    "/home/workspace/rlyh/model_ini_dorts/active_learning/dorts/full_finetune/"
    "estimated_e0_light_fmax60_mindist0p65_E100_F50_blr1e-4_rlr5e-4_warmup800_s50000_DDP4_ema0p99_gradlog/"
    "checkpoints/step-0030000_raw.ckpt"
)
DEFAULT_OUTPUT_DIR = Path(
    "/home/workspace/rlyh/model_ini_dorts/active_learning/dorts/full_finetune/"
    "estimated_e0_light_fmax60_mindist0p65_E100_F50_blr5e-5_rlr2p5e-4_from_step30000_add20000_DDP4_ema0p99_gradlog"
)
DEFAULT_RUN_NAME = "dorts-estimated-e0-light-E100-F50-blr5e-5-rlr2p5e-4-from-step30000-add20000-DDP4-ema0p99-gradlog"


class EMAWeightCallback(Callback):
    """Maintain EMA weights and use them for validation/test metrics."""

    def __init__(self, decay: float = 0.99, validate: bool = True) -> None:
        super().__init__()
        self.decay = float(decay)
        self.validate = bool(validate)
        self.ema = None
        self._loaded_state_dict = None
        self._stored = False

    @property
    def state_key(self) -> str:
        return f"EMAWeightCallback(decay={self.decay})"

    @staticmethod
    def _parameters(pl_module):
        return [param for param in pl_module.parameters() if param.requires_grad]

    def _ensure_ema(self, pl_module) -> None:
        if self.ema is not None:
            return
        from torch_ema import ExponentialMovingAverage

        self.ema = ExponentialMovingAverage(
            self._parameters(pl_module),
            decay=self.decay,
        )
        if self._loaded_state_dict is not None:
            self.ema.load_state_dict(self._loaded_state_dict)
            self._loaded_state_dict = None

    def on_fit_start(self, trainer, pl_module) -> None:
        self._ensure_ema(pl_module)
        if trainer.is_global_zero:
            print(f"model_ema: enabled decay={self.decay}, validate={self.validate}")

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        self._ensure_ema(pl_module)
        if self._stored:
            return
        self.ema.update(self._parameters(pl_module))

    def _apply_ema(self, pl_module, force: bool = False) -> None:
        if not self.validate and not force:
            return
        self._ensure_ema(pl_module)
        if self._stored:
            return
        params = self._parameters(pl_module)
        self.ema.store(params)
        self.ema.copy_to(params)
        self._stored = True

    def _restore(self, pl_module) -> None:
        if self.ema is None or not self._stored:
            return
        self.ema.restore(self._parameters(pl_module))
        self._stored = False

    def on_validation_start(self, trainer, pl_module) -> None:
        self._apply_ema(pl_module)

    def on_validation_end(self, trainer, pl_module) -> None:
        self._restore(pl_module)

    def on_test_start(self, trainer, pl_module) -> None:
        self._apply_ema(pl_module)

    def on_test_end(self, trainer, pl_module) -> None:
        self._restore(pl_module)

    def on_fit_end(self, trainer, pl_module) -> None:
        self._restore(pl_module)

    def state_dict(self) -> dict:
        return {
            "decay": self.decay,
            "ema": None if self.ema is None else self.ema.state_dict(),
        }

    def load_state_dict(self, state_dict: dict) -> None:
        self.decay = float(state_dict.get("decay", self.decay))
        self._loaded_state_dict = state_dict.get("ema")


class EMAExportCallback(Callback):
    """Export EMA checkpoints while raw checkpoints are handled by ModelCheckpoint."""

    def __init__(
        self,
        dirpath: Path,
        every_n_train_steps: int,
        ema_callback: EMAWeightCallback,
        best_checkpoint: ModelCheckpoint,
    ) -> None:
        super().__init__()
        self.dirpath = Path(dirpath)
        self.every_n_train_steps = int(every_n_train_steps)
        self.ema_callback = ema_callback
        self.best_checkpoint = best_checkpoint
        self._best_score = None

    @property
    def state_key(self) -> str:
        return "EMAExportCallback"

    def setup(self, trainer, pl_module, stage=None) -> None:
        self.dirpath.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _metric_to_float(value):
        if value is None:
            return None
        try:
            if hasattr(value, "detach"):
                value = value.detach().cpu().item()
            return float(value)
        except (TypeError, ValueError):
            return None

    def _save_ema_checkpoint(self, trainer, pl_module, path: Path) -> None:
        self.ema_callback._apply_ema(pl_module, force=True)
        try:
            trainer.save_checkpoint(str(path), weights_only=False)
        finally:
            self.ema_callback._restore(pl_module)
        if trainer.is_global_zero:
            print(f"saved ema checkpoint: {path}")

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        if self.every_n_train_steps <= 0:
            return
        step = int(trainer.global_step)
        if step <= 0 or step % self.every_n_train_steps != 0:
            return
        self._save_ema_checkpoint(
            trainer,
            pl_module,
            self.dirpath / f"step-{step:07d}_ema.ckpt",
        )

    def on_validation_end(self, trainer, pl_module) -> None:
        if getattr(trainer, "sanity_checking", False):
            return
        self._save_ema_checkpoint(trainer, pl_module, self.dirpath / "last_ema.ckpt")

        score = self._metric_to_float(self.best_checkpoint.best_model_score)
        if score is None or score == self._best_score:
            return
        self._best_score = score
        self._save_ema_checkpoint(trainer, pl_module, self.dirpath / "best_ema.ckpt")

    def on_fit_end(self, trainer, pl_module) -> None:
        self._save_ema_checkpoint(trainer, pl_module, self.dirpath / "last_ema.ckpt")

    def state_dict(self) -> dict:
        return {"best_score": self._best_score}

    def load_state_dict(self, state_dict: dict) -> None:
        self._best_score = state_dict.get("best_score")


def _optional_int(value: str) -> Optional[int]:
    if value.lower() in {"none", "null"}:
        return None
    return int(value)


def _normalize_val_check_interval(value):
    if isinstance(value, float) and value >= 1.0 and value.is_integer():
        return int(value)
    return value


def _resolve_resume_checkpoint(value: Optional[str], output_dir: Path) -> Optional[str]:
    if value is None or value.lower() in {"", "none", "null"}:
        return None
    if value.lower() in {"last", "auto"}:
        checkpoint_dir = output_dir / "checkpoints"
        candidates = (
            checkpoint_dir / "last_raw.ckpt",
            checkpoint_dir / "last.ckpt",
        )
        checkpoint_path = next(
            (path for path in candidates if path.exists()),
            candidates[0],
        )
    else:
        checkpoint_path = Path(value)
    if checkpoint_path.name.endswith("_ema.ckpt"):
        raise ValueError(
            "EMA checkpoints are for evaluation/export only. "
            "Resume training from a *_raw.ckpt checkpoint."
        )
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"resume checkpoint not found: {checkpoint_path}")
    return str(checkpoint_path)


def _wandb_run_id_from_run_dir(run_dir: Path) -> Optional[str]:
    name = run_dir.name
    if name.startswith("run-") and "-" in name:
        return name.rsplit("-", 1)[-1]
    return None


def _resolve_wandb_run_id(args: argparse.Namespace) -> Optional[str]:
    run_id = args.wandb_run_id
    if run_id is None or run_id.lower() in {"", "none", "null"}:
        return None
    if run_id.lower() != "auto":
        return run_id

    wandb_root = Path(args.wandb_dir) if args.wandb_dir else args.output_dir / "wandb"
    search_roots = [wandb_root / "wandb", wandb_root]
    for root in search_roots:
        latest_run = root / "latest-run"
        if latest_run.exists():
            resolved = latest_run.resolve()
            detected = _wandb_run_id_from_run_dir(resolved)
            if detected is not None:
                return detected

    candidates = []
    for root in search_roots:
        if root.exists():
            candidates.extend(
                path for path in root.glob("run-*-*") if path.is_dir()
            )
    if not candidates:
        raise FileNotFoundError(f"no previous WandB run found under {wandb_root}")
    latest = max(candidates, key=lambda path: path.stat().st_mtime)
    detected = _wandb_run_id_from_run_dir(latest)
    if detected is None:
        raise ValueError(f"could not parse WandB run id from {latest}")
    return detected


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datadir", type=Path, default=DEFAULT_DATADIR)
    parser.add_argument("--source-checkpoint-path", type=Path, default=DEFAULT_SOURCE_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--run-name", default=DEFAULT_RUN_NAME)
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--seed", type=int, default=20260711)

    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lr", type=float, default=5.0e-5)
    parser.add_argument("--backbone-lr", type=float, default=5.0e-5)
    parser.add_argument("--readout-lr", type=float, default=2.5e-4)
    parser.add_argument("--min-lr", type=float, default=2.5e-6)
    parser.add_argument("--warmup-steps", type=int, default=800)
    parser.add_argument("--max-steps", type=int, default=20000)
    parser.add_argument("--max-epochs", type=int, default=-1)
    parser.add_argument("--energy-weight", type=float, default=100.0)
    parser.add_argument("--forces-weight", type=float, default=50.0)
    parser.add_argument("--weight-decay", type=float, default=1.0e-8)
    parser.add_argument("--clip-grad", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--clip-grad-mode", choices=("fixed", "adaptive"), default="fixed")
    parser.add_argument("--clip-grad-max-norm", type=float, default=10000.0)

    parser.add_argument("--accelerator", default="gpu")
    parser.add_argument("--devices", type=int, default=4)
    parser.add_argument("--precision", default="64-true")
    parser.add_argument("--strategy-find-unused-parameters", action=argparse.BooleanOptionalAction, default=False)

    parser.add_argument("--val-check-interval", type=float, default=1000)
    parser.add_argument("--check-val-every-n-epoch", type=_optional_int, default=None)
    parser.add_argument("--limit-val-batches", type=int, default=None)
    parser.add_argument("--num-sanity-val-steps", type=int, default=0)
    parser.add_argument("--log-every-n-steps", type=int, default=20)
    parser.add_argument("--train-log-ema-beta", type=float, default=0.98)
    parser.add_argument("--ema", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ema-decay", type=float, default=0.99)
    parser.add_argument("--ema-validate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--checkpoint-every-n-steps", type=int, default=1000)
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
    if ema_callback is not None:
        callbacks.append(
            EMAExportCallback(
                dirpath=checkpoint_dir,
                every_n_train_steps=args.checkpoint_every_n_steps,
                ema_callback=ema_callback,
                best_checkpoint=best_raw_checkpoint,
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

    print("DORTS full single-head fine-tuning")
    print(f"datadir: {args.datadir}")
    print(f"source_checkpoint_path: {args.source_checkpoint_path}")
    print(f"output_dir: {args.output_dir}")
    print(f"devices: {args.devices}")
    print(f"batch_size_per_device: {args.batch_size}")
    print(f"eval_batch_size_per_device: {args.eval_batch_size}")
    print(f"num_workers_per_process: {args.num_workers}")
    print(f"pin_memory: {args.pin_memory}")
    print(f"lr: {args.lr}")
    print(f"backbone_lr: {args.backbone_lr}")
    print(f"readout_lr: {args.readout_lr}")
    print(f"min_lr: {args.min_lr}")
    print(f"warmup_steps: {args.warmup_steps}")
    print(f"max_steps: {args.max_steps}")
    print(f"energy_weight: {args.energy_weight}")
    print(f"forces_weight: {args.forces_weight}")
    print(f"clip_grad: {args.clip_grad}")
    print(f"clip_grad_mode: {args.clip_grad_mode}")
    print(f"clip_grad_max_norm: {args.clip_grad_max_norm}")
    print(f"val_check_interval: {args.val_check_interval}")
    print(f"check_val_every_n_epoch: {args.check_val_every_n_epoch}")
    resume_checkpoint = _resolve_resume_checkpoint(
        args.resume_from_checkpoint,
        args.output_dir,
    )
    wandb_run_id = _resolve_wandb_run_id(args) if args.wandb else None

    print(f"checkpoint_every_n_steps: {args.checkpoint_every_n_steps}")
    print("raw_checkpoint_backend: Lightning ModelCheckpoint")
    print("ema_checkpoint_backend: EMAExportCallback")
    print("checkpoint_names: best_raw/best_ema, last_raw/last_ema, step-xxxxxxx_raw/step-xxxxxxx_ema")
    print(f"train_log_ema_beta: {args.train_log_ema_beta}")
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
