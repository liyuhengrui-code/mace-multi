from typing import Dict, Optional, Sequence

from pathlib import Path
import math
import re
import torch
import torch.distributed as dist
from torch import nn

from torch.utils.data import DataLoader, RandomSampler, BatchSampler
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, LambdaLR, StepLR
from pytorch_lightning import LightningModule
from torchmetrics import MeanAbsoluteError, MeanAbsolutePercentageError, CosineSimilarity

from mace import data
from mace.tools.utils import AtomicNumberTable
from mace.data.atomic_data import get_data_loader
from mace.tools.committee_bootstrap import (
    CommitteeBootstrapDataset,
    create_committee_bootstrap_loader,
    get_batch_committee_head_idx,
)
from mace.tools.committee_loss import (
    committee_head_energy_forces_loss,
    resolve_committee_head_position,
)
from mace.tools.committee_uncertainty import (
    committee_uncertainty_from_output,
    committee_uncertainty_info,
    has_committee_outputs,
)
from mace.calculators import mace_off
from mace.utils import pretty_print
import mace.utils as utils_diff


class DistributedEvalSampler(torch.utils.data.Sampler):
    """Shard evaluation indices across ranks without padding duplicates."""

    def __init__(self, dataset, rank: int, world_size: int):
        self.dataset = dataset
        self.rank = int(rank)
        self.world_size = int(world_size)

    def __iter__(self):
        return iter(range(self.rank, len(self.dataset), self.world_size))

    def __len__(self):
        return max(0, (len(self.dataset) - self.rank + self.world_size - 1) // self.world_size)


LR_SCHEDULER = {
    "cos": CosineAnnealingWarmRestarts,
    "step": StepLR,
}
LINEAR_WARMUP_COSINE = "linear_warmup_cosine"


def _linear_warmup_cosine_lambda(
    step: int,
    base_lr: float,
    warmup_steps: int,
    max_steps: int,
    min_lr: float,
) -> float:
    if warmup_steps <= 0:
        raise ValueError("warmup_steps must be positive")
    if max_steps <= warmup_steps:
        raise ValueError("max_steps must be greater than warmup_steps")
    if base_lr <= 0:
        raise ValueError("base learning rate must be positive")
    if min_lr < 0 or min_lr > base_lr:
        raise ValueError("min_lr must be in the interval [0, base_lr]")

    if step < warmup_steps:
        return float(step + 1) / float(warmup_steps)

    progress = min(
        1.0,
        float(step - warmup_steps) / float(max_steps - warmup_steps),
    )
    min_factor = min_lr / base_lr
    cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_factor + (1.0 - min_factor) * cosine_factor


def _build_linear_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_config: Dict,
) -> LambdaLR:
    warmup_steps = int(scheduler_config["warmup_steps"])
    max_steps = int(scheduler_config["max_steps"])
    min_lr = float(scheduler_config["min_lr"])

    lr_lambdas = []
    for group in optimizer.param_groups:
        base_lr = float(group["lr"])
        lr_lambdas.append(
            lambda step, base_lr=base_lr: _linear_warmup_cosine_lambda(
                step=step,
                base_lr=base_lr,
                warmup_steps=warmup_steps,
                max_steps=max_steps,
                min_lr=min_lr,
            )
        )
    return LambdaLR(optimizer, lr_lambda=lr_lambdas)


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    training_config: Dict,
):
    schedule_type = training_config.get("lr_schedule_type")
    if schedule_type is None:
        return None

    scheduler_config = training_config.get("lr_schedule_config", {})
    if schedule_type == LINEAR_WARMUP_COSINE:
        scheduler = _build_linear_warmup_cosine_scheduler(optimizer, scheduler_config)
        return {
            "scheduler": scheduler,
            "interval": "step",
            "frequency": 1,
        }

    scheduler_func = LR_SCHEDULER[schedule_type]
    scheduler = scheduler_func(optimizer=optimizer, **scheduler_config)
    return {
        "scheduler": scheduler,
        "interval": training_config.get("lr_schedule_interval", "epoch"),
        "frequency": 1,
    }


class PotentialModule(LightningModule):
    def __init__(
        self,
        model_config: Dict,
        optimizer_config: Dict,
        training_config: Dict,
    ) -> None:
        super().__init__()
        
        self.potential = self._init_potential(model_config)
        
        # ---MACE-OFF Specific Configurations---
        self.mace_off_atom_reference = {
            35: -70045.28385080204, 6: -1030.5671648271828, 17: -12522.649269035726, 9: -2715.318528602957, 1: -13.571964772646918, 53: -8102.524593409054, 7: -1486.3750255780376, 8: -2043.933693071156, 15: -9287.407133426237, 16: -10834.4844708122
        } 
        self.r_max = 5.
        self.z_table = AtomicNumberTable(sorted(list(self.mace_off_atom_reference.keys())))
        
        self.model_config = model_config
        self.optimizer_config = optimizer_config
        self.training_config = training_config

        self.clip_grad = training_config["clip_grad"]
        self.clip_grad_mode = training_config.get("clip_grad_mode", "adaptive")
        self.clip_grad_max_norm = float(
            training_config.get("clip_grad_max_norm", 10000.0)
        )
        if self.clip_grad and self.clip_grad_mode == "adaptive":
            self.gradnorm_queue = utils_diff.Queue()
            self.gradnorm_queue.add(
                float(training_config.get("clip_grad_adaptive_initial_norm", 3000.0))
            )
        self.save_hyperparameters()

        self.loss_fn = nn.MSELoss()
        self.MAEEval = MeanAbsoluteError()
        self.MAPEEval = MeanAbsolutePercentageError()
        self.cosineEval = CosineSimilarity(reduction="mean")


    def _init_potential(self, model_config: Dict) -> torch.nn.Module:
        if "source_checkpoint_path" in model_config:
            if model_config.get("load_source_potential_only", False):
                return self._init_source_potential(model_config)
            return self._init_committee_potential(model_config)

        potential = mace_off(model=model_config["pretrained"]).models[0]
        for parameter in potential.parameters():
            parameter.requires_grad = True
        return potential

    def _init_source_potential(self, model_config: Dict) -> torch.nn.Module:
        from mace.tools.committee_init import load_source_potential, unfreeze_module

        potential = load_source_potential(
            model_config["source_checkpoint_path"],
            map_location=model_config.get("map_location", "cpu"),
        )
        unfreeze_module(potential)
        potential.train()
        return potential

    def _init_committee_potential(self, model_config: Dict) -> torch.nn.Module:
        committee_size = model_config.get("committee_size")
        if committee_size is None:
            raise ValueError(
                "committee_size must be set when source_checkpoint_path is used"
            )

        from mace.tools.committee_init import (
            attach_committee_readouts,
            load_source_potential,
            unfreeze_backbone_for_committee,
        )

        potential = load_source_potential(
            model_config["source_checkpoint_path"],
            map_location=model_config.get("map_location", "cpu"),
        )
        if model_config.get("reuse_source_committee", False):
            from mace.tools.committee_init import freeze_module, unfreeze_module

            committee_readouts = getattr(potential, "committee_readouts", None)
            if not isinstance(committee_readouts, torch.nn.ModuleList):
                raise ValueError("source checkpoint does not contain committee_readouts")
            if len(committee_readouts) != int(committee_size):
                raise ValueError(
                    "source committee size does not match requested committee_size: "
                    f"{len(committee_readouts)} != {committee_size}"
                )
            freeze_module(potential)
            unfreeze_module(committee_readouts)
        else:
            attach_committee_readouts(
                potential,
                committee_size=int(committee_size),
                seed=model_config.get("committee_seed"),
                init_std=model_config.get("committee_init_std"),
                init_strategy=model_config.get("committee_readout_init", "default"),
                noise_std=model_config.get("committee_readout_noise_std", 1.0e-3),
            )
        if model_config.get("committee_train_backbone", False):
            unfreeze_backbone_for_committee(potential)
        return potential

    def configure_optimizers(self):
        optimizer_config = dict(self.optimizer_config)
        backbone_lr = optimizer_config.pop("backbone_lr", None)
        readout_lr = optimizer_config.pop("readout_lr", None)
        if backbone_lr is not None or readout_lr is not None:
            base_lr = float(optimizer_config.pop("lr"))
            readout_modules = []
            for module_name in ("readouts", "committee_readouts"):
                module = getattr(self.potential, module_name, None)
                if isinstance(module, torch.nn.Module):
                    readout_modules.append(module)
            readout_ids = {
                id(parameter)
                for module in readout_modules
                for parameter in module.parameters()
            }
            readout_parameters = [
                parameter for parameter in self.potential.parameters()
                if parameter.requires_grad and id(parameter) in readout_ids
            ]
            backbone_parameters = [
                parameter for parameter in self.potential.parameters()
                if parameter.requires_grad and id(parameter) not in readout_ids
            ]
            parameter_groups = []
            if backbone_parameters:
                parameter_groups.append({
                    "params": backbone_parameters,
                    "lr": float(backbone_lr if backbone_lr is not None else base_lr),
                    "name": "backbone",
                })
            if readout_parameters:
                parameter_groups.append({
                    "params": readout_parameters,
                    "lr": float(readout_lr if readout_lr is not None else base_lr),
                    "name": "readouts",
                })
            optimizer = torch.optim.AdamW(parameter_groups, **optimizer_config)
        else:
            optimizer = torch.optim.AdamW(
                (p for p in self.potential.parameters() if p.requires_grad),
                **optimizer_config
            )
        scheduler_config = build_lr_scheduler(optimizer, self.training_config)
        if scheduler_config is None:
            return optimizer
        return {
            "optimizer": optimizer,
            "lr_scheduler": scheduler_config,
        }

    def setup(self, stage: Optional[str] = None):
        if stage == "fit":
            self.train_dataset = data.dataset_from_sharded_hdf5(
                self.training_config["datadir"] + "/train/", 
                r_max=self.r_max, 
                z_table=self.z_table,
                heads=None, 
                head=None
            )
            self.val_dataset = data.dataset_from_sharded_hdf5(
                self.training_config["datadir"] + "/val/", 
                r_max=self.r_max, 
                z_table=self.z_table,
                heads=None, 
                head=None
            )
            validation_max_samples = self.training_config.get(
                "validation_max_samples"
            )
            if validation_max_samples is not None:
                validation_max_samples = int(validation_max_samples)
                if validation_max_samples <= 0:
                    raise ValueError("validation_max_samples must be positive")
                if validation_max_samples < len(self.val_dataset):
                    validation_seed = int(
                        self.training_config.get("validation_subsample_seed", 0)
                    )
                    generator = torch.Generator().manual_seed(validation_seed)
                    indices = torch.randperm(
                        len(self.val_dataset), generator=generator
                    )[:validation_max_samples].tolist()
                    self.val_dataset = torch.utils.data.Subset(
                        self.val_dataset, indices
                    )
                    print(
                        "validation dataset deterministically subsampled: "
                        f"count={validation_max_samples}, seed={validation_seed}"
                    )
            self.val_head_dataset = None
            print("# of training data: ", len(self.train_dataset))
            print("# of validation data: ", len(self.val_dataset))
            if self.training_config.get("committee_bootstrap", False):
                committee_size = self.training_config.get("committee_size")
                if committee_size is None:
                    committee_readouts = getattr(
                        self.potential,
                        "committee_readouts",
                        None,
                    )
                    if committee_readouts is None:
                        raise ValueError(
                            "committee_size must be set when committee_bootstrap "
                            "is enabled for a model without committee_readouts"
                        )
                    committee_size = len(committee_readouts)
                self.train_dataset = CommitteeBootstrapDataset(
                    self.train_dataset,
                    committee_size=committee_size,
                    samples_per_head=self.training_config.get(
                        "committee_bootstrap_samples_per_head"
                    ),
                    sample_fraction=self.training_config.get(
                        "committee_bootstrap_sample_fraction",
                        0.9,
                    ),
                    strategy=self.training_config.get(
                        "committee_data_strategy",
                        "bootstrap",
                    ),
                    seed=self.training_config.get("committee_bootstrap_seed", 0),
                )
                self.val_head_dataset = CommitteeBootstrapDataset(
                    self.val_dataset,
                    committee_size=committee_size,
                    samples_per_head=self.training_config.get(
                        "committee_validation_samples_per_head"
                    ),
                    sample_fraction=self.training_config.get(
                        "committee_validation_sample_fraction",
                        self.training_config.get(
                            "committee_bootstrap_sample_fraction",
                            0.9,
                        ),
                    ),
                    strategy=self.training_config.get(
                        "committee_data_strategy",
                        "bootstrap",
                    ),
                    seed=self.training_config.get("committee_bootstrap_seed", 0),
                )
                print(
                    "# of committee bootstrap training data: ",
                    len(self.train_dataset),
                )
                print(
                    "# of committee validation head data: ",
                    len(self.val_head_dataset),
                )
            self._print_fit_dataloader_summary()
        elif stage == "test":
            self.test_dataset = data.dataset_from_sharded_hdf5(
                self.training_config["datadir"] + "/test/", 
                r_max=self.r_max, 
                z_table=self.z_table,
                heads=None, 
                head=None
            )
        else:
            raise NotImplementedError

    def _print_fit_dataloader_summary(self):
        trainer = self._attached_trainer()
        if trainer is not None and not trainer.is_global_zero:
            return
        batch_size = int(self.training_config["bz"])
        world_size = max(1, int(self._trainer_world_size()))
        global_batch_size = batch_size * world_size
        train_drop_last = not isinstance(
            self.train_dataset, CommitteeBootstrapDataset
        ) or self.training_config.get("committee_train_drop_last", False)
        if train_drop_last:
            approx_train_steps = len(self.train_dataset) // global_batch_size
        else:
            approx_train_steps = math.ceil(len(self.train_dataset) / global_batch_size)
        val_batch_size = int(
            self.training_config.get(
                "committee_eval_bz",
                self.training_config["bz"] * 3,
            )
        )
        approx_val_steps = math.ceil(len(self.val_dataset) / (val_batch_size * world_size))
        print(
            "train dataloader: "
            f"batch_size_per_device={batch_size}, "
            f"global_batch_size={global_batch_size}, "
            f"num_workers_per_process={self.training_config.get('num_workers', 0)}, "
            f"pin_memory={self.training_config.get('pin_memory', False)}, "
            f"drop_last={train_drop_last}, "
            f"approx_steps_per_epoch={approx_train_steps}"
        )
        print(
            "val dataloader: "
            f"batch_size_per_device={val_batch_size}, "
            f"global_batch_size={val_batch_size * world_size}, "
            "drop_last=False, "
            f"approx_steps_per_validation={approx_val_steps}"
        )

    def train_dataloader(self) -> DataLoader:
        if isinstance(self.train_dataset, CommitteeBootstrapDataset):
            return create_committee_bootstrap_loader(
                self.train_dataset,
                batch_size=self.training_config["bz"],
                drop_last=self.training_config.get(
                    "committee_train_drop_last",
                    False,
                ),
                shuffle_batches=self.training_config.get(
                    "committee_bootstrap_shuffle_batches",
                    True,
                ),
                batch_schedule=self.training_config.get(
                    "committee_batch_schedule",
                    "round_robin",
                ),
                seed=self.training_config.get("committee_bootstrap_seed", 0),
                distributed=self._trainer_world_size() > 1,
            )
        return get_data_loader(
            self.train_dataset, 
            batch_size=self.training_config["bz"], 
            shuffle=True, 
            drop_last=True,
            num_workers=self.training_config.get("num_workers", 0),
            pin_memory=self.training_config.get("pin_memory", False),
            persistent_workers=self.training_config.get("persistent_workers", False),
        )

    def val_dataloader(self) -> DataLoader:
        distributed = self._trainer_world_size() > 1
        committee_sampler = None
        if distributed:
            rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
            committee_sampler = DistributedEvalSampler(
                self.val_dataset, rank=rank, world_size=self._trainer_world_size()
            )
        committee_loader = get_data_loader(
            self.val_dataset,
            batch_size=self.training_config.get(
                "committee_eval_bz",
                self.training_config["bz"] * 3,
            ),
            shuffle=False,
            drop_last=False,
            num_workers=self.training_config.get("num_workers", 0),
            pin_memory=self.training_config.get("pin_memory", False),
            persistent_workers=self.training_config.get("persistent_workers", False),
            sampler=committee_sampler,
        )
        val_head_dataset = getattr(self, "val_head_dataset", None)
        if val_head_dataset is None:
            return committee_loader
        head_loader = create_committee_bootstrap_loader(
            val_head_dataset,
            batch_size=self.training_config["bz"],
            drop_last=False,
            shuffle_batches=False,
            batch_schedule=self.training_config.get(
                "committee_batch_schedule",
                "round_robin",
            ),
            seed=self.training_config.get("committee_bootstrap_seed", 0),
            distributed=distributed,
        )
        return [committee_loader, head_loader]

    def test_dataloader(self) -> DataLoader:
        return 

    @staticmethod
    def _num_atoms_per_graph(batch, num_graphs, device, dtype):
        ptr = getattr(batch, "ptr", None)
        if ptr is not None:
            num_atoms = ptr[1:] - ptr[:-1]
        else:
            atom_batch = getattr(batch, "batch", None)
            if atom_batch is not None:
                num_atoms = torch.bincount(
                    atom_batch.to(device),
                    minlength=num_graphs,
                )
            elif num_graphs == 1:
                num_atoms = torch.tensor([batch.forces.shape[0]], device=device)
            else:
                raise RuntimeError(
                    "batch ptr or atom-to-graph batch mapping is required "
                    "for per-atom energy MAE"
                )
        return num_atoms.to(device=device, dtype=dtype)

    @staticmethod
    def _structure_reduce_atom_values(batch, values, num_graphs):
        ptr = getattr(batch, "ptr", None)
        if ptr is not None:
            ptr = ptr.to(device=values.device, dtype=torch.long)
            graph_values = [
                values[int(ptr[index]): int(ptr[index + 1])]
                for index in range(num_graphs)
            ]
        else:
            atom_batch = getattr(batch, "batch", None)
            if atom_batch is None:
                if num_graphs != 1:
                    raise RuntimeError(
                        "batch ptr or atom-to-graph mapping is required for "
                        "structure-level force metrics"
                    )
                graph_values = [values]
            else:
                atom_batch = atom_batch.to(device=values.device, dtype=torch.long)
                graph_values = [
                    values[atom_batch == index]
                    for index in range(num_graphs)
                ]
        if any(graph_value.numel() == 0 for graph_value in graph_values):
            raise RuntimeError("each structure must contain at least one atom")
        means = torch.stack([graph_value.mean() for graph_value in graph_values])
        maxes = torch.stack([graph_value.max() for graph_value in graph_values])
        return means, maxes

    @staticmethod
    def _tensor_values(value) -> list[float]:
        if value is None:
            return []
        if torch.is_tensor(value):
            return [float(item) for item in value.detach().cpu().reshape(-1).tolist()]
        if isinstance(value, (list, tuple)):
            return [float(item) for item in value]
        return [float(value)]

    @classmethod
    def _committee_structure_calibration_info(
        cls,
        uncertainty,
        hat_forces,
        forces,
        batch,
    ):
        num_graphs = uncertainty["force_std_max"].numel()
        atom_force_component_mae = torch.abs(hat_forces - forces).mean(dim=-1)
        structure_error_mean, structure_error_max = cls._structure_reduce_atom_values(
            batch=batch,
            values=atom_force_component_mae,
            num_graphs=num_graphs,
        )
        return {
            "committee-struct_uncertainty_max_values": cls._tensor_values(
                uncertainty["force_std_max"]
            ),
            "committee-struct_error_max_values": cls._tensor_values(
                structure_error_max
            ),
            "committee-struct_uncertainty_mean_values": cls._tensor_values(
                uncertainty["force_std_mean"]
            ),
            "committee-struct_error_mean_values": cls._tensor_values(
                structure_error_mean
            ),
        }

    @staticmethod
    def _average_ranks(values: Sequence[float]) -> list[float]:
        indexed_values = sorted(enumerate(values), key=lambda item: item[1])
        ranks = [0.0 for _ in values]
        cursor = 0
        while cursor < len(indexed_values):
            stop = cursor + 1
            while stop < len(indexed_values) and indexed_values[stop][1] == indexed_values[cursor][1]:
                stop += 1
            average_rank = (cursor + stop - 1) / 2.0 + 1.0
            for index in range(cursor, stop):
                ranks[indexed_values[index][0]] = average_rank
            cursor = stop
        return ranks

    @staticmethod
    def _pearson_correlation(left: Sequence[float], right: Sequence[float]) -> float:
        if len(left) != len(right) or len(left) < 2:
            return float("nan")
        left_mean = sum(left) / len(left)
        right_mean = sum(right) / len(right)
        left_centered = [value - left_mean for value in left]
        right_centered = [value - right_mean for value in right]
        numerator = sum(
            left_value * right_value
            for left_value, right_value in zip(left_centered, right_centered)
        )
        left_square = sum(value * value for value in left_centered)
        right_square = sum(value * value for value in right_centered)
        denominator = math.sqrt(left_square * right_square)
        if denominator == 0.0:
            return float("nan")
        return numerator / denominator

    @classmethod
    def _spearman_correlation(cls, left: Sequence[float], right: Sequence[float]) -> float:
        if len(left) != len(right) or len(left) < 2:
            return float("nan")
        return cls._pearson_correlation(
            cls._average_ranks(left),
            cls._average_ranks(right),
        )

    @staticmethod
    def _kendall_tau_b(left: Sequence[float], right: Sequence[float]) -> float:
        if len(left) != len(right) or len(left) < 2:
            return float("nan")
        from scipy.stats import kendalltau

        result = kendalltau(left, right, variant="b", nan_policy="omit")
        return float(result.statistic)

    @staticmethod
    def _extend_metric_values(target, source):
        for key, values in source.items():
            target.setdefault(key, []).extend(values)

    @classmethod
    def _calibration_values_from_outputs(cls, step_outputs):
        step_outputs = cls._flatten_eval_outputs(step_outputs)
        value_keys = (
            "val-committee-struct_uncertainty_max_values",
            "val-committee-struct_error_max_values",
            "val-committee-struct_uncertainty_mean_values",
            "val-committee-struct_error_mean_values",
        )
        values = {key: [] for key in value_keys}
        for output in step_outputs:
            for key in value_keys:
                if key in output:
                    values[key].extend(cls._tensor_values(output[key]))
        return values

    def _gather_calibration_values(self, local_values):
        if not self._distributed_is_initialized():
            return local_values
        gathered_values = [None for _ in range(dist.get_world_size())]
        dist.all_gather_object(gathered_values, local_values)
        merged = {}
        for values in gathered_values:
            if values is not None:
                self._extend_metric_values(merged, values)
        return merged

    def _committee_calibration_epoch_metrics(self, step_outputs, gather=True):
        local_values = self._calibration_values_from_outputs(step_outputs)
        values = self._gather_calibration_values(local_values) if gather else local_values
        uncertainty_max = values.get("val-committee-struct_uncertainty_max_values", [])
        error_max = values.get("val-committee-struct_error_max_values", [])
        uncertainty_mean = values.get("val-committee-struct_uncertainty_mean_values", [])
        error_mean = values.get("val-committee-struct_error_mean_values", [])
        if len(uncertainty_max) == 0 or len(uncertainty_max) != len(error_max):
            return {}

        metrics = {
            "val-committee-struct_force_pearson_max": self._pearson_correlation(
                uncertainty_max,
                error_max,
            ),
            "val-committee-struct_force_pearson_mean": self._pearson_correlation(
                uncertainty_mean,
                error_mean,
            ),
            "val-committee-struct_force_spearman_max": self._spearman_correlation(
                uncertainty_max,
                error_max,
            ),
            "val-committee-struct_force_spearman_mean": self._spearman_correlation(
                uncertainty_mean,
                error_mean,
            ),
            "val-committee-calibration_structure_count": float(len(uncertainty_max)),
        }
        training_config = getattr(self, "training_config", {}) or {}
        if training_config.get("committee_correlation_compute_kendall", True):
            metrics.update({
                "val-committee-struct_force_kendall_max": self._kendall_tau_b(
                    uncertainty_max,
                    error_max,
                ),
                "val-committee-struct_force_kendall_mean": self._kendall_tau_b(
                    uncertainty_mean,
                    error_mean,
                ),
            })
        return metrics

    def _energy_mse_per_atom(self, batch, pred_energy, ref_energy):
        num_atoms = self._num_atoms_per_graph(
            batch=batch,
            num_graphs=pred_energy.shape[0],
            device=pred_energy.device,
            dtype=pred_energy.dtype,
        )
        return torch.mean(torch.square((ref_energy - pred_energy) / num_atoms))


    def _committee_mean_metric_info(self, hat_ae, hat_forces, ae, forces, batch, loss):
        num_atoms = self._num_atoms_per_graph(
            batch=batch,
            num_graphs=hat_ae.shape[0],
            device=hat_ae.device,
            dtype=hat_ae.dtype,
        )
        energy_error = hat_ae - ae
        force_error = hat_forces - forces
        energy_per_atom_error = energy_error / num_atoms
        abs_energy_error = torch.abs(energy_error)
        abs_force_error = torch.abs(force_error)
        energy_sq_error = energy_per_atom_error.square()
        force_sq_error = force_error.square()
        return {
            "committee-MAE_E_eV": abs_energy_error.mean().item(),
            "committee-MAE_E_per_atom_eV": (
                abs_energy_error / num_atoms
            ).mean().item(),
            "committee-MAE_F_eV_A": abs_force_error.mean().item(),
            "committee-MAE_E_meV": (abs_energy_error.mean() * 1000.0).item(),
            "committee-MAE_E_per_atom_meV": (
                (abs_energy_error / num_atoms).mean() * 1000.0
            ).item(),
            "committee-MAE_F_meV_A": (abs_force_error.mean() * 1000.0).item(),
            "committee-Loss_E": energy_sq_error.mean().item(),
            "committee-Loss_F": force_sq_error.mean().item(),
            "committee-totloss": loss.item(),
            "committee-energy_abs_error_sum": abs_energy_error.sum().item(),
            "committee-energy_per_atom_abs_error_sum": (
                abs_energy_error / num_atoms
            ).sum().item(),
            "committee-energy_sq_error_sum": energy_sq_error.sum().item(),
            "committee-energy_error_count": float(energy_error.numel()),
            "committee-force_abs_error_sum": abs_force_error.sum().item(),
            "committee-force_sq_error_sum": force_sq_error.sum().item(),
            "committee-force_error_count": float(force_error.numel()),
        }

    @torch.enable_grad()
    def compute_loss(self, batch):
        batch = batch.to(self.device)
        res = self.potential.forward(batch, training=self.training)
        committee_head_idx = get_batch_committee_head_idx(batch)
        ae = batch.energy.to(self.device)
        forces = batch.forces.to(self.device)

        extra_info = {}
        is_committee_mean_eval = False
        if committee_head_idx is None:
            if has_committee_outputs(res):
                if self.training:
                    raise RuntimeError(
                        "committee training batches must include committee_head_idx"
                    )
                uncertainty = committee_uncertainty_from_output(res, batch=batch)
                hat_ae = uncertainty["energy_mean"].to(self.device)
                hat_forces = uncertainty["forces_mean"].to(self.device)
                extra_info = committee_uncertainty_info(uncertainty)
                is_committee_mean_eval = True
            else:
                hat_ae = res["energy"].to(self.device)
                hat_forces = res["forces"].to(self.device)
            eloss = self._energy_mse_per_atom(batch, hat_ae, ae)
            floss = self.loss_fn(forces, hat_forces)
            loss = self._total_energy_forces_loss(eloss, floss)
            if is_committee_mean_eval:
                extra_info.update(
                    self._committee_mean_metric_info(
                        hat_ae=hat_ae,
                        hat_forces=hat_forces,
                        ae=ae,
                        forces=forces,
                        batch=batch,
                        loss=loss,
                    )
                )
                extra_info.update(
                    self._committee_structure_calibration_info(
                        uncertainty=uncertainty,
                        hat_forces=hat_forces,
                        forces=forces,
                        batch=batch,
                    )
                )
        else:
            if "committee" not in res:
                raise RuntimeError(
                    "committee_head_idx was provided but model did not return "
                    "committee outputs"
                )
            head_position = resolve_committee_head_position(res, committee_head_idx)
            hat_ae = res["committee"]["energy"][head_position].to(self.device)
            hat_forces = res["committee"]["forces"][head_position].to(self.device)
            eloss = self._energy_mse_per_atom(batch, hat_ae, ae)
            floss = self.loss_fn(forces, hat_forces)
            loss = committee_head_energy_forces_loss(
                output=res,
                ref=batch,
                head_idx=committee_head_idx,
                energy_weight=self._energy_weight(),
                forces_weight=self._forces_weight(),
            )
            energy_error = hat_ae - ae
            force_error = hat_forces - forces
            num_atoms = self._num_atoms_per_graph(
                batch=batch,
                num_graphs=hat_ae.shape[0],
                device=hat_ae.device,
                dtype=hat_ae.dtype,
            )
            energy_per_atom_error = energy_error / num_atoms
            per_head_prefix = f"head_{committee_head_idx}"
            head_metric_info = {
                "Loss_E": eloss.item(),
                "Loss_F": floss.item(),
                "totloss": loss.item(),
                "MAE_E_eV": torch.abs(energy_error).mean().item(),
                "MAE_E_per_atom_eV": torch.abs(energy_per_atom_error).mean().item(),
                "MAE_F_eV_A": torch.abs(force_error).mean().item(),
                "energy_abs_error_sum": torch.abs(energy_error).sum().item(),
                "energy_per_atom_abs_error_sum": (
                    torch.abs(energy_per_atom_error).sum().item()
                ),
                "energy_sq_error_sum": energy_per_atom_error.square().sum().item(),
                "energy_error_count": float(energy_error.numel()),
                "force_abs_error_sum": torch.abs(force_error).sum().item(),
                "force_sq_error_sum": force_error.square().sum().item(),
                "force_error_count": float(force_error.numel()),
            }
            extra_info.update({
                "committee_head_idx": float(committee_head_idx),
                **{
                    f"head-{key}": value
                    for key, value in head_metric_info.items()
                },
                **{
                    f"{per_head_prefix}-{key}": value
                    for key, value in head_metric_info.items()
                },
            })

        energy_error = hat_ae - ae
        force_error = hat_forces - forces
        num_atoms = self._num_atoms_per_graph(
            batch=batch,
            num_graphs=hat_ae.shape[0],
            device=hat_ae.device,
            dtype=hat_ae.dtype,
        )
        energy_per_atom_error = energy_error / num_atoms
        abs_energy_error = torch.abs(energy_error)
        abs_energy_per_atom_error = torch.abs(energy_per_atom_error)
        abs_force_error = torch.abs(force_error)

        # fcosloss = 1 - self.cosineEval(hat_forces, forces)
        info = {
            "MAE_E": abs_energy_error.mean().item(),
            "MAE_E_per_atom": abs_energy_per_atom_error.mean().item(),
            "MAE_F": abs_force_error.mean().item(),
            "MAE_E_meV": (abs_energy_error.mean() * 1000.0).item(),
            "MAE_E_per_atom_meV": (
                abs_energy_per_atom_error.mean() * 1000.0
            ).item(),
            "MAE_F_meV_A": (abs_force_error.mean() * 1000.0).item(),
            "MAPE_E": self.MAPEEval(hat_ae, ae).item(),
            "MAPE_F": self.MAPEEval(hat_forces, forces).item(),
            "MAE_Fcos": 1 - self.cosineEval(hat_forces.detach().cpu(), forces.detach().cpu()),
            "Loss_E": eloss.item(),
            "Loss_F": floss.item(),
            "energy_abs_error_sum": abs_energy_error.sum().item(),
            "energy_per_atom_abs_error_sum": abs_energy_per_atom_error.sum().item(),
            "energy_sq_error_sum": energy_per_atom_error.square().sum().item(),
            "energy_error_count": float(energy_error.numel()),
            "force_abs_error_sum": abs_force_error.sum().item(),
            "force_sq_error_sum": force_error.square().sum().item(),
            "force_error_count": float(force_error.numel()),
            "force_group_records": self._force_group_records(batch, forces, force_error),
        }
        info.update(extra_info)

        return loss, info

    def _energy_weight(self) -> float:
        training_config = getattr(self, "training_config", {}) or {}
        return float(training_config.get("energy_weight", 1.0))

    def _forces_weight(self) -> float:
        training_config = getattr(self, "training_config", {}) or {}
        return float(training_config.get("forces_weight", 100.0))

    @staticmethod
    def _safe_metric_label(value) -> str:
        if isinstance(value, bytes):
            value = value.decode("utf-8", errors="ignore")
        label = str(value or "unknown").strip()
        label = re.sub(r"[^0-9A-Za-z]+", "_", label).strip("_").lower()
        return label[:80] or "unknown"

    @staticmethod
    def _max_force_bin_label(max_force: float) -> str:
        bins = (
            (5.0, "0_5"),
            (10.0, "5_10"),
            (20.0, "10_20"),
            (40.0, "20_40"),
            (60.0, "40_60"),
        )
        for upper, label in bins:
            if max_force < upper:
                return label
        return "gt_60"

    @staticmethod
    def _batch_config_types(batch, num_graphs: int):
        config_types = getattr(batch, "config_type", None)
        if config_types is None:
            return ["unknown"] * num_graphs
        if isinstance(config_types, str):
            config_types = [config_types]
        elif isinstance(config_types, tuple):
            config_types = list(config_types)
        elif not isinstance(config_types, list):
            try:
                config_types = list(config_types)
            except TypeError:
                config_types = [str(config_types)]
        if len(config_types) < num_graphs:
            config_types = list(config_types) + ["unknown"] * (num_graphs - len(config_types))
        return config_types[:num_graphs]

    @classmethod
    def _force_group_records(cls, batch, forces, force_error):
        ptr = getattr(batch, "ptr", None)
        if ptr is None:
            return []
        ptr_values = ptr.detach().cpu().tolist() if torch.is_tensor(ptr) else list(ptr)
        if len(ptr_values) < 2:
            return []

        num_graphs = len(ptr_values) - 1
        config_types = cls._batch_config_types(batch, num_graphs)
        force_norms = torch.linalg.norm(forces.detach(), dim=1)
        abs_force_error = torch.abs(force_error.detach())
        sq_force_error = force_error.detach().square()
        records = []
        for graph_idx in range(num_graphs):
            start = int(ptr_values[graph_idx])
            end = int(ptr_values[graph_idx + 1])
            if end <= start:
                continue
            records.append({
                "config_type": config_types[graph_idx],
                "max_force": float(force_norms[start:end].max().detach().cpu().item()),
                "force_abs_error_sum": float(abs_force_error[start:end].sum().detach().cpu().item()),
                "force_sq_error_sum": float(sq_force_error[start:end].sum().detach().cpu().item()),
                "force_error_count": float(abs_force_error[start:end].numel()),
            })
        return records

    def _total_energy_forces_loss(self, energy_loss, force_loss):
        return self._energy_weight() * energy_loss + self._forces_weight() * force_loss

    def _trainer_world_size(self):
        try:
            return self.trainer.world_size
        except RuntimeError:
            return 1

    def _attached_trainer(self):
        try:
            return self.trainer
        except RuntimeError:
            return None

    @staticmethod
    def _logger_metric_name(name):
        for prefix in ("train-", "val-", "test-"):
            if name.startswith(prefix):
                stage = prefix[:-1]
                metric = name[len(prefix):].replace("-", "/")
                return f"{stage}/{metric}"
        return name.replace("-", "/")

    @staticmethod
    def _logger_metric_value(value):
        if torch.is_tensor(value):
            value = value.detach()
            if value.numel() == 1:
                return value.cpu().item()
        return value

    @staticmethod
    def _metric_is_number(value):
        return isinstance(value, (int, float)) and value == value

    @classmethod
    def _add_unit_metric_aliases(cls, logger_metrics):
        base_names = set()
        source_suffixes = (
            "MAE_E_meV",
            "MAE_E_per_atom_meV",
            "MAE_F_meV_A",
            "MAE_E_eV",
            "MAE_E_per_atom_eV",
            "MAE_F_eV_A",
        )
        for name in logger_metrics:
            for suffix in source_suffixes:
                marker = f"/{suffix}"
                if name.endswith(marker):
                    base_names.add(name[:-len(marker)])

        aliases = {}
        for base in base_names:
            def get(suffix):
                return logger_metrics.get(f"{base}/{suffix}")

            energy_mev = get("MAE_E_meV")
            if energy_mev is None and cls._metric_is_number(get("MAE_E_eV")):
                energy_mev = get("MAE_E_eV") * 1000.0
            if cls._metric_is_number(energy_mev):
                aliases[f"{base}/mae/E_total_meV"] = energy_mev

            energy_per_atom_mev = get("MAE_E_per_atom_meV")
            if energy_per_atom_mev is None and cls._metric_is_number(
                get("MAE_E_per_atom_eV")
            ):
                energy_per_atom_mev = get("MAE_E_per_atom_eV") * 1000.0
            if cls._metric_is_number(energy_per_atom_mev):
                aliases[f"{base}/mae/E_per_atom_meV"] = energy_per_atom_mev

            force_mev_a = get("MAE_F_meV_A")
            if force_mev_a is None and cls._metric_is_number(get("MAE_F_eV_A")):
                force_mev_a = get("MAE_F_eV_A") * 1000.0
            if cls._metric_is_number(force_mev_a):
                aliases[f"{base}/mae/F_meV_A"] = force_mev_a


        logger_metrics.update(aliases)

    @staticmethod
    def _train_head_idx_from_logger_metrics(metrics):
        head_idx = metrics.get("train-committee_head_idx")
        if head_idx is None:
            return None
        if torch.is_tensor(head_idx):
            head_idx = head_idx.detach().cpu().item()
        return int(head_idx)

    def _next_train_head_update_step(self, head_idx):
        if not hasattr(self, "_train_head_update_steps"):
            self._train_head_update_steps = {}
        next_step = self._train_head_update_steps.get(head_idx, 0) + 1
        self._train_head_update_steps[head_idx] = next_step
        return next_step

    def _current_train_head_update_step(self, head_idx):
        if not hasattr(self, "_train_head_update_steps"):
            return 0
        return self._train_head_update_steps.get(head_idx, 0)

    def _external_logger_payload(self, metrics):
        logger_metrics = {
            self._logger_metric_name(name): self._logger_metric_value(value)
            for name, value in metrics.items()
        }
        logger_metrics["trainer/global_step"] = int(self.global_step)
        if any(
            name.startswith(("val-", "test-", "train-epoch-"))
            for name in metrics
        ):
            logger_metrics["epoch"] = int(self.current_epoch)
        self._add_unit_metric_aliases(logger_metrics)

        head_idx = self._train_head_idx_from_logger_metrics(metrics)
        if head_idx is not None:
            logger_metrics[f"train/head_{head_idx}/update_step"] = (
                self._next_train_head_update_step(head_idx)
            )
        return logger_metrics

    @staticmethod
    def _metric_step_metric(name):
        if name in {"trainer/global_step", "epoch"}:
            return None
        if name.startswith("train/epoch/"):
            return "epoch"
        if name.startswith("train/ema/"):
            return "trainer/global_step"
        if name.startswith("train/head_"):
            parts = name.split("/")
            if len(parts) >= 3:
                head_prefix = "/".join(parts[:2])
                if name == f"{head_prefix}/update_step":
                    return "trainer/global_step"
                return f"{head_prefix}/update_step"
        if name.startswith("train/"):
            return "trainer/global_step"
        if name.startswith(("val/", "test/")):
            return "epoch"
        return None

    def _define_external_metric_steps(self, logger_metrics):
        logger = getattr(self, "logger", None)
        experiment = getattr(logger, "experiment", None)
        define_metric = getattr(experiment, "define_metric", None)
        if define_metric is None:
            return
        if not hasattr(self, "_defined_external_metrics"):
            self._defined_external_metrics = set()

        def define(name, step_metric=None):
            key = (name, step_metric)
            if key in self._defined_external_metrics:
                return
            if step_metric is None:
                define_metric(name)
            else:
                define_metric(name, step_metric=step_metric)
            self._defined_external_metrics.add(key)

        define("trainer/global_step")
        define("epoch")

        for name in logger_metrics:
            step_metric = self._metric_step_metric(name)
            if step_metric is not None:
                define(step_metric)
            define(name, step_metric=step_metric)

    @staticmethod
    def _module_grad_stats(module):
        total_square = 0.0
        abs_sum = 0.0
        abs_max = 0.0
        count = 0
        for parameter in module.parameters():
            grad = parameter.grad
            if grad is None or grad.numel() == 0:
                continue
            grad = grad.detach()
            grad_abs = grad.abs()
            total_square += grad.square().sum().item()
            abs_sum += grad_abs.sum().item()
            abs_max = max(abs_max, grad_abs.max().item())
            count += grad.numel()
        if count == 0:
            return None
        return {
            "grad_norm": total_square ** 0.5,
            "grad_abs_mean": abs_sum / count,
            "grad_abs_max": abs_max,
        }

    def _gradient_clip_max_norm_for_logging(self):
        if not self.clip_grad:
            return None
        if self.clip_grad_mode == "fixed":
            return float(self.clip_grad_max_norm)
        if self.clip_grad_mode == "adaptive":
            return float(
                2 * self.gradnorm_queue.mean() + 3 * self.gradnorm_queue.std()
            )
        raise ValueError(f"unsupported clip_grad_mode: {self.clip_grad_mode}")

    def _global_gradient_logger_payload(self):
        stats = self._module_grad_stats(self)
        if stats is None:
            return {}

        payload = {"trainer/global_step": int(self.global_step)}
        for key, value in stats.items():
            payload[f"train/{key}"] = value

        max_grad_norm = self._gradient_clip_max_norm_for_logging()
        if max_grad_norm is not None and max_grad_norm > 0.0:
            grad_clip_ratio = stats["grad_norm"] / max_grad_norm
            payload["train/grad_clip_max_norm"] = max_grad_norm
            payload["train/grad_clip_ratio"] = grad_clip_ratio
            payload["train/grad_was_clipped"] = float(grad_clip_ratio > 1.0)
        return payload

    def _committee_gradient_logger_payload(self):
        committee_readouts = getattr(self.potential, "committee_readouts", None)
        if not isinstance(committee_readouts, torch.nn.ModuleList):
            return {}

        payload = {"trainer/global_step": int(self.global_step)}
        for head_idx, readout in enumerate(committee_readouts):
            stats = self._module_grad_stats(readout)
            if stats is None:
                continue
            head_prefix = f"train/head_{head_idx}"
            payload[f"{head_prefix}/update_step"] = (
                self._current_train_head_update_step(head_idx)
            )
            for key, value in stats.items():
                payload[f"{head_prefix}/{key}"] = value
        return payload

    @staticmethod
    def _distributed_is_initialized():
        return dist.is_available() and dist.is_initialized()

    def _log_payload_to_external_logger(self, logger, payload):
        self._define_external_metric_steps(payload)
        logger.log_metrics(payload, step=self.global_step)

    def _log_to_external_logger(self, metrics):
        trainer = self._attached_trainer()
        logger = getattr(self, "logger", None)
        if trainer is None or logger is None or not trainer.is_global_zero:
            return
        if getattr(logger, "log_metrics", None) is None:
            return
        self._log_payload_to_external_logger(
            logger,
            self._external_logger_payload(metrics),
        )

    def on_before_optimizer_step(self, optimizer):
        interval = int(self.training_config.get("gradient_monitor_interval", 1))
        completed_step = int(self.global_step) + 1
        if interval <= 0 or completed_step % interval != 0:
            return
        payload = {"trainer/global_step": int(self.global_step)}
        payload.update(self._global_gradient_logger_payload())
        payload.update(self._committee_gradient_logger_payload())
        if len(payload) <= 1:
            return
        for name, value in payload.items():
            if name == "trainer/global_step":
                continue
            if not math.isfinite(float(value)):
                raise FloatingPointError(
                    f"non-finite gradient diagnostic {name}={value} "
                    f"at optimizer step {completed_step}"
                )
        trainer = self._attached_trainer()
        logger = getattr(self, "logger", None)
        if trainer is None or logger is None or not trainer.is_global_zero:
            return
        if getattr(logger, "log_metrics", None) is None:
            return
        self._log_payload_to_external_logger(logger, payload)

    def _gather_external_train_metrics(self, metrics):
        local_metrics = {
            name: self._logger_metric_value(value)
            for name, value in metrics.items()
        }
        if not self._distributed_is_initialized():
            return [local_metrics]
        gathered_metrics = [None for _ in range(dist.get_world_size())]
        dist.all_gather_object(gathered_metrics, local_metrics)
        return [metric for metric in gathered_metrics if metric is not None]

    def _gather_step_outputs(self, step_outputs):
        step_outputs = self._flatten_eval_outputs(step_outputs)
        if not self._distributed_is_initialized():
            return step_outputs
        gathered_outputs = [None for _ in range(dist.get_world_size())]
        dist.all_gather_object(gathered_outputs, step_outputs)
        merged_outputs = []
        for rank_outputs in gathered_outputs:
            if rank_outputs is None:
                continue
            merged_outputs.extend(self._flatten_eval_outputs(rank_outputs))
        return merged_outputs

    def _train_ema_metric_group(self, metric_group):
        beta = float(self.training_config.get("train_log_ema_beta", 0.98))
        if beta <= 0.0 or beta >= 1.0:
            return {}
        if not hasattr(self, "_train_ema_metrics"):
            self._train_ema_metrics = {}

        ema_group = {}
        for name, value in metric_group.items():
            if name == "train-committee_head_idx" or not name.startswith("train-"):
                continue
            value = self._logger_metric_value(value)
            if not isinstance(value, (int, float)) or value != value:
                continue
            ema_name = name.replace("train-", "train-ema-", 1)
            previous = self._train_ema_metrics.get(ema_name)
            ema_value = float(value) if previous is None else (
                beta * previous + (1.0 - beta) * float(value)
            )
            self._train_ema_metrics[ema_name] = ema_value
            ema_group[ema_name] = ema_value
            if name in {"train-Loss_E", "train-Loss_F", "train-totloss"}:
                ema_group[f"{name}_ema"] = ema_value
        return ema_group

    @staticmethod
    def _is_train_head_metric(name):
        return name.startswith("train-head_")

    @staticmethod
    def _is_train_global_metric(name):
        return (
            name.startswith("train-")
            and name != "train-committee_head_idx"
            and not name.startswith("train-head")
        )

    @staticmethod
    def _mean_metric_values(metrics_list, metric_names):
        averaged = {}
        for name in metric_names:
            values = [metrics[name] for metrics in metrics_list if name in metrics]
            if values:
                averaged[name] = sum(values) / len(values)
        return averaged

    def _external_train_metric_groups(self, gathered_metrics):
        global_metric_names = sorted({
            name
            for metrics in gathered_metrics
            for name in metrics
            if self._is_train_global_metric(name)
        })
        metric_groups = [
            self._mean_metric_values(gathered_metrics, global_metric_names)
        ]

        head_metrics_by_idx = {}
        for metrics in gathered_metrics:
            head_idx = self._train_head_idx_from_logger_metrics(metrics)
            if head_idx is None:
                continue
            head_prefix = f"train-head_{head_idx}-"
            head_metrics = {
                name: value
                for name, value in metrics.items()
                if name.startswith(head_prefix)
            }
            if head_metrics:
                head_metrics_by_idx.setdefault(head_idx, []).append(head_metrics)

        for head_idx in sorted(head_metrics_by_idx):
            head_metric_names = sorted({
                name
                for metrics in head_metrics_by_idx[head_idx]
                for name in metrics
            })
            averaged = self._mean_metric_values(
                head_metrics_by_idx[head_idx],
                head_metric_names,
            )
            if averaged:
                metric_groups.append({
                    "train-committee_head_idx": float(head_idx),
                    **averaged,
                })
        return [metrics for metrics in metric_groups if metrics]

    def _log_train_to_external_logger(self, metrics):
        trainer = self._attached_trainer()
        gathered_metrics = self._gather_external_train_metrics(metrics)
        logger = getattr(self, "logger", None)
        if trainer is None or logger is None or not trainer.is_global_zero:
            return
        if getattr(logger, "log_metrics", None) is None:
            return
        for metric_group in self._external_train_metric_groups(gathered_metrics):
            metric_group = {
                **metric_group,
                **self._train_ema_metric_group(metric_group),
            }
            self._log_payload_to_external_logger(
                logger,
                self._external_logger_payload(metric_group),
            )

    def on_train_epoch_start(self):
        self.train_step_outputs = []

    def training_step(self, batch, batch_idx):
        loss, info = self.compute_loss(batch)
        metrics = {"train-totloss": loss}
        metrics.update({
            f"train-{k}": v
            for k, v in self._drop_internal_eval_metrics(info).items()
        })
        for k, v in metrics.items():
            self.log(k, v, rank_zero_only=True, logger=False)

        if not hasattr(self, "train_step_outputs"):
            self.train_step_outputs = []
        train_epoch_output = {"train-epoch-totloss": loss.detach().item()}
        train_epoch_output.update({
            f"train-epoch-{key}": value
            for key, value in info.items()
            if key != "force_group_records"
        })
        self.train_step_outputs.append(train_epoch_output)

        self._log_train_to_external_logger(metrics)
        return loss

    def on_train_epoch_end(self):
        train_step_outputs = getattr(self, "train_step_outputs", [])
        if len(train_step_outputs) == 0:
            return
        train_epoch_metrics = self._average_eval_metrics(
            self._gather_step_outputs(train_step_outputs),
            energy_weight=self._energy_weight(),
            forces_weight=self._forces_weight(),
        )
        if self.trainer.is_global_zero:
            pretty_print(self.current_epoch, train_epoch_metrics, prefix="train_epoch")
        train_epoch_metrics.update({"epoch": self.current_epoch})
        for k, v in train_epoch_metrics.items():
            self.log(k, v, sync_dist=False, rank_zero_only=True, logger=False)
        self._log_to_external_logger(train_epoch_metrics)
        self.train_step_outputs.clear()

    @staticmethod
    def _filter_eval_info(info):
        has_named_committee_metric = any(
            key.startswith(("head-", "committee-"))
            for key in info
        )
        if not has_named_committee_metric:
            return info

        ambiguous_keys = {
            "MAE_E",
            "MAE_F",
            "MAPE_E",
            "MAPE_F",
            "MAE_Fcos",
            "Loss_E",
            "Loss_F",
            "committee_head_idx",
        }
        return {
            key: value
            for key, value in info.items()
            if key not in ambiguous_keys
        }

    def _shared_eval(self, batch, batch_idx, prefix, *args):
        loss, info = self.compute_loss(batch)
        info = self._filter_eval_info(info)
        if not any(key.endswith("-totloss") for key in info):
            info["totloss"] = loss.item()

        info_prefix = {}
        for k, v in info.items():
            info_prefix[f"{prefix}-{k}"] = v
        return info_prefix

    def on_validation_epoch_start(self):
        self.validation_step_outputs = []

    def validation_step(self, batch, batch_idx, *args):
        output = self._shared_eval(batch, batch_idx, "val", *args)
        if not hasattr(self, "validation_step_outputs"):
            self.validation_step_outputs = []
        self.validation_step_outputs.append(output)
        return output

    def on_test_epoch_start(self):
        self.test_step_outputs = []

    def test_step(self, batch, batch_idx, *args):
        output = self._shared_eval(batch, batch_idx, "test", *args)
        if not hasattr(self, "test_step_outputs"):
            self.test_step_outputs = []
        self.test_step_outputs.append(output)
        return output

    @staticmethod
    def _flatten_eval_outputs(step_outputs):
        if len(step_outputs) == 0:
            return step_outputs
        if isinstance(step_outputs[0], list):
            return [
                output
                for dataloader_outputs in step_outputs
                for output in dataloader_outputs
            ]
        return step_outputs

    @staticmethod
    def _to_metric_float(value):
        if torch.is_tensor(value):
            value = value.detach().cpu().item()
        return float(value)

    @classmethod
    def _average_available_metrics(cls, step_outputs):
        totals = {}
        counts = {}
        for output in step_outputs:
            for key, value in output.items():
                try:
                    value = cls._to_metric_float(value)
                except (TypeError, ValueError):
                    continue
                if value != value:
                    continue
                totals[key] = totals.get(key, 0.0) + value
                counts[key] = counts.get(key, 0) + 1
        return {
            key: totals[key] / counts[key]
            for key in totals
        }

    @staticmethod
    def _weighted_mean(step_outputs, sum_key, count_key):
        total_sum = 0.0
        total_count = 0.0
        for output in step_outputs:
            if sum_key in output and count_key in output:
                total_sum += float(output[sum_key])
                total_count += float(output[count_key])
        if total_count == 0.0:
            return None
        return total_sum / total_count

    @classmethod
    def _force_group_epoch_metrics(cls, step_outputs):
        aggregates = {}

        def update(metric_prefix, record):
            aggregate = aggregates.setdefault(metric_prefix, {
                "n_structures": 0.0,
                "force_abs_error_sum": 0.0,
                "force_sq_error_sum": 0.0,
                "force_error_count": 0.0,
                "max_force_sum": 0.0,
            })
            aggregate["n_structures"] += 1.0
            aggregate["force_abs_error_sum"] += float(record.get("force_abs_error_sum", 0.0))
            aggregate["force_sq_error_sum"] += float(record.get("force_sq_error_sum", 0.0))
            aggregate["force_error_count"] += float(record.get("force_error_count", 0.0))
            aggregate["max_force_sum"] += float(record.get("max_force", 0.0))

        for output in step_outputs:
            for key, records in output.items():
                if not key.endswith("force_group_records"):
                    continue
                if not isinstance(records, (list, tuple)):
                    continue
                prefix = key[:-len("force_group_records")]
                for record in records:
                    if not isinstance(record, dict):
                        continue
                    max_force = float(record.get("max_force", 0.0))
                    force_bin = cls._max_force_bin_label(max_force)
                    config_type = cls._safe_metric_label(record.get("config_type", "unknown"))
                    update(f"{prefix}force_bin_{force_bin}", record)
                    update(f"{prefix}config_type_{config_type}", record)

        metrics = {}
        for metric_prefix, aggregate in aggregates.items():
            component_count = aggregate["force_error_count"]
            if component_count <= 0.0:
                continue
            n_structures = aggregate["n_structures"]
            metrics[f"{metric_prefix}-count"] = component_count
            metrics[f"{metric_prefix}-n_structures"] = n_structures
            metrics[f"{metric_prefix}-MAE_F_meV_A"] = (
                aggregate["force_abs_error_sum"] / component_count * 1000.0
            )
            metrics[f"{metric_prefix}-RMSE_F_meV_A"] = (
                math.sqrt(aggregate["force_sq_error_sum"] / component_count) * 1000.0
            )
            metrics[f"{metric_prefix}-max_force_mean_eV_A"] = (
                aggregate["max_force_sum"] / n_structures
            )
        return metrics

    @staticmethod
    def _eval_metric_prefixes(step_outputs):
        prefixes = set()
        for output in step_outputs:
            for key in output:
                if key.endswith("committee-energy_abs_error_sum"):
                    prefixes.add(key[:-len("committee-energy_abs_error_sum")])
                elif key.endswith("head-energy_sq_error_sum"):
                    prefixes.add(key[:-len("head-energy_sq_error_sum")])
                elif "head_" in key and key.endswith("-energy_sq_error_sum"):
                    prefixes.add(key[:key.index("head_")])
        return prefixes

    @staticmethod
    def _single_head_metric_prefixes(step_outputs):
        prefixes = set()
        suffix = "energy_abs_error_sum"
        excluded = (
            "committee-energy_abs_error_sum",
            "head-energy_abs_error_sum",
        )
        for output in step_outputs:
            for key in output:
                if not key.endswith(suffix):
                    continue
                if key.endswith(excluded) or "head_" in key:
                    continue
                prefixes.add(key[:-len(suffix)])
        return prefixes

    @staticmethod
    def _head_metric_labels(step_outputs, prefix):
        suffix = "-energy_sq_error_sum"
        labels = set()
        for output in step_outputs:
            for key in output:
                if not key.startswith(prefix) or not key.endswith(suffix):
                    continue
                label = key[len(prefix):-len(suffix)]
                if label == "head" or label.startswith("head_"):
                    labels.add(label)
        return sorted(
            labels,
            key=lambda label: (-1, -1) if label == "head" else (0, label),
        )

    @staticmethod
    def _drop_internal_eval_metrics(metrics):
        internal_suffixes = (
            "energy_abs_error_sum",
            "energy_per_atom_abs_error_sum",
            "energy_sq_error_sum",
            "energy_error_count",
            "force_abs_error_sum",
            "force_sq_error_sum",
            "force_error_count",
            "force_group_records",
            "struct_uncertainty_max_values",
            "struct_error_max_values",
            "struct_uncertainty_mean_values",
            "struct_error_mean_values",
        )
        return {
            key: value
            for key, value in metrics.items()
            if not key.endswith(internal_suffixes)
        }

    @classmethod
    def _average_eval_metrics(
        cls,
        step_outputs,
        energy_weight: float = 1.0,
        forces_weight: float = 100.0,
    ):
        step_outputs = cls._flatten_eval_outputs(step_outputs)
        epoch_metrics = cls._average_available_metrics(step_outputs)
        for prefix in cls._single_head_metric_prefixes(step_outputs):
            energy_count = f"{prefix}energy_error_count"
            force_count = f"{prefix}force_error_count"
            energy_abs = cls._weighted_mean(
                step_outputs,
                f"{prefix}energy_abs_error_sum",
                energy_count,
            )
            energy_per_atom_abs = cls._weighted_mean(
                step_outputs,
                f"{prefix}energy_per_atom_abs_error_sum",
                energy_count,
            )
            force_abs = cls._weighted_mean(
                step_outputs,
                f"{prefix}force_abs_error_sum",
                force_count,
            )
            loss_e = cls._weighted_mean(
                step_outputs,
                f"{prefix}energy_sq_error_sum",
                energy_count,
            )
            loss_f = cls._weighted_mean(
                step_outputs,
                f"{prefix}force_sq_error_sum",
                force_count,
            )
            if energy_abs is not None:
                epoch_metrics[f"{prefix}MAE_E"] = energy_abs
                epoch_metrics[f"{prefix}MAE_E_meV"] = energy_abs * 1000.0
            if energy_per_atom_abs is not None:
                epoch_metrics[f"{prefix}MAE_E_per_atom"] = energy_per_atom_abs
                epoch_metrics[f"{prefix}MAE_E_per_atom_meV"] = (
                    energy_per_atom_abs * 1000.0
                )
            if force_abs is not None:
                epoch_metrics[f"{prefix}MAE_F"] = force_abs
                epoch_metrics[f"{prefix}MAE_F_meV_A"] = force_abs * 1000.0
            if loss_e is not None:
                epoch_metrics[f"{prefix}Loss_E"] = loss_e
            if loss_f is not None:
                epoch_metrics[f"{prefix}Loss_F"] = loss_f
            if loss_e is not None and loss_f is not None:
                epoch_metrics[f"{prefix}totloss"] = (
                    energy_weight * loss_e + forces_weight * loss_f
                )

        for prefix in cls._eval_metric_prefixes(step_outputs):
            committee_energy_count = f"{prefix}committee-energy_error_count"
            committee_force_count = f"{prefix}committee-force_error_count"
            committee_energy_abs = cls._weighted_mean(
                step_outputs,
                f"{prefix}committee-energy_abs_error_sum",
                committee_energy_count,
            )
            committee_energy_per_atom_abs = cls._weighted_mean(
                step_outputs,
                f"{prefix}committee-energy_per_atom_abs_error_sum",
                committee_energy_count,
            )
            committee_force_abs = cls._weighted_mean(
                step_outputs,
                f"{prefix}committee-force_abs_error_sum",
                committee_force_count,
            )
            committee_loss_e = cls._weighted_mean(
                step_outputs,
                f"{prefix}committee-energy_sq_error_sum",
                committee_energy_count,
            )
            committee_loss_f = cls._weighted_mean(
                step_outputs,
                f"{prefix}committee-force_sq_error_sum",
                committee_force_count,
            )
            if committee_energy_abs is not None:
                epoch_metrics[f"{prefix}committee-MAE_E_eV"] = committee_energy_abs
                epoch_metrics[f"{prefix}committee-MAE_E_meV"] = (
                    committee_energy_abs * 1000.0
                )
            if committee_energy_per_atom_abs is not None:
                epoch_metrics[f"{prefix}committee-MAE_E_per_atom_eV"] = (
                    committee_energy_per_atom_abs
                )
                epoch_metrics[f"{prefix}committee-MAE_E_per_atom_meV"] = (
                    committee_energy_per_atom_abs * 1000.0
                )
            if committee_force_abs is not None:
                epoch_metrics[f"{prefix}committee-MAE_F_eV_A"] = committee_force_abs
                epoch_metrics[f"{prefix}committee-MAE_F_meV_A"] = (
                    committee_force_abs * 1000.0
                )
            if committee_loss_e is not None:
                epoch_metrics[f"{prefix}committee-Loss_E"] = committee_loss_e
            if committee_loss_f is not None:
                epoch_metrics[f"{prefix}committee-Loss_F"] = committee_loss_f
            if committee_loss_e is not None and committee_loss_f is not None:
                epoch_metrics[f"{prefix}committee-totloss"] = (
                    energy_weight * committee_loss_e + forces_weight * committee_loss_f
                )

            for head_label in cls._head_metric_labels(step_outputs, prefix):
                head_energy_count = f"{prefix}{head_label}-energy_error_count"
                head_force_count = f"{prefix}{head_label}-force_error_count"
                head_energy_abs = cls._weighted_mean(
                    step_outputs,
                    f"{prefix}{head_label}-energy_abs_error_sum",
                    head_energy_count,
                )
                head_energy_per_atom_abs = cls._weighted_mean(
                    step_outputs,
                    f"{prefix}{head_label}-energy_per_atom_abs_error_sum",
                    head_energy_count,
                )
                head_force_abs = cls._weighted_mean(
                    step_outputs,
                    f"{prefix}{head_label}-force_abs_error_sum",
                    head_force_count,
                )
                head_loss_e = cls._weighted_mean(
                    step_outputs,
                    f"{prefix}{head_label}-energy_sq_error_sum",
                    head_energy_count,
                )
                head_loss_f = cls._weighted_mean(
                    step_outputs,
                    f"{prefix}{head_label}-force_sq_error_sum",
                    head_force_count,
                )
                if head_energy_abs is not None:
                    epoch_metrics[f"{prefix}{head_label}-MAE_E_eV"] = head_energy_abs
                if head_energy_per_atom_abs is not None:
                    epoch_metrics[f"{prefix}{head_label}-MAE_E_per_atom_eV"] = (
                        head_energy_per_atom_abs
                    )
                if head_force_abs is not None:
                    epoch_metrics[f"{prefix}{head_label}-MAE_F_eV_A"] = head_force_abs
                if head_loss_e is not None:
                    epoch_metrics[f"{prefix}{head_label}-Loss_E"] = head_loss_e
                if head_loss_f is not None:
                    epoch_metrics[f"{prefix}{head_label}-Loss_F"] = head_loss_f
                if head_loss_e is not None and head_loss_f is not None:
                    epoch_metrics[f"{prefix}{head_label}-totloss"] = (
                        energy_weight * head_loss_e + forces_weight * head_loss_f
                    )
        epoch_metrics.update(cls._force_group_epoch_metrics(step_outputs))
        return cls._drop_internal_eval_metrics(epoch_metrics)

    def on_validation_epoch_end(self):
        val_step_outputs = self._gather_step_outputs(
            getattr(self, "validation_step_outputs", [])
        )
        val_epoch_metrics = self._average_eval_metrics(
            val_step_outputs,
            energy_weight=self._energy_weight(),
            forces_weight=self._forces_weight(),
        )
        val_epoch_metrics.update(
            self._committee_calibration_epoch_metrics(val_step_outputs, gather=False)
        )
        if self.trainer.is_global_zero:
            pretty_print(self.current_epoch, val_epoch_metrics, prefix="val")
        val_epoch_metrics.update({"epoch": self.current_epoch})
        for k, v in val_epoch_metrics.items():
            self.log(k, v, sync_dist=True, logger=False)
        self._log_to_external_logger(val_epoch_metrics)
        self.validation_step_outputs.clear()

    def on_test_epoch_end(self):
        test_step_outputs = self._gather_step_outputs(
            getattr(self, "test_step_outputs", [])
        )
        test_epoch_metrics = self._average_eval_metrics(
            test_step_outputs,
            energy_weight=self._energy_weight(),
            forces_weight=self._forces_weight(),
        )
        if self.trainer.is_global_zero:
            pretty_print(self.current_epoch, test_epoch_metrics, prefix="test")
        test_epoch_metrics.update({"epoch": self.current_epoch})
        for k, v in test_epoch_metrics.items():
            self.log(k, v, sync_dist=True, logger=False)
        self._log_to_external_logger(test_epoch_metrics)
        self.test_step_outputs.clear()

    def configure_gradient_clipping(
        self,
        optimizer,
        gradient_clip_val,
        gradient_clip_algorithm,
        optimizer_idx=None,
    ):

        if not self.clip_grad:
            return

        params = [p for g in optimizer.param_groups for p in g['params']]
        grad_norm = utils_diff.get_grad_norm(params)

        if self.clip_grad_mode == "fixed":
            max_grad_norm = self.clip_grad_max_norm
        elif self.clip_grad_mode == "adaptive":
            max_grad_norm = 2 * self.gradnorm_queue.mean() + \
                3 * self.gradnorm_queue.std()
        else:
            raise ValueError(
                f"unsupported clip_grad_mode: {self.clip_grad_mode}"
            )

        if max_grad_norm <= 0.0:
            return

        grad_norm_float = float(grad_norm)
        max_grad_norm_float = float(max_grad_norm)
        grad_clip_ratio = grad_norm_float / max_grad_norm_float
        was_clipped = grad_norm_float > max_grad_norm_float

        self.clip_gradients(
            optimizer,
            gradient_clip_val=max_grad_norm_float,
            gradient_clip_algorithm="norm",
        )

        if self.clip_grad_mode == "adaptive":
            if was_clipped:
                self.gradnorm_queue.add(max_grad_norm_float)
            else:
                self.gradnorm_queue.add(grad_norm_float)

        if was_clipped:
            print(f'Clipped gradient with value {grad_norm_float:.1f} '
                  f'while allowed {max_grad_norm_float:.1f}')
