import tempfile
import unittest
from unittest.mock import patch

import torch
from pytorch_lightning import LightningModule, Trainer

from mace.mace_module import PotentialModule
from mace.tools import torch_geometric
from mace.tools.committee_bootstrap import (
    CommitteeBootstrapDataset,
    get_batch_committee_head_idx,
)


class FakeMetric:
    def __call__(self, pred, target):
        return torch.mean(torch.abs(pred - target))


class FakeCosineMetric:
    def __call__(self, pred, target):
        return torch.tensor(1.0)


class FakeCommitteePotential(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.energy = torch.nn.Parameter(
            torch.tensor(
                [
                    [10.0, 10.0],
                    [3.0, 5.0],
                    [0.0, 0.0],
                ]
            )
        )
        self.forces = torch.nn.Parameter(
            torch.tensor(
                [
                    [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]],
                    [[2.0, 0.0, 0.0], [0.0, 3.0, 0.0]],
                    [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                ]
            )
        )

    def forward(self, batch, training=False):
        return {
            "committee": {
                "energy": self.energy,
                "forces": self.forces,
            },
            "energy": self.energy[0],
            "forces": self.forces[0],
        }


class FakeCommitteePotentialVariableAtoms(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.energy = torch.nn.Parameter(
            torch.tensor(
                [
                    [5.0, 10.0],
                    [7.0, 16.0],
                ]
            )
        )
        self.forces = torch.nn.Parameter(torch.full((2, 3, 3), 2.0))

    def forward(self, batch, training=False):
        return {
            "committee": {
                "energy": self.energy,
                "forces": self.forces,
            },
            "energy": self.energy[0],
            "forces": self.forces[0],
        }


class FakeSinglePotential(torch.nn.Module):
    def forward(self, batch, training=False):
        return {
            "energy": torch.tensor([3.0, 5.0]),
            "forces": torch.tensor([[2.0, 0.0, 0.0], [0.0, 3.0, 0.0]]),
        }


class FakeRoutedCommitteePotential(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.energy = torch.nn.Parameter(torch.tensor([[3.0, 5.0]]))
        self.forces = torch.nn.Parameter(
            torch.tensor([[[2.0, 0.0, 0.0], [0.0, 3.0, 0.0]]])
        )

    def forward(self, batch, training=False):
        return {
            "committee": {
                "energy": self.energy,
                "forces": self.forces,
                "head_indices": torch.tensor([1]),
            },
            "energy": self.energy[0],
            "forces": self.forces[0],
        }


class FakeReadoutPotential(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.node_embedding = torch.nn.Linear(2, 2)
        self.radial_embedding = torch.nn.Identity()
        self.interactions = torch.nn.ModuleList([torch.nn.Linear(2, 2)])
        self.products = torch.nn.ModuleList([torch.nn.Linear(2, 2)])
        self.readouts = torch.nn.ModuleList([torch.nn.Linear(2, 1)])


class FakeMACEOffCalculator:
    def __init__(self, model):
        self.models = [model]



def make_module(potential):
    module = PotentialModule.__new__(PotentialModule)
    LightningModule.__init__(module)
    module.potential = potential
    module.loss_fn = torch.nn.MSELoss()
    module.MAEEval = FakeMetric()
    module.MAPEEval = FakeMetric()
    module.cosineEval = FakeCosineMetric()
    module.train()
    return module


def make_batch(head_idx=None):
    items = []
    for energy, force in (
        (2.0, torch.tensor([[1.0, 0.0, 0.0]])),
        (4.0, torch.tensor([[0.0, 1.0, 0.0]])),
    ):
        kwargs = {
            "x": torch.ones((1, 1)),
            "energy": torch.tensor(energy),
            "forces": force,
        }
        if head_idx is not None:
            kwargs["committee_head_idx"] = torch.tensor(head_idx)
        items.append(torch_geometric.Data(**kwargs))
    return torch_geometric.Batch.from_data_list(items)


def make_variable_atom_batch(head_idx=None):
    items = [
        torch_geometric.Data(
            x=torch.ones((1, 1)),
            energy=torch.tensor(2.0),
            forces=torch.zeros((1, 3)),
        ),
        torch_geometric.Data(
            x=torch.ones((2, 1)),
            energy=torch.tensor(4.0),
            forces=torch.zeros((2, 3)),
        ),
    ]
    if head_idx is not None:
        for item in items:
            item.committee_head_idx = torch.tensor(head_idx)
    return torch_geometric.Batch.from_data_list(items)


def expected_per_atom_energy_mse(batch, pred_energy):
    num_atoms = batch.ptr[1:] - batch.ptr[:-1]
    return torch.mean(torch.square((batch.energy - pred_energy) / num_atoms))


class PotentialModuleCommitteeTest(unittest.TestCase):

    def test_init_keeps_default_mace_off_path_trainable(self):
        source = FakeReadoutPotential()

        with patch(
            "mace.mace_module.mace_off",
            return_value=FakeMACEOffCalculator(source),
        ) as mace_off_mock:
            module = PotentialModule(
                model_config={"pretrained": "medium"},
                optimizer_config={},
                training_config={"clip_grad": False},
            )

        mace_off_mock.assert_called_once_with(model="medium")
        self.assertIs(module.potential, source)
        self.assertFalse(hasattr(module.potential, "committee_readouts"))
        self.assertTrue(all(parameter.requires_grad for parameter in source.parameters()))

    def test_init_from_source_checkpoint_attaches_trainable_committee_readouts(self):
        source = FakeReadoutPotential()

        with patch(
            "mace.tools.committee_init.load_source_potential",
            return_value=source,
        ) as load_source_mock:
            module = PotentialModule(
                model_config={
                    "source_checkpoint_path": "/tmp/source.ckpt",
                    "committee_size": 2,
                    "committee_seed": 7,
                },
                optimizer_config={},
                training_config={"clip_grad": False},
            )

        load_source_mock.assert_called_once_with(
            "/tmp/source.ckpt",
            map_location="cpu",
        )
        self.assertIs(module.potential, source)
        self.assertEqual(len(module.potential.committee_readouts), 2)
        self.assertFalse(
            any(parameter.requires_grad for parameter in module.potential.readouts.parameters())
        )
        self.assertFalse(
            any(
                parameter.requires_grad
                for parameter in module.potential.node_embedding.parameters()
            )
        )
        self.assertTrue(
            any(
                parameter.requires_grad
                for parameter in module.potential.committee_readouts.parameters()
            )
        )

    def test_init_from_source_checkpoint_can_unfreeze_backbone_only(self):
        source = FakeReadoutPotential()

        with patch(
            "mace.tools.committee_init.load_source_potential",
            return_value=source,
        ):
            module = PotentialModule(
                model_config={
                    "source_checkpoint_path": "/tmp/source.ckpt",
                    "committee_size": 2,
                    "committee_train_backbone": True,
                },
                optimizer_config={},
                training_config={"clip_grad": False},
            )

        self.assertTrue(
            any(
                parameter.requires_grad
                for parameter in module.potential.node_embedding.parameters()
            )
        )
        self.assertFalse(
            any(parameter.requires_grad for parameter in module.potential.readouts.parameters())
        )
        self.assertTrue(
            any(
                parameter.requires_grad
                for parameter in module.potential.committee_readouts.parameters()
            )
        )

    def test_init_from_source_checkpoint_requires_committee_size(self):
        with self.assertRaisesRegex(ValueError, "committee_size"):
            PotentialModule(
                model_config={"source_checkpoint_path": "/tmp/source.ckpt"},
                optimizer_config={},
                training_config={"clip_grad": False},
            )

    def test_compute_loss_uses_committee_head_idx_when_present(self):
        module = make_module(FakeCommitteePotential())
        batch = make_batch(head_idx=1)

        loss, info = module.compute_loss(batch)

        expected_energy_loss = torch.nn.functional.mse_loss(
            module.potential.energy[1],
            batch.energy,
        )
        expected_force_loss = torch.nn.functional.mse_loss(
            module.potential.forces[1],
            batch.forces,
        )
        self.assertTrue(
            torch.equal(loss, expected_energy_loss + 100.0 * expected_force_loss)
        )
        self.assertEqual(info["Loss_E"], expected_energy_loss.item())
        self.assertEqual(info["Loss_F"], expected_force_loss.item())
        self.assertEqual(info["head-Loss_E"], expected_energy_loss.item())
        self.assertEqual(info["head-Loss_F"], expected_force_loss.item())
        self.assertEqual(
            info["head-totloss"],
            (expected_energy_loss + 100.0 * expected_force_loss).item(),
        )
        self.assertEqual(info["committee_head_idx"], 1.0)
        self.assertEqual(info["head_1-Loss_E"], expected_energy_loss.item())
        self.assertEqual(info["head_1-Loss_F"], expected_force_loss.item())
        self.assertEqual(
            info["head_1-totloss"],
            (expected_energy_loss + 100.0 * expected_force_loss).item(),
        )

    def test_compute_loss_accepts_routed_committee_output_with_head_indices(self):
        module = make_module(FakeRoutedCommitteePotential())
        batch = make_batch(head_idx=1)

        loss, info = module.compute_loss(batch)

        expected_energy_loss = torch.nn.functional.mse_loss(
            module.potential.energy[0],
            batch.energy,
        )
        expected_force_loss = torch.nn.functional.mse_loss(
            module.potential.forces[0],
            batch.forces,
        )
        self.assertTrue(
            torch.equal(loss, expected_energy_loss + 100.0 * expected_force_loss)
        )
        self.assertEqual(info["committee_head_idx"], 1.0)
        self.assertEqual(info["head_1-Loss_E"], expected_energy_loss.item())

    def test_compute_loss_uses_per_atom_energy_mse_for_routed_head(self):
        module = make_module(FakeCommitteePotentialVariableAtoms())
        batch = make_variable_atom_batch(head_idx=1)

        loss, info = module.compute_loss(batch)

        expected_energy_loss = expected_per_atom_energy_mse(
            batch,
            module.potential.energy[1],
        )
        expected_force_loss = torch.nn.functional.mse_loss(
            module.potential.forces[1],
            batch.forces,
        )
        self.assertTrue(
            torch.equal(loss, expected_energy_loss + 100.0 * expected_force_loss)
        )
        self.assertEqual(info["Loss_E"], expected_energy_loss.item())
        self.assertEqual(info["head-Loss_E"], expected_energy_loss.item())
        self.assertEqual(info["head_1-Loss_E"], expected_energy_loss.item())

    def test_training_step_logs_current_head_metrics_by_head_index(self):
        module = make_module(FakeCommitteePotential())
        batch = make_batch(head_idx=1)

        with patch.object(module, "log") as log_mock:
            module.training_step(batch, 0)

        logged = {
            call.args[0]: call.args[1]
            for call in log_mock.call_args_list
        }
        self.assertIn("train-committee_head_idx", logged)
        self.assertIn("train-head_1-Loss_E", logged)
        self.assertIn("train-head_1-Loss_F", logged)
        self.assertIn("train-head_1-totloss", logged)
        self.assertNotIn("train-head_0-Loss_E", logged)
        self.assertEqual(logged["train-committee_head_idx"], 1.0)

    def test_logger_metric_name_uses_train_val_namespaces(self):
        self.assertEqual(
            PotentialModule._logger_metric_name("train-head_1-Loss_E"),
            "train/head_1/Loss_E",
        )
        self.assertEqual(
            PotentialModule._logger_metric_name("val-committee-MAE_F_meV_A"),
            "val/committee/MAE_F_meV_A",
        )

    def test_external_train_metric_groups_average_global_and_keep_each_head(self):
        module = make_module(FakeCommitteePotential())

        groups = module._external_train_metric_groups([
            {
                "train-totloss": 10.0,
                "train-Loss_E": 2.0,
                "train-committee_head_idx": 0.0,
                "train-head_0-Loss_E": 3.0,
            },
            {
                "train-totloss": 14.0,
                "train-Loss_E": 6.0,
                "train-committee_head_idx": 1.0,
                "train-head_1-Loss_E": 5.0,
            },
        ])

        self.assertEqual(groups[0]["train-totloss"], 12.0)
        self.assertEqual(groups[0]["train-Loss_E"], 4.0)
        self.assertEqual(groups[1]["train-head_0-Loss_E"], 3.0)
        self.assertEqual(groups[2]["train-head_1-Loss_E"], 5.0)

    def test_external_train_metric_groups_average_same_head_across_ranks(self):
        module = make_module(FakeCommitteePotential())

        groups = module._external_train_metric_groups([
            {
                "train-totloss": 10.0,
                "train-Loss_F": 2.0,
                "train-committee_head_idx": 0.0,
                "train-head_0-Loss_F": 3.0,
                "train-head_0-totloss": 300.0,
            },
            {
                "train-totloss": 14.0,
                "train-Loss_F": 6.0,
                "train-committee_head_idx": 0.0,
                "train-head_0-Loss_F": 5.0,
                "train-head_0-totloss": 500.0,
            },
        ])

        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[0]["train-totloss"], 12.0)
        self.assertEqual(groups[0]["train-Loss_F"], 4.0)
        self.assertEqual(groups[1]["train-committee_head_idx"], 0.0)
        self.assertEqual(groups[1]["train-head_0-Loss_F"], 4.0)
        self.assertEqual(groups[1]["train-head_0-totloss"], 400.0)

    def test_external_logger_payload_adds_per_head_update_step(self):
        module = make_module(FakeCommitteePotential())
        metrics = {
            "train-totloss": torch.tensor(3.0),
            "train-committee_head_idx": 1.0,
            "train-head_1-Loss_E": 2.0,
            "train-head_1-Loss_F": 0.5,
        }

        first = module._external_logger_payload(metrics)
        second = module._external_logger_payload(metrics)

        self.assertEqual(first["trainer/global_step"], 0)
        self.assertEqual(first["train/head_1/update_step"], 1)
        self.assertEqual(first["train/head_1/Loss_E"], 2.0)
        self.assertEqual(second["train/head_1/update_step"], 2)

    def test_external_metric_steps_do_not_route_head_metrics_to_global_step(self):
        self.assertEqual(
            PotentialModule._metric_step_metric("train/head_0/totloss"),
            "train/head_0/update_step",
        )
        self.assertEqual(
            PotentialModule._metric_step_metric("train/head_0/Loss_F"),
            "train/head_0/update_step",
        )
        self.assertEqual(
            PotentialModule._metric_step_metric("train/head_0/update_step"),
            "trainer/global_step",
        )
        self.assertEqual(
            PotentialModule._metric_step_metric("train/Loss_F"),
            "trainer/global_step",
        )
        self.assertEqual(
            PotentialModule._metric_step_metric("val/committee/MAE_F_meV_A"),
            "epoch",
        )

    def test_committee_gradient_payload_logs_scalar_stats_on_current_head_step(self):
        module = make_module(FakeReadoutPotential())
        module.potential.committee_readouts = torch.nn.ModuleList([
            torch.nn.ModuleList([torch.nn.Linear(2, 1)]),
            torch.nn.ModuleList([torch.nn.Linear(2, 1)]),
        ])
        for parameter in module.potential.committee_readouts[1].parameters():
            parameter.grad = torch.full_like(parameter, 2.0)
        module._train_head_update_steps = {1: 3}

        payload = module._committee_gradient_logger_payload()

        self.assertNotIn("train/head_0/grad_norm", payload)
        self.assertEqual(payload["train/head_1/update_step"], 3)
        self.assertIn("train/head_1/grad_norm", payload)
        self.assertEqual(payload["train/head_1/grad_abs_mean"], 2.0)
        self.assertEqual(payload["train/head_1/grad_abs_max"], 2.0)

    def test_compute_loss_keeps_original_path_without_committee_head_idx(self):
        module = make_module(FakeSinglePotential())
        batch = make_batch()

        loss, info = module.compute_loss(batch)

        expected_energy_loss = torch.nn.functional.mse_loss(
            torch.tensor([3.0, 5.0]),
            batch.energy,
        )
        expected_force_loss = torch.nn.functional.mse_loss(
            torch.tensor([[2.0, 0.0, 0.0], [0.0, 3.0, 0.0]]),
            batch.forces,
        )
        self.assertTrue(
            torch.equal(loss, expected_energy_loss + 100.0 * expected_force_loss)
        )
        self.assertEqual(info["Loss_E"], expected_energy_loss.item())
        self.assertEqual(info["Loss_F"], expected_force_loss.item())


    def test_eval_compute_loss_uses_committee_mean_without_head_idx(self):
        module = make_module(FakeCommitteePotential())
        module.eval()
        batch = make_batch()

        loss, info = module.compute_loss(batch)

        expected_energy = module.potential.energy.mean(dim=0)
        expected_forces = module.potential.forces.mean(dim=0)
        expected_energy_loss = expected_per_atom_energy_mse(
            batch,
            expected_energy,
        )
        expected_force_loss = torch.nn.functional.mse_loss(
            expected_forces,
            batch.forces,
        )
        expected_energy_std = module.potential.energy.std(
            dim=0,
            unbiased=False,
        ).mean()
        expected_atom_force_uncertainty = module.potential.forces.std(
            dim=0,
            unbiased=False,
        ).mean(dim=-1)
        expected_force_std_mean = expected_atom_force_uncertainty.mean()
        expected_force_std_max = expected_atom_force_uncertainty.max()

        self.assertTrue(
            torch.equal(loss, expected_energy_loss + 100.0 * expected_force_loss)
        )
        self.assertEqual(info["Loss_E"], expected_energy_loss.item())
        self.assertEqual(info["Loss_F"], expected_force_loss.item())
        self.assertEqual(info["Committee_E_STD"], expected_energy_std.item())
        self.assertEqual(info["Committee_F_STD_MEAN"], expected_force_std_mean.item())
        self.assertEqual(info["Committee_F_STD_MAX"], expected_force_std_max.item())
        self.assertEqual(info["Committee_F_STD"], expected_force_std_max.item())

    def test_eval_compute_loss_adds_structure_calibration_values(self):
        module = make_module(FakeCommitteePotential())
        module.eval()
        batch = make_batch()

        _loss, info = module.compute_loss(batch)

        self.assertIn("committee-struct_uncertainty_max_values", info)
        self.assertIn("committee-struct_error_max_values", info)
        self.assertEqual(len(info["committee-struct_uncertainty_max_values"]), 2)
        self.assertEqual(len(info["committee-struct_error_max_values"]), 2)
        self.assertGreater(info["committee-struct_error_max_values"][1], 0.0)

    def test_committee_calibration_epoch_metrics_use_structure_level_rankings(self):
        module = make_module(FakeCommitteePotential())
        step_outputs = [
            {
                "val-committee-struct_uncertainty_max_values": [0.1, 0.3, 0.2],
                "val-committee-struct_error_max_values": [1.0, 3.0, 2.0],
                "val-committee-struct_uncertainty_mean_values": [0.2, 0.1, 0.3],
                "val-committee-struct_error_mean_values": [2.0, 1.0, 3.0],
            }
        ]

        metrics = module._committee_calibration_epoch_metrics(step_outputs)

        self.assertEqual(metrics["val-committee-calibration_structure_count"], 3.0)
        self.assertAlmostEqual(
            metrics["val-committee-struct_force_spearman_max"],
            1.0,
        )
        self.assertAlmostEqual(
            metrics["val-committee-struct_force_kendall_max"],
            1.0,
        )
        self.assertAlmostEqual(
            metrics["val-committee-struct_force_spearman_mean"],
            1.0,
        )

    def test_eval_committee_mean_metrics_use_mev_units(self):
        module = make_module(FakeCommitteePotentialVariableAtoms())
        module.eval()
        batch = make_variable_atom_batch()

        loss, info = module.compute_loss(batch)

        expected_energy = module.potential.energy.mean(dim=0)
        expected_forces = module.potential.forces.mean(dim=0)
        expected_energy_loss = expected_per_atom_energy_mse(
            batch,
            expected_energy,
        )
        expected_force_loss = torch.nn.functional.mse_loss(
            expected_forces,
            batch.forces,
        )

        self.assertTrue(
            torch.equal(loss, expected_energy_loss + 100.0 * expected_force_loss)
        )
        self.assertEqual(info["committee-Loss_E"], expected_energy_loss.item())
        self.assertEqual(info["committee-Loss_F"], expected_force_loss.item())
        self.assertEqual(
            info["committee-totloss"],
            (expected_energy_loss + 100.0 * expected_force_loss).item(),
        )
        self.assertEqual(info["committee-MAE_E_meV"], 6500.0)
        self.assertEqual(info["committee-MAE_E_per_atom_meV"], 4250.0)
        self.assertEqual(info["committee-MAE_F_meV_A"], 2000.0)

    def test_shared_eval_uses_head_and_committee_metric_names(self):
        module = make_module(FakeCommitteePotential())
        head_metrics = module._shared_eval(make_batch(head_idx=1), 0, "val")

        self.assertIn("val-head-Loss_E", head_metrics)
        self.assertIn("val-head-Loss_F", head_metrics)
        self.assertIn("val-head-totloss", head_metrics)
        self.assertNotIn("val-Loss_E", head_metrics)
        self.assertNotIn("val-routed-Loss_E", head_metrics)

        module.eval()
        committee_metrics = module._shared_eval(make_batch(), 0, "val")

        self.assertIn("val-committee-MAE_E_meV", committee_metrics)
        self.assertIn("val-committee-MAE_E_per_atom_meV", committee_metrics)
        self.assertIn("val-committee-MAE_F_meV_A", committee_metrics)
        self.assertIn("val-committee-totloss", committee_metrics)
        self.assertNotIn("val-Loss_E", committee_metrics)

    def test_training_committee_loss_requires_head_idx(self):
        module = make_module(FakeCommitteePotential())
        batch = make_batch()

        with self.assertRaisesRegex(RuntimeError, "committee_head_idx"):
            module.compute_loss(batch)


    def test_train_dataloader_defaults_to_round_robin_schedule(self):
        module = make_module(FakeSinglePotential())
        module.train_dataset = CommitteeBootstrapDataset(
            [
                torch_geometric.Data(x=torch.ones((1, 1)))
                for _ in range(6)
            ],
            committee_size=3,
            samples_per_head=4,
            seed=7,
        )
        module.training_config = {
            "bz": 2,
            "committee_bootstrap_shuffle_batches": True,
            "committee_bootstrap_seed": 13,
        }

        loader = module.train_dataloader()
        batch_heads = [get_batch_committee_head_idx(batch) for batch in loader]

        self.assertFalse(loader.batch_sampler.drop_last)
        self.assertEqual(batch_heads, [0, 1, 2, 0, 1, 2])

    def test_train_dataloader_uses_committee_batch_schedule_config(self):
        module = make_module(FakeSinglePotential())
        module.train_dataset = CommitteeBootstrapDataset(
            [
                torch_geometric.Data(x=torch.ones((1, 1)))
                for _ in range(6)
            ],
            committee_size=3,
            samples_per_head=4,
            seed=7,
        )
        module.training_config = {
            "bz": 2,
            "committee_batch_schedule": "round_robin",
            "committee_bootstrap_shuffle_batches": True,
            "committee_bootstrap_seed": 13,
        }

        loader = module.train_dataloader()
        batch_heads = [get_batch_committee_head_idx(batch) for batch in loader]

        self.assertEqual(batch_heads, [0, 1, 2, 0, 1, 2])

    def test_setup_builds_validation_head_dataset_with_matching_sampling(self):
        module = make_module(FakeSinglePotential())
        module.r_max = 5.0
        module.z_table = None
        module.training_config = {
            "datadir": "/tmp/data",
            "bz": 2,
            "committee_bootstrap": True,
            "committee_size": 3,
            "committee_bootstrap_sample_fraction": 0.5,
            "committee_data_strategy": "bootstrap",
            "committee_bootstrap_seed": 13,
        }
        train_dataset = [
            torch_geometric.Data(x=torch.ones((1, 1)))
            for _ in range(8)
        ]
        val_dataset = [
            torch_geometric.Data(x=torch.ones((1, 1)))
            for _ in range(6)
        ]

        with patch(
            "mace.mace_module.data.dataset_from_sharded_hdf5",
            side_effect=[train_dataset, val_dataset],
        ):
            module.setup("fit")

        expected_val_head_dataset = CommitteeBootstrapDataset(
            val_dataset,
            committee_size=3,
            sample_fraction=0.5,
            strategy="bootstrap",
            seed=13,
        )
        self.assertIs(module.val_dataset, val_dataset)
        self.assertEqual(
            module.val_head_dataset.source_indices_by_head,
            expected_val_head_dataset.source_indices_by_head,
        )

    def test_val_dataloader_keeps_committee_eval_and_adds_head_eval_loader(self):
        module = make_module(FakeSinglePotential())
        module.val_dataset = [
            torch_geometric.Data(x=torch.ones((1, 1)))
            for _ in range(6)
        ]
        module.val_head_dataset = CommitteeBootstrapDataset(
            module.val_dataset,
            committee_size=3,
            sample_fraction=0.5,
            strategy="bootstrap",
            seed=13,
        )
        module.training_config = {
            "bz": 2,
            "committee_batch_schedule": "round_robin",
            "committee_bootstrap_shuffle_batches": True,
            "committee_bootstrap_seed": 13,
        }

        loaders = module.val_dataloader()

        self.assertEqual(len(loaders), 2)
        self.assertIsNone(get_batch_committee_head_idx(next(iter(loaders[0]))))
        self.assertEqual(get_batch_committee_head_idx(next(iter(loaders[1]))), 0)

    def test_trainer_fit_smoke_runs_with_committee_train_and_validation(self):
        module = make_module(FakeCommitteePotential())
        dataset = [
            torch_geometric.Data(
                x=torch.ones((1, 1)),
                energy=torch.tensor(2.0),
                forces=torch.tensor([[1.0, 0.0, 0.0]]),
            ),
            torch_geometric.Data(
                x=torch.ones((1, 1)),
                energy=torch.tensor(4.0),
                forces=torch.tensor([[0.0, 1.0, 0.0]]),
            ),
        ]
        module.r_max = 5.0
        module.z_table = None
        module.optimizer_config = {"lr": 1.0e-4}
        module.training_config = {
            "datadir": "/tmp/data",
            "bz": 2,
            "lr_schedule_type": None,
            "committee_bootstrap": True,
            "committee_size": 3,
            "committee_bootstrap_samples_per_head": 2,
            "committee_validation_samples_per_head": 2,
            "committee_batch_schedule": "round_robin",
            "committee_bootstrap_shuffle_batches": False,
            "committee_bootstrap_seed": 7,
        }
        module.clip_grad = False

        with tempfile.TemporaryDirectory() as tmpdir:
            trainer = Trainer(
                accelerator="cpu",
                devices=1,
                default_root_dir=tmpdir,
                enable_checkpointing=False,
                enable_model_summary=False,
                enable_progress_bar=False,
                logger=False,
                limit_train_batches=1,
                limit_val_batches=1,
                max_epochs=1,
                num_sanity_val_steps=0,
            )
            with patch(
                "mace.mace_module.data.dataset_from_sharded_hdf5",
                side_effect=[dataset, dataset],
            ):
                trainer.fit(module)

        self.assertIn("val-head-totloss", trainer.callback_metrics)
        self.assertIn("val-committee-MAE_F_meV_A", trainer.callback_metrics)

    def test_average_eval_metrics_uses_global_counts_for_committee_and_head_metrics(self):
        metrics = PotentialModule._average_eval_metrics([
            {
                "val-committee-MAE_E_meV": 1000.0,
                "val-committee-MAE_E_per_atom_meV": 1000.0,
                "val-committee-MAE_F_meV_A": 1000.0,
                "val-committee-Loss_E": 4.0,
                "val-committee-Loss_F": 9.0,
                "val-committee-totloss": 904.0,
                "val-committee-energy_abs_error_sum": 1.0,
                "val-committee-energy_per_atom_abs_error_sum": 1.0,
                "val-committee-energy_sq_error_sum": 4.0,
                "val-committee-energy_error_count": 1.0,
                "val-committee-force_abs_error_sum": 3.0,
                "val-committee-force_sq_error_sum": 27.0,
                "val-committee-force_error_count": 3.0,
                "val-head-Loss_E": 4.0,
                "val-head-Loss_F": 9.0,
                "val-head-totloss": 904.0,
                "val-head-energy_abs_error_sum": 1.0,
                "val-head-energy_per_atom_abs_error_sum": 1.0,
                "val-head-energy_sq_error_sum": 4.0,
                "val-head-energy_error_count": 1.0,
                "val-head-force_abs_error_sum": 3.0,
                "val-head-force_sq_error_sum": 27.0,
                "val-head-force_error_count": 3.0,
            },
            {
                "val-committee-MAE_E_meV": 333.0,
                "val-committee-MAE_E_per_atom_meV": 333.0,
                "val-committee-MAE_F_meV_A": 333.0,
                "val-committee-Loss_E": 2.0,
                "val-committee-Loss_F": 3.0,
                "val-committee-totloss": 302.0,
                "val-committee-energy_abs_error_sum": 1.0,
                "val-committee-energy_per_atom_abs_error_sum": 1.0,
                "val-committee-energy_sq_error_sum": 6.0,
                "val-committee-energy_error_count": 3.0,
                "val-committee-force_abs_error_sum": 3.0,
                "val-committee-force_sq_error_sum": 18.0,
                "val-committee-force_error_count": 9.0,
                "val-head-Loss_E": 2.0,
                "val-head-Loss_F": 3.0,
                "val-head-totloss": 302.0,
                "val-head-energy_abs_error_sum": 1.0,
                "val-head-energy_per_atom_abs_error_sum": 1.0,
                "val-head-energy_sq_error_sum": 6.0,
                "val-head-energy_error_count": 3.0,
                "val-head-force_abs_error_sum": 3.0,
                "val-head-force_sq_error_sum": 18.0,
                "val-head-force_error_count": 9.0,
            },
        ])

        self.assertEqual(metrics["val-committee-MAE_E_eV"], 0.5)
        self.assertEqual(metrics["val-committee-MAE_E_per_atom_eV"], 0.5)
        self.assertEqual(metrics["val-committee-MAE_F_eV_A"], 0.5)
        self.assertEqual(metrics["val-committee-MAE_E_meV"], 500.0)
        self.assertEqual(metrics["val-committee-MAE_E_per_atom_meV"], 500.0)
        self.assertEqual(metrics["val-committee-MAE_F_meV_A"], 500.0)
        self.assertEqual(metrics["val-committee-Loss_E"], 2.5)
        self.assertEqual(metrics["val-committee-Loss_F"], 3.75)
        self.assertEqual(metrics["val-committee-totloss"], 377.5)
        self.assertEqual(metrics["val-head-MAE_E_eV"], 0.5)
        self.assertEqual(metrics["val-head-MAE_E_per_atom_eV"], 0.5)
        self.assertEqual(metrics["val-head-MAE_F_eV_A"], 0.5)
        self.assertEqual(metrics["val-head-Loss_E"], 2.5)
        self.assertEqual(metrics["val-head-Loss_F"], 3.75)
        self.assertEqual(metrics["val-head-totloss"], 377.5)
        self.assertNotIn("val-committee-energy_abs_error_sum", metrics)
        self.assertNotIn("val-head-energy_sq_error_sum", metrics)

    def test_average_eval_metrics_uses_configurable_loss_weights(self):
        metrics = PotentialModule._average_eval_metrics(
            [
                {
                    "val-committee-energy_sq_error_sum": 4.0,
                    "val-committee-energy_error_count": 2.0,
                    "val-committee-force_sq_error_sum": 9.0,
                    "val-committee-force_error_count": 3.0,
                    "val-head-energy_sq_error_sum": 4.0,
                    "val-head-energy_error_count": 2.0,
                    "val-head-force_sq_error_sum": 9.0,
                    "val-head-force_error_count": 3.0,
                }
            ],
            energy_weight=2.0,
            forces_weight=40.0,
        )

        self.assertEqual(metrics["val-committee-Loss_E"], 2.0)
        self.assertEqual(metrics["val-committee-Loss_F"], 3.0)
        self.assertEqual(metrics["val-committee-totloss"], 124.0)
        self.assertEqual(metrics["val-head-Loss_E"], 2.0)
        self.assertEqual(metrics["val-head-Loss_F"], 3.0)
        self.assertEqual(metrics["val-head-totloss"], 124.0)

    def test_average_eval_metrics_uses_global_counts_for_per_head_metrics(self):
        metrics = PotentialModule._average_eval_metrics([
            {
                "val-head_0-Loss_E": 4.0,
                "val-head_0-Loss_F": 9.0,
                "val-head_0-totloss": 904.0,
                "val-head_0-energy_abs_error_sum": 1.0,
                "val-head_0-energy_per_atom_abs_error_sum": 1.0,
                "val-head_0-energy_sq_error_sum": 4.0,
                "val-head_0-energy_error_count": 1.0,
                "val-head_0-force_abs_error_sum": 3.0,
                "val-head_0-force_sq_error_sum": 27.0,
                "val-head_0-force_error_count": 3.0,
            },
            {
                "val-head_0-Loss_E": 2.0,
                "val-head_0-Loss_F": 3.0,
                "val-head_0-totloss": 302.0,
                "val-head_0-energy_abs_error_sum": 1.0,
                "val-head_0-energy_per_atom_abs_error_sum": 1.0,
                "val-head_0-energy_sq_error_sum": 6.0,
                "val-head_0-energy_error_count": 3.0,
                "val-head_0-force_abs_error_sum": 3.0,
                "val-head_0-force_sq_error_sum": 18.0,
                "val-head_0-force_error_count": 9.0,
            },
            {
                "val-head_1-Loss_E": 9.0,
                "val-head_1-Loss_F": 2.0,
                "val-head_1-totloss": 209.0,
                "val-head_1-energy_abs_error_sum": 3.0,
                "val-head_1-energy_per_atom_abs_error_sum": 3.0,
                "val-head_1-energy_sq_error_sum": 18.0,
                "val-head_1-energy_error_count": 2.0,
                "val-head_1-force_abs_error_sum": 6.0,
                "val-head_1-force_sq_error_sum": 12.0,
                "val-head_1-force_error_count": 6.0,
            },
        ])

        self.assertEqual(metrics["val-head_0-MAE_E_eV"], 0.5)
        self.assertEqual(metrics["val-head_0-MAE_E_per_atom_eV"], 0.5)
        self.assertEqual(metrics["val-head_0-MAE_F_eV_A"], 0.5)
        self.assertEqual(metrics["val-head_0-Loss_E"], 2.5)
        self.assertEqual(metrics["val-head_0-Loss_F"], 3.75)
        self.assertEqual(metrics["val-head_0-totloss"], 377.5)
        self.assertEqual(metrics["val-head_1-MAE_E_eV"], 1.5)
        self.assertEqual(metrics["val-head_1-MAE_E_per_atom_eV"], 1.5)
        self.assertEqual(metrics["val-head_1-MAE_F_eV_A"], 1.0)
        self.assertEqual(metrics["val-head_1-Loss_E"], 9.0)
        self.assertEqual(metrics["val-head_1-Loss_F"], 2.0)
        self.assertEqual(metrics["val-head_1-totloss"], 209.0)
        self.assertNotIn("val-head_0-energy_sq_error_sum", metrics)
        self.assertNotIn("val-head_1-force_error_count", metrics)

    def test_compute_loss_rejects_mixed_committee_heads(self):
        module = make_module(FakeCommitteePotential())
        batch = torch_geometric.Batch.from_data_list(
            [
                torch_geometric.Data(
                    x=torch.ones((1, 1)),
                    energy=torch.tensor(2.0),
                    forces=torch.tensor([[1.0, 0.0, 0.0]]),
                    committee_head_idx=torch.tensor(0),
                ),
                torch_geometric.Data(
                    x=torch.ones((1, 1)),
                    energy=torch.tensor(4.0),
                    forces=torch.tensor([[0.0, 1.0, 0.0]]),
                    committee_head_idx=torch.tensor(1),
                ),
            ]
        )

        with self.assertRaisesRegex(ValueError, "single committee head"):
            module.compute_loss(batch)


if __name__ == "__main__":
    unittest.main()
