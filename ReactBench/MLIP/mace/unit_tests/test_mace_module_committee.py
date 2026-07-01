import unittest
from unittest.mock import patch

import torch
from pytorch_lightning import LightningModule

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


class FakeSinglePotential(torch.nn.Module):
    def forward(self, batch, training=False):
        return {
            "energy": torch.tensor([3.0, 5.0]),
            "forces": torch.tensor([[2.0, 0.0, 0.0], [0.0, 3.0, 0.0]]),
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
        expected_energy_loss = torch.nn.functional.mse_loss(
            expected_energy,
            batch.energy,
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

    def test_training_committee_loss_requires_head_idx(self):
        module = make_module(FakeCommitteePotential())
        batch = make_batch()

        with self.assertRaisesRegex(RuntimeError, "committee_head_idx"):
            module.compute_loss(batch)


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
