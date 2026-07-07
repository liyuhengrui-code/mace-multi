from pathlib import Path
import unittest

import numpy as np
import torch

from mace.data import AtomicData, Configuration
from mace.modules.models import ScaleShiftMACE
from mace.tools import AtomicNumberTable, torch_geometric
from mace.tools.committee_init import (
    attach_committee_readouts,
    count_trainable_parameters,
    create_committee_readouts,
    freeze_backbone,
    freeze_module,
    freeze_original_readouts,
    freeze_source_model_for_committee,
    load_source_potential,
    unfreeze_backbone_for_committee,
    unfreeze_module,
)
from mace.tools.committee_loss import (
    committee_head_energy_forces_loss,
    committee_head_energy_loss,
)


CKPT_PATH = (
    Path(__file__).resolve().parents[3] / "ckpt" / "mace (1).ckpt"
)


class CommitteeInitTest(unittest.TestCase):
    def make_water_batch(self, model):
        z_table = AtomicNumberTable([int(z) for z in model.atomic_numbers.tolist()])
        config = Configuration(
            atomic_numbers=np.array([8, 1, 1]),
            positions=np.array(
                [
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.96],
                    [0.0, 0.76, -0.24],
                ]
            ),
            energy=0.0,
            forces=np.zeros((3, 3)),
            pbc=(False, False, False),
            head="Default",
        )
        atomic_data = AtomicData.from_config(
            config,
            z_table=z_table,
            cutoff=float(model.r_max),
            heads=["Default"],
        )
        loader = torch_geometric.DataLoader([atomic_data], batch_size=1, shuffle=False)
        return next(iter(loader))

    def assert_module_requires_grad(self, module, expected):
        parameters = list(module.parameters())
        if not parameters:
            self.assertEqual(count_trainable_parameters(module), 0)
            return
        self.assertTrue(
            all(parameter.requires_grad is expected for parameter in parameters)
        )

    def assert_parameters_equal(self, left, right):
        for left_parameter, right_parameter in zip(left.parameters(), right.parameters()):
            self.assertTrue(
                torch.equal(
                    left_parameter.detach().cpu(),
                    right_parameter.detach().cpu(),
                )
            )

    def make_simple_readouts(self):
        readouts = torch.nn.ModuleList([
            torch.nn.Linear(3, 2),
            torch.nn.Sequential(
                torch.nn.Linear(2, 2),
                torch.nn.SiLU(),
                torch.nn.Linear(2, 1),
            ),
        ])
        value = 0.0
        with torch.no_grad():
            for parameter in readouts.parameters():
                values = torch.arange(
                    value,
                    value + parameter.numel(),
                    dtype=parameter.dtype,
                ).reshape_as(parameter)
                parameter.copy_(values / 100.0)
                value += parameter.numel()
        return readouts

    def assert_any_parameter_differs(self, left, right):
        self.assertTrue(
            any(
                not torch.equal(
                    left_parameter.detach().cpu(),
                    right_parameter.detach().cpu(),
                )
                for left_parameter, right_parameter in zip(
                    left.parameters(),
                    right.parameters(),
                )
            )
        )

    def assert_all_parameters_are_close_but_not_equal(self, source, clone):
        found_difference = False
        for source_parameter, clone_parameter in zip(source.parameters(), clone.parameters()):
            delta = (source_parameter.detach() - clone_parameter.detach()).abs()
            if delta.numel() > 0 and torch.any(delta > 0.0):
                found_difference = True
            self.assertLess(float(delta.max().item()), 1.0e-3)
        self.assertTrue(found_difference)

    def assert_trainable_parameters_are_committee_readouts(self, model):
        self.assertEqual(
            count_trainable_parameters(model),
            count_trainable_parameters(model.committee_readouts),
        )
        self.assertEqual(count_trainable_parameters(model.readouts), 0)

    def assert_module_has_no_gradients(self, module):
        for parameter in module.parameters():
            if parameter.grad is not None:
                self.assertTrue(torch.equal(parameter.grad, torch.zeros_like(parameter.grad)))

    def assert_module_has_any_gradient(self, module):
        self.assertTrue(
            any(
                parameter.grad is not None
                and not torch.equal(parameter.grad, torch.zeros_like(parameter.grad))
                for parameter in module.parameters()
            )
        )

    @unittest.skipUnless(CKPT_PATH.exists(), "source checkpoint is not available")
    def test_load_source_potential_returns_finetuned_mace_model(self):
        model = load_source_potential(CKPT_PATH, map_location="cpu")

        self.assertIsInstance(model, ScaleShiftMACE)
        self.assertEqual(len(model.readouts), 2)
        self.assertEqual(
            model.atomic_numbers.tolist(),
            [1, 6, 7, 8, 9, 15, 16, 17, 35, 53],
        )

    @unittest.skipUnless(CKPT_PATH.exists(), "source checkpoint is not available")
    def test_freeze_module_disables_all_parameter_gradients(self):
        model = load_source_potential(CKPT_PATH, map_location="cpu")

        freeze_module(model)

        self.assertTrue(
            all(not parameter.requires_grad for parameter in model.parameters())
        )

    @unittest.skipUnless(CKPT_PATH.exists(), "source checkpoint is not available")
    def test_freeze_backbone_leaves_original_readouts_trainable(self):
        model = load_source_potential(CKPT_PATH, map_location="cpu")
        unfreeze_module(model)

        freeze_backbone(model)

        self.assert_module_requires_grad(model.node_embedding, False)
        self.assert_module_requires_grad(model.radial_embedding, False)
        self.assert_module_requires_grad(model.interactions, False)
        self.assert_module_requires_grad(model.products, False)
        self.assert_module_requires_grad(model.readouts, True)

    @unittest.skipUnless(CKPT_PATH.exists(), "source checkpoint is not available")
    def test_freeze_original_readouts_leaves_backbone_trainable(self):
        model = load_source_potential(CKPT_PATH, map_location="cpu")
        unfreeze_module(model)

        freeze_original_readouts(model)

        self.assert_module_requires_grad(model.readouts, False)
        self.assert_module_requires_grad(model.node_embedding, True)
        self.assert_module_requires_grad(model.interactions, True)

    @unittest.skipUnless(CKPT_PATH.exists(), "source checkpoint is not available")
    def test_freeze_source_model_for_committee_freezes_existing_parameters(self):
        model = load_source_potential(CKPT_PATH, map_location="cpu")
        unfreeze_module(model)
        self.assertGreater(count_trainable_parameters(model), 0)

        freeze_source_model_for_committee(model)

        self.assertEqual(count_trainable_parameters(model), 0)

    @unittest.skipUnless(CKPT_PATH.exists(), "source checkpoint is not available")
    def test_create_committee_readouts_clones_structure_and_randomizes_weights(self):
        model = load_source_potential(CKPT_PATH, map_location="cpu")

        committee_readouts = create_committee_readouts(
            model.readouts,
            committee_size=8,
            seed=7,
        )

        self.assertIsInstance(committee_readouts, torch.nn.ModuleList)
        self.assertEqual(len(committee_readouts), 8)
        for readout_stack in committee_readouts:
            self.assertIsInstance(readout_stack, torch.nn.ModuleList)
            self.assertEqual(len(readout_stack), len(model.readouts))
            for source_readout, cloned_readout in zip(model.readouts, readout_stack):
                self.assertIs(type(cloned_readout), type(source_readout))
                self.assertEqual(
                    set(cloned_readout.state_dict()),
                    set(source_readout.state_dict()),
                )
                for (source_name, source_parameter), (clone_name, clone_parameter) in zip(
                    source_readout.named_parameters(),
                    cloned_readout.named_parameters(),
                ):
                    self.assertEqual(source_name, clone_name)
                    self.assertTrue(clone_parameter.requires_grad)
                    self.assertNotEqual(
                        source_parameter.untyped_storage().data_ptr(),
                        clone_parameter.untyped_storage().data_ptr(),
                    )
                    if source_parameter.numel() > 0:
                        self.assertFalse(
                            torch.equal(
                                source_parameter.detach(),
                                clone_parameter.detach(),
                            )
                        )

    def test_create_committee_readouts_can_copy_original_readouts_with_seeded_noise(self):
        source_readouts = self.make_simple_readouts()

        first = create_committee_readouts(
            source_readouts,
            committee_size=3,
            seed=17,
            init_strategy="copy_original_noise",
            noise_std=1.0e-6,
        )
        second = create_committee_readouts(
            source_readouts,
            committee_size=3,
            seed=17,
            init_strategy="copy_original_noise",
            noise_std=1.0e-6,
        )
        different_seed = create_committee_readouts(
            source_readouts,
            committee_size=3,
            seed=18,
            init_strategy="copy_original_noise",
            noise_std=1.0e-6,
        )

        self.assert_parameters_equal(first, second)
        self.assert_any_parameter_differs(first, different_seed)
        self.assertEqual(len(first), 3)
        for readout_stack in first:
            self.assertEqual(len(readout_stack), len(source_readouts))
            self.assert_all_parameters_are_close_but_not_equal(
                source_readouts,
                readout_stack,
            )
            for source_readout, cloned_readout in zip(source_readouts, readout_stack):
                self.assertIs(type(cloned_readout), type(source_readout))
                self.assertEqual(
                    set(cloned_readout.state_dict()),
                    set(source_readout.state_dict()),
                )
                for source_parameter, clone_parameter in zip(
                    source_readout.parameters(),
                    cloned_readout.parameters(),
                ):
                    self.assertTrue(clone_parameter.requires_grad)
                    self.assertNotEqual(
                        source_parameter.untyped_storage().data_ptr(),
                        clone_parameter.untyped_storage().data_ptr(),
                    )
        self.assert_any_parameter_differs(first[0], first[1])

    def test_create_committee_readouts_rejects_ambiguous_copy_noise_std_init(self):
        with self.assertRaisesRegex(ValueError, "committee_init_std"):
            create_committee_readouts(
                self.make_simple_readouts(),
                committee_size=1,
                init_strategy="copy_original_noise",
                init_std=1.0,
            )

    @unittest.skipUnless(CKPT_PATH.exists(), "source checkpoint is not available")
    def test_create_committee_readouts_supports_default_initializer(self):
        model = load_source_potential(CKPT_PATH, map_location="cpu")

        first = create_committee_readouts(
            model.readouts,
            committee_size=2,
            seed=7,
            init_std=None,
        )
        second = create_committee_readouts(
            model.readouts,
            committee_size=2,
            seed=7,
            init_std=None,
        )
        different_seed = create_committee_readouts(
            model.readouts,
            committee_size=2,
            seed=8,
            init_std=None,
        )

        self.assert_parameters_equal(first, second)
        self.assertTrue(
            any(
                not torch.equal(
                    left_parameter.detach(),
                    right_parameter.detach(),
                )
                for left_parameter, right_parameter in zip(
                    first[0].parameters(),
                    first[1].parameters(),
                )
            )
        )
        self.assertTrue(
            any(
                not torch.equal(
                    left_parameter.detach(),
                    right_parameter.detach(),
                )
                for left_parameter, right_parameter in zip(
                    first.parameters(),
                    different_seed.parameters(),
                )
            )
        )

    @unittest.skipUnless(
        CKPT_PATH.exists() and torch.cuda.is_available(),
        "source checkpoint and CUDA are required",
    )
    def test_create_committee_readouts_is_seed_reproducible_on_cuda(self):
        model = load_source_potential(CKPT_PATH, map_location="cuda:0")

        first = create_committee_readouts(model.readouts, committee_size=2, seed=7)
        second = create_committee_readouts(model.readouts, committee_size=2, seed=7)
        different_seed = create_committee_readouts(
            model.readouts,
            committee_size=2,
            seed=8,
        )

        self.assertEqual(
            {parameter.device.type for parameter in first.parameters()},
            {"cuda"},
        )
        self.assert_parameters_equal(first, second)
        self.assertTrue(
            any(
                not torch.equal(
                    left_parameter.detach().cpu(),
                    right_parameter.detach().cpu(),
                )
                for left_parameter, right_parameter in zip(
                    first.parameters(),
                    different_seed.parameters(),
                )
            )
        )

    @unittest.skipUnless(CKPT_PATH.exists(), "source checkpoint is not available")
    def test_attach_committee_readouts_uses_requested_committee_size(self):
        model = load_source_potential(CKPT_PATH, map_location="cpu")

        attach_committee_readouts(model, committee_size=3, seed=7)

        self.assertEqual(len(model.committee_readouts), 3)
        self.assert_trainable_parameters_are_committee_readouts(model)

        attach_committee_readouts(model, committee_size=5, seed=7)

        self.assertEqual(len(model.committee_readouts), 5)
        self.assert_trainable_parameters_are_committee_readouts(model)

    @unittest.skipUnless(CKPT_PATH.exists(), "source checkpoint is not available")
    def test_unfreeze_backbone_for_committee_keeps_original_readouts_frozen(self):
        model = load_source_potential(CKPT_PATH, map_location="cpu")
        attach_committee_readouts(model, committee_size=2, seed=7)

        unfreeze_backbone_for_committee(model)

        self.assert_module_requires_grad(model.node_embedding, True)
        self.assert_module_requires_grad(model.interactions, True)
        self.assert_module_requires_grad(model.products, True)
        self.assert_module_requires_grad(model.readouts, False)
        self.assert_module_requires_grad(model.committee_readouts, True)
        self.assertGreater(
            count_trainable_parameters(model),
            count_trainable_parameters(model.committee_readouts),
        )

    @unittest.skipUnless(CKPT_PATH.exists(), "source checkpoint is not available")
    def test_forward_returns_committee_energy_outputs(self):
        model = load_source_potential(CKPT_PATH, map_location="cpu")
        attach_committee_readouts(model, committee_size=3, seed=7)
        batch = self.make_water_batch(model)

        output = model(batch.to_dict(), compute_force=False)

        self.assertIn("committee", output)
        self.assertIn("energy", output["committee"])
        self.assertEqual(output["committee"]["energy"].shape, (3, batch.num_graphs))
        self.assertEqual(output["energy"].shape, (batch.num_graphs,))

    @unittest.skipUnless(CKPT_PATH.exists(), "source checkpoint is not available")
    def test_forward_routes_committee_head_idx_to_single_head(self):
        model = load_source_potential(CKPT_PATH, map_location="cpu")
        attach_committee_readouts(model, committee_size=3, seed=7)
        batch = self.make_water_batch(model)
        data = batch.to_dict()
        data["committee_head_idx"] = torch.tensor([2])

        output = model(data, compute_force=False)

        self.assertEqual(output["committee"]["energy"].shape, (1, batch.num_graphs))
        self.assertTrue(
            torch.equal(output["committee"]["head_indices"], torch.tensor([2]))
        )

    @unittest.skipUnless(CKPT_PATH.exists(), "source checkpoint is not available")
    def test_forward_returns_committee_force_outputs(self):
        model = load_source_potential(CKPT_PATH, map_location="cpu")
        attach_committee_readouts(model, committee_size=3, seed=7)
        batch = self.make_water_batch(model)

        output = model(batch.to_dict(), compute_force=True)

        self.assertIn("committee", output)
        self.assertIn("forces", output["committee"])
        self.assertEqual(
            output["committee"]["forces"].shape,
            (3, batch.positions.shape[0], 3),
        )
        self.assertEqual(output["forces"].shape, batch.forces.shape)

    @unittest.skipUnless(CKPT_PATH.exists(), "source checkpoint is not available")
    def test_committee_head_energy_loss_backpropagates_only_selected_head(self):
        model = load_source_potential(CKPT_PATH, map_location="cpu")
        attach_committee_readouts(model, committee_size=3, seed=7)
        batch = self.make_water_batch(model)
        output = model(batch.to_dict(), compute_force=False)

        loss = committee_head_energy_loss(output, batch, head_idx=1)
        loss.backward()

        self.assert_module_has_no_gradients(model.readouts)
        self.assert_module_has_no_gradients(model.committee_readouts[0])
        self.assert_module_has_any_gradient(model.committee_readouts[1])
        self.assert_module_has_no_gradients(model.committee_readouts[2])

    @unittest.skipUnless(CKPT_PATH.exists(), "source checkpoint is not available")
    def test_committee_head_energy_forces_loss_backpropagates_only_selected_head(self):
        model = load_source_potential(CKPT_PATH, map_location="cpu")
        attach_committee_readouts(model, committee_size=3, seed=7)
        batch = self.make_water_batch(model)
        output = model(batch.to_dict(), compute_force=True, training=True)

        loss = committee_head_energy_forces_loss(output, batch, head_idx=1)
        loss.backward()

        self.assert_module_has_no_gradients(model.readouts)
        self.assert_module_has_no_gradients(model.committee_readouts[0])
        self.assert_module_has_any_gradient(model.committee_readouts[1])
        self.assert_module_has_no_gradients(model.committee_readouts[2])

    @unittest.skipUnless(CKPT_PATH.exists(), "source checkpoint is not available")
    def test_forward_rejects_committee_readout_stack_length_mismatch(self):
        model = load_source_potential(CKPT_PATH, map_location="cpu")
        attach_committee_readouts(model, committee_size=1, seed=7)
        model.committee_readouts[0] = torch.nn.ModuleList(
            list(model.committee_readouts[0])[:-1]
        )
        batch = self.make_water_batch(model)

        with self.assertRaisesRegex(RuntimeError, "committee readout stack length"):
            model(batch.to_dict(), compute_force=False)

    @unittest.skipUnless(CKPT_PATH.exists(), "source checkpoint is not available")
    def test_forward_rejects_committee_readout_with_multiple_outputs(self):
        class TwoOutputReadout(torch.nn.Module):
            def forward(self, x, heads=None):
                return x.new_zeros((x.shape[0], 2))

        model = load_source_potential(CKPT_PATH, map_location="cpu")
        attach_committee_readouts(model, committee_size=1, seed=7)
        model.committee_readouts[0][0] = TwoOutputReadout()
        batch = self.make_water_batch(model)

        with self.assertRaisesRegex(RuntimeError, "single scalar per node"):
            model(batch.to_dict(), compute_force=False)

    @unittest.skipUnless(CKPT_PATH.exists(), "source checkpoint is not available")
    def test_forward_handles_empty_committee_readouts(self):
        model = load_source_potential(CKPT_PATH, map_location="cpu")
        model.committee_readouts = torch.nn.ModuleList()
        batch = self.make_water_batch(model)

        output = model(batch.to_dict(), compute_force=False)

        self.assertIn("committee", output)
        self.assertEqual(output["committee"]["energy"].shape, (0, batch.num_graphs))
        self.assertIsNone(output["committee"]["forces"])

    @unittest.skipUnless(CKPT_PATH.exists(), "source checkpoint is not available")
    def test_forward_rejects_committee_contribution_shape_mismatch(self):
        class ExtraDimReadout(torch.nn.Module):
            def forward(self, x, heads=None):
                return x.new_zeros((x.shape[0], 1, 1))

        model = load_source_potential(CKPT_PATH, map_location="cpu")
        attach_committee_readouts(model, committee_size=1, seed=7)
        model.committee_readouts[0][0] = ExtraDimReadout()
        batch = self.make_water_batch(model)

        with self.assertRaisesRegex(RuntimeError, "committee energy shape mismatch"):
            model(batch.to_dict(), compute_force=False)


if __name__ == "__main__":
    unittest.main()
