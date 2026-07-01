import unittest

import torch

from mace.modules.loss import mean_squared_error_energy
from mace.tools.committee_loss import (
    committee_head_energy_forces_loss,
    committee_head_energy_loss,
)


class CommitteeHeadEnergyLossTest(unittest.TestCase):
    def test_loss_uses_only_requested_head(self):
        committee_energy = torch.tensor(
            [
                [1.0, 2.0],
                [3.0, 5.0],
                [10.0, 10.0],
            ],
            requires_grad=True,
        )
        ref = {"energy": torch.tensor([2.0, 4.0])}

        loss = committee_head_energy_loss(
            {"committee": {"energy": committee_energy}},
            ref,
            head_idx=1,
        )

        expected = mean_squared_error_energy(
            ref=ref,
            pred={"energy": committee_energy[1]},
        )
        self.assertTrue(torch.equal(loss, expected))

        loss.backward()

        self.assertTrue(torch.equal(committee_energy.grad[0], torch.zeros(2)))
        self.assertFalse(torch.equal(committee_energy.grad[1], torch.zeros(2)))
        self.assertTrue(torch.equal(committee_energy.grad[2], torch.zeros(2)))

    def test_loss_rejects_target_shape_mismatch(self):
        committee_energy = torch.zeros((2, 3))
        ref = {"energy": torch.zeros((3, 1))}

        with self.assertRaisesRegex(RuntimeError, "target energy shape"):
            committee_head_energy_loss(
                {"committee": {"energy": committee_energy}},
                ref,
                head_idx=0,
            )

    def test_loss_rejects_head_index_out_of_range(self):
        committee_energy = torch.zeros((2, 3))
        ref = {"energy": torch.zeros(3)}

        with self.assertRaisesRegex(IndexError, "head_idx"):
            committee_head_energy_loss(
                {"committee": {"energy": committee_energy}},
                ref,
                head_idx=2,
            )

    def test_energy_forces_loss_uses_only_requested_head(self):
        committee_energy = torch.tensor(
            [
                [1.0, 2.0],
                [3.0, 5.0],
                [10.0, 10.0],
            ],
            requires_grad=True,
        )
        committee_forces = torch.tensor(
            [
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                [[2.0, 0.0, 0.0], [0.0, 3.0, 0.0]],
                [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]],
            ],
            requires_grad=True,
        )
        ref = {
            "energy": torch.tensor([2.0, 4.0]),
            "forces": torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        }

        loss = committee_head_energy_forces_loss(
            {
                "committee": {
                    "energy": committee_energy,
                    "forces": committee_forces,
                }
            },
            ref,
            head_idx=1,
        )

        expected = mean_squared_error_energy(
            ref=ref,
            pred={"energy": committee_energy[1]},
        ) + 100.0 * torch.nn.functional.mse_loss(
            committee_forces[1],
            ref["forces"],
        )
        self.assertTrue(torch.equal(loss, expected))

        loss.backward()

        self.assertTrue(torch.equal(committee_energy.grad[0], torch.zeros(2)))
        self.assertFalse(torch.equal(committee_energy.grad[1], torch.zeros(2)))
        self.assertTrue(torch.equal(committee_energy.grad[2], torch.zeros(2)))
        self.assertTrue(torch.equal(committee_forces.grad[0], torch.zeros((2, 3))))
        self.assertFalse(
            torch.equal(committee_forces.grad[1], torch.zeros((2, 3)))
        )
        self.assertTrue(torch.equal(committee_forces.grad[2], torch.zeros((2, 3))))

    def test_energy_forces_loss_rejects_force_shape_mismatch(self):
        committee_energy = torch.zeros((2, 3))
        committee_forces = torch.zeros((2, 4, 3))
        ref = {
            "energy": torch.zeros(3),
            "forces": torch.zeros((4, 1, 3)),
        }

        with self.assertRaisesRegex(RuntimeError, "target forces shape"):
            committee_head_energy_forces_loss(
                {
                    "committee": {
                        "energy": committee_energy,
                        "forces": committee_forces,
                    }
                },
                ref,
                head_idx=0,
            )


if __name__ == "__main__":
    unittest.main()
