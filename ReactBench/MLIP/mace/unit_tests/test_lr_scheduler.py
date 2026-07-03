import unittest

import torch

from mace.mace_module import build_lr_scheduler


class LinearWarmupCosineSchedulerTest(unittest.TestCase):

    def test_build_scheduler_returns_step_interval_config(self):
        parameter = torch.nn.Parameter(torch.tensor([1.0]))
        optimizer = torch.optim.AdamW([parameter], lr=3e-5)

        scheduler_config = build_lr_scheduler(
            optimizer,
            {
                "lr_schedule_type": "linear_warmup_cosine",
                "lr_schedule_config": {
                    "warmup_steps": 300,
                    "max_steps": 10000,
                    "min_lr": 3e-6,
                },
            },
        )

        self.assertEqual(scheduler_config["interval"], "step")
        self.assertEqual(scheduler_config["frequency"], 1)

    def test_linear_warmup_cosine_reaches_base_and_min_lr(self):
        parameter = torch.nn.Parameter(torch.tensor([1.0]))
        optimizer = torch.optim.AdamW([parameter], lr=3e-5)
        scheduler = build_lr_scheduler(
            optimizer,
            {
                "lr_schedule_type": "linear_warmup_cosine",
                "lr_schedule_config": {
                    "warmup_steps": 300,
                    "max_steps": 10000,
                    "min_lr": 3e-6,
                },
            },
        )["scheduler"]

        self.assertAlmostEqual(scheduler.get_last_lr()[0], 3e-5 / 300)

        for _ in range(299):
            optimizer.step()
            scheduler.step()
        self.assertAlmostEqual(scheduler.get_last_lr()[0], 3e-5)

        for _ in range(10000 - 299):
            optimizer.step()
            scheduler.step()
        self.assertAlmostEqual(scheduler.get_last_lr()[0], 3e-6)

    def test_none_scheduler_returns_none(self):
        parameter = torch.nn.Parameter(torch.tensor([1.0]))
        optimizer = torch.optim.AdamW([parameter], lr=3e-5)

        self.assertIsNone(
            build_lr_scheduler(
                optimizer,
                {"lr_schedule_type": None, "lr_schedule_config": {}},
            )
        )


if __name__ == "__main__":
    unittest.main()
