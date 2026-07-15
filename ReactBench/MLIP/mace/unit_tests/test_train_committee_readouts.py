import io
import unittest
from contextlib import redirect_stderr
from pathlib import Path

from train_committee_readouts import (
    MinStepMetricEarlyStopping,
    build_configs,
    build_trainer,
    normalize_val_check_interval,
    parse_args,
)


class TrainCommitteeReadoutsScriptTest(unittest.TestCase):

    def test_default_args_target_sample500_four_gpu_10000_step_run(self):
        args = parse_args([])

        self.assertEqual(
            Path(args.datadir),
            Path(
                "/home/workspace/rlyh/model_ini/data/"
                "transition1x_full_dedup_sample500_seed20260701"
            ),
        )
        self.assertEqual(
            Path(args.source_checkpoint_path),
            Path("/home/workspace/rlyh/model_ini/ReactBench/ckpt/mace (1).ckpt"),
        )
        self.assertEqual(args.max_steps, 10000)
        self.assertEqual(args.devices, 4)
        self.assertEqual(args.committee_size, 8)
        self.assertEqual(args.committee_readout_init, "default")
        self.assertEqual(args.committee_readout_noise_std, 1.0e-3)
        self.assertEqual(args.batch_size, 16)
        self.assertEqual(args.val_check_interval, 1000)
        self.assertEqual(args.max_epochs, -1)
        self.assertFalse(args.wandb)
        self.assertFalse(args.train_backbone)
        self.assertEqual(args.lr_schedule_type, "linear_warmup_cosine")
        self.assertEqual(args.warmup_steps, 300)
        self.assertEqual(args.lr, 1e-4)
        self.assertEqual(args.min_lr, 1e-5)
        self.assertEqual(args.energy_weight, 1.0)
        self.assertEqual(args.forces_weight, 25.0)
        self.assertEqual(args.committee_validation_sample_fraction, 0.2)
        self.assertFalse(args.committee_train_drop_last)
        self.assertFalse(args.wandb_log_gradients)
        self.assertTrue(args.committee_correlation_kendall)
        self.assertFalse(args.committee_correlation_early_stop)
        self.assertEqual(
            args.committee_correlation_monitor,
            "val-committee-struct_force_spearman_max",
        )

    def test_default_configs_use_step_warmup_cosine_scheduler(self):
        args = parse_args([])

        _, _, training_config = build_configs(args)

        self.assertEqual(training_config["lr_schedule_type"], "linear_warmup_cosine")
        self.assertEqual(
            training_config["lr_schedule_config"],
            {
                "warmup_steps": 300,
                "max_steps": 10000,
                "min_lr": 1e-5,
            },
        )

    def test_round_idx_derives_reproducible_per_round_seeds(self):
        args = parse_args(["--round-idx", "1"])

        self.assertEqual(args.committee_seed, 20260801)
        self.assertEqual(args.committee_bootstrap_seed, 20260811)
        self.assertEqual(args.seed, 20260821)

    def test_explicit_seed_arguments_override_round_idx_defaults(self):
        args = parse_args([
            "--round-idx",
            "3",
            "--committee-seed",
            "123",
            "--committee-bootstrap-seed",
            "456",
            "--seed",
            "789",
        ])

        self.assertEqual(args.committee_seed, 123)
        self.assertEqual(args.committee_bootstrap_seed, 456)
        self.assertEqual(args.seed, 789)

    def test_build_configs_maps_committee_training_parameters(self):
        args = parse_args([
            "--committee-size",
            "6",
            "--committee-seed",
            "11",
            "--batch-size",
            "12",
            "--lr",
            "2e-4",
            "--energy-weight",
            "2.0",
            "--forces-weight",
            "80.0",
            "--weight-decay",
            "3e-8",
            "--committee-bootstrap-sample-fraction",
            "0.8",
            "--committee-readout-init",
            "copy_original_noise",
            "--committee-readout-noise-std",
            "0.002",
            "--committee-validation-sample-fraction",
            "0.1",
            "--committee-data-strategy",
            "partition",
            "--train-backbone",
        ])

        model_config, optimizer_config, training_config = build_configs(args)

        self.assertEqual(model_config["committee_size"], 6)
        self.assertEqual(model_config["committee_seed"], 11)
        self.assertEqual(model_config["committee_readout_init"], "copy_original_noise")
        self.assertEqual(model_config["committee_readout_noise_std"], 0.002)
        self.assertTrue(model_config["committee_train_backbone"])
        self.assertEqual(optimizer_config["lr"], 2e-4)
        self.assertEqual(optimizer_config["weight_decay"], 3e-8)
        self.assertEqual(training_config["bz"], 12)
        self.assertTrue(training_config["committee_bootstrap"])
        self.assertEqual(training_config["committee_size"], 6)
        self.assertEqual(training_config["committee_bootstrap_sample_fraction"], 0.8)
        self.assertEqual(training_config["committee_validation_sample_fraction"], 0.1)
        self.assertEqual(training_config["committee_data_strategy"], "partition")
        self.assertEqual(training_config["committee_batch_schedule"], "round_robin")
        self.assertFalse(training_config["committee_train_drop_last"])
        self.assertEqual(training_config["energy_weight"], 2.0)
        self.assertEqual(training_config["forces_weight"], 80.0)
        self.assertTrue(training_config["committee_correlation_compute_kendall"])

    def test_smoke_flag_uses_twenty_epoch_four_gpu_wandb_settings(self):
        args = parse_args(["--smoke"])

        model_config, optimizer_config, training_config = build_configs(args)

        self.assertEqual(args.max_steps, -1)
        self.assertEqual(args.max_epochs, 20)
        self.assertEqual(args.batch_size, 128)
        self.assertEqual(args.lr, 1e-4)
        self.assertTrue(args.wandb)
        self.assertEqual(args.limit_val_batches, 10)
        self.assertEqual(args.val_check_interval, 1.0)
        self.assertEqual(args.committee_eval_batch_size, 16)
        self.assertFalse(model_config["committee_train_backbone"])
        self.assertEqual(model_config["committee_size"], 8)
        self.assertEqual(optimizer_config["lr"], 1e-4)
        self.assertEqual(training_config["committee_size"], 8)
        self.assertEqual(training_config["bz"], 128)
        self.assertEqual(training_config["committee_eval_bz"], 16)

    def test_normalize_val_check_interval_preserves_step_and_epoch_modes(self):
        self.assertEqual(normalize_val_check_interval(1000), 1000)
        self.assertEqual(normalize_val_check_interval(1.0), 1.0)
        self.assertEqual(normalize_val_check_interval(0.5), 0.5)

    def test_trainer_preserves_committee_batch_sampler_under_ddp(self):
        args = parse_args([
            "--accelerator",
            "cpu",
            "--devices",
            "1",
            "--max-epochs",
            "1",
        ])

        trainer = build_trainer(args)

        self.assertFalse(trainer._accelerator_connector.use_distributed_sampler)

    def test_trainer_accepts_epoch_spaced_validation(self):
        args = parse_args([
            "--accelerator",
            "cpu",
            "--devices",
            "1",
            "--max-epochs",
            "200",
            "--val-check-interval",
            "1.0",
            "--check-val-every-n-epoch",
            "167",
        ])

        trainer = build_trainer(args)

        self.assertEqual(args.check_val_every_n_epoch, 167)
        self.assertEqual(trainer.check_val_every_n_epoch, 167)

    def test_parse_args_rejects_copy_original_noise_with_init_std(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args([
                "--committee-readout-init",
                "copy_original_noise",
                "--committee-init-std",
                "1.0",
            ])

    def test_parse_args_rejects_negative_readout_noise_std(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["--committee-readout-noise-std", "-0.1"])

    def test_build_configs_can_disable_kendall_correlation_metric(self):
        args = parse_args(["--no-committee-correlation-kendall"])

        _, _, training_config = build_configs(args)

        self.assertFalse(training_config["committee_correlation_compute_kendall"])

    def test_trainer_adds_min_step_correlation_early_stopping_when_enabled(self):
        args = parse_args([
            "--accelerator",
            "cpu",
            "--devices",
            "1",
            "--max-epochs",
            "1",
            "--committee-correlation-early-stop",
            "--committee-correlation-min-steps",
            "3000",
            "--committee-correlation-patience",
            "3",
            "--committee-correlation-min-delta",
            "0.01",
        ])

        trainer = build_trainer(args)
        early_stoppers = [
            callback
            for callback in trainer.callbacks
            if isinstance(callback, MinStepMetricEarlyStopping)
        ]

        self.assertEqual(len(early_stoppers), 1)
        self.assertEqual(early_stoppers[0].monitor, "val-committee-struct_force_spearman_max")
        self.assertEqual(early_stoppers[0].min_steps, 3000)
        self.assertEqual(early_stoppers[0].patience, 3)
        self.assertEqual(early_stoppers[0].min_delta, 0.01)

    def test_trainer_checkpoint_policy_keeps_best_last_and_step_snapshots(self):
        args = parse_args([
            "--accelerator",
            "cpu",
            "--devices",
            "1",
            "--max-epochs",
            "1",
            "--checkpoint-every-n-steps",
            "500",
        ])

        trainer = build_trainer(args)
        checkpoints = [
            callback
            for callback in trainer.callbacks
            if callback.__class__.__name__ == "ModelCheckpoint"
        ]
        self.assertEqual(len(checkpoints), 2)
        checkpoint = checkpoints[0]
        step_checkpoint = checkpoints[1]

        self.assertEqual(checkpoint.monitor, "val-committee-MAE_F_meV_A")
        self.assertEqual(checkpoint.mode, "min")
        self.assertEqual(checkpoint.save_top_k, 1)
        self.assertTrue(checkpoint.save_last)
        self.assertFalse(checkpoint._enable_version_counter)
        self.assertEqual(step_checkpoint._every_n_train_steps, 500)
        self.assertEqual(step_checkpoint.save_top_k, -1)
        self.assertFalse(step_checkpoint.save_last)
        self.assertEqual(step_checkpoint.filename, "step-{step:07d}")
        self.assertFalse(step_checkpoint.auto_insert_metric_name)


if __name__ == "__main__":
    unittest.main()
