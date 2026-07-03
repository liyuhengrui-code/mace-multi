import json
import tempfile
import unittest
from pathlib import Path

from run_active_learning_round import (
    build_train_command,
    latest_round_idx,
    parse_args,
    resolve_datadir,
    resolve_round_idx,
)


class ActiveLearningDriverTest(unittest.TestCase):

    def test_latest_round_idx_uses_highest_round_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "round_000").mkdir()
            (root / "round_002").mkdir()
            (root / "round_bad").mkdir()
            (root / "pool").mkdir()

            self.assertEqual(latest_round_idx(root), 2)

    def test_resolve_round_idx_prefers_explicit_argument(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "round_000").mkdir()
            args = parse_args([
                "--active-learning-root",
                str(root),
                "--round-idx",
                "4",
            ])

            self.assertEqual(resolve_round_idx(args), 4)

    def test_resolve_datadir_uses_initial_h5_from_config(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            data_root = root / "data"
            train_h5 = data_root / "train" / "train_0.h5"
            train_h5.parent.mkdir(parents=True)
            train_h5.touch()
            (root / "config.json").write_text(
                json.dumps({"initial_train_h5": str(train_h5)}),
                encoding="utf-8",
            )
            args = parse_args(["--active-learning-root", str(root)])

            self.assertEqual(resolve_datadir(args, 0), data_root)

    def test_build_train_command_passes_detected_round_idx(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            data_root = root / "data"
            train_h5 = data_root / "train" / "train_0.h5"
            train_h5.parent.mkdir(parents=True)
            train_h5.touch()
            (root / "round_000").mkdir()
            (root / "round_001").mkdir()
            (root / "config.json").write_text(
                json.dumps({"initial_train_h5": str(train_h5)}),
                encoding="utf-8",
            )
            args = parse_args([
                "--active-learning-root",
                str(root),
                "--python",
                "python",
                "--train-script",
                str(root / "train_committee_readouts.py"),
                "--source-checkpoint-path",
                str(root / "source.ckpt"),
                "--dry-run",
            ])

            round_idx = resolve_round_idx(args)
            command = build_train_command(args, round_idx)

            self.assertEqual(round_idx, 1)
            self.assertIn("--round-idx", command)
            self.assertEqual(command[command.index("--round-idx") + 1], "1")
            self.assertEqual(command[command.index("--datadir") + 1], str(data_root))
            self.assertEqual(
                command[command.index("--committee-validation-sample-fraction") + 1],
                "0.2",
            )
            self.assertEqual(
                command[command.index("--output-dir") + 1],
                str(root / "round_001" / "train_run_E1_F25_10k"),
            )
            self.assertEqual(
                command[command.index("--run-name") + 1],
                "round001-E1-F25-lr1e-4-10k",
            )
            self.assertEqual(command[command.index("--lr") + 1], "0.0001")
            self.assertEqual(command[command.index("--energy-weight") + 1], "1.0")
            self.assertEqual(command[command.index("--forces-weight") + 1], "25.0")
            self.assertEqual(
                command[command.index("--lr-schedule-type") + 1],
                "linear_warmup_cosine",
            )
            self.assertEqual(command[command.index("--warmup-steps") + 1], "300")
            self.assertEqual(command[command.index("--min-lr") + 1], "1e-05")
            self.assertEqual(
                command[command.index("--checkpoint-every-n-steps") + 1],
                "1000",
            )
            self.assertEqual(
                command[command.index("--check-val-every-n-epoch") + 1],
                "125",
            )
            self.assertNotIn("--committee-train-drop-last", command)

    def test_build_train_command_forwards_committee_train_drop_last_when_requested(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            data_root = root / "data"
            train_h5 = data_root / "train" / "train_0.h5"
            train_h5.parent.mkdir(parents=True)
            train_h5.touch()
            (root / "round_000").mkdir()
            (root / "config.json").write_text(
                json.dumps({"initial_train_h5": str(train_h5)}),
                encoding="utf-8",
            )
            args = parse_args([
                "--active-learning-root",
                str(root),
                "--python",
                "python",
                "--train-script",
                str(root / "train_committee_readouts.py"),
                "--source-checkpoint-path",
                str(root / "source.ckpt"),
                "--committee-train-drop-last",
                "--dry-run",
            ])

            command = build_train_command(args, resolve_round_idx(args))

            self.assertIn("--committee-train-drop-last", command)


if __name__ == "__main__":
    unittest.main()
