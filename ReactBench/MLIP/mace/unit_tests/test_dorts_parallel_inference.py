import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]


def load_script():
    spec = importlib.util.spec_from_file_location(
        "run_dorts_parallel_committee_inference",
        ROOT / "run_dorts_parallel_committee_inference.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeProcess:
    def __init__(self, pid, return_code=None):
        self.pid = pid
        self.returncode = return_code
        self.terminated = False
        self.killed = False

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = -15

    def kill(self):
        self.killed = True
        self.returncode = -9

    def wait(self, timeout=None):
        return self.returncode


class DortsParallelInferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_script()

    def fixtures(self, root):
        checkpoint = root / "model.ckpt"
        metadata = root / "metadata.csv"
        exclusion = root / "selected.csv"
        data_dir = root / "train"
        checkpoint.touch()
        metadata.write_text("dorts_key,h5_file\n", encoding="utf-8")
        exclusion.write_text("dorts_key\na\n", encoding="utf-8")
        data_dir.mkdir()
        return checkpoint, metadata, exclusion, data_dir

    def arguments(self, root, output):
        checkpoint, metadata, exclusion, data_dir = self.fixtures(root)
        return [
            "--checkpoint", str(checkpoint),
            "--data-dir", str(data_dir),
            "--output-dir", str(output),
            "--expected", "99",
            "--gpus", "2,3",
            "--metadata-manifest", str(metadata),
            "--exclude-manifest", str(exclusion),
        ]

    def test_dry_run_builds_two_complete_shard_commands(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "output"
            args = self.arguments(root, output) + ["--dry-run"]
            self.assertEqual(self.module.main(args), 0)
            launch = json.loads((output / "launch.json").read_text())
            self.assertEqual(launch["status"], "dry_run")
            self.assertEqual(launch["gpus"], ["2", "3"])
            self.assertEqual(launch["expected"], 99)
            commands = [row["command"] for row in launch["inference_commands"]]
            self.assertIn("--shard-index 0 --num-shards 2", commands[0])
            self.assertIn("--shard-index 1 --num-shards 2", commands[1])
            for command in commands:
                self.assertIn("--metadata-manifest", command)
                self.assertIn("--exclude-manifest", command)
                self.assertIn("--prediction-archive", command)
                self.assertIn("--no-skip-original-force", command)
            self.assertEqual(launch["analysis_command"].count("--archive"), 2)

    def test_nonempty_output_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "output"
            output.mkdir()
            (output / "existing.txt").write_text("keep", encoding="utf-8")
            args = self.arguments(root, output) + ["--dry-run"]
            with self.assertRaises(FileExistsError):
                self.module.main(args)
            self.assertEqual((output / "existing.txt").read_text(), "keep")

    def test_failed_shard_terminates_running_peer_and_marks_launch_failed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "output"
            args = self.arguments(root, output)
            failed = FakeProcess(101, return_code=7)
            running = FakeProcess(102, return_code=None)
            with mock.patch.object(
                self.module.subprocess,
                "Popen",
                side_effect=[failed, running],
            ), mock.patch.object(self.module.time, "sleep", return_value=None):
                with self.assertRaisesRegex(RuntimeError, "shard failure"):
                    self.module.main(args)
            self.assertTrue(running.terminated)
            self.assertFalse(running.killed)
            launch = json.loads((output / "launch.json").read_text())
            self.assertEqual(launch["status"], "failed")
            self.assertEqual(launch["return_codes"], [7, -15])


if __name__ == "__main__":
    unittest.main()
