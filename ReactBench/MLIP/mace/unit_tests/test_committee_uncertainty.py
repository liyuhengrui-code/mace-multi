import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from mace.tools.committee_uncertainty import (
    committee_uncertainty_from_output,
    committee_uncertainty_records,
    score_committee_uncertainty,
    sort_uncertainty_records,
    summarize_uncertainty_records,
    write_uncertainty_summary,
    write_uncertainty_records,
)


class FakeCommitteeModel(torch.nn.Module):
    def __init__(self, output):
        super().__init__()
        self.output = output
        self.last_forward_kwargs = None

    def forward(self, batch, training=False, compute_force=True, **kwargs):
        self.last_forward_kwargs = kwargs
        return self.output


class CommitteeUncertaintyTest(unittest.TestCase):
    def make_output(self):
        return {
            "energy": torch.tensor([1.5, 8.0]),
            "forces": torch.zeros((3, 3)),
            "committee": {
                "energy": torch.tensor(
                    [
                        [1.0, 5.0],
                        [3.0, 9.0],
                    ]
                ),
                "forces": torch.tensor(
                    [
                        [
                            [0.0, 0.0, 0.0],
                            [0.0, 0.0, 0.0],
                            [0.0, 0.0, 0.0],
                        ],
                        [
                            [2.0, 4.0, 6.0],
                            [10.0, 0.0, 0.0],
                            [0.0, 3.0, 0.0],
                        ],
                    ]
                ),
            }
        }

    def make_batch(self):
        return {"batch": torch.tensor([0, 0, 1], dtype=torch.long)}

    def test_uncertainty_from_output_returns_per_structure_scores(self):
        uncertainty = committee_uncertainty_from_output(
            self.make_output(),
            self.make_batch(),
        )

        self.assertTrue(torch.allclose(
            uncertainty["energy_mean"],
            torch.tensor([2.0, 7.0]),
        ))
        self.assertTrue(torch.allclose(
            uncertainty["energy_std"],
            torch.tensor([1.0, 2.0]),
        ))
        self.assertTrue(torch.allclose(
            uncertainty["force_atom_std"],
            torch.tensor([2.0, 5.0 / 3.0, 0.5]),
        ))
        self.assertTrue(torch.allclose(
            uncertainty["force_std_mean"],
            torch.tensor([11.0 / 6.0, 0.5]),
        ))
        self.assertTrue(torch.allclose(
            uncertainty["force_std_max"],
            torch.tensor([2.0, 0.5]),
        ))
        self.assertTrue(torch.allclose(
            uncertainty["uncertainty_score"],
            uncertainty["force_std_max"],
        ))

    def test_uncertainty_records_are_ready_for_structure_screening(self):
        records = committee_uncertainty_records(
            self.make_output(),
            self.make_batch(),
            start_index=10,
        )

        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["structure_index"], 10)
        self.assertEqual(records[1]["structure_index"], 11)
        self.assertEqual(records[0]["uncertainty_score"], records[0]["force_std_max"])
        self.assertEqual(records[1]["uncertainty_score"], records[1]["force_std_max"])
        self.assertGreater(records[0]["uncertainty_score"], records[1]["uncertainty_score"])

    def test_uncertainty_records_include_original_head_comparison(self):
        records = committee_uncertainty_records(
            self.make_output(),
            self.make_batch(),
        )

        self.assertEqual(records[0]["original_energy"], 1.5)
        self.assertEqual(records[0]["original_committee_energy_delta"], -0.5)
        self.assertEqual(records[1]["original_energy"], 8.0)
        self.assertEqual(records[1]["original_committee_energy_delta"], 1.0)
        self.assertAlmostEqual(records[0]["original_committee_force_mae"], 11.0 / 6.0, places=6)
        self.assertAlmostEqual(records[1]["original_committee_force_mae"], 0.5)
        self.assertAlmostEqual(records[0]["original_committee_force_max_abs"], 5.0)
        self.assertAlmostEqual(records[1]["original_committee_force_max_abs"], 1.5)

    def test_uncertainty_records_include_reference_errors_for_correlation(self):
        batch = self.make_batch()
        batch["energy"] = torch.tensor([1.0, 8.0])
        batch["forces"] = torch.zeros((3, 3))
        records = committee_uncertainty_records(self.make_output(), batch)

        self.assertEqual(records[0]["reference_energy"], 1.0)
        self.assertAlmostEqual(records[0]["committee_energy_error"], 1.0)
        self.assertAlmostEqual(records[0]["committee_energy_abs_error_per_atom"], 0.5)
        self.assertAlmostEqual(records[1]["committee_energy_abs_error_per_atom"], 1.0)
        self.assertAlmostEqual(
            records[0]["committee_force_error_mean"], 11.0 / 6.0, places=6
        )
        self.assertAlmostEqual(records[0]["committee_force_error_max"], 2.0)
        self.assertAlmostEqual(records[1]["committee_force_error_mean"], 0.5)
        self.assertAlmostEqual(records[1]["committee_force_error_max"], 0.5)

    def test_write_uncertainty_records_sorts_and_writes_jsonl_and_csv(self):
        records = [
            {"structure_index": 0, "uncertainty_score": 0.1},
            {"structure_index": 1, "uncertainty_score": 0.9},
            {"structure_index": 2, "uncertainty_score": 0.4},
        ]
        sorted_records = sort_uncertainty_records(records, top_k=2)

        with tempfile.TemporaryDirectory() as tmpdir:
            jsonl_path = Path(tmpdir) / "uncertainty.jsonl"
            csv_path = Path(tmpdir) / "uncertainty.csv"

            write_uncertainty_records(sorted_records, jsonl_path)
            write_uncertainty_records(sorted_records, csv_path)

            with jsonl_path.open() as f:
                jsonl_records = [json.loads(line) for line in f]
            with csv_path.open(newline="") as f:
                csv_records = list(csv.DictReader(f))

        self.assertEqual([record["structure_index"] for record in jsonl_records], [1, 2])
        self.assertEqual([record["structure_index"] for record in csv_records], ["1", "2"])

    def test_uncertainty_summary_reports_distribution_quantiles(self):
        records = [
            {"structure_index": 0, "uncertainty_score": 0.1, "force_std_mean": 0.05},
            {"structure_index": 1, "uncertainty_score": 0.9, "force_std_mean": 0.45},
            {"structure_index": 2, "uncertainty_score": 0.4, "force_std_mean": 0.20},
        ]

        summary = summarize_uncertainty_records(records)

        self.assertEqual(summary["count"], 3)
        self.assertEqual(summary["score_key"], "uncertainty_score")
        self.assertAlmostEqual(
            summary["metrics"]["uncertainty_score"]["p50"],
            0.4,
        )
        self.assertAlmostEqual(
            summary["metrics"]["uncertainty_score"]["max"],
            0.9,
        )
        self.assertGreater(
            summary["metrics"]["uncertainty_score"]["p95_to_p50"],
            1.0,
        )

    def test_write_uncertainty_summary_writes_json(self):
        records = [
            {"structure_index": 0, "uncertainty_score": 0.1},
            {"structure_index": 1, "uncertainty_score": 0.9},
        ]
        summary = summarize_uncertainty_records(records)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "summary.json"
            write_uncertainty_summary(summary, output_path)

            with output_path.open() as f:
                loaded = json.load(f)

        self.assertEqual(loaded["count"], 2)
        self.assertIn("uncertainty_score", loaded["metrics"])

    def test_export_cli_writes_sorted_top_k_records(self):
        from mace.cli import export_committee_uncertainty

        fake_model = Mock()
        fake_model.atomic_numbers = torch.tensor([1, 6, 8])
        fake_model.r_max = 5.0
        fake_model.parameters.return_value = []
        fake_module = Mock()
        fake_module.potential = fake_model
        records = [
            {"structure_index": 0, "uncertainty_score": 0.1},
            {"structure_index": 1, "uncertainty_score": 0.9},
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "records.jsonl"
            args = SimpleNamespace(
                checkpoint="committee.ckpt",
                data_dir="/tmp/h5/val",
                output=output_path,
                summary_output=None,
                batch_size=4,
                device="cpu",
                file_format=None,
                top_k=1,
            )
            with patch(
                "mace.cli.export_committee_uncertainty.PotentialModule.load_from_checkpoint",
                return_value=fake_module,
            ) as load_mock, patch(
                "mace.cli.export_committee_uncertainty.data.dataset_from_sharded_hdf5",
                return_value=[object()],
            ) as dataset_mock, patch(
                "mace.cli.export_committee_uncertainty.get_data_loader",
                return_value=["batch"],
            ) as loader_mock, patch(
                "mace.cli.export_committee_uncertainty.score_committee_uncertainty",
                return_value=records,
            ) as score_mock:
                export_committee_uncertainty.run(args)

            with output_path.open() as f:
                exported = [json.loads(line) for line in f]
            summary_exists = output_path.with_name("records.summary.json").exists()

        self.assertEqual(exported, [{"structure_index": 1, "uncertainty_score": 0.9}])
        self.assertTrue(summary_exists)
        load_mock.assert_called_once_with("committee.ckpt", map_location="cpu")
        dataset_mock.assert_called_once()
        loader_mock.assert_called_once()
        score_mock.assert_called_once_with(fake_model, ["batch"], device=torch.device("cpu"))

    def test_uncertainty_requires_batch_mapping_for_multiple_graphs(self):
        with self.assertRaisesRegex(RuntimeError, "batch"):
            committee_uncertainty_from_output(self.make_output())

    def test_score_committee_uncertainty_scores_loader_records(self):
        records = score_committee_uncertainty(
            FakeCommitteeModel(self.make_output()),
            [self.make_batch()],
        )

        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["structure_index"], 0)
        self.assertEqual(records[1]["structure_index"], 1)
        self.assertIn("energy_std", records[0])
        self.assertIn("force_std_max", records[0])
        self.assertIn("uncertainty_score", records[0])

    def test_score_committee_uncertainty_reports_cumulative_progress(self):
        progress = []
        records = score_committee_uncertainty(
            FakeCommitteeModel(self.make_output()),
            [self.make_batch(), self.make_batch()],
            progress_callback=progress.append,
        )

        self.assertEqual(len(records), 4)
        self.assertEqual(progress, [2, 4])

    def test_score_committee_uncertainty_forwards_optional_model_flags(self):
        model = FakeCommitteeModel(self.make_output())
        score_committee_uncertainty(
            model,
            [self.make_batch()],
            forward_kwargs={"compute_original_force": False},
        )

        self.assertEqual(model.last_forward_kwargs, {"compute_original_force": False})


if __name__ == "__main__":
    unittest.main()
