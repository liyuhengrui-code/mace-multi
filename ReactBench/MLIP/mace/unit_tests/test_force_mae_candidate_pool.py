import argparse
import csv
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

from build_force_mae_candidate_pool import (
    COMMITTEE_SCORE_FIELDNAMES,
    SCORE_FIELDNAMES,
    allocate_bucket_sizes,
    allocate_low_frequency_quotas,
    committee_manifest_candidate_label,
    default_committee_manifest_inference_dir,
    discover_h5_heads,
    extract_extxyz_metadata,
    extend_train_h5,
    filter_manifest,
    iter_h5_records,
    iter_manifest_h5_record_batches,
    load_fingerprint_set_from_extxyz,
    load_index_set,
    manifest_committee_heads,
    merge_csv_parts,
    merge_score_metadata,
    resolve_committee_manifest_outputs,
    resolve_selection_size,
    select_candidates,
    compare_score_selections,
    split_contiguous,
    split_manifest_by_head_groups,
    stream_extxyz,
    write_h5,
)


def write_small_extxyz(path: Path) -> None:
    frames = [
        (
            0,
            "rxn0",
            "reactant",
            "H2",
            -1.0,
            [
                "H 0.0 0.0 0.0 0.1 0.0 0.0",
                "H 0.0 0.0 0.7 0.0 0.2 0.0",
            ],
        ),
        (
            1,
            "rxn1",
            "transition_state",
            "CH",
            -2.0,
            [
                "C 0.0 0.0 0.0 0.3 0.0 0.0",
                "H 0.0 0.0 1.1 0.0 0.4 0.0",
            ],
        ),
        (
            2,
            "rxn0",
            "product",
            "H2",
            -3.0,
            [
                "H 0.0 0.1 0.0 0.5 0.0 0.0",
                "H 0.0 0.1 0.7 0.0 0.6 0.0",
            ],
        ),
    ]
    with path.open("w", encoding="utf-8") as handle:
        for source_index, rxn_id, config_type, formula, energy, atoms in frames:
            handle.write(f"{len(atoms)}\n")
            handle.write(
                "Properties=species:S:1:pos:R:3:REF_forces:R:3 "
                f"REF_energy={energy} rxn={source_index} rxn_id={rxn_id} "
                f"reaction_key={rxn_id} config_type={config_type} type={config_type} "
                f"formula={formula} frame_index={source_index} num_frames=3 "
                "pbc=\"F F F\"\n"
            )
            for atom_line in atoms:
                handle.write(atom_line + "\n")


def write_official_h5(path: Path, head: str = "committee_0") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h5_file:
        h5_file.attrs["drop_last"] = False
        batch = h5_file.create_group("config_batch_0")
        payloads = [
            (
                "config_0",
                np.array([1, 1], dtype=np.int64),
                np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.7]], dtype=np.float64),
                -1.0,
                np.array([[0.1, 0.0, 0.0], [0.0, 0.2, 0.0]], dtype=np.float64),
                "reactant",
            ),
            (
                "config_1",
                np.array([6, 1], dtype=np.int64),
                np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.2]], dtype=np.float64),
                -4.0,
                np.array([[0.3, 0.0, 0.0], [0.0, 0.4, 0.0]], dtype=np.float64),
                "intermediate",
            ),
        ]
        for name, atomic_numbers, positions, energy, forces, config_type in payloads:
            config = batch.create_group(name)
            config["atomic_numbers"] = atomic_numbers
            config["positions"] = positions
            config["cell"] = np.zeros((3, 3), dtype=np.float64)
            config["pbc"] = np.array([False, False, False])
            config["config_type"] = np.bytes_(config_type)
            config["weight"] = np.float64(1.0)
            properties = config.create_group("properties")
            properties["energy"] = np.float64(energy)
            properties["forces"] = forces
            properties["head"] = np.bytes_(head)
            properties["stress"] = np.zeros(6, dtype=np.float64)
            properties["virials"] = np.zeros((3, 3), dtype=np.float64)
            properties["dipole"] = np.zeros(3, dtype=np.float64)
            properties["charges"] = np.zeros(len(atomic_numbers), dtype=np.float64)
            property_weights = config.create_group("property_weights")
            for key in properties.keys():
                property_weights[key] = np.float64(1.0 if key in {"energy", "forces", "head"} else 0.0)


def write_scores_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SCORE_FIELDNAMES)
        writer.writeheader()
        for row in rows:
            base = {
                "rxn": row["index"],
                "rxn_id": f"rxn{row['index'] % 3}",
                "reaction_key": f"rxn{row['index'] % 3}",
                "config_type": "transition_state" if row["index"] % 2 else "reactant",
                "type": "transition_state" if row["index"] % 2 else "reactant",
                "formula": "H2",
                "frame_index": row["index"],
                "num_frames": 10,
                "num_atoms": 2,
                "energy_ref": -1.0,
                "energy_pred": -1.0,
                "energy_abs_error": 0.0,
                "energy_abs_error_per_atom": 0.0,
                "force_rmse": row["force_mae"],
                "force_max_abs_error": row["force_mae"],
                "ref_force_rms": 0.1,
                "ref_force_max_norm": 0.2,
            }
            base.update(row)
            writer.writerow({field: base.get(field) for field in SCORE_FIELDNAMES})


class ForceMaeCandidatePoolTest(unittest.TestCase):
    def test_split_contiguous_keeps_head_ranges_ordered_for_parallel_merge(self):
        heads = [f"committee_{index}" for index in range(8)]

        groups = split_contiguous(heads, 2)

        self.assertEqual(
            groups,
            [
                ["committee_0", "committee_1", "committee_2", "committee_3"],
                ["committee_4", "committee_5", "committee_6", "committee_7"],
            ],
        )

    def test_h5_head_discovery_and_include_heads_filter_records(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            write_official_h5(tmp_path / "train" / "committee_1" / "train_0.h5", head="committee_1")
            write_official_h5(tmp_path / "train" / "committee_0" / "train_0.h5", head="committee_0")

            heads = discover_h5_heads(tmp_path / "train")
            records = list(
                iter_h5_records(
                    tmp_path / "train",
                    include_heads={"committee_1"},
                    max_configs=1,
                )
            )

        self.assertEqual(heads, ["committee_0", "committee_1"])
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].committee_head, "committee_1")
        self.assertEqual(records[0].source_id, "committee_1:0")
        self.assertEqual(records[0].source_index, 1_000_000_000)

    def test_merge_csv_parts_writes_single_header_in_given_order(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            first = tmp_path / "first.csv"
            second = tmp_path / "second.csv"
            output = tmp_path / "merged.csv"
            write_scores_csv(first, [{"index": 0, "force_mae": 0.1}])
            write_scores_csv(second, [{"index": 100, "force_mae": 0.2}])

            written = merge_csv_parts([first, second], output, SCORE_FIELDNAMES)
            with output.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))

        self.assertEqual(written, 2)
        self.assertEqual([row["index"] for row in rows], ["0", "100"])

    def test_load_index_set_reads_manifest_csv_and_h5_iterator_filters_indices(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            h5_path = tmp_path / "train" / "committee_1" / "train_0.h5"
            manifest = tmp_path / "manifest.csv"
            write_official_h5(h5_path, head="committee_1")
            write_scores_csv(manifest, [{"index": 1_000_000_001, "force_mae": 0.2}])

            include_indices = load_index_set(manifest)
            records = list(
                iter_h5_records(
                    tmp_path / "train",
                    include_indices=include_indices,
                )
            )

        self.assertEqual(include_indices, {1_000_000_001})
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].source_id, "committee_1:1")
        self.assertEqual(records[0].source_index, 1_000_000_001)

    def test_manifest_h5_batches_read_exact_listed_configs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            h5_path = tmp_path / "train" / "committee_0" / "train_0.h5"
            manifest = tmp_path / "manifest.csv"
            write_official_h5(h5_path, head="committee_0")
            fieldnames = [
                "selection_rank",
                "selection_bucket",
                "index",
                "source_id",
                "committee_head",
                "h5_file",
                "h5_batch",
                "h5_config",
                "h5_local_index",
                "force_mae",
            ]
            with manifest.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerow({
                    "selection_rank": 1,
                    "selection_bucket": "top_intermediate",
                    "index": 1,
                    "source_id": "committee_0:1",
                    "committee_head": "committee_0",
                    "h5_file": str(h5_path),
                    "h5_batch": "config_batch_0",
                    "h5_config": "config_1",
                    "h5_local_index": 1,
                    "force_mae": 0.2,
                })

            batches = list(iter_manifest_h5_record_batches(
                [{
                    "selection_rank": "1",
                    "selection_bucket": "top_intermediate",
                    "index": "1",
                    "source_id": "committee_0:1",
                    "committee_head": "committee_0",
                    "h5_file": str(h5_path),
                    "h5_batch": "config_batch_0",
                    "h5_config": "config_1",
                    "h5_local_index": "1",
                    "force_mae": "0.2",
                }],
                batch_size=4,
            ))

        self.assertEqual(len(batches), 1)
        manifest_rows, records = batches[0]
        self.assertEqual(manifest_rows[0]["source_id"], "committee_0:1")
        self.assertEqual(records[0].source_index, 1)
        self.assertEqual(records[0].source_id, "committee_0:1")
        self.assertEqual(records[0].config_type, "intermediate")
        self.assertEqual(records[0].energy, -4.0)

    def test_committee_manifest_default_outputs_follow_checkpoint_run_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            manifest = tmp_path / "candidate_manifest.csv"
            checkpoint = tmp_path / "round_000" / "train_run_E1_F25_10k" / "checkpoints" / "step-0002000.ckpt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.touch()
            with manifest.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["index", "committee_head", "h5_file", "h5_batch", "h5_config"])
                writer.writeheader()
                writer.writerow({"index": 0, "committee_head": "committee_0", "h5_file": "0.h5", "h5_batch": "batch", "h5_config": "config_0"})
                writer.writerow({"index": 1, "committee_head": "committee_1", "h5_file": "1.h5", "h5_batch": "batch", "h5_config": "config_0"})

            self.assertEqual(
                committee_manifest_candidate_label(manifest),
                "candidate2",
            )
            inference_dir = default_committee_manifest_inference_dir(checkpoint, manifest)
            output_csv, summary_output, parts_dir, resolved_dir = resolve_committee_manifest_outputs(
                argparse.Namespace(
                    checkpoint=checkpoint,
                    manifest=manifest,
                    output_csv=None,
                    summary_output=None,
                    parts_dir=None,
                    max_configs=None,
                    max_configs_per_worker=None,
                ),
                parallel=True,
            )
            smoke_output, smoke_summary, smoke_parts, smoke_dir = resolve_committee_manifest_outputs(
                argparse.Namespace(
                    checkpoint=checkpoint,
                    manifest=manifest,
                    output_csv=None,
                    summary_output=None,
                    max_configs=1,
                    max_configs_per_worker=None,
                ),
                parallel=False,
            )

        expected_dir = checkpoint.parent.parent / "inference" / "step-0002000_candidate2"
        self.assertEqual(inference_dir, expected_dir)
        self.assertEqual(resolved_dir, expected_dir)
        self.assertEqual(output_csv, expected_dir / "committee_scores.csv")
        self.assertEqual(summary_output, expected_dir / "committee_scores_summary.json")
        self.assertEqual(parts_dir, expected_dir / "committee_scores_parts")
        self.assertEqual(smoke_dir.name, "step-0002000_candidate_smoke1")
        self.assertEqual(smoke_output, smoke_dir / "committee_scores.csv")
        self.assertEqual(smoke_summary, smoke_dir / "committee_scores_summary.json")
        self.assertIsNone(smoke_parts)

    def test_manifest_split_by_head_groups_writes_worker_parts(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            manifest = tmp_path / "manifest.csv"
            parts_dir = tmp_path / "parts"
            fieldnames = ["index", "committee_head", "h5_file", "h5_batch", "h5_config"]
            with manifest.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                for index, head in enumerate(["committee_0", "committee_1", "committee_2"]):
                    writer.writerow({
                        "index": index,
                        "committee_head": head,
                        "h5_file": f"{head}.h5",
                        "h5_batch": "config_batch_0",
                        "h5_config": "config_0",
                    })

            heads = manifest_committee_heads(manifest)
            part_paths = split_manifest_by_head_groups(
                manifest,
                [["committee_0", "committee_1"], ["committee_2"]],
                parts_dir,
            )
            with part_paths[0].open("r", encoding="utf-8", newline="") as handle:
                first_rows = list(csv.DictReader(handle))
            with part_paths[1].open("r", encoding="utf-8", newline="") as handle:
                second_rows = list(csv.DictReader(handle))

        self.assertEqual(heads, ["committee_0", "committee_1", "committee_2"])
        self.assertEqual([row["committee_head"] for row in first_rows], ["committee_0", "committee_1"])
        self.assertEqual([row["committee_head"] for row in second_rows], ["committee_2"])

    def test_iter_h5_records_reads_official_schema_and_excludes_fingerprints(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            configs = tmp_path / "exclude.extxyz"
            h5_path = tmp_path / "train" / "committee_0" / "train_0.h5"
            write_small_extxyz(configs)
            write_official_h5(h5_path)
            exclude_fingerprints = load_fingerprint_set_from_extxyz(configs)

            records = list(
                iter_h5_records(
                    tmp_path / "train",
                    exclude_fingerprints=exclude_fingerprints,
                    max_configs=2,
                )
            )

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].source_id, "committee_0:1")
        self.assertEqual(records[0].committee_head, "committee_0")
        self.assertEqual(records[0].h5_local_index, 1)
        self.assertEqual(records[0].config_type, "intermediate")
        self.assertEqual(records[0].energy, -4.0)
        self.assertEqual(records[0].forces.shape, (2, 3))

    def test_metadata_extract_and_merge_updates_h5_score_rows(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            extxyz_root = tmp_path / "extxyz"
            extxyz_root.mkdir()
            write_small_extxyz(extxyz_root / "head_0_train.extxyz")
            metadata_csv = tmp_path / "metadata.csv"
            merged_csv = tmp_path / "merged.csv"
            scores_csv = tmp_path / "scores.csv"
            extract_extxyz_metadata(
                argparse.Namespace(
                    extxyz_root=extxyz_root,
                    output_csv=metadata_csv,
                    summary_output=tmp_path / "metadata_summary.json",
                    head_index_stride=100,
                    max_configs=2,
                    progress_interval=0,
                )
            )
            with scores_csv.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=SCORE_FIELDNAMES)
                writer.writeheader()
                for index in [0, 1]:
                    writer.writerow({
                        "index": index,
                        "source_id": f"committee_0:{index}",
                        "committee_head": "committee_0",
                        "h5_local_index": index,
                        "num_atoms": 0,
                        "energy_ref": -1.0,
                        "energy_pred": -1.0,
                        "energy_abs_error": 0.0,
                        "energy_abs_error_per_atom": 0.0,
                        "force_mae": 0.1,
                        "force_rmse": 0.1,
                        "force_max_abs_error": 0.1,
                        "ref_force_rms": 0.1,
                        "ref_force_max_norm": 0.1,
                    })
            merge_score_metadata(
                argparse.Namespace(
                    scores_csv=scores_csv,
                    metadata_csv=metadata_csv,
                    output_csv=merged_csv,
                    summary_output=tmp_path / "merge_summary.json",
                )
            )

            with merged_csv.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))

        self.assertEqual(rows[0]["rxn_id"], "rxn0")
        self.assertEqual(rows[0]["config_type"], "reactant")
        self.assertEqual(rows[0]["formula"], "H2")
        self.assertEqual(rows[0]["num_atoms"], "2")
        self.assertEqual(rows[1]["rxn_id"], "rxn1")
        self.assertEqual(rows[1]["config_type"], "transition_state")

    def test_merge_metadata_preserves_committee_score_columns(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            extxyz_root = tmp_path / "extxyz"
            extxyz_root.mkdir()
            write_small_extxyz(extxyz_root / "head_0_train.extxyz")
            metadata_csv = tmp_path / "metadata.csv"
            scores_csv = tmp_path / "committee_scores.csv"
            merged_csv = tmp_path / "merged.csv"
            extract_extxyz_metadata(
                argparse.Namespace(
                    extxyz_root=extxyz_root,
                    output_csv=metadata_csv,
                    summary_output=tmp_path / "metadata_summary.json",
                    head_index_stride=100,
                    max_configs=1,
                    progress_interval=0,
                )
            )
            with scores_csv.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=COMMITTEE_SCORE_FIELDNAMES)
                writer.writeheader()
                writer.writerow({
                    "index": 0,
                    "source_id": "committee_0:0",
                    "committee_head": "committee_0",
                    "h5_local_index": 0,
                    "num_atoms": 2,
                    "energy_ref": -1.0,
                    "energy_pred": -1.0,
                    "energy_abs_error": 0.0,
                    "energy_abs_error_per_atom": 0.0,
                    "force_mae": 0.1,
                    "force_rmse": 0.1,
                    "force_max_abs_error": 0.1,
                    "ref_force_rms": 0.1,
                    "ref_force_max_norm": 0.1,
                    "force_std_max": 0.8,
                    "uncertainty_score": 0.8,
                })
            merge_score_metadata(
                argparse.Namespace(
                    scores_csv=scores_csv,
                    metadata_csv=metadata_csv,
                    output_csv=merged_csv,
                    summary_output=tmp_path / "merge_summary.json",
                )
            )

            with merged_csv.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))

        self.assertEqual(rows[0]["rxn_id"], "rxn0")
        self.assertEqual(rows[0]["force_std_max"], "0.8")
        self.assertEqual(rows[0]["uncertainty_score"], "0.8")

    def test_stream_extxyz_parses_metadata_and_supports_excluding_indices(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            configs = Path(tmpdir) / "small.extxyz"
            write_small_extxyz(configs)

            frames = list(
                stream_extxyz(
                    configs,
                    exclude_indices={1},
                    max_configs=2,
                )
            )

        self.assertEqual([index for index, _atoms in frames], [0, 2])
        self.assertEqual(frames[0][1].info["rxn_id"], "rxn0")
        self.assertEqual(frames[0][1].info["config_type"], "reactant")
        self.assertEqual(frames[0][1].info["formula"], "H2")
        self.assertEqual(frames[0][1].info["REF_energy"], -1.0)
        self.assertEqual(frames[0][1].arrays["REF_forces"].shape, (2, 3))

    def test_low_frequency_quotas_fill_requested_total_when_capacity_allows(self):
        counts = Counter({
            ("rare", "reactant"): 2,
            ("common", "intermediate"): 100,
        })

        quotas = allocate_low_frequency_quotas(counts, 10)

        self.assertEqual(sum(quotas.values()), 10)
        self.assertEqual(quotas[("rare", "reactant")], 2)
        self.assertLess(quotas[("common", "intermediate")], 100)

    def test_selection_size_defaults_to_current_train_size_until_target(self):
        self.assertEqual(
            resolve_selection_size(
                current_train_size=500,
                target_train_size=30_000,
                max_add_size=None,
                explicit_size=None,
            ),
            500,
        )
        self.assertEqual(
            resolve_selection_size(
                current_train_size=20_000,
                target_train_size=30_000,
                max_add_size=None,
                explicit_size=None,
            ),
            10_000,
        )
        self.assertEqual(
            resolve_selection_size(
                current_train_size=20_000,
                target_train_size=30_000,
                max_add_size=6_000,
                explicit_size=None,
            ),
            6_000,
        )
        self.assertEqual(
            allocate_bucket_sizes(
                10,
                top_fraction=0.50,
                mid_fraction=0.30,
                reserve_fraction=0.20,
            ),
            (5, 3, 2),
        )


    def test_filter_manifest_removes_excluded_indices(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            manifest = tmp_path / "manifest.csv"
            exclude = tmp_path / "exclude.csv"
            output = tmp_path / "filtered.csv"
            summary = tmp_path / "summary.json"
            fieldnames = ["index", "value"]
            for path, rows in [
                (manifest, [{"index": "1", "value": "a"}, {"index": "2", "value": "b"}, {"index": "3", "value": "c"}]),
                (exclude, [{"index": "2", "value": "b"}]),
            ]:
                with path.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows(rows)

            filter_manifest(
                argparse.Namespace(
                    manifest=manifest,
                    exclude_manifest=[exclude],
                    output_manifest=output,
                    summary_output=summary,
                )
            )

            with output.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            summary_data = json.loads(summary.read_text(encoding="utf-8"))

        self.assertEqual([row["index"] for row in rows], ["1", "3"])
        self.assertEqual(summary_data["read_count"], 3)
        self.assertEqual(summary_data["removed_count"], 1)
        self.assertEqual(summary_data["written_count"], 2)

    def test_extend_train_h5_appends_selected_manifest_records(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            base_train_h5 = tmp_path / "base" / "train_0.h5"
            selected_h5 = tmp_path / "selected" / "train_0.h5"
            base_val_h5 = tmp_path / "base" / "val_0.h5"
            write_official_h5(base_train_h5, head="Default")
            write_official_h5(selected_h5, head="committee_0")
            write_official_h5(base_val_h5, head="Default")
            selected_manifest = tmp_path / "selected_manifest.csv"
            with selected_manifest.open("w", encoding="utf-8", newline="") as handle:
                fieldnames = [
                    "index",
                    "h5_file",
                    "h5_batch",
                    "h5_config",
                    "h5_local_index",
                    "config_type",
                    "rxn_id",
                ]
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerow({
                    "index": "42",
                    "h5_file": str(selected_h5),
                    "h5_batch": "config_batch_0",
                    "h5_config": "config_1",
                    "h5_local_index": "1",
                    "config_type": "intermediate",
                    "rxn_id": "rxn42",
                })
            output_datadir = tmp_path / "round_next" / "data"
            summary = tmp_path / "round_next" / "metadata.json"

            extend_train_h5(
                argparse.Namespace(
                    base_train_h5=[base_train_h5],
                    selected_manifest=selected_manifest,
                    output_datadir=output_datadir,
                    summary_output=summary,
                    base_val_h5=base_val_h5,
                    head="Default",
                    batch_size=2,
                    overwrite=False,
                )
            )

            with h5py.File(output_datadir / "train" / "train_0.h5", "r") as h5_file:
                batch = h5_file["config_batch_0"]
                self.assertEqual(len(batch.keys()), 3)
                appended = batch["config_2"]
                self.assertEqual(appended["head"][()], b"Default")
                self.assertEqual(appended["charges"][()], b"None")
                self.assertEqual(appended["stress"][()], b"None")
                self.assertEqual(appended["atomic_numbers"].shape, (2,))
            self.assertTrue((output_datadir / "val" / "val_0.h5").exists())
            summary_data = json.loads(summary.read_text(encoding="utf-8"))

        self.assertEqual(summary_data["base_count"], 2)
        self.assertEqual(summary_data["selected_count"], 1)
        self.assertEqual(summary_data["total_train_count"], 3)
        self.assertEqual(summary_data["selected_rxn_id_count"], 1)

    def test_select_candidates_auto_size_uses_strategy_b_without_overlap(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            scores_csv = tmp_path / "scores.csv"
            manifest = tmp_path / "selected_manifest.csv"
            summary = tmp_path / "selection_summary.json"
            write_scores_csv(
                scores_csv,
                [
                    {"index": index, "force_mae": float(index)}
                    for index in range(100)
                ],
            )

            select_candidates(
                argparse.Namespace(
                    scores_csv=scores_csv,
                    output_manifest=manifest,
                    summary_output=summary,
                    selection_size=None,
                    current_train_size=10,
                    target_train_size=30,
                    max_add_size=None,
                    top_size=None,
                    mid_size=None,
                    reserve_size=None,
                    top_fraction=0.50,
                    mid_fraction=0.30,
                    reserve_fraction=0.20,
                    mid_low_quantile=0.80,
                    mid_high_quantile=0.95,
                    score_column="force_mae",
                    group_keys="rxn_id,config_type",
                    seed=7,
                )
            )

            with manifest.open("r", encoding="utf-8", newline="") as handle:
                selected = list(csv.DictReader(handle))
            summary_data = json.loads(summary.read_text(encoding="utf-8"))

        top_indices = [
            int(row["index"])
            for row in selected
            if row["selection_bucket"] == "top_uncertainty"
        ]
        mid_indices = [
            int(row["index"])
            for row in selected
            if row["selection_bucket"] == "mid_quantile_diverse"
        ]
        reserve_indices = [
            int(row["index"])
            for row in selected
            if row["selection_bucket"] == "low_frequency_reserve"
        ]
        self.assertEqual(summary_data["target_size"], 10)
        self.assertEqual(summary_data["next_train_size"], 20)
        self.assertEqual(summary_data["bucket_counts"]["top_uncertainty"], 5)
        self.assertEqual(summary_data["bucket_counts"]["mid_quantile_diverse"], 3)
        self.assertEqual(summary_data["bucket_counts"]["low_frequency_reserve"], 2)
        self.assertEqual(top_indices, [99, 98, 97, 96, 95])
        self.assertTrue(all(80 <= index < 95 for index in mid_indices))
        self.assertEqual(len({row["index"] for row in selected}), len(selected))
        self.assertEqual(len(reserve_indices), 2)

    def test_config_type_rxn_balanced_strategy_prevents_intermediate_domination(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            scores_csv = tmp_path / "committee_scores.csv"
            manifest = tmp_path / "selected_manifest.csv"
            summary = tmp_path / "selection_summary.json"
            fieldnames = [*SCORE_FIELDNAMES, "force_std_max"]
            rows = []
            source_index = 0
            for config_type, count, base_score in [
                ("reactant", 20, 100.0),
                ("product", 20, 200.0),
                ("transition_state", 20, 300.0),
                ("intermediate", 120, 1000.0),
            ]:
                for offset in range(count):
                    rows.append({
                        "index": source_index,
                        "source_id": f"committee_0:{source_index}",
                        "committee_head": "committee_0",
                        "h5_local_index": source_index,
                        "rxn_id": f"{config_type}_rxn_{offset % 40}",
                        "reaction_key": f"{config_type}_rxn_{offset % 40}",
                        "config_type": config_type,
                        "type": config_type,
                        "formula": "H2",
                        "frame_index": offset,
                        "num_frames": count,
                        "num_atoms": 2,
                        "energy_ref": -1.0,
                        "energy_pred": -1.0,
                        "energy_abs_error": 0.0,
                        "energy_abs_error_per_atom": 0.0,
                        "force_mae": 0.01,
                        "force_rmse": 0.01,
                        "force_max_abs_error": 0.01,
                        "ref_force_rms": 0.1,
                        "ref_force_max_norm": 0.2,
                        "force_std_max": base_score + offset,
                    })
                    source_index += 1
            with scores_csv.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                for row in rows:
                    writer.writerow({field: row.get(field) for field in fieldnames})

            select_candidates(
                argparse.Namespace(
                    scores_csv=scores_csv,
                    output_manifest=manifest,
                    summary_output=summary,
                    selection_size=20,
                    current_train_size=None,
                    target_train_size=30_000,
                    max_add_size=None,
                    top_size=None,
                    mid_size=None,
                    reserve_size=None,
                    top_fraction=0.50,
                    mid_fraction=0.30,
                    reserve_fraction=0.20,
                    mid_low_quantile=0.80,
                    mid_high_quantile=0.95,
                    score_column="force_std_max",
                    group_keys="rxn_id,config_type",
                    selection_strategy="config_type_rxn_balanced",
                    type_fractions="reactant:0.15,product:0.15,transition_state:0.30,intermediate:0.40",
                    type_key="config_type",
                    rxn_key="rxn_id",
                    max_per_rxn_type=1,
                    seed=7,
                )
            )

            with manifest.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                output_fieldnames = list(reader.fieldnames or [])
                selected = list(reader)
            summary_data = json.loads(summary.read_text(encoding="utf-8"))

        counts = Counter(row["config_type"] for row in selected)
        rxn_type_counts = Counter((row["rxn_id"], row["config_type"]) for row in selected)
        self.assertEqual(counts["reactant"], 3)
        self.assertEqual(counts["product"], 3)
        self.assertEqual(counts["transition_state"], 6)
        self.assertEqual(counts["intermediate"], 8)
        self.assertLess(counts["intermediate"], 20)
        self.assertLessEqual(max(rxn_type_counts.values()), 1)
        self.assertIn("force_std_max", output_fieldnames)
        self.assertEqual(summary_data["selection_strategy"], "config_type_rxn_balanced")
        self.assertEqual(summary_data["type_counts_selected"]["intermediate"], 8)
        self.assertEqual(summary_data["score_column"], "force_std_max")

    def test_select_compare_writes_two_manifests_and_overlap_summary(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            scores_csv = tmp_path / "committee_scores.csv"
            output_dir = tmp_path / "compare"
            fieldnames = [
                *SCORE_FIELDNAMES,
                "force_std_max",
                "force_std_mean",
                "committee_force_mae",
                "committee_force_max_abs_error",
            ]
            rows = []
            source_index = 0
            for config_type, count, base_score in [
                ("reactant", 10, 100.0),
                ("product", 10, 200.0),
                ("transition_state", 10, 300.0),
                ("intermediate", 40, 1000.0),
            ]:
                for offset in range(count):
                    rows.append({
                        "index": source_index,
                        "source_id": f"committee_0:{source_index}",
                        "committee_head": "committee_0",
                        "h5_local_index": source_index,
                        "rxn_id": f"{config_type}_rxn_{offset % 20}",
                        "reaction_key": f"{config_type}_rxn_{offset % 20}",
                        "config_type": config_type,
                        "type": config_type,
                        "formula": "H2",
                        "frame_index": offset,
                        "num_frames": count,
                        "num_atoms": 2,
                        "energy_ref": -1.0,
                        "energy_pred": -1.0,
                        "energy_abs_error": 0.0,
                        "energy_abs_error_per_atom": 0.0,
                        "force_mae": 0.01,
                        "force_rmse": 0.01,
                        "force_max_abs_error": 0.01,
                        "ref_force_rms": 0.1,
                        "ref_force_max_norm": 0.2,
                        "force_std_max": base_score + offset,
                        "force_std_mean": base_score + (count - offset),
                        "committee_force_mae": base_score * 0.01 + offset,
                        "committee_force_max_abs_error": base_score * 0.02 + offset,
                    })
                    source_index += 1
            with scores_csv.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                for row in rows:
                    writer.writerow({field: row.get(field) for field in fieldnames})

            compare_score_selections(
                argparse.Namespace(
                    scores_csv=scores_csv,
                    output_dir=output_dir,
                    output_prefix="selected_next",
                    comparison_output=None,
                    score_columns="force_std_max,force_std_mean",
                    error_columns="committee_force_max_abs_error,committee_force_mae",
                    selection_size=20,
                    current_train_size=None,
                    target_train_size=30_000,
                    max_add_size=None,
                    top_size=None,
                    mid_size=None,
                    reserve_size=None,
                    top_fraction=0.50,
                    mid_fraction=0.30,
                    reserve_fraction=0.20,
                    mid_low_quantile=0.80,
                    mid_high_quantile=0.95,
                    group_keys="rxn_id,config_type",
                    selection_strategy="config_type_rxn_balanced",
                    type_fractions="reactant:0.15,product:0.15,transition_state:0.30,intermediate:0.40",
                    type_key="config_type",
                    rxn_key="rxn_id",
                    max_per_rxn_type=1,
                    seed=7,
                )
            )

            max_manifest = output_dir / "selected_next_force_std_max_manifest.csv"
            mean_manifest = output_dir / "selected_next_force_std_mean_manifest.csv"
            comparison = json.loads((output_dir / "selected_next_comparison.json").read_text(encoding="utf-8"))

            self.assertTrue(max_manifest.exists())
            self.assertTrue(mean_manifest.exists())
            self.assertEqual(comparison["score_columns"], ["force_std_max", "force_std_mean"])
            self.assertEqual(len(comparison["pairwise_overlap"]), 1)
            self.assertIn("force_std_max", comparison["selections"])
            self.assertIn("force_std_mean", comparison["selections"])
            self.assertIn(
                "force_std_max__vs__committee_force_max_abs_error",
                comparison["all_candidate_error_correlations"],
            )
            self.assertEqual(
                comparison["selections"]["force_std_max"]["summary"]["selection_strategy"],
                "config_type_rxn_balanced",
            )

    def test_select_candidates_writes_mixed_manifest_and_summary(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            scores_csv = tmp_path / "scores.csv"
            manifest = tmp_path / "selected_manifest.csv"
            summary = tmp_path / "selection_summary.json"
            write_scores_csv(
                scores_csv,
                [
                    {"index": index, "force_mae": score}
                    for index, score in enumerate(
                        [0.01, 0.02, 0.03, 0.04, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
                    )
                ],
            )

            select_candidates(
                argparse.Namespace(
                    scores_csv=scores_csv,
                    output_manifest=manifest,
                    summary_output=summary,
                    top_size=3,
                    mid_size=2,
                    reserve_size=2,
                    mid_low_quantile=0.4,
                    mid_high_quantile=0.8,
                    score_column="force_mae",
                    group_keys="rxn_id,config_type",
                    seed=7,
                )
            )

            with manifest.open("r", encoding="utf-8", newline="") as handle:
                selected = list(csv.DictReader(handle))
            summary_data = json.loads(summary.read_text(encoding="utf-8"))

        self.assertEqual(len(selected), 7)
        self.assertEqual(summary_data["selected_count"], 7)
        self.assertEqual(summary_data["bucket_counts"]["top_uncertainty"], 3)
        self.assertIn("mid_quantile_diverse", summary_data["bucket_counts"])
        self.assertIn("low_frequency_reserve", summary_data["bucket_counts"])
        self.assertEqual(len({row["index"] for row in selected}), len(selected))
        self.assertEqual([row["index"] for row in selected[:3]], ["9", "8", "7"])

    def test_write_h5_streams_selected_extxyz_frames_to_flat_h5(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            configs = tmp_path / "small.extxyz"
            manifest = tmp_path / "selected_manifest.csv"
            output_dir = tmp_path / "h5"
            summary = tmp_path / "h5_summary.json"
            write_small_extxyz(configs)
            write_scores_csv(
                manifest,
                [
                    {"index": 2, "force_mae": 0.6},
                    {"index": 0, "force_mae": 0.2},
                ],
            )

            write_h5(
                argparse.Namespace(
                    configs=configs,
                    manifest=manifest,
                    output_dir=output_dir,
                    summary_output=summary,
                    prefix="candidates",
                    head="Default",
                    shard_size=2,
                    energy_key="REF_energy",
                    forces_key="REF_forces",
                )
            )

            h5_path = output_dir / "candidates_0.h5"
            with h5py.File(h5_path, "r") as h5_file:
                group = h5_file["config_batch_0"]
                first = group["config_0"]
                second = group["config_1"]
                first_config_type = first["config_type"][()].decode()
                first_rxn_id = first["rxn_id"][()].decode()
                second_energy = float(second["energy"][()])
                second_forces_shape = second["forces"].shape
            summary_data = json.loads(summary.read_text(encoding="utf-8"))

        self.assertEqual(first_config_type, "reactant")
        self.assertEqual(first_rxn_id, "rxn0")
        self.assertEqual(second_energy, -3.0)
        self.assertEqual(second_forces_shape, (2, 3))
        self.assertEqual(summary_data["written_count"], 2)
        self.assertEqual(summary_data["shard_count"], 1)


if __name__ == "__main__":
    unittest.main()
