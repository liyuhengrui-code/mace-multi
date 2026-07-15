import csv
import importlib.util
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


def load_script():
    spec = importlib.util.spec_from_file_location(
        "score_dorts_committee_pool",
        ROOT / "score_dorts_committee_pool.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DortsPoolMetadataManifestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_script()

    def write_manifest(self, path, rows, fields=None):
        fields = fields or list(self.module.METADATA_FIELDS)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def row(file_name, key, index):
        return {
            "h5_file": file_name,
            "h5_batch": "config_batch_0",
            "h5_config": f"config_{index}",
            "dorts_key": key,
            "parent_id": f"parent-{key}",
            "config_type": "ts",
            "formula": "CH4",
            "n_atoms": "5",
        }

    def test_reorders_rows_to_selected_h5_file_order(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "metadata.csv"
            self.write_manifest(manifest, [
                self.row("train_1.h5", "b", 0),
                self.row("train_0.h5", "a0", 0),
                self.row("train_0.h5", "a1", 1),
            ])
            rows = self.module.metadata_from_manifest(
                manifest,
                [Path("train_0.h5"), Path("train_1.h5")],
            )
            self.assertEqual([row["dorts_key"] for row in rows], ["a0", "a1", "b"])
            self.assertEqual([row["n_atoms"] for row in rows], [5, 5, 5])

    def test_rejects_missing_required_field(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "metadata.csv"
            fields = [field for field in self.module.METADATA_FIELDS if field != "formula"]
            self.write_manifest(manifest, [], fields=fields)
            with self.assertRaisesRegex(ValueError, "missing fields"):
                self.module.metadata_from_manifest(manifest, [Path("train_0.h5")])

    def test_rejects_selected_h5_file_without_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "metadata.csv"
            self.write_manifest(manifest, [self.row("train_0.h5", "a", 0)])
            with self.assertRaisesRegex(ValueError, "no rows"):
                self.module.metadata_from_manifest(
                    manifest,
                    [Path("train_0.h5"), Path("train_1.h5")],
                )


if __name__ == "__main__":
    unittest.main()
