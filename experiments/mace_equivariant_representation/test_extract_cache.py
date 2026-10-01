import h5py
import numpy as np
import pytest


def geometry(path, labels=False):
    with h5py.File(path, "w") as f:
        f["ptr"] = [0, 2, 3]
        f["numbers"] = np.array([1, 6, 8], dtype=np.int16)
        f["positions"] = np.zeros((3, 3), dtype=np.float64)
        f["uids"] = np.array([b"a", b"b"])
        f["frame_ids"] = np.array([b"fa", b"fb"])
        f["master_indices"] = [9, 12]
        if labels:
            f["forces"] = np.zeros((3, 3))


def test_geometry_reader_rejects_label_files_and_changed_inputs(tmp_path):
    from experiments.mace_equivariant_representation.extract_cache import read_training_geometry
    from experiments.mace_equivariant_representation.pipeline import sha256_file
    path = tmp_path / "geometry.h5"
    geometry(path, labels=True)
    with pytest.raises(ValueError, match="label"):
        read_training_geometry(path, sha256_file(path), "train")
    geometry(path)
    with pytest.raises(ValueError, match="digest"):
        read_training_geometry(path, "not-the-file-hash", "train")
    with pytest.raises(ValueError, match="train"):
        read_training_geometry(path, sha256_file(path), "val")


def test_geometry_reader_preserves_uid_atom_and_frame_order(tmp_path):
    from experiments.mace_equivariant_representation.extract_cache import read_training_geometry
    from experiments.mace_equivariant_representation.pipeline import sha256_file
    path = tmp_path / "geometry.h5"
    geometry(path)
    result = read_training_geometry(path, sha256_file(path), "train")
    assert result["uids"].tolist() == ["a", "b"]
    assert result["frame_ids"].tolist() == ["fa", "fb"]
    assert result["numbers"].tolist() == [1, 6, 8]
    assert result["ptr"].tolist() == [0, 2, 3]
