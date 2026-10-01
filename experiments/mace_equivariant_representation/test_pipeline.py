import json

import numpy as np
import pytest
import torch
from e3nn import o3

from experiments.mace_equivariant_representation.mace_irreps import LayerFeatures


def sample():
    generator = torch.Generator().manual_seed(51)
    numbers = torch.tensor([1, 6, 1, 8, 1, 6], dtype=torch.long)
    positions = torch.randn(6, 3, generator=generator, dtype=torch.float64)
    ptr = np.array([0, 3, 6], dtype=np.int64)
    layer0 = LayerFeatures(
        torch.randn(6, 2, generator=generator, dtype=torch.float64),
        torch.randn(6, 2, 3, generator=generator, dtype=torch.float64),
        o3.Irreps("2x0e + 2x1o"),
    )
    layer1 = LayerFeatures(
        torch.randn(6, 1, generator=generator, dtype=torch.float64),
        torch.empty(6, 0, 3, dtype=torch.float64),
        o3.Irreps("1x0e"),
    )
    return (layer0, layer1), numbers, positions, ptr, ("frame-a", "frame-b")


def write_cache(path, **overrides):
    from experiments.mace_equivariant_representation.pipeline import write_atomic_cache

    layers, numbers, positions, ptr, uids = sample()
    arguments = dict(
        output=path,
        layers=layers,
        numbers=numbers,
        positions=positions,
        ptr=ptr,
        uids=uids,
        pool_digest="pool-sha",
        checkpoint_digest="model-sha",
        source_split="train",
        labels_read=False,
        validation_or_test_used=False,
    )
    arguments.update(overrides)
    return write_atomic_cache(**arguments)


def test_raw_cache_requires_training_geometry_and_forbids_label_reads(tmp_path):
    with pytest.raises(ValueError, match="training split"):
        write_cache(tmp_path / "val", source_split="val")
    with pytest.raises(ValueError, match="labels"):
        write_cache(tmp_path / "labels", labels_read=True)
    with pytest.raises(ValueError, match="validation/test"):
        write_cache(tmp_path / "leak", validation_or_test_used=True)


def test_cache_preserves_atomic_order_and_pins_all_input_digests(tmp_path):
    from experiments.mace_equivariant_representation.pipeline import load_atomic_cache

    directory = tmp_path / "cache"
    write_cache(directory)
    loaded = load_atomic_cache(
        directory,
        expected_pool_digest="pool-sha",
        expected_checkpoint_digest="model-sha",
    )
    _, numbers, positions, ptr, uids = sample()
    np.testing.assert_array_equal(loaded.numbers, numbers.numpy())
    np.testing.assert_array_equal(loaded.positions, positions.numpy())
    np.testing.assert_array_equal(loaded.ptr, ptr)
    assert loaded.uids == uids
    with pytest.raises(ValueError, match="pool digest"):
        load_atomic_cache(directory, expected_pool_digest="changed")
    with pytest.raises(ValueError, match="checkpoint digest"):
        load_atomic_cache(directory, expected_checkpoint_digest="changed")


def test_cache_rejects_changed_artifacts_and_invalid_structure_bridge(tmp_path):
    from experiments.mace_equivariant_representation.pipeline import (
        load_atomic_cache,
        write_atomic_cache,
    )

    directory = tmp_path / "cache"
    write_cache(directory)
    positions_path = directory / "positions.npy"
    positions = np.load(positions_path, allow_pickle=False)
    positions[0, 0] += 1
    np.save(positions_path, positions, allow_pickle=False)
    with pytest.raises(ValueError, match="changed"):
        load_atomic_cache(directory)

    layers, numbers, positions, _, uids = sample()
    with pytest.raises(ValueError, match="ptr"):
        write_atomic_cache(
            tmp_path / "invalid",
            layers,
            numbers,
            positions,
            np.array([0, 2, 5]),
            uids,
            pool_digest="pool-sha",
            checkpoint_digest="model-sha",
        )


def test_streamed_whitener_round_trip_is_locked_to_cache(tmp_path):
    from experiments.mace_equivariant_representation.pipeline import (
        fit_whitener,
        load_atomic_cache,
        load_whitener,
    )

    cache = tmp_path / "cache"
    output = tmp_path / "whitener"
    write_cache(cache)
    fit_whitener(cache, output, chunk_atoms=2)
    loaded_cache = load_atomic_cache(cache)
    whitener = load_whitener(output, loaded_cache)
    transformed = whitener.transform(loaded_cache.torch_layers(), loaded_cache.torch_numbers())

    assert len(transformed) == 2
    assert all(torch.isfinite(layer.scalars).all() for layer in transformed)
    assert json.loads((output / "RECEIPT.json").read_text())["labels_read"] is False
    with pytest.raises(ValueError, match="cache receipt"):
        changed = json.loads((output / "RECEIPT.json").read_text())
        changed["input_cache_receipt_sha256"] = "changed"
        (output / "RECEIPT.json").write_text(json.dumps(changed))
        load_whitener(output, loaded_cache)


def test_get_encoding_refuses_untrained_checkpoint_then_writes_ordered_features(tmp_path):
    from experiments.mace_equivariant_representation.get_encoder import (
        GETConfigurationEncoder,
        state_dict_sha256,
    )
    from experiments.mace_equivariant_representation.pipeline import (
        encode_get,
        fit_whitener,
        save_get_checkpoint,
        sha256_file,
    )

    cache = tmp_path / "cache"
    whitener = tmp_path / "whitener"
    write_cache(cache)
    fit_whitener(cache, whitener, chunk_atoms=2)
    config = {
        "scalar_dim": 3,
        "atomic_numbers": (1, 6, 8),
        "hidden_dim": 12,
        "radial_dim": 6,
        "num_rbf": 6,
        "num_heads": 3,
        "num_layers": 1,
        "sparse_k": 3,
        "dropout": 0.0,
    }
    model = GETConfigurationEncoder(**config).eval()
    untrained = tmp_path / "untrained.pt"
    save_get_checkpoint(untrained, model, config)
    with pytest.raises(RuntimeError, match="untrained GET"):
        encode_get(cache, whitener, untrained, tmp_path / "rejected", chunk_structures=1)

    model.mark_trained(
        {
            "status": "complete",
            "objective": "get_paper_denoising",
            "training_digest": "get-training-sha",
            "checkpoint_digest": "get-model-sha",
            "input_cache_receipt_sha256": sha256_file(cache / "RECEIPT.json"),
            "whitener_receipt_sha256": sha256_file(whitener / "RECEIPT.json"),
            "state_dict_sha256": state_dict_sha256(model),
            "step": 50,
        }
    )
    trained = tmp_path / "trained.pt"
    save_get_checkpoint(trained, model, config)
    output = tmp_path / "encoded"
    encode_get(cache, whitener, trained, output, chunk_structures=1)
    features = np.load(output / "configuration_features.npy", allow_pickle=False)
    uids = np.load(output / "uids.npy", allow_pickle=False)

    assert features.shape == (2, 12)
    assert np.isfinite(features).all()
    assert uids.tolist() == ["frame-a", "frame-b"]
    receipt = json.loads((output / "RECEIPT.json").read_text())
    assert receipt["trained_get_provenance"]["step"] == 50
    assert receipt["labels_read"] is False

    for field in ("input_cache_receipt_sha256", "whitener_receipt_sha256"):
        changed = torch.load(trained)
        changed["trained_provenance"][field] = "different-input"
        bad_path = tmp_path / f"bad_{field}.pt"
        torch.save(changed, bad_path)
        with pytest.raises(ValueError, match="provenance"):
            encode_get(cache, whitener, bad_path, tmp_path / field, chunk_structures=1)
