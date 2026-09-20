from types import SimpleNamespace

import pytest
import torch
from e3nn import o3


def fake_model(*specs: str):
    products = [
        SimpleNamespace(linear=SimpleNamespace(irreps_out=o3.Irreps(spec)))
        for spec in specs
    ]
    return SimpleNamespace(products=products, num_interactions=len(products))


def test_splits_each_mace_layer_into_exact_scalar_and_vector_channels():
    from experiments.mace_equivariant_representation.mace_irreps import (
        layer_irreps,
        split_node_irreps,
    )

    model = fake_model("2x0e + 2x1o", "2x0e")
    node_feats = torch.arange(20, dtype=torch.float64).reshape(2, 10)

    assert tuple(map(str, layer_irreps(model))) == ("2x0e+2x1o", "2x0e")
    layers = split_node_irreps(model, node_feats)

    assert len(layers) == 2
    torch.testing.assert_close(layers[0].scalars, node_feats[:, :2])
    torch.testing.assert_close(layers[0].vectors, node_feats[:, 2:8].reshape(2, 2, 3))
    torch.testing.assert_close(layers[1].scalars, node_feats[:, 8:10])
    assert layers[1].vectors.shape == (2, 0, 3)
    assert layers[0].scalars.dtype == node_feats.dtype
    assert layers[0].vectors.device == node_feats.device


def test_rejects_a_feature_width_that_disagrees_with_model_irreps():
    from experiments.mace_equivariant_representation.mace_irreps import split_node_irreps

    with pytest.raises(ValueError, match="width"):
        split_node_irreps(fake_model("2x0e + 2x1o", "2x0e"), torch.zeros(3, 9))


def test_rejects_persistent_irreps_other_than_current_mace_scalars_and_vectors():
    from experiments.mace_equivariant_representation.mace_irreps import split_node_irreps

    with pytest.raises(ValueError, match="l=2"):
        split_node_irreps(fake_model("1x0e + 1x2e"), torch.zeros(2, 6))


def test_rejects_nonfinite_node_features():
    from experiments.mace_equivariant_representation.mace_irreps import split_node_irreps

    features = torch.zeros(2, 4)
    features[0, 0] = torch.nan
    with pytest.raises(ValueError, match="non-finite"):
        split_node_irreps(fake_model("1x0e + 1x1o"), features)

