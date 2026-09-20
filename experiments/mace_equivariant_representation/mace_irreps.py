"""Lossless extraction of the persistent scalar/vector states returned by MACE."""

from dataclasses import dataclass
from typing import Tuple

import torch
from e3nn import o3


@dataclass(frozen=True)
class LayerFeatures:
    """One MACE interaction layer separated by irreducible representation."""

    scalars: torch.Tensor
    vectors: torch.Tensor
    irreps: o3.Irreps


def layer_irreps(model) -> Tuple[o3.Irreps, ...]:
    """Read each product block's actual output irreps from a loaded MACE model."""

    products = tuple(getattr(model, "products", ()))
    if not products:
        raise ValueError("Model exposes no MACE product layers")
    expected = int(getattr(model, "num_interactions", len(products)))
    if expected != len(products):
        raise ValueError(
            f"MACE interaction/product mismatch: {expected} interactions, "
            f"{len(products)} products"
        )
    result = []
    for layer, product in enumerate(products):
        try:
            result.append(o3.Irreps(product.linear.irreps_out))
        except AttributeError as error:
            raise ValueError(f"MACE product layer {layer} has no output irreps") from error
    return tuple(result)


def _split_layer(values: torch.Tensor, irreps: o3.Irreps) -> LayerFeatures:
    scalars = []
    vectors = []
    for (multiplicity, irrep), columns in zip(irreps, irreps.slices()):
        if irrep.l not in (0, 1):
            raise ValueError(
                f"Persistent l={irrep.l} feature found in {irreps}; this pipeline "
                "is frozen to the current MACE checkpoint's l=0/l=1 outputs"
            )
        block = values[:, columns].reshape(values.shape[0], multiplicity, irrep.dim)
        if irrep.l == 0:
            scalars.append(block[..., 0])
        else:
            vectors.append(block)
    scalar_tensor = (
        torch.cat(scalars, dim=1)
        if scalars
        else values.new_empty((values.shape[0], 0))
    )
    vector_tensor = (
        torch.cat(vectors, dim=1)
        if vectors
        else values.new_empty((values.shape[0], 0, 3))
    )
    return LayerFeatures(scalar_tensor, vector_tensor, irreps)


def split_node_irreps(model, node_feats: torch.Tensor) -> Tuple[LayerFeatures, ...]:
    """Split concatenated ``model(...)["node_feats"]`` by layer and irrep.

    MACE concatenates its product-layer outputs along the last dimension.  This
    routine uses the model's recorded irreps to reverse that operation without
    discarding vector components or manufacturing absent tensor degrees.
    """

    if node_feats.ndim != 2:
        raise ValueError(f"node_feats must be rank two, got shape {tuple(node_feats.shape)}")
    if not torch.isfinite(node_feats).all():
        raise ValueError("node_feats contains non-finite values")
    irreps_by_layer = layer_irreps(model)
    expected_width = sum(irreps.dim for irreps in irreps_by_layer)
    if node_feats.shape[1] != expected_width:
        raise ValueError(
            f"node_feats width {node_feats.shape[1]} disagrees with model irreps "
            f"width {expected_width}"
        )
    layers = []
    start = 0
    for irreps in irreps_by_layer:
        stop = start + irreps.dim
        layers.append(_split_layer(node_feats[:, start:stop], irreps))
        start = stop
    return tuple(layers)

