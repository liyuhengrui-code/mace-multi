import pytest
import torch
from e3nn import o3

from experiments.mace_equivariant_representation.mace_irreps import LayerFeatures


def layer(scalars, vectors):
    c0 = scalars.shape[1]
    c1 = vectors.shape[1]
    parts = []
    if c0:
        parts.append(f"{c0}x0e")
    if c1:
        parts.append(f"{c1}x1o")
    return LayerFeatures(scalars, vectors, o3.Irreps(" + ".join(parts)))


def covariance(x):
    return x.T @ x / len(x)


def vector_covariance(v):
    return torch.einsum("ncm,ndm->cd", v, v) / (3 * len(v))


def fitted(layers, numbers, **kwargs):
    from experiments.mace_equivariant_representation.irrep_whitening import (
        ElementIrrepWhitener,
    )

    return ElementIrrepWhitener.fit(
        layers,
        numbers,
        pool_digest="pool-sha",
        checkpoint_digest="model-sha",
        **kwargs,
    )


def test_centers_and_whitens_scalars_separately_for_each_element_and_layer():
    generator = torch.Generator().manual_seed(9)
    base = torch.randn(800, 3, generator=generator, dtype=torch.float64)
    mix = torch.tensor([[2.0, 0.2, 0.0], [0.5, 1.3, 0.1], [0.2, -0.4, 0.8]], dtype=torch.float64)
    numbers = torch.cat((torch.ones(400, dtype=torch.long), torch.full((400,), 6)))
    scalars0 = base @ mix.T + torch.where(numbers[:, None] == 1, 7.0, -3.0)
    scalars1 = (base[:, :2] @ torch.tensor([[1.1, 0.4], [-0.3, 2.0]], dtype=torch.float64).T) + 11.0
    empty0 = torch.empty(800, 0, 3, dtype=torch.float64)

    whitener = fitted((layer(scalars0, empty0), layer(scalars1, empty0)), numbers)
    transformed = whitener.transform((layer(scalars0, empty0), layer(scalars1, empty0)), numbers)

    for result in transformed:
        for z in (1, 6):
            values = result.scalars[numbers == z]
            torch.testing.assert_close(values.mean(0), torch.zeros(values.shape[1], dtype=values.dtype), atol=2e-12, rtol=0)
            torch.testing.assert_close(covariance(values), torch.eye(values.shape[1], dtype=values.dtype), atol=2e-10, rtol=2e-10)


def test_whitens_vector_multiplicity_covariance_without_subtracting_vector_mean():
    generator = torch.Generator().manual_seed(21)
    raw = torch.randn(600, 3, 3, generator=generator, dtype=torch.float64)
    mixing = torch.tensor([[2.0, 0.2, 0.1], [0.5, 1.1, -0.2], [0.3, 0.4, 1.7]], dtype=torch.float64)
    vectors = torch.einsum("ncm,dc->ndm", raw, mixing)
    scalars = torch.empty(600, 0, dtype=torch.float64)
    numbers = torch.full((600,), 8, dtype=torch.long)

    result = fitted((layer(scalars, vectors),), numbers).transform((layer(scalars, vectors),), numbers)[0]

    torch.testing.assert_close(vector_covariance(result.vectors), torch.eye(3, dtype=torch.float64), atol=2e-10, rtol=2e-10)
    assert torch.linalg.vector_norm(result.vectors.mean((0, 1))) > 0


def test_vector_whitening_commutes_with_proper_rotations():
    generator = torch.Generator().manual_seed(31)
    vectors = torch.randn(200, 4, 3, generator=generator, dtype=torch.float64)
    scalars = torch.randn(200, 2, generator=generator, dtype=torch.float64)
    numbers = torch.full((200,), 7, dtype=torch.long)
    q, _ = torch.linalg.qr(torch.randn(3, 3, generator=generator, dtype=torch.float64))
    if torch.linalg.det(q) < 0:
        q[:, 0] *= -1
    source = (layer(scalars, vectors),)
    rotated = (layer(scalars, vectors @ q),)
    whitener = fitted(source, numbers)

    expected = whitener.transform(source, numbers)[0].vectors @ q
    actual = whitener.transform(rotated, numbers)[0].vectors

    torch.testing.assert_close(actual, expected, atol=2e-12, rtol=2e-12)


def test_low_rank_element_statistics_remain_finite_with_eigenvalue_floor():
    scalars = torch.tensor([[1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]], dtype=torch.float64)
    vectors = scalars[:, :, None].repeat(1, 1, 3)
    numbers = torch.tensor([1, 1])

    result = fitted((layer(scalars, vectors),), numbers, relative_floor=1e-4).transform((layer(scalars, vectors),), numbers)[0]

    assert torch.isfinite(result.scalars).all()
    assert torch.isfinite(result.vectors).all()


def test_rejects_elements_that_were_not_present_during_fit():
    scalars = torch.arange(12, dtype=torch.float64).reshape(6, 2)
    vectors = torch.zeros(6, 0, 3, dtype=torch.float64)
    whitener = fitted((layer(scalars, vectors),), torch.ones(6, dtype=torch.long))

    with pytest.raises(ValueError, match="Unseen element 6"):
        whitener.transform((layer(scalars, vectors),), torch.full((6,), 6, dtype=torch.long))


def test_state_round_trip_pins_pool_checkpoint_and_irrep_layout():
    from experiments.mace_equivariant_representation.irrep_whitening import ElementIrrepWhitener

    generator = torch.Generator().manual_seed(43)
    scalars = torch.randn(40, 2, generator=generator, dtype=torch.float64)
    vectors = torch.randn(40, 2, 3, generator=generator, dtype=torch.float64)
    numbers = torch.full((40,), 6, dtype=torch.long)
    original = fitted((layer(scalars, vectors),), numbers)
    state = original.state_dict()
    restored = ElementIrrepWhitener.from_state_dict(
        state,
        expected_pool_digest="pool-sha",
        expected_checkpoint_digest="model-sha",
    )

    expected = original.transform((layer(scalars, vectors),), numbers)[0]
    actual = restored.transform((layer(scalars, vectors),), numbers)[0]
    torch.testing.assert_close(actual.scalars, expected.scalars)
    torch.testing.assert_close(actual.vectors, expected.vectors)
    with pytest.raises(ValueError, match="pool digest"):
        ElementIrrepWhitener.from_state_dict(state, expected_pool_digest="changed")
    with pytest.raises(ValueError, match="checkpoint digest"):
        ElementIrrepWhitener.from_state_dict(state, expected_checkpoint_digest="changed")


def test_rejects_layout_changes_after_fit():
    scalars = torch.randn(20, 2, dtype=torch.float64)
    vectors = torch.randn(20, 1, 3, dtype=torch.float64)
    numbers = torch.ones(20, dtype=torch.long)
    whitener = fitted((layer(scalars, vectors),), numbers)
    changed = layer(torch.cat((scalars, scalars[:, :1]), dim=1), vectors)

    with pytest.raises(ValueError, match="irrep layout"):
        whitener.transform((changed,), numbers)

