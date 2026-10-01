import pytest
import torch


def encoder():
    from experiments.mace_equivariant_representation.get_encoder import (
        GETConfigurationEncoder,
    )

    torch.manual_seed(17)
    model = GETConfigurationEncoder(
        scalar_dim=5,
        atomic_numbers=(1, 6, 8),
        hidden_dim=24,
        radial_dim=12,
        num_rbf=12,
        num_heads=3,
        num_layers=2,
        sparse_k=3,
        dropout=0.0,
    )
    return model.eval()


def example():
    generator = torch.Generator().manual_seed(23)
    scalar = torch.randn(7, 5, generator=generator)
    numbers = torch.tensor([1, 6, 8, 1, 6, 1, 8])
    positions = torch.randn(7, 3, generator=generator)
    batch = torch.tensor([0, 0, 0, 1, 1, 1, 1])
    return scalar, numbers, positions, batch


def proper_rotation(seed):
    generator = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(3, 3, generator=generator))
    if torch.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def test_configuration_hidden_is_invariant_and_coordinates_are_equivariant():
    model = encoder()
    scalar, numbers, positions, batch = example()
    original = model(scalar, numbers, positions, batch)
    moved = positions.clone()
    rotations = (proper_rotation(3), proper_rotation(5))
    translations = (torch.tensor([2.0, -1.0, 0.5]), torch.tensor([-3.0, 0.2, 1.1]))
    for graph in (0, 1):
        mask = batch == graph
        moved[mask] = positions[mask] @ rotations[graph] + translations[graph]

    transformed = model(scalar, numbers, moved, batch)

    torch.testing.assert_close(
        transformed.configuration_embedding,
        original.configuration_embedding,
        atol=2e-5,
        rtol=2e-5,
    )
    expected_coordinates = original.coordinates.clone()
    for graph in (0, 1):
        mask = batch == graph
        expected_coordinates[mask] = (
            original.coordinates[mask] @ rotations[graph] + translations[graph]
        )
    torch.testing.assert_close(
        transformed.coordinates, expected_coordinates, atol=3e-5, rtol=3e-5
    )


def test_atom_permutations_preserve_configuration_embedding_and_permute_outputs():
    model = encoder()
    scalar, numbers, positions, batch = example()
    reference = model(scalar, numbers, positions, batch)
    permutation = torch.tensor([2, 0, 1, 6, 3, 5, 4])
    inverse = torch.argsort(permutation)

    actual = model(
        scalar[permutation],
        numbers[permutation],
        positions[permutation],
        batch[permutation],
    )

    torch.testing.assert_close(
        actual.configuration_embedding,
        reference.configuration_embedding,
        atol=2e-5,
        rtol=2e-5,
    )
    torch.testing.assert_close(actual.atom_hidden[inverse], reference.atom_hidden, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(actual.coordinates[inverse], reference.coordinates, atol=2e-5, rtol=2e-5)


def test_batched_graphs_are_isolated():
    model = encoder()
    scalar, numbers, positions, batch = example()
    together = model(scalar, numbers, positions, batch)
    separate = []
    for graph in (0, 1):
        mask = batch == graph
        separate.append(
            model(
                scalar[mask], numbers[mask], positions[mask], torch.zeros(mask.sum(), dtype=torch.long)
            )
        )

    torch.testing.assert_close(
        together.configuration_embedding,
        torch.cat([item.configuration_embedding for item in separate]),
        atol=2e-5,
        rtol=2e-5,
    )
    torch.testing.assert_close(together.atom_hidden, torch.cat([item.atom_hidden for item in separate]), atol=2e-5, rtol=2e-5)


def test_acquisition_features_require_trained_provenance():
    from experiments.mace_equivariant_representation.get_encoder import state_dict_sha256

    model = encoder()
    inputs = example()
    with pytest.raises(RuntimeError, match="untrained GET"):
        model.acquisition_features(*inputs)
    with pytest.raises(ValueError, match="digest"):
        model.mark_trained({"training_digest": ""})

    with pytest.raises(ValueError, match="state_dict_sha256"):
        model.mark_trained(
            {
                "status": "complete",
                "objective": "get_paper_denoising",
                "training_digest": "train-sha",
                "checkpoint_digest": "get-sha",
                "step": 1200,
            }
        )
    provenance = {
        "status": "complete",
        "objective": "get_paper_denoising",
        "training_digest": "train-sha",
        "checkpoint_digest": "get-sha",
        "state_dict_sha256": state_dict_sha256(model),
        "step": 1200,
    }
    model.mark_trained(provenance)
    expected = model(*inputs).configuration_embedding
    actual = model.acquisition_features(*inputs)
    torch.testing.assert_close(actual, expected)
    assert not actual.requires_grad

    with torch.no_grad():
        next(model.parameters()).add_(1.0)
    with pytest.raises(RuntimeError, match="weights changed"):
        model.acquisition_features(*inputs)


def test_rejects_unknown_elements_and_noncontiguous_batch_ids():
    model = encoder()
    scalar, numbers, positions, batch = example()
    changed = numbers.clone()
    changed[0] = 9
    with pytest.raises(ValueError, match="atomic number 9"):
        model(scalar, changed, positions, batch)
    with pytest.raises(ValueError, match="contiguous"):
        model(scalar, numbers, positions, batch + 1)


def test_energy_gradient_denoising_has_finite_second_derivatives():
    model = encoder().double()
    scalar, numbers, positions, batch = example()
    positions = positions.double().requires_grad_(True)
    energy = model(scalar.double(), numbers, positions, batch).configuration_embedding[:, 0].sum()
    score = -torch.autograd.grad(energy, positions, create_graph=True)[0]
    score.square().sum().backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)


def test_sparse_boundary_ties_do_not_depend_on_atom_order():
    model = encoder().double()
    scalar = torch.arange(25, dtype=torch.float64).reshape(5, 5) / 25
    positions = torch.tensor([[0., 0., 0.], [1., 0., 0.], [-1., 0., 0.],
                              [0., 1., 0.], [0., -1., 0.]], dtype=torch.float64)
    numbers = torch.tensor([1, 6, 8, 1, 6])
    batch = torch.zeros(5, dtype=torch.long)
    reference = model(scalar, numbers, positions, batch).configuration_embedding
    permutation = torch.tensor([0, 4, 2, 1, 3])
    result = model(scalar[permutation], numbers[permutation], positions[permutation], batch)
    torch.testing.assert_close(result.configuration_embedding, reference, atol=1e-10, rtol=1e-10)


def test_layer_norm_matches_official_unbiased_axis_standard_deviation():
    from experiments.mace_equivariant_representation.get_encoder import EquivariantLayerNorm
    layer = EquivariantLayerNorm(6, 1, 6, 7.).double()
    positions = torch.tensor([[[1., 0., 0.]], [[-1., 0., 0.]], [[0., 0., 0.]]], dtype=torch.float64)
    _, _, scale = layer(torch.zeros(3, 6, dtype=torch.float64), positions,
                         torch.zeros(3, dtype=torch.long), torch.zeros(1, dtype=torch.long))
    # Nine centered axes, sum of squares=2, unbiased variance=2/(9-1).
    torch.testing.assert_close(scale, torch.full_like(scale, 2.), atol=1e-6, rtol=1e-6)
