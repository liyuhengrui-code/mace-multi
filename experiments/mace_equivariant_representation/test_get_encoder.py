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
