import pytest
import torch


def inputs():
    rng = torch.Generator().manual_seed(913)
    return (torch.randn(7, 5, dtype=torch.float64, generator=rng),
            torch.tensor([1, 6, 8, 1, 6, 1, 8]),
            torch.randn(7, 3, dtype=torch.float64, generator=rng),
            torch.tensor([0, 0, 0, 1, 1, 1, 1]),
            torch.randn(7, 3, 3, dtype=torch.float64, generator=rng))


def encoder():
    from experiments.mace_equivariant_representation.vector_get import MACEVectorGET
    torch.manual_seed(91)
    return MACEVectorGET(scalar_dim=5, vector_dim=3, atomic_numbers=(1, 6, 8),
                         hidden_dim=24, radial_dim=12, num_rbf=12, num_heads=3,
                         num_layers=2, dropout=0.).double().eval()


def test_every_vector_channel_has_a_nonzero_path_to_configuration_embedding():
    model = encoder()
    scalar, numbers, position, batch, vector = inputs()
    vector.requires_grad_(True)
    output = model(scalar, numbers, position, batch, vector)
    gradient = torch.autograd.grad(output.configuration_embedding[:, 0].sum(), vector)[0]
    assert torch.isfinite(gradient).all()
    assert (gradient.abs().sum((0, 2)) > 1e-10).all()
    zero = model(scalar, numbers, position, batch, torch.zeros_like(vector))
    assert (output.configuration_embedding - zero.configuration_embedding).abs().max() > 1e-7
    shifted = vector.detach().clone()
    shifted[:, 0] += torch.tensor([.5, .2, -.3])
    common = model(scalar, numbers, position, batch, shifted)
    assert (output.configuration_embedding - common.configuration_embedding).abs().max() > 1e-7


def test_vector_get_is_independently_rigid_motion_and_permutation_invariant():
    model = encoder()
    scalar, numbers, position, batch, vector = inputs()
    original = model(scalar, numbers, position, batch, vector)
    moved, rotated = position.clone(), vector.clone()
    rng = torch.Generator().manual_seed(48)
    for graph in (0, 1):
        rotation, _ = torch.linalg.qr(torch.randn(3, 3, generator=rng, dtype=torch.float64))
        translation = torch.randn(3, generator=rng, dtype=torch.float64)
        mask = batch == graph
        moved[mask] = position[mask] @ rotation.T + translation
        rotated[mask] = vector[mask] @ rotation.T
    permutation = torch.tensor([5, 0, 3, 2, 1, 6, 4])
    changed = model(scalar[permutation], numbers[permutation], moved[permutation],
                    batch[permutation], rotated[permutation])
    torch.testing.assert_close(changed.configuration_embedding, original.configuration_embedding,
                               atol=1e-9, rtol=1e-9)
    assert original.block_hidden.shape == (4, 24)
    assert original.block_batch.tolist() == [0, 1, 0, 1]


def test_multiple_blocks_per_graph_remain_batch_isolated():
    model = encoder()
    data = inputs()
    together = model(*data).configuration_embedding
    separate = []
    for graph in (0, 1):
        s, z, r, b, v = [x[data[3] == graph] for x in data]
        separate.append(model(s, z, r, torch.zeros_like(b), v).configuration_embedding)
    torch.testing.assert_close(together, torch.cat(separate), atol=1e-9, rtol=1e-9)


def test_vector_get_energy_gradient_backpropagation_is_finite():
    model = encoder()
    scalar, numbers, position, batch, vector = inputs()
    position.requires_grad_(True)
    output = model(scalar, numbers, position, batch, vector)
    score = -torch.autograd.grad(output.block_hidden[:, 0].sum(), position, create_graph=True)[0]
    score.square().sum().backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(x).all() for x in gradients)


def test_missing_or_wrong_vector_channels_cannot_silently_fall_back():
    model = encoder()
    s, z, r, b, v = inputs()
    with pytest.raises(ValueError, match="vector"):
        model(s, z, r, b, None)
    with pytest.raises(ValueError, match="vector"):
        model(s, z, r, b, v[:, :2])


def test_vector_checkpoint_factory_preserves_type_precision_and_vector_use(tmp_path):
    from experiments.mace_equivariant_representation.vector_get import MACEVectorGET
    from experiments.mace_equivariant_representation.pipeline import save_get_checkpoint, _load_get_checkpoint
    from experiments.mace_equivariant_representation.get_encoder import state_dict_sha256
    model = encoder()
    config = dict(scalar_dim=5, vector_dim=3, atomic_numbers=(1, 6, 8), hidden_dim=24,
                  radial_dim=12, num_rbf=12, num_heads=3, num_layers=2, dropout=0.)
    model.mark_trained(dict(status="complete", objective="test_only", training_digest="a",
                            checkpoint_digest="b", step=1, state_dict_sha256=state_dict_sha256(model)))
    path = tmp_path / "encoder.pt"
    save_get_checkpoint(path, model, config)
    loaded, _ = _load_get_checkpoint(path)
    assert isinstance(loaded, MACEVectorGET)
    assert next(loaded.parameters()).dtype == torch.float64
    torch.testing.assert_close(loaded.acquisition_features(*inputs()), model.acquisition_features(*inputs()))


def test_float64_checkpoint_restores_function_under_default_float32(tmp_path):
    from experiments.mace_equivariant_representation.vector_get import MACEVectorGET
    from experiments.mace_equivariant_representation.pipeline import save_get_checkpoint, _load_get_checkpoint
    from experiments.mace_equivariant_representation.get_encoder import RadialBasis
    previous = torch.get_default_dtype()
    config = dict(scalar_dim=5, vector_dim=3, atomic_numbers=(1, 6, 8), hidden_dim=24,
                  radial_dim=12, num_rbf=32, num_heads=4, num_layers=2, dropout=0.)
    try:
        torch.set_default_dtype(torch.float64)
        model = MACEVectorGET(**config).eval()
        save_get_checkpoint(tmp_path / "double.pt", model, config)
        torch.set_default_dtype(torch.float32)
        loaded, _ = _load_get_checkpoint(tmp_path / "double.pt")
        original = [m.coefficient for m in model.modules() if isinstance(m, RadialBasis)]
        restored = [m.coefficient for m in loaded.modules() if isinstance(m, RadialBasis)]
        assert restored == original
        torch.testing.assert_close(loaded(*inputs()).configuration_embedding,
                                   model(*inputs()).configuration_embedding, atol=0, rtol=0)
    finally:
        torch.set_default_dtype(previous)
