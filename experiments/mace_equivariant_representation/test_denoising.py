import numpy as np
import pytest
import torch


def test_energy_gradient_noise_objective_has_correct_sign_and_graph_reduction():
    from experiments.mace_equivariant_representation.denoising import noise_loss
    position = torch.tensor([[1., 2., 3.], [2., 1., 0.], [3., 2., 1.]], requires_grad=True)
    energy = -.5 * position.square().sum()
    batch = torch.tensor([0, 0, 1])
    loss, score = noise_loss(energy, position, position.detach(), batch, training=True)
    torch.testing.assert_close(score, position)
    assert loss.item() == 0.
    energy2 = position.sum() * 0
    loss, _ = noise_loss(energy2, position, torch.ones_like(position), batch, training=True)
    # graph0: 2*3, graph1: 1*3; half their mean = 2.25, not mean per atom.
    assert loss.item() == pytest.approx(2.25)


def test_quality_gate_rejects_untrained_worse_nonfinite_or_vector_blind_encoder():
    from experiments.mace_equivariant_representation.denoising import quality_gate
    good = dict(step=5, best_loss=8., initial_loss=10., zero_loss=11.,
                vector_ablation=1e-3, invariance_error=1e-9, changed_weights=True)
    assert quality_gate(**good)["passed"]
    for changes in (dict(step=0), dict(best_loss=12.), dict(best_loss=np.nan),
                    dict(vector_ablation=0.), dict(invariance_error=.1), dict(changed_weights=False)):
        assert not quality_gate(**{**good, **changes})["passed"]


def test_geometry_group_split_is_reproducible_disjoint_and_order_independent():
    from experiments.mace_equivariant_representation.denoising import group_split
    groups = np.array(["a", "a", "b", "c", "c", "d", "e", "f"])
    train, held = group_split(groups, seed=42, fraction=.25)
    assert set(groups[train]).isdisjoint(groups[held])
    assert sorted(np.r_[train, held]) == list(range(len(groups)))
    t2, h2 = group_split(groups[::-1], seed=42, fraction=.25)
    assert set(groups[held]) == set(groups[::-1][h2])
    with pytest.raises(ValueError):
        group_split(np.array(["a", "a"]))


def test_resume_rejects_changed_geometry_or_training_configuration(tmp_path):
    from experiments.mace_equivariant_representation.train_vector_get import load_training_state
    path = tmp_path / "last.pt"
    torch.save({"pins": {"cache": "a", "config": "b"}, "step": 5}, path)
    assert load_training_state(path, {"cache": "a", "config": "b"})["step"] == 5
    with pytest.raises(ValueError, match="changed"):
        load_training_state(path, {"cache": "c", "config": "b"})
