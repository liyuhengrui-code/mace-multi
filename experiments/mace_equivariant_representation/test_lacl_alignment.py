import copy

import pytest
import torch
from torch import nn


def eligible_audit():
    from experiments.mace_equivariant_representation.lacl_alignment import (
        audit_geometry_pairs,
    )

    source = [
        {
            "pair_id": "rxn-1",
            "domain": "dft",
            "atom_ids": [0, 1, 2],
            "atomic_numbers": [6, 1, 8],
        }
    ]
    target = [
        {
            "pair_id": "rxn-1",
            "domain": "xtb",
            "atom_ids": [0, 1, 2],
            "atomic_numbers": [6, 1, 8],
        }
    ]
    return audit_geometry_pairs(source, target)


def test_normalized_cross_view_loss_is_cosine_distance():
    from experiments.mace_equivariant_representation.lacl_alignment import (
        normalized_cross_view_loss,
    )

    x = torch.tensor([[3.0, 0.0], [0.0, 4.0]])
    torch.testing.assert_close(normalized_cross_view_loss(x, x), torch.zeros(2))
    torch.testing.assert_close(normalized_cross_view_loss(x, -x), torch.full((2,), 4.0))


def test_cosine_ema_matches_lacl_schedule_and_updates_parameters():
    from experiments.mace_equivariant_representation.lacl_alignment import CosineEMA

    ema = CosineEMA(decay=0.99, total_steps=10)
    assert ema.coefficient() == pytest.approx(0.99)
    ema.step = 5
    assert ema.coefficient() == pytest.approx(0.995)
    ema.step = 10
    assert ema.coefficient() == pytest.approx(1.0)

    ema = CosineEMA(decay=0.5, total_steps=2)
    online = nn.Linear(2, 1, bias=False)
    target = copy.deepcopy(online)
    with torch.no_grad():
        target.weight.zero_()
        online.weight.fill_(2.0)
    ema.update_module(target, online)
    torch.testing.assert_close(target.weight, torch.full_like(target.weight, 1.0))
    assert ema.step == 1


def test_lacl_loss_is_symmetric_and_target_encoder_has_no_gradient():
    from experiments.mace_equivariant_representation.lacl_alignment import LACLAlignment

    torch.manual_seed(4)
    model = LACLAlignment(
        encoder=nn.Linear(4, 3),
        embedding_dim=3,
        predictor_dim=7,
        ema_decay=0.99,
        total_steps=20,
    )
    source = torch.randn(8, 4)
    target = torch.randn(8, 4)
    audit = eligible_audit()

    first = model((source,), (target,), audit).loss
    second = model((target,), (source,), audit).loss
    torch.testing.assert_close(first, second)
    first.backward()

    assert any(parameter.grad is not None for parameter in model.online_encoder.parameters())
    assert any(parameter.grad is not None for parameter in model.online_predictor.parameters())
    assert all(not parameter.requires_grad for parameter in model.target_encoder.parameters())
    assert all(parameter.grad is None for parameter in model.target_encoder.parameters())


def test_pair_audit_rejects_inexact_atom_mapping():
    from experiments.mace_equivariant_representation.lacl_alignment import (
        audit_geometry_pairs,
    )

    source = [{"pair_id": "a", "domain": "dft", "atom_ids": [0, 1], "atomic_numbers": [6, 8]}]
    reordered = [{"pair_id": "a", "domain": "xtb", "atom_ids": [1, 0], "atomic_numbers": [8, 6]}]
    with pytest.raises(ValueError, match="exact atom mapping"):
        audit_geometry_pairs(source, reordered)


def test_unpaired_domains_are_not_eligible_and_cannot_train():
    from experiments.mace_equivariant_representation.lacl_alignment import (
        LACLAlignment,
        audit_geometry_pairs,
    )

    source = [{"pair_id": "a", "domain": "dft", "atom_ids": [0], "atomic_numbers": [6]}]
    target = [{"pair_id": "b", "domain": "xtb", "atom_ids": [0], "atomic_numbers": [6]}]
    audit = audit_geometry_pairs(source, target)
    assert audit.status == "not_eligible"
    assert audit.pair_ids == ()
    assert audit.receipt()["nearest_neighbor_fallback"] is False
    model = LACLAlignment(nn.Identity(), 2, 4, total_steps=5)
    with pytest.raises(RuntimeError, match="not eligible"):
        model((torch.ones(2, 2),), (torch.ones(2, 2),), audit)


def test_pair_audit_requires_different_declared_domains():
    from experiments.mace_equivariant_representation.lacl_alignment import (
        audit_geometry_pairs,
    )

    rows = [{"pair_id": "a", "domain": "dft", "atom_ids": [0], "atomic_numbers": [6]}]
    with pytest.raises(ValueError, match="different geometry domains"):
        audit_geometry_pairs(rows, rows)


def test_lacl_resume_preserves_ema_schedule():
    from experiments.mace_equivariant_representation.lacl_alignment import LACLAlignment
    model = LACLAlignment(nn.Linear(3, 3), 3, 4, total_steps=10)
    model.update_target()
    restored = LACLAlignment(nn.Linear(3, 3), 3, 4, total_steps=10)
    restored.load_state_dict(model.state_dict())
    assert restored.ema.step == 1
    assert restored.update_target() == model.update_target()


def test_lacl_resume_rejects_changed_input_provenance():
    from experiments.mace_equivariant_representation.lacl_alignment import LACLAlignment
    model = LACLAlignment(nn.Linear(3, 3), 3, 4, total_steps=10,
                          input_provenance={"pool_digest": "a", "checkpoint_digest": "m"})
    restored = LACLAlignment(nn.Linear(3, 3), 3, 4, total_steps=10,
                             input_provenance={"pool_digest": "b", "checkpoint_digest": "m"})
    with pytest.raises(ValueError, match="provenance"):
        restored.load_state_dict(model.state_dict())
