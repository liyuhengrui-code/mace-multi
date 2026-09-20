import json

import numpy as np
import pytest


def test_nested_budget_uses_increment_keys_without_reselecting_prefix():
    from experiments.mace_equivariant_representation.vector_workflow import nested_indices
    actual = nested_indices(["a", "b", "c", "d"], ["b", "d"], np.array([2]), 3)
    assert actual.tolist() == [2, 1, 3]
    for increment in (["c", "d"], ["b", "b"], ["b", "outside"]):
        with pytest.raises(ValueError):
            nested_indices(["a", "b", "c", "d"], increment, np.array([2]), 3)


def test_failed_representation_gate_cannot_authorize_acquisition(tmp_path):
    from experiments.mace_equivariant_representation.vector_workflow import require_encoder_ready
    (tmp_path / "COMPLETED.json").write_text(json.dumps({"passed": True, "mace_vector_channels_used": 128}))
    (tmp_path / "QUALITY.json").write_text(json.dumps({"passed": False}))
    with pytest.raises(ValueError, match="quality"):
        require_encoder_ready(tmp_path)


def test_training_recipe_must_match_baseline_including_initialization():
    from experiments.mace_equivariant_representation.vector_workflow import assert_matched_config
    baseline = dict(batch_size=8, backbone_lr=1e-5, readout_lr=1e-4, source_sha256="fixed",
                    hard_max_steps=12000, minimum_lrs=[1e-7, 1e-6], training_count=131)
    assert_matched_config(dict(baseline), baseline)
    for change in (dict(batch_size=32), dict(source_sha256="previous_round"), dict(hard_max_steps=8000)):
        with pytest.raises(ValueError, match="matched"):
            assert_matched_config({**baseline, **change}, baseline)
