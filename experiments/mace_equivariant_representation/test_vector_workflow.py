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


@pytest.mark.parametrize("field", ["input_cache_receipt_sha256", "whitener_receipt_sha256",
                                  "mace_checkpoint_sha256", "manifest_sha256", "settings"])
def test_completed_get_rejects_coherent_but_stale_upstream_protocol(tmp_path, field):
    from experiments.mace_equivariant_representation.pipeline import sha256_file
    from experiments.mace_equivariant_representation.vector_workflow import require_encoder_ready
    protocol = dict(input_cache_receipt_sha256="cache", whitener_receipt_sha256="white",
                    mace_checkpoint_sha256="mace", manifest_sha256="manifest", settings={"steps": 4000})
    (tmp_path / "PROTOCOL.json").write_text(json.dumps(protocol))
    (tmp_path / "QUALITY.json").write_text(json.dumps({"passed": True}))
    (tmp_path / "trained_get.pt").write_bytes(b"self-consistent-weights")
    receipt = dict(passed=True, mace_vector_channels_used=128,
                   checkpoint_sha256=sha256_file(tmp_path / "trained_get.pt"),
                   quality_sha256=sha256_file(tmp_path / "QUALITY.json"),
                   protocol_sha256=sha256_file(tmp_path / "PROTOCOL.json"))
    (tmp_path / "COMPLETED.json").write_text(json.dumps(receipt))
    assert require_encoder_ready(tmp_path, expected_protocol=protocol).name == "trained_get.pt"
    changed = {**protocol, field: {"steps": 2} if field == "settings" else "changed"}
    with pytest.raises(ValueError, match="upstream"):
        require_encoder_ready(tmp_path, expected_protocol=changed)


def test_features_and_selection_reject_stale_dependency_receipts(tmp_path):
    from experiments.mace_equivariant_representation.pipeline import sha256_file
    from experiments.mace_equivariant_representation.vector_workflow import verify_feature_receipt, verify_selection_dependencies
    checkpoint = tmp_path / "encoder.pt"
    checkpoint.write_bytes(b"encoder")
    expected = {"input_cache_receipt_sha256": "cache", "whitener_receipt_sha256": "white"}
    receipt = {**expected, "get_checkpoint_sha256": sha256_file(checkpoint),
               "mace_vector_channels_used": 128, "files": {}}
    (tmp_path / "RECEIPT.json").write_text(json.dumps(receipt))
    verify_feature_receipt(tmp_path, checkpoint, expected_inputs=expected)
    with pytest.raises(ValueError, match="upstream"):
        verify_feature_receipt(tmp_path, checkpoint, expected_inputs={**expected, "whitener_receipt_sha256": "new"})
    selection = {"feature_receipt_sha256": sha256_file(tmp_path / "RECEIPT.json"),
                 "acquisition_checkpoint_sha256": sha256_file(checkpoint)}
    verify_selection_dependencies(selection, tmp_path, checkpoint)
    selection["feature_receipt_sha256"] = "old-features"
    with pytest.raises(ValueError, match="upstream"):
        verify_selection_dependencies(selection, tmp_path, checkpoint)


def test_completed_pes_rejects_stale_training_input_chain(tmp_path):
    from experiments.mace_equivariant_representation.pipeline import sha256_file
    from experiments.mace_equivariant_representation.vector_workflow import require_pes_ready
    (tmp_path / "best_ema.model").write_bytes(b"trained")
    pins = dict(config_sha256="cfg", train_sha256="data", source_sha256="prior",
                validation_geometry_sha256="geometry", validation_oracle_sha256="oracle")
    (tmp_path / "INPUTS.json").write_text(json.dumps(pins))
    (tmp_path / "COMPLETED.json").write_text(json.dumps(dict(
        convergence_gate_passed=True, model_sha256=sha256_file(tmp_path / "best_ema.model"), inputs=pins)))
    assert require_pes_ready(tmp_path, pins).name == "best_ema.model"
    for field in pins:
        with pytest.raises(ValueError, match="upstream"):
            require_pes_ready(tmp_path, {**pins, field: "changed"})


@pytest.mark.parametrize("partial_summary", [False, True])
def test_interrupted_selector_is_preserved_and_restarted_in_fresh_directory(tmp_path, partial_summary):
    from experiments.mace_equivariant_representation.vector_workflow import selector_attempt
    old = tmp_path / "selector"
    old.mkdir()
    (old / "manifest.csv").write_text("key\na\n")
    if partial_summary:
        (old / "manifest.summary.json").write_text('{"steps":')
        (old / "manifest.centroids.pt").write_bytes(b"centers")
        (old / "manifest.optimization.csv").write_text("step,loss\n1,1\n")
    fresh = selector_attempt(tmp_path)
    assert fresh == old and fresh.is_dir() and not list(fresh.iterdir())
    backups = list(tmp_path.glob("selector.interrupted.*"))
    assert len(backups) == 1
    assert (backups[0] / "manifest.csv").read_text() == "key\na\n"
