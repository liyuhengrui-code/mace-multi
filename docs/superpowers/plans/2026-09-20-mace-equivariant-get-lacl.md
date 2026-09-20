# MACE Equivariant GET/LACL Representation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a tested MACE `l=0/l=1` extraction, per-element irrep whitening, GET configuration encoder, and LACL alignment interface for label-free SWAP acquisition.

**Architecture:** A frozen `ScaleShiftMACE` produces layer-separated atomic irreps.  A train-only calibrator whitens scalar and vector multiplicity spaces without breaking equivariance.  A paper-faithful GET branch creates configuration vectors, while a separately gated LACL objective aligns only audited paired geometry domains.

**Tech Stack:** Python 3.10, PyTorch 2.0, e3nn 0.4.4, MACE, NumPy, pytest.

**Spec:** `docs/superpowers/specs/2026-09-20-mace-equivariant-get-lacl-design.md`

## Global Constraints

- Use the existing DORTS-trained `ScaleShiftMACE` checkpoint as the only atomistic backbone.
- Emit only irreps exposed by the checkpoint; never synthesize `l=2`.
- Fit all calibration statistics on the training candidate pool only.
- Preserve element identity and use element-and-layer-conditioned statistics.
- Never flatten raw vector components into an ActiveFT structure vector.
- Do not permit acquisition from an untrained GET encoder or LACL from unpaired domains.

## Review Focus

- A MACE checkpoint with different layer irreps must be introspected correctly or rejected with the exact incompatibility.
- An element with fewer samples than feature channels must remain finite under the declared eigenvalue floor.
- Independent rotations of separate structures must not change GET configuration vectors.
- Atom permutations within a structure must preserve the configuration vector.
- Resume/load must reject whitening, GET, or LACL artifacts whose checkpoint or training-pool digest changed.

---

### Task 1: MACE irrep extraction

**Files:**
- Create: `experiments/mace_equivariant_representation/mace_irreps.py`
- Create: `experiments/mace_equivariant_representation/test_mace_irreps.py`

**Interfaces:**
- Consumes: a loaded MACE model and its returned `node_feats: Tensor[N,D]`.
- Produces: `layer_irreps(model) -> tuple[Irreps,...]` and `split_node_irreps(model, node_feats) -> tuple[LayerFeatures,...]`, where `LayerFeatures.scalars` is `[N,C0]` and `.vectors` is `[N,C1,3]` or an empty tensor.

- [ ] Write tests using a two-layer fake model with irreps `2x0e+2x1o`, `2x0e`; assert exact scalar/vector values, shapes, and absence of `l=2`.
- [ ] Run `python -m pytest -q experiments/mace_equivariant_representation/test_mace_irreps.py`; expect failure because the module does not exist.
- [ ] Implement irrep introspection and slice-based extraction using `Irreps.slices()`.
- [ ] Run the focused test; expect all tests to pass.
- [ ] Load the real checkpoint and assert the recorded layout is `128x0e+128x1o`, `128x0e`.
- [ ] Commit only Task 1 source and tests.

### Task 2: Full per-element irrep whitening

**Files:**
- Create: `experiments/mace_equivariant_representation/irrep_whitening.py`
- Create: `experiments/mace_equivariant_representation/test_irrep_whitening.py`

**Interfaces:**
- Consumes: `tuple[LayerFeatures,...]`, atomic numbers `[N]`, `pool_digest`, and `checkpoint_digest`.
- Produces: `ElementIrrepWhitener.fit(...)`, `.transform(...)`, `.state_dict()`, and `.from_state_dict(...)`.

- [ ] Write failing tests for scalar centering/covariance, vector covariance, rotation commutation, layer separation, unseen elements, finite low-rank regularization, and digest round-trip rejection.
- [ ] Run the focused tests; expect import failure.
- [ ] Implement float64 sufficient-statistic fitting and symmetric eigendecomposition whitening with a relative/absolute eigenvalue floor.
- [ ] Apply scalar centering only for `l=0`; apply one multiplicity transform to all vector `m` components without centering.
- [ ] Run focused tests and Task 1 tests; expect all to pass.
- [ ] Commit only Task 2 source and tests.

### Task 3: GET paper modules and configuration readout

**Files:**
- Create: `experiments/mace_equivariant_representation/get_encoder.py`
- Create: `experiments/mace_equivariant_representation/test_get_encoder.py`
- Create: `experiments/mace_equivariant_representation/THIRD_PARTY.md`

**Interfaces:**
- Consumes: whitened invariant atom states, atomic numbers, coordinates, atom-to-configuration ids, and a trained state dict.
- Produces: `GETConfigurationEncoder.forward(...) -> Tensor[B,D]` and an equivariant coordinate diagnostic.

- [ ] Write failing tests for rigid-motion invariance/equivariance, atom permutation invariance, disconnected batch isolation, and refusal to expose acquisition vectors before `mark_trained(provenance)`.
- [ ] Run the focused tests; expect import failure.
- [ ] Port the GET bilevel attention, equivariant FFN, and Equivariant LayerNorm equations with pure-PyTorch indexed reductions matching official scatter semantics.
- [ ] Implement element embedding, one geometric atom set per molecule, and invariant mean readout after the final GET layer.
- [ ] Record the official GET paper/repository revision and adaptation boundary in `THIRD_PARTY.md`.
- [ ] Run focused tests plus Tasks 1-2 tests; expect all to pass.
- [ ] Commit only Task 3 files.

### Task 4: LACL/BGRL alignment gate

**Files:**
- Create: `experiments/mace_equivariant_representation/lacl_alignment.py`
- Create: `experiments/mace_equivariant_representation/test_lacl_alignment.py`

**Interfaces:**
- Consumes: paired source/target invariant embeddings and an explicit atom-mapping/pair audit record.
- Produces: `normalized_cross_view_loss`, `CosineEMA`, `LACLAlignment`, and an eligibility receipt.

- [ ] Write failing tests for normalized cosine loss, symmetric view exchange, target stop-gradient, cosine EMA coefficients, exact mapping rejection, and unpaired `not_eligible` status.
- [ ] Run the focused tests; expect import failure.
- [ ] Implement the paper's predictor, symmetric BGRL loss, target deepcopy/freeze, and cosine-scheduled EMA.
- [ ] Implement the pair-audit gate without nearest-neighbor or feature-similarity fallback.
- [ ] Run focused tests plus Tasks 1-3 tests; expect all to pass.
- [ ] Commit only Task 4 files.

### Task 5: Provenance-locked feature pipeline and real-checkpoint smoke test

**Files:**
- Create: `experiments/mace_equivariant_representation/pipeline.py`
- Create: `experiments/mace_equivariant_representation/test_pipeline.py`
- Create: `experiments/mace_equivariant_representation/README.md`

**Interfaces:**
- Consumes: frozen checkpoint, training geometry manifest/cache, trained GET checkpoint, and optional audited LACL pairs.
- Produces: raw/whitened atomic caches, fitted transform, GET configuration matrix, diagnostics, and immutable receipts.

- [ ] Write failing tests for training-only split enforcement, input digests, atomic ordering, no-label reads, trained-GET gate, and changed-artifact rejection.
- [ ] Run the focused tests; expect import failure.
- [ ] Implement streaming cache/fit/transform orchestration and atomic JSON/NPZ receipts.
- [ ] Add CLI subcommands `inspect-model`, `fit-whitener`, `encode-get`, and `audit-lacl-pairs`.
- [ ] Run the entire module test suite; expect all to pass.
- [ ] Run `inspect-model` on the real checkpoint and save an audit receipt showing exactly `128x0e+128x1o`, `128x0e`, with no learned `l=2`.
- [ ] Run a small real-geometry rotation/permutation smoke test without starting a training job.
- [ ] Commit Task 5 files and receipts excluding large feature arrays.

