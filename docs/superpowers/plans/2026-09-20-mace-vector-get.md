# MACE-vector GET Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans inline; user has authorized direct execution without repeated permission prompts.

**Goal:** Make all existing MACE vectors affect trained GET selection and run the matched 131/262 workflow using existing labels.

**Architecture:** An anchored multi-coordinate-channel adapter feeds GET's existing equivariant core. A frozen differentiable MACE supplies noisy-geometry features for energy-gradient denoising. A gated controller reuses the existing selector and PES trainer.

**Tech Stack:** Python 3.10, PyTorch 2.0, e3nn, MACE, HDF5, screen.

**Spec:** `docs/superpowers/specs/2026-09-20-mace-vector-get-design.md`

## Global Constraints

- All 128 vector and 256 scalar channels, no invented l=2.
- Geometry-only representation learning; no additional labels.
- Explicitly name the method an adaptation, not original GET.
- Preserve matched pool, nested budgets, training initialization and recipe.
- Never stop unrelated tasks; resume through checked immutable receipts.

## Review Focus

- Multiple blocks per graph must not be confused with multiple graphs.
- The centroid anchor must preserve common vector modes without violating translation equivariance.
- Denoising features must come from noisy coordinates and retain their coordinate derivative.
- A completed optimizer loop alone must not satisfy the acquisition quality gate.
- A 262 restart must not train from the 131 PES model, although acquisition uses it.

### Task 1: Anchored vector adapter and pipeline integration

**Files:** `vector_get.py`, `test_vector_get.py`, `get_encoder.py`, `pipeline.py` under `experiments/mace_equivariant_representation/`.

**Interfaces:** consumes scalar [N,256], vector [N,128,3], numbers, positions, batch; produces GETOutput with atom, block and configuration states. Checkpoint factory distinguishes scalar GET from MACEVectorGET.

- [ ] Write failing tests: independent rotations/permutations, vector-zero and common-vector-shift effects, every-channel gradient, finite energy second derivatives, multiblock batch isolation.
- [ ] Run `pytest -q experiments/mace_equivariant_representation/test_vector_get.py`; expect missing adapter failures.
- [ ] Implement `Z=torch.cat((R[:,None],R[:,None]+V),dim=1)`, two blocks and anchor per graph; fix GETCore graph-count calculation. Use upstream normalized sum readout and output block states.
- [ ] Update checkpoint factory and geometry encoding to pass concatenated whitened vectors, maintain dtype and provenance.
- [ ] Run module tests, commit adapter and tests.

### Task 2: Physical-coordinate energy-gradient denoising

**Files:** `denoising.py`, `train_vector_get.py`, `test_denoising.py` in the same module.

**Interfaces:** frozen MACE + whitener + MACEVectorGET -> geometry-only score loss; trained checkpoint + quality receipt -> acquisition eligibility.

- [ ] Write analytic test `energy=-.5*sum(x*x); noise=x; loss=0` and verify graph-wise reduction, nonfinite gate, changed provenance, deterministic group split and resume state.
- [ ] Run focused tests; expect missing objective/gate failures.
- [ ] Implement `score=-autograd.grad(energy.sum(),positions,create_graph=training)[0]` and `0.5*scatter_sum((score-noise).square().sum(-1),batch).mean()`.
- [ ] Rebuild MACE graphs on noisy geometries, freeze parameters but not position gradients, whiten live features, train the auxiliary GET/head with resumable optimizer/RNG.
- [ ] Evaluate fixed train-only held-out noise against initialization/zero-score, perform geometric and vector-ablation checks; save only eligible encoder receipts.
- [ ] Run real-model smoke and module tests, commit trainer and tests.

### Task 3: Durable matched-budget workflow

**Files:** `vector_workflow.py`, `test_vector_workflow.py`, README and method provenance.

**Interfaces:** completed encoder -> ordered feature matrix -> unchanged ActiveFT -> existing selected-label NPZ and PES trainer; own131 best EMA feeds second-round extraction.

- [ ] Write tests for nested identity, rejection of failed GET gate, exact matched budget config and source initialization pins.
- [ ] Run focused tests; expect missing workflow failures.
- [ ] Implement immutable protocol, stage receipts and source hashes. Reuse the original runtime read-only with separate output directories; no additional label entry point.
- [ ] Launch the controller in screen on an idle GPU, confirm actual optimizer progress. Keep quality-gate failures explicit instead of substituting a method.
- [ ] Run combined package/module tests and fresh code review; update the existing draft PR after verification.
