# MACE-vector GET review and experimental boundaries

The user explicitly selected a vector-informed GET extension, not the old
scalar-only prototype. Review range: `a7c065f..846911c`; corrective commit:
`bc44f1e`. A fresh, read-only reviewer examined the implementation and the
actual pinned selector/trainer. There was one review and one corrective pass.

## Findings and corrections

1. Completed-stage reuse could accept a self-consistent but stale upstream
   dependency. GET now compares its entire prescribed protocol, including
   cache, whitener, MACE, manifest, source hashes and 4,000-step settings.
   Feature, selection and completed PES receipts check their expected
   dependency chain as well. The actual prior is checked before acquisition.
2. Interrupted selector publication could deadlock resume. Partial attempts,
   including truncated summaries, are preserved in an explicitly named
   interrupted directory; the unchanged selector restarts in a fresh one.
3. A float64 checkpoint loaded under ambient float32 could change an untracked
   radial coefficient by a small amount (sampled RBF error about `2.19e-8`).
   Although numerically small, this was treated as a checkpoint-function
   fidelity issue. The coefficient is restored from the saved offset buffer,
   without changing the basis or checkpoint schema.

Ten regression cases failed before correction and then passed. The precision
test verifies exact embedding equality, not merely a loose tolerance.

## Evidence

- Representation module after correction: **57 passed**.
- Combined MACE package and representation tests: **184 passed, 19 skipped**,
  two data-loader worker-count warnings.
- Real frozen-MACE smoke: three denoising updates, all gradients finite,
  **128 vector channels**. Rotation/permutation error `1.94e-16`, smallest
  per-channel gradient sum `0.00894`, vector-zero embedding change `0.0322`.
  This smoke never authorizes acquisition.
- Production-shape batch-32 double backward: 424/417 atoms, finite gradients,
  0.90/0.67 seconds per measured batch, peak allocation **6.10 GiB** on GPU7.
  This is a short benchmark, not a full-pool timing promise.
- Legacy selector/trainer and frozen dataset hashes were verified read-only.

Test command from `ReactBench/MLIP/mace`:

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=.:../../.. python -m pytest -q unit_tests \
  ../../../experiments/mace_equivariant_representation \
  --rootdir=. --import-mode=importlib --tb=short
```

The unrelated repository-root `pysisyphus` import limitation recorded in the
previous audit still applies; this is not a claim that root-level pytest is
green.

## Decisions and remaining empirical questions

- Proceed under the user's explicit authorization without repeated approval
  prompts. This authorizes the scoped experiment, not stopping other jobs.
- Preserve all existing vector channels through anchored coordinate channels.
  This is a new adaptation, not an exact published GET reproduction; if it is
  ineffective, representation compute is spent, but no new DFT labels.
- Recompute noisy MACE features and their coordinate derivatives. Preserve the
  published gradient-noise objective while declaring the single-molecule
  noise-scale adaptation. Its suitability remains an empirical question.
- Four thousand steps and the quality gate do not prove better PES accuracy.
  A failed gate stops continuation; successful eligibility still requires the
  matched downstream comparison.
- Use a GPU lock and inspect actual startup on a free GPU. Peak usage and
  wall-clock duration can differ from the short benchmark; no unrelated job
  is stopped to make room.
- Preserve optimizer/RNG state and provenance, but do not promise bitwise
  reproducibility across different devices or library environments.
- Tests and GPU benchmarks were executed by the implementing agent. The
  reviewer checked code independently, not an independent experimental
  reproduction of those measurements.

No deferred code-review minors remain. LACL is still gated off: neither an
unpaired substitute nor a validated domain-alignment experiment is claimed.
Large caches, labels, checkpoints and W&B artifacts are not committed.
