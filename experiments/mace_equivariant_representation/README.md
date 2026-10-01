# MACE equivariant selection representation

This experimental implementation prepares an alternative to the previous
scalar-only/max-RBF selection fingerprint. A real-model training smoke test
has passed; **downstream accuracy improvement is not yet established**:

1. use the matched experiments' fixed MACE checkpoint as the atomistic backbone;
2. split every returned interaction layer by its recorded e3nn irreps;
3. preserve the checkpoint's scalar (`l=0`) and vector (`l=1`) channels;
4. fit full element/layer-conditioned multiplicity covariance whitening on
   training-pool geometry only;
5. use GET's invariant hidden state plus equivariant coordinate updates to
   construct a fixed-dimensional structure representation;
6. optionally train LACL only when two geometry domains have exact pair and
   atom mappings.

The current checkpoint has `128x0e+128x1o` in interaction layer 0 and
`128x0e` in layer 1.  No persistent `l=2` feature is synthesized.

`MACEVectorGET` uses every one of the 128 whitened vector channels, together
with all 256 scalar channels. Its equivariant coordinate channels are
`[R, R + V_1, ..., R + V_128]` (one angstrom per whitened vector unit).
A centroid anchor block prevents common vector modes from being removed by
coordinate centering. This is an explicitly new **MACE-vector GET adaptation**,
not an unmodified implementation of the paper. No vector norms replace vectors.

The geometry-only trainer follows GET's auxiliary energy-gradient denoising
loss. MACE features are recomputed on each noisy geometry, with frozen MACE
parameters but live coordinate derivatives. Encoder quality is checked on
parent-disjoint geometries held out inside the training pool, without using
DFT energies, DFT forces or official validation/test data. The zero-score and
initial-model baselines, vector dependence, finite gradients and geometric
invariance must pass before acquisition is authorized. A three-step smoke test
cannot authorize selection. LACL remains disabled: no validated paired-domain
alignment experiment is claimed.

`extract_cache` now runs full-pool geometry-only extraction, real-geometry
rotation/permutation checks, and whitener fitting. It deliberately stops
after those stages; it does not silently start an unvalidated encoder.
`vector_workflow` supplies the gated continuation: full denoising training,
ordered GET embeddings, unchanged global ActiveFT, selected-label reuse and
matched MACE training. The requested downstream budgets are 131 and 262
structures, batch size 8. The second acquisition retains the first 131 and
refreshes MACE/GET features from that run's best EMA; both PES training runs
restart from the same fixed prior. Failed gates stop the workflow explicitly.
Large caches, labels and model checkpoints are not tracked by Git.

## Commands

Run with the MACE source and this repository on `PYTHONPATH`:

```bash
PYTHONPATH=ReactBench/MLIP/mace:. \
  /mnt/public/lyh/home/workspace/rlyh/.venvs/mace-dorts-py310/bin/python \
  -m experiments.mace_equivariant_representation.pipeline inspect-model \
  --checkpoint /path/to/model.model --output /path/to/model_irreps.json
```

Fit whitening from a completed raw atomic cache:

```bash
python -m experiments.mace_equivariant_representation.pipeline fit-whitener \
  --cache /path/to/raw_cache --output /path/to/whitener --chunk-atoms 65536
```

Encode configurations only with a trained GET checkpoint carrying its
training provenance:

```bash
python -m experiments.mace_equivariant_representation.pipeline encode-get \
  --cache /path/to/raw_cache --whitener /path/to/whitener \
  --get-checkpoint /path/to/trained_get.pt --output /path/to/get_features \
  --device cuda:0
```

Train the vector encoder before encoding (defaults: 4,000 updates, batch 32):

```bash
python -m experiments.mace_equivariant_representation.train_vector_get \
  --cache /path/to/raw_cache --whitener /path/to/whitener \
  --mace-checkpoint /path/to/source.model --manifest /path/to/train/manifest.csv \
  --output /path/to/get_training --device cuda:0
```

For the pinned local matched experiment, the durable controller is:

```bash
python -u -m experiments.mace_equivariant_representation.vector_workflow \
  --initial-cache-root /path/to/completed_cache_and_whitener \
  --output /path/to/new_experiment --gpu 7
```

Run the controller inside `screen`; it prints stage and optimizer progress.
Resume with the identical command: input/code hashes, selections and stable
W&B IDs are checked. A `STOP` file in the controller output prevents subsequent
stages; a `STOP` file in `get_131` or `get_262` stops that denoising loop at the
next update. Its last validation checkpoint is retained. This controller is
specific to the already pinned local pool, selector and training runtime;
it does not fetch or publish datasets and never launches DFT labeling.

Every cache and transform records SHA256 digests. GET acquisition requires
matching input-cache and whitener-receipt hashes. GET training provenance is
also bound to the deterministic SHA256 of every parameter and buffer; changing
the weights invalidates acquisition.  A changed input, non-train split, label
read, validation/test dependency, unknown element, untrained GET, or unpaired
LACL input is rejected rather than silently downgraded.
