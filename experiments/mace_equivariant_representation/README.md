# MACE equivariant selection representation

This experimental scaffold prepares an alternative to the previous
scalar-only/max-RBF selection fingerprint. It is **not yet a trained
representation or a completed ActiveFT/MACE experiment**:

1. use the existing DORTS-trained MACE as the only atomistic backbone;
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

The GET configuration branch currently consumes scalars and coordinates only.
Vector extraction/whitening does not mean that vectors participate in
acquisition. There is no GET denoising trainer or validated LACL training
experiment in this PR yet. LACL checkpoint resumption preserves its EMA
schedule and rejects changes to explicitly configured input provenance;
callers must supply the actual pool/checkpoint provenance for production use.

`extract_cache` now runs full-pool geometry-only extraction, real-geometry
rotation/permutation checks, and whitener fitting. It deliberately stops
after those stages; it does not silently start an unvalidated encoder.
The requested downstream budgets are 131 and 262 structures, batch size 8.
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
  --get-checkpoint /path/to/trained_get.pt --output /path/to/get_features
```

Every cache and transform records SHA256 digests. GET acquisition requires
matching input-cache and whitener-receipt hashes. GET training provenance is
also bound to the deterministic SHA256 of every parameter and buffer; changing
the weights invalidates acquisition.  A changed input, non-train split, label
read, validation/test dependency, unknown element, untrained GET, or unpaired
LACL input is rejected rather than silently downgraded.
