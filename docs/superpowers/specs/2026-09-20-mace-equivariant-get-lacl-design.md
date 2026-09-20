# MACE Equivariant Selection Representation Design

**Date:** 2026-09-20

## Objective

Build an auditable active-learning representation for SWAP structures that uses
the existing DORTS-trained `ScaleShiftMACE` model as the sole atomistic
backbone.  The representation must preserve every scalar and vector channel
that the checkpoint actually exposes, must not invent an `l=2` feature, and
must not flatten equivariant vectors into an orientation-dependent ActiveFT
input.

## Frozen scientific decisions

- The frozen initial checkpoint is
  `/mnt/public/lyh/home/workspace/rlyh/model_ini_dorts/experiments/swap_threelevel_maxherding_20260918/lowbudget_v1/initial_dft.model`.
- The checkpoint exposes two product layers:
  `128x0e + 128x1o` followed by `128x0e`.  Its spherical-harmonic edge basis
  reaches `l=3`, but the returned learned node state contains no persistent
  `l=2` channel.
- MACE remains the feature backbone and PES model.  EquiformerV2, TensorNet,
  ViSNet, and Allegro are not replacement backbones.
- Raw MACE outputs are immutable provenance.  Every fitted transform is stored
  separately with its training-only statistics and checkpoint digest.
- Scalars and vectors are split by the per-layer `e3nn.o3.Irreps` recorded on
  the loaded model, never by a hard-coded column count.
- Statistics are fitted only on the candidate training pool.  Validation and
  test structures, energies, and forces are forbidden inputs.
- Statistics are conditioned on element and MACE interaction layer.  Element
  identity remains explicit after normalization.

## Irrep-aware whitening

For element `Z`, layer `r`, and scalar multiplicity channels `c,d`, fit

```
mu[Z,r,c] = E[x[i,c]]
C0[Z,r,c,d] = E[(x[i,c]-mu[c]) (x[i,d]-mu[d])]
```

and apply symmetric inverse-square-root whitening with an eigenvalue floor.

For vector features `v[i,c,m]`, `m in {-1,0,1}`, do not subtract a vector
mean.  Fit the rotation-invariant multiplicity covariance

```
C1[Z,r,c,d] = E[(1/3) sum_m v[i,c,m] v[i,d,m]]
```

and apply the same `C1**(-1/2)` channel transform to every `m` component.
This commutes with rotations.  Statistics use float64 accumulation; transformed
features retain the input floating dtype.

An unseen element, an incompatible model irrep layout, non-finite input, or a
rank-deficient covariance without a configured eigenvalue floor is a hard
error.  No silent identity fallback is allowed.

## Configuration representation

Ordinary ActiveFT selects whole structures and therefore requires a
fixed-dimensional configuration representation.  Atom-only rows are not
sufficient for the existing ActiveFT interface.

The configuration encoder is a paper-faithful GET branch:

- invariant hidden state `H` is initialized from the whitened MACE scalar
  channels plus an explicit element embedding;
- coordinates `X` remain coordinates and are not concatenated into `H`;
- GET retains equivariant bilevel attention, equivariant feed-forward updates,
  and its own Equivariant LayerNorm;
- each molecular configuration is represented as a geometric set of atoms;
  no SWAP role, reaction tier, NMS class, or validation statistic defines the
  blocks;
- the final fixed vector is the paper's invariant hidden-state readout, not a
  max pool over hand-built fingerprints.

MACE vector channels are retained in the atomic branch.  They are not flattened
into GET's invariant `H` because the published GET interface accepts invariant
hidden states plus equivariant coordinates, not general spherical-tensor node
features.  A later equivariant fusion model would be a new method and is out of
scope for this implementation.

## Domain alignment

LACL alignment follows the paper's negative-free BGRL/BYOL structure:

- an online encoder and predictor;
- a stop-gradient target encoder updated by the paper's cosine-scheduled EMA;
- symmetric cross-view loss;
- `L2` normalization only in the projection loss;
- positive pairs must be the same mapped molecule/reaction geometry source
  under two declared geometry domains.

Unpaired structures must never be treated as positives.  If an auditable
DFT/xTB geometry pairing with identical atom mapping is unavailable, the LACL
training stage reports `not_eligible`; it does not fabricate pairs from nearby
features.

## Outputs and provenance

The pipeline writes:

- checkpoint and source-code hashes;
- exact per-layer irreps;
- raw scalar/vector cache index;
- per-element scalar means and `l=0/l=1` covariance whitening matrices;
- GET and LACL configuration plus upstream paper/code provenance;
- rotation, permutation, element-coverage, and train-only leakage audits;
- a fixed configuration feature matrix suitable for ActiveFT only after the
  GET encoder has a declared trained checkpoint.

No untrained random GET embedding may be used for acquisition.

## Acceptance criteria

1. The real MACE checkpoint is introspected as
   `128x0e+128x1o`, `128x0e`; no `l=2` output is emitted.
2. Scalar whitening centers and whitens well-conditioned training data per
   element and layer.
3. Vector whitening produces identity multiplicity covariance and commutes
   numerically with arbitrary proper rotations.
4. Atom permutations do not alter configuration embeddings.
5. GET hidden output is invariant and coordinate output equivariant to
   independent rigid motions of configurations.
6. LACL implements symmetric normalized cross-view loss and stop-gradient EMA.
7. The pipeline refuses validation/test statistics, unseen elements,
   incompatible irreps, untrained GET acquisition, and unpaired LACL data.

