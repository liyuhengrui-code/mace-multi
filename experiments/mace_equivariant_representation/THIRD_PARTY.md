# Third-party method provenance

## GET

- Paper: Kong et al., *Generalist Equivariant Transformer Towards 3D
  Molecular Interaction Learning*, ICML 2024.
- Official repository: <https://github.com/THUNLP-MT/GET>
- Audited upstream revision: `ce68ea833c45f3c2b0336bdb713ed9c9ce9a86a3`
- Upstream license: MIT, copyright 2024 THUNLP.

`get_encoder.py` follows the official `get_clean/get.py` modules:

- hierarchical unit and block attention (`alpha` and `beta`);
- invariant and coordinate message updates;
- centroid/RBF equivariant feed-forward update;
- hidden-state and coordinate Equivariant LayerNorm;
- accumulated coordinate-scale recovery.

The frozen MACE Python environment lacks `torch_scatter`.  The implementation
therefore uses native `index_add_` and `scatter_reduce_` implementations of
sum, mean, and grouped softmax.  This is a reduction-backend substitution, not
an architectural change for ordinary reductions. Equivariant LayerNorm uses
the upstream unbiased axis variance and its `1e-6` denominator stabilization.
Two numerical safety adaptations are explicit: Euclidean norms floor their
squared length at `1e-20` to permit energy-gradient denoising at self edges;
sparse neighborhoods include every distance-boundary tie (within roundoff)
to avoid atom-index-dependent selections. These are not claimed as unmodified
upstream behavior. A tiny `1e-12` variance floor also handles degenerate sets.

The original scalar-only wrapper uses one atom-set block per molecule.
`vector_get.py` explicitly extends this: the molecular atom set and a centroid
anchor form two blocks connected by self and cross edges. Coordinate channels
`[R, R + V_1, ..., R + V_128]` carry **all** whitened MACE vectors through GET's
multi-coordinate-channel core. The anchor has the physical centroid in every
channel and a learned invariant hidden state. It makes common vector modes
observable without introducing an external orientation. Channel scale is one
angstrom. No reaction role, NMS label or head/middle/tail tier defines the set.
This adapter is not an original GET interface, nor an exact paper reproduction.

`denoising.py` follows upstream `models/pretrain_model.py`: a SiLU/Linear/
SiLU/Linear auxiliary energy head on block states, graph energy summed over
blocks, predicted noise `-grad(energy, physical_positions)`, and half the mean
graph-summed squared error against standard normal perturbations. The official
block/graph normalized-sum readout is retained. The single-molecule adaptation
uses 50 log-spaced physical noise scales from 0.01 to 1 angstrom, rather than
the original receptor/ligand perturbation and coordinate normalization.
Frozen MACE features and their coordinate derivatives are recomputed from
noisy coordinates, never supplied from the clean cache during denoising.
No claim of improved PES accuracy follows from denoising loss alone.

## LACL

- Paper: Park et al., *Deep contrastive learning of molecular conformation for
  efficient property prediction*, Nature Computational Science 2023.
- Official repository: <https://github.com/parkyjmit/LACL>
- Audited upstream revision: `6e996e84b8bbb03a3f2cebe9a1abaaefe0940166`
- Upstream license: MIT, copyright 2023 parkyjmit.

`lacl_alignment.py` ports the official `model/bgrl.py` behavior: the
`2 - 2 cosine` projection loss, BentIdentity predictor, frozen target encoder,
and the EMA coefficient that rises from the base decay to one on a cosine
schedule.  The SWAP adaptation adds a strict data gate: source and target rows
must have identical pair identifiers, atom identifiers, order, and elements,
while declaring different geometry domains.  It deliberately provides no
nearest-neighbor or feature-similarity pairing fallback.
