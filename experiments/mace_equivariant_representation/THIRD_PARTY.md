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

For SWAP small molecules, one molecular configuration is one geometric atom
set.  Its single block has a self edge, so atom attention is active and the
block-level attention is mathematically present but degenerates to weight one.
No reaction role, NMS label, head/middle/tail tier, or validation distribution
defines the set.

GET accepts invariant `H` plus equivariant coordinates `Z`; it does not accept
general MACE spherical-tensor node states.  Consequently the GET branch uses
whitened MACE scalar channels and element embeddings.  MACE vectors remain in
the separately audited atomic representation and are never flattened into a
rotation-dependent structure vector.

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
