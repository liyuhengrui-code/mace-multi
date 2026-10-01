# MACE-vector GET adaptation and matched acquisition

## Intent and authorization

The user explicitly chose to extend GET and requires MACE vectors to affect
acquisition. They previously authorized direct execution, existing labels
only, 131 and 262 structures, and matched batch-eight MACE controls. This
supersedes the old scalar-only GET boundary. It does not authorize changing
the PES model architecture, supervision budget, validation set or training
recipe, or stopping unrelated jobs.

## Selected architecture

Reject vector-norm-only concatenation (direction loss) and replacement of GET
by a new tensor-attention network (unnecessary architecture change). Use the
existing GET multi-coordinate-channel interface:

```
Z[i,0,:] = R[i,:]
Z[i,c+1,:] = R[i,:] + ell * V_white[i,c,:]
ell = 1 Angstrom
```

All 128 existing MACE polar-vector channels are retained, with no compression,
norm-only reduction, synthesized l=2 or raw-component scalar concatenation.
The 256 scalar channels and explicit element embedding initialize invariant
hidden states. Full multiplicity whitening remains element/layer conditioned.

Each molecule has two generic GET blocks: its physical atoms and one
geometric-centroid anchor. The anchor repeats the physical centroid in all
129 channels and has a learned invariant anchor embedding. Its edges activate
both levels of attention, and prevent a common vector shift across physical
atoms being lost to independently centered coordinate channels. It is not a
physical atom and gets no DFT label. No reaction roles/tiers define blocks.

Under R'=R Q^T+t and V'=V Q^T, every channel transforms as Z'=Z Q^T+t.
GET's invariant readout follows upstream normalized block-sum then normalized
graph-sum. Energy-gradient denoising uses the upstream scalar energy head on
block representations and sums block energies per graph.

This is explicitly a new MACE-vector GET adaptation, not unchanged GET.
The single-molecule setting, MACE input embedding, anchored vector channels
and physical-coordinate denoising derivative are declared adaptations.

## Real representation training

Freeze MACE parameters, but retain the coordinate derivative through MACE.
Perturb physical atom coordinates; rebuild the neighborhood and recompute
both scalar and vector features from the perturbed geometry. Never provide
clean-geometry MACE features as denoising inputs. The clean cache is used for
whitening and final acquisition encoding only.

Preserve the published energy-gradient noise-matching objective:

```
R_tilde = R + sigma * epsilon
epsilon_hat = -grad_R_tilde(sum_blocks U(block_repr))
L = 0.5 * mean_graph(sum_atom,sum_xyz (epsilon_hat - epsilon)^2)
```

Noise prediction is an auxiliary score, not predicted DFT force/energy.
Use 50 log-spaced physical noise levels, 0.01 to 1 Angstrom (declared small-
molecule scale, not claimed as original large-complex default). All training
and held-out denoising checks use training-pool geometry only. Hold out parent
groups deterministically, never the official validation/test split. No oracle
energies or forces are opened during representation training or selection.

Initial encoder settings: hidden 128, radial 64, 32 RBF, 4 heads, 3 layers,
cutoff 7, sparse k=3 including boundary ties, dropout 0.1. AdamW LR=1e-4,
weight decay=1e-6, batch=32, max_steps=4000, gradient clip=10, seed=42;
cosine LR ends at 1e-6. Evaluate a fixed noisy held-out set every 250 steps.
Only a genuinely updated finite model with held-out denoising loss below both
its initial value and the zero-score baseline is eligible for acquisition.
If quality/invariance/vector-use checks fail, retain diagnostics and do not
silently substitute random/untrained features or launch a PES fit.

## Controlled downstream comparison

Pool: existing labeled reactive-PES-balanced training geometry, 130769 frames.
131 training frames first; 262 preserves the first 131 and adds 131 new ones.
Use ordinary global full-repulsion ActiveFT exactly as the matched global arm:
seed 42, steps 100, temperature .07, LR .001, balance 1, candidate batch 100000.
After 131 PES training, update acquisition MACE features from that arm's own
best EMA and refit whitening/retrain the GET encoder with the same protocol.
Restart each budget's PES fit from the same frozen initial_dft.model.

Reuse the existing budget_settings, selected-label materialization, energy
reference fitting, trainer and 24808-frame frozen validation set. Batch=8,
backbone/readout LR=1e-5/1e-4, floors=1e-7/1e-6, E/F weights=15/9,
seed42, EMA .99; fixed caps 12000/15400 for 131/262. No new label jobs.

## Gates and provenance

Test independent rigid motions, permutations, nondegenerate block attention,
finite second derivatives, every-channel vector gradients, uniform vector
shift visibility, vector-zero ablation and input mismatch rejection. Bind
the trained representation to cache, whitener, MACE, training split/config,
source hashes and actual trained weights. Preserve resumable optimizer and
RNG state and stable W&B run IDs. Run in screen on an available GPU only.
