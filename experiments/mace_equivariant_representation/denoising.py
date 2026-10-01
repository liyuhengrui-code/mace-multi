"""Energy-gradient noise matching on physical geometry, without DFT targets."""
import math

import numpy as np
import torch
from torch import nn

from .get_encoder import _scatter_sum
from .mace_irreps import split_node_irreps


def noise_loss(energy, positions, noise, batch, *, training):
    if positions.shape != noise.shape or positions.shape != (len(batch), 3):
        raise ValueError("Noise must match the physical atomic coordinates")
    score = -torch.autograd.grad(energy.sum(), positions, create_graph=training,
                                retain_graph=training)[0]
    per_atom = (score - noise).square().sum(-1)
    loss = .5 * _scatter_sum(per_atom, batch, int(batch.max()) + 1).mean()
    return loss, score


def group_split(groups, seed=42, fraction=.02):
    groups = np.asarray(groups, dtype=str)
    unique = np.unique(groups)
    if len(unique) < 2 or not 0 < fraction < 1:
        raise ValueError("Need at least two groups and an interior held-out fraction")
    ordered = np.random.default_rng(seed).permutation(unique)
    count = min(len(unique) - 1, max(1, int(np.ceil(len(unique) * fraction))))
    held = np.isin(groups, ordered[:count])
    return np.flatnonzero(~held), np.flatnonzero(held)


def quality_gate(*, step, best_loss, initial_loss, zero_loss, vector_ablation,
                 invariance_error, changed_weights, feature_std=1., min_channel_gradient=1.):
    values = (best_loss, initial_loss, zero_loss, vector_ablation, invariance_error,
              feature_std, min_channel_gradient)
    checks = {
        "finite_metrics": all(math.isfinite(float(x)) for x in values),
        "updated_checkpoint": int(step) > 0 and bool(changed_weights),
        "beats_initialization": best_loss < initial_loss,
        "beats_zero_score": best_loss < zero_loss,
        "vectors_affect_embedding": vector_ablation > 1e-7,
        "every_channel_connected": min_channel_gradient > 1e-14,
        "rigid_motion_invariance": invariance_error < 1e-6,
        "noncollapsed_features": feature_std > 1e-4,
    }
    return {"passed": all(checks.values()), "checks": checks,
            "step": int(step), "best_loss": float(best_loss), "initial_loss": float(initial_loss),
            "zero_loss": float(zero_loss), "vector_ablation": float(vector_ablation),
            "invariance_error": float(invariance_error), "feature_std": float(feature_std),
            "min_channel_gradient": float(min_channel_gradient)}


class GeometryScoreModel(nn.Module):
    def __init__(self, mace, whitener, encoder):
        super().__init__()
        self.mace = mace.eval()
        for parameter in self.mace.parameters():
            parameter.requires_grad_(False)
        self.whitener = whitener
        self.encoder = encoder
        hidden = encoder.scalar_projection.out_features
        self.energy_head = nn.Sequential(nn.SiLU(), nn.Linear(hidden, hidden),
                                         nn.SiLU(), nn.Linear(hidden, 1, bias=False))

    def forward(self, graph, numbers):
        self.mace.eval()
        graph.positions.requires_grad_(True)
        # Deliberately recompute features from this NOISY graph. Do not detach:
        # the energy-gradient objective includes the MACE input Jacobian.
        features = self.mace(graph.to_dict(), compute_force=False)["node_feats"]
        layers = self.whitener.transform(split_node_irreps(self.mace, features), numbers)
        scalar = torch.cat([x.scalars for x in layers], dim=1)
        vector = torch.cat([x.vectors for x in layers], dim=1)
        output = self.encoder(scalar, numbers, graph.positions, graph.batch, vector)
        energy = _scatter_sum(self.energy_head(output.block_hidden).squeeze(-1),
                              output.block_batch, graph.num_graphs)
        return energy, output
