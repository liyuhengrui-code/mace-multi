from typing import Dict, Union

import torch

from mace.modules.loss import mean_squared_error_energy
from mace.tools.torch_geometric import Batch


def normalize_head_idx(head_idx: Union[int, torch.Tensor]) -> int:
    if isinstance(head_idx, torch.Tensor):
        if head_idx.numel() != 1:
            raise ValueError("head_idx tensor must contain exactly one value")
        head_idx = int(head_idx.item())
    else:
        head_idx = int(head_idx)
    return head_idx


def committee_head_energy_loss(
    output: Dict[str, Dict[str, torch.Tensor]],
    ref: Batch,
    head_idx: Union[int, torch.Tensor],
) -> torch.Tensor:
    committee_energy = output["committee"]["energy"]
    if committee_energy.ndim != 2:
        raise RuntimeError(
            "committee energy must have shape [n_heads, n_graphs]"
        )
    if ref["energy"].shape != committee_energy.shape[1:]:
        raise RuntimeError(
            "target energy shape must match committee energy graph dimension"
        )

    head_idx = normalize_head_idx(head_idx)
    if head_idx < 0 or head_idx >= committee_energy.shape[0]:
        raise IndexError("head_idx is out of range for committee energy")

    pred_energy = committee_energy[head_idx]
    return mean_squared_error_energy(ref=ref, pred={"energy": pred_energy})


def committee_head_energy_forces_loss(
    output: Dict[str, Dict[str, torch.Tensor]],
    ref: Batch,
    head_idx: Union[int, torch.Tensor],
    forces_weight: float = 100.0,
) -> torch.Tensor:
    energy_loss = committee_head_energy_loss(output, ref, head_idx)
    committee_forces = output["committee"]["forces"]
    if committee_forces is None:
        raise RuntimeError("committee forces are required for force loss")
    if committee_forces.ndim != 3:
        raise RuntimeError(
            "committee forces must have shape [n_heads, n_atoms, 3]"
        )
    if ref["forces"].shape != committee_forces.shape[1:]:
        raise RuntimeError(
            "target forces shape must match committee forces atom dimension"
        )

    head_idx = normalize_head_idx(head_idx)
    if head_idx < 0 or head_idx >= committee_forces.shape[0]:
        raise IndexError("head_idx is out of range for committee forces")

    force_loss = torch.nn.functional.mse_loss(
        committee_forces[head_idx],
        ref["forces"],
    )
    return energy_loss + forces_weight * force_loss
