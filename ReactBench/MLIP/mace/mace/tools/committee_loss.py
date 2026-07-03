from typing import Dict, Union

import torch

from mace.tools.torch_geometric import Batch


def normalize_head_idx(head_idx: Union[int, torch.Tensor]) -> int:
    if isinstance(head_idx, torch.Tensor):
        if head_idx.numel() != 1:
            raise ValueError("head_idx tensor must contain exactly one value")
        head_idx = int(head_idx.item())
    else:
        head_idx = int(head_idx)
    return head_idx


def resolve_committee_head_position(
    output: Dict[str, Dict[str, torch.Tensor]],
    head_idx: Union[int, torch.Tensor],
) -> int:
    committee = output["committee"]
    head_idx = normalize_head_idx(head_idx)
    head_indices = committee.get("head_indices")
    if head_indices is None:
        return head_idx

    if not torch.is_tensor(head_indices):
        head_indices = torch.as_tensor(head_indices, dtype=torch.long)
    head_indices = head_indices.detach().cpu().reshape(-1)

    energy = committee.get("energy")
    if energy is not None and head_indices.numel() != energy.shape[0]:
        raise RuntimeError("head_indices length must match committee energy heads")

    matches = torch.nonzero(head_indices == head_idx, as_tuple=False).reshape(-1)
    if matches.numel() != 1:
        raise IndexError("head_idx is out of range for committee output")
    return int(matches.item())


def _batch_value(batch, key: str):
    try:
        return batch[key]
    except (KeyError, TypeError):
        return getattr(batch, key)


def _num_atoms_per_graph(ref: Batch, device: torch.device, dtype: torch.dtype):
    try:
        ptr = _batch_value(ref, "ptr")
    except AttributeError as exc:
        raise RuntimeError(
            "batch ptr is required for per-atom energy loss"
        ) from exc
    num_atoms = ptr[1:] - ptr[:-1]
    return num_atoms.to(device=device, dtype=dtype)


def mean_squared_error_energy_per_atom(ref: Batch, pred: Dict[str, torch.Tensor]) -> torch.Tensor:
    pred_energy = pred["energy"]
    ref_energy = _batch_value(ref, "energy")
    if ref_energy.shape != pred_energy.shape:
        raise RuntimeError(
            "target energy shape must match predicted energy shape"
        )
    num_atoms = _num_atoms_per_graph(
        ref,
        device=pred_energy.device,
        dtype=pred_energy.dtype,
    )
    if num_atoms.shape != pred_energy.shape:
        raise RuntimeError(
            "batch ptr must define one atom count per energy value"
        )
    return torch.mean(torch.square((ref_energy - pred_energy) / num_atoms))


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

    head_position = resolve_committee_head_position(output, head_idx)
    if head_position < 0 or head_position >= committee_energy.shape[0]:
        raise IndexError("head_idx is out of range for committee energy")

    pred_energy = committee_energy[head_position]
    return mean_squared_error_energy_per_atom(
        ref=ref,
        pred={"energy": pred_energy},
    )


def committee_head_energy_forces_loss(
    output: Dict[str, Dict[str, torch.Tensor]],
    ref: Batch,
    head_idx: Union[int, torch.Tensor],
    energy_weight: float = 1.0,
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

    head_position = resolve_committee_head_position(output, head_idx)
    if head_position < 0 or head_position >= committee_forces.shape[0]:
        raise IndexError("head_idx is out of range for committee forces")

    force_loss = torch.nn.functional.mse_loss(
        committee_forces[head_position],
        ref["forces"],
    )
    return energy_weight * energy_loss + forces_weight * force_loss
