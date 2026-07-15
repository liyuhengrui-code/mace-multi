import csv
import json
import math
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import torch


def has_committee_outputs(output: Dict) -> bool:
    committee = output.get("committee")
    return isinstance(committee, dict) and committee.get("energy") is not None


def _get_atom_batch(batch, num_atoms: int, num_graphs: int, device: torch.device):
    if batch is None:
        if num_graphs != 1:
            raise RuntimeError("batch mapping is required for multiple structures")
        return torch.zeros(num_atoms, dtype=torch.long, device=device)

    atom_batch = batch.get("batch") if isinstance(batch, dict) else getattr(batch, "batch", None)
    if atom_batch is None:
        if num_graphs != 1:
            raise RuntimeError("batch mapping is required for multiple structures")
        return torch.zeros(num_atoms, dtype=torch.long, device=device)

    atom_batch = atom_batch.to(device=device, dtype=torch.long)
    if atom_batch.numel() != num_atoms:
        raise RuntimeError("batch mapping must contain one graph index per atom")
    return atom_batch


def _graph_reduce_mean(values: torch.Tensor, atom_batch: torch.Tensor, num_graphs: int) -> torch.Tensor:
    sums = values.new_zeros(num_graphs)
    counts = values.new_zeros(num_graphs)
    ones = torch.ones_like(values)
    sums.scatter_add_(0, atom_batch, values)
    counts.scatter_add_(0, atom_batch, ones)
    if torch.any(counts == 0):
        raise RuntimeError("each structure must contain at least one atom")
    return sums / counts


def _graph_reduce_sum(values: torch.Tensor, atom_batch: torch.Tensor, num_graphs: int) -> torch.Tensor:
    sums = values.new_zeros(num_graphs)
    sums.scatter_add_(0, atom_batch, values)
    return sums


def _graph_reduce_max(values: torch.Tensor, atom_batch: torch.Tensor, num_graphs: int) -> torch.Tensor:
    max_values = []
    for graph_idx in range(num_graphs):
        graph_values = values[atom_batch == graph_idx]
        if graph_values.numel() == 0:
            raise RuntimeError("each structure must contain at least one atom")
        max_values.append(graph_values.max())
    return torch.stack(max_values)


def committee_uncertainty_from_output(
    output: Dict,
    batch=None,
) -> Dict[str, torch.Tensor]:
    committee = output.get("committee")
    if not isinstance(committee, dict):
        raise RuntimeError("committee outputs are required")

    energy = committee.get("energy")
    forces = committee.get("forces")
    if energy is None or energy.ndim != 2:
        raise RuntimeError("committee energy must have shape [n_heads, n_graphs]")
    if forces is None or forces.ndim != 3:
        raise RuntimeError("committee forces must have shape [n_heads, n_atoms, 3]")
    if forces.shape[-1] != 3:
        raise RuntimeError("committee forces last dimension must contain x/y/z components")

    num_graphs = energy.shape[1]
    atom_batch = _get_atom_batch(
        batch=batch,
        num_atoms=forces.shape[1],
        num_graphs=num_graphs,
        device=forces.device,
    )

    energy_mean = energy.mean(dim=0)
    forces_mean = forces.mean(dim=0)
    energy_std = energy.std(dim=0, unbiased=False)
    force_component_std = forces.std(dim=0, unbiased=False)
    force_atom_std = force_component_std.mean(dim=-1)
    force_std_mean = _graph_reduce_mean(force_atom_std, atom_batch, num_graphs)
    force_std_max = _graph_reduce_max(force_atom_std, atom_batch, num_graphs)

    return {
        "energy_mean": energy_mean,
        "forces_mean": forces_mean,
        "energy_std": energy_std,
        "force_component_std": force_component_std,
        "force_atom_std": force_atom_std,
        "force_std_mean": force_std_mean,
        "force_std_max": force_std_max,
        "uncertainty_score": force_std_max,
    }


def committee_uncertainty_info(uncertainty: Dict[str, torch.Tensor]) -> Dict[str, float]:
    force_std_max = uncertainty["force_std_max"].max().item()
    return {
        "Committee_E_STD": uncertainty["energy_std"].mean().item(),
        "Committee_F_STD": force_std_max,
        "Committee_F_STD_MEAN": uncertainty["force_std_mean"].mean().item(),
        "Committee_F_STD_MAX": force_std_max,
    }


def _tensor_float(value: torch.Tensor) -> float:
    return float(value.detach().cpu())


def _original_head_comparison(
    output: Dict,
    uncertainty: Dict[str, torch.Tensor],
    batch=None,
) -> Dict[str, torch.Tensor]:
    original_energy = output.get("energy")
    original_forces = output.get("forces")
    if original_energy is None or original_forces is None:
        return {}

    energy_mean = uncertainty["energy_mean"]
    forces_mean = uncertainty["forces_mean"]
    if original_energy.shape != energy_mean.shape:
        raise RuntimeError("original energy shape must match committee energy mean")
    if original_forces.shape != forces_mean.shape:
        raise RuntimeError("original forces shape must match committee forces mean")

    num_graphs = energy_mean.numel()
    atom_batch = _get_atom_batch(
        batch=batch,
        num_atoms=forces_mean.shape[0],
        num_graphs=num_graphs,
        device=forces_mean.device,
    )
    force_abs_delta = torch.abs(original_forces - forces_mean)
    return {
        "original_energy": original_energy,
        "original_committee_energy_delta": original_energy - energy_mean,
        "original_committee_force_mae": _graph_reduce_mean(
            force_abs_delta.mean(dim=-1),
            atom_batch,
            num_graphs,
        ),
        "original_committee_force_max_abs": _graph_reduce_max(
            force_abs_delta.max(dim=-1).values,
            atom_batch,
            num_graphs,
        ),
    }


def _batch_reference(batch, key: str):
    if batch is None:
        return None
    if isinstance(batch, dict):
        return batch.get(key)
    return getattr(batch, key, None)


def _reference_comparison(
    uncertainty: Dict[str, torch.Tensor],
    batch=None,
) -> Dict[str, torch.Tensor]:
    reference_energy = _batch_reference(batch, "energy")
    reference_forces = _batch_reference(batch, "forces")
    if reference_energy is None or reference_forces is None:
        return {}
    energy_mean = uncertainty["energy_mean"]
    forces_mean = uncertainty["forces_mean"]
    reference_energy = reference_energy.to(energy_mean.device)
    reference_forces = reference_forces.to(forces_mean.device)
    if reference_energy.shape != energy_mean.shape:
        raise RuntimeError("reference energy shape must match committee energy mean")
    if reference_forces.shape != forces_mean.shape:
        raise RuntimeError("reference forces shape must match committee forces mean")
    num_graphs = energy_mean.numel()
    atom_batch = _get_atom_batch(
        batch=batch,
        num_atoms=forces_mean.shape[0],
        num_graphs=num_graphs,
        device=forces_mean.device,
    )
    atom_counts = torch.bincount(atom_batch, minlength=num_graphs).to(energy_mean.dtype)
    energy_error = energy_mean - reference_energy
    force_error = forces_mean - reference_forces
    force_abs_error = torch.abs(force_error)
    atom_force_component_mae = force_abs_error.mean(dim=-1)
    atom_force_component_mse = force_error.square().mean(dim=-1)
    force_abs_error_sum = _graph_reduce_sum(
        force_abs_error.sum(dim=-1), atom_batch, num_graphs
    )
    force_sq_error_sum = _graph_reduce_sum(
        force_error.square().sum(dim=-1), atom_batch, num_graphs
    )
    force_component_count = atom_counts * force_error.shape[-1]
    return {
        "reference_energy": reference_energy,
        "committee_energy_error": energy_error,
        "committee_energy_abs_error": torch.abs(energy_error),
        "committee_energy_error_per_atom": energy_error / atom_counts,
        "committee_energy_abs_error_per_atom": torch.abs(energy_error) / atom_counts,
        "committee_force_abs_error_sum": force_abs_error_sum,
        "committee_force_sq_error_sum": force_sq_error_sum,
        "committee_force_component_count": force_component_count,
        "committee_force_error_mean": _graph_reduce_mean(
            atom_force_component_mae, atom_batch, num_graphs
        ),
        "committee_force_rmse": torch.sqrt(
            _graph_reduce_mean(atom_force_component_mse, atom_batch, num_graphs)
        ),
        "committee_force_error_max": _graph_reduce_max(
            atom_force_component_mae, atom_batch, num_graphs
        ),
        "committee_force_component_error_max": _graph_reduce_max(
            force_abs_error.max(dim=-1).values, atom_batch, num_graphs
        ),
    }


def committee_uncertainty_records(
    output: Dict,
    batch=None,
    start_index: int = 0,
) -> List[Dict[str, float]]:
    uncertainty = committee_uncertainty_from_output(output, batch)
    original_comparison = _original_head_comparison(output, uncertainty, batch)
    reference_comparison = _reference_comparison(uncertainty, batch)
    records = []
    num_graphs = uncertainty["energy_std"].numel()
    committee_energy = output["committee"]["energy"]
    for graph_idx in range(num_graphs):
        record = {
            "structure_index": int(start_index + graph_idx),
            "energy_mean": _tensor_float(uncertainty["energy_mean"][graph_idx]),
            "energy_std": _tensor_float(uncertainty["energy_std"][graph_idx]),
            "force_std_mean": _tensor_float(uncertainty["force_std_mean"][graph_idx]),
            "force_std_max": _tensor_float(uncertainty["force_std_max"][graph_idx]),
            "uncertainty_score": _tensor_float(uncertainty["uncertainty_score"][graph_idx]),
        }
        for key, values in original_comparison.items():
            record[key] = _tensor_float(values[graph_idx])
        for key, values in reference_comparison.items():
            record[key] = _tensor_float(values[graph_idx])
        for head_idx in range(committee_energy.shape[0]):
            record[f"committee_energy_head_{head_idx}"] = _tensor_float(
                committee_energy[head_idx, graph_idx]
            )
        records.append(record)
    return records


SUMMARY_METRIC_KEYS = (
    "uncertainty_score",
    "force_std_max",
    "force_std_mean",
    "energy_std",
    "original_committee_energy_delta",
    "original_committee_force_mae",
    "original_committee_force_max_abs",
    "committee_energy_abs_error",
    "committee_energy_abs_error_per_atom",
    "committee_force_abs_error_sum",
    "committee_force_sq_error_sum",
    "committee_force_error_mean",
    "committee_force_rmse",
    "committee_force_error_max",
    "committee_force_component_error_max",
)


def _numeric_record_values(
    records: Sequence[Dict[str, float]],
    key: str,
) -> List[float]:
    values = []
    for record in records:
        value = record.get(key)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            values.append(float(value))
    return values


def _distribution_summary(values: Sequence[float]) -> Dict[str, Optional[float]]:
    tensor = torch.tensor(list(values), dtype=torch.float64)
    quantile_levels = torch.tensor(
        [0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0],
        dtype=torch.float64,
    )
    quantiles = torch.quantile(tensor, quantile_levels).tolist()
    sorted_values = torch.sort(tensor, descending=True).values

    stats = {
        "count": int(tensor.numel()),
        "mean": float(tensor.mean().item()),
        "std": float(tensor.std(unbiased=False).item()),
        "min": float(quantiles[0]),
        "p25": float(quantiles[1]),
        "p50": float(quantiles[2]),
        "p75": float(quantiles[3]),
        "p90": float(quantiles[4]),
        "p95": float(quantiles[5]),
        "p99": float(quantiles[6]),
        "max": float(quantiles[7]),
    }
    for fraction, label in ((0.01, "top_1pct_mean"), (0.05, "top_5pct_mean"), (0.10, "top_10pct_mean")):
        top_k = max(1, int(math.ceil(tensor.numel() * fraction)))
        stats[label] = float(sorted_values[:top_k].mean().item())

    median = stats["p50"]
    stats["p95_to_p50"] = stats["p95"] / median if median != 0.0 else None
    stats["p99_to_p50"] = stats["p99"] / median if median != 0.0 else None
    return stats


def summarize_uncertainty_records(
    records: Sequence[Dict[str, float]],
    score_key: str = "uncertainty_score",
    metric_keys: Optional[Sequence[str]] = None,
) -> Dict:
    records = list(records)
    metric_keys = tuple(metric_keys or SUMMARY_METRIC_KEYS)
    summary = {
        "count": len(records),
        "score_key": score_key,
        "metrics": {},
    }
    for key in metric_keys:
        values = _numeric_record_values(records, key)
        if values:
            summary["metrics"][key] = _distribution_summary(values)
    if score_key in summary["metrics"]:
        ordered = sort_uncertainty_records(records, score_key=score_key)
        summary["top_structure_indices"] = [
            int(record["structure_index"])
            for record in ordered[: min(20, len(ordered))]
            if "structure_index" in record
        ]
    return summary


def write_uncertainty_summary(summary: Dict, output_path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(summary, output_file, indent=2, sort_keys=True)
        output_file.write("\n")
    return output_path


def sort_uncertainty_records(
    records: Sequence[Dict[str, float]],
    score_key: str = "uncertainty_score",
    top_k: Optional[int] = None,
    reverse: bool = True,
) -> List[Dict[str, float]]:
    if top_k is not None and top_k < 0:
        raise ValueError("top_k must be non-negative")
    sorted_records = sorted(
        records,
        key=lambda record: record[score_key],
        reverse=reverse,
    )
    if top_k is None:
        return sorted_records
    return sorted_records[:top_k]


def _infer_records_format(output_path: Path, file_format: Optional[str]) -> str:
    if file_format is not None:
        file_format = file_format.lower()
    elif output_path.suffix.lower() == ".csv":
        file_format = "csv"
    else:
        file_format = "jsonl"
    if file_format not in {"jsonl", "csv"}:
        raise ValueError("file_format must be 'jsonl' or 'csv'")
    return file_format


def _record_fieldnames(records: Sequence[Dict[str, float]]) -> List[str]:
    fieldnames = []
    for record in records:
        for key in record:
            if key not in fieldnames:
                fieldnames.append(key)
    return fieldnames


def write_uncertainty_records(
    records: Sequence[Dict[str, float]],
    output_path,
    file_format: Optional[str] = None,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    records = list(records)
    file_format = _infer_records_format(output_path, file_format)

    if file_format == "jsonl":
        with output_path.open("w", encoding="utf-8") as output_file:
            for record in records:
                output_file.write(json.dumps(record, sort_keys=True) + "\n")
        return output_path

    with output_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=_record_fieldnames(records))
        if records:
            writer.writeheader()
            writer.writerows(records)
    return output_path


def _move_batch_to_device(batch, device: Optional[torch.device]):
    if device is None:
        return batch
    if hasattr(batch, "to"):
        return batch.to(device)
    return batch


def score_committee_uncertainty(
    model: torch.nn.Module,
    data_loader: Iterable,
    device: Optional[torch.device] = None,
    progress_callback: Optional[Callable[[int], None]] = None,
    forward_kwargs: Optional[Dict] = None,
    batch_callback: Optional[Callable[[Dict, object, int], None]] = None,
) -> List[Dict[str, float]]:
    was_training = model.training
    model.eval()
    records = []
    start_index = 0
    forward_kwargs = dict(forward_kwargs or {})
    try:
        for batch in data_loader:
            batch = _move_batch_to_device(batch, device)
            with torch.enable_grad():
                output = model.forward(
                    batch,
                    training=False,
                    compute_force=True,
                    **forward_kwargs,
                )
            if batch_callback is not None:
                batch_callback(output, batch, start_index)
            batch_records = committee_uncertainty_records(
                output,
                batch=batch,
                start_index=start_index,
            )
            records.extend(batch_records)
            start_index += len(batch_records)
            if progress_callback is not None:
                progress_callback(start_index)
    finally:
        model.train(was_training)
    return records
