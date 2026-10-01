"""Element- and layer-conditioned whitening that preserves SO(3) irreps."""

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence, Tuple

import torch

from .mace_irreps import LayerFeatures


@dataclass(frozen=True)
class _Statistics:
    count: int
    scalar_mean: torch.Tensor
    scalar_whitener: torch.Tensor
    vector_whitener: torch.Tensor


def _inverse_sqrt(
    covariance: torch.Tensor, relative_floor: float, absolute_floor: float
) -> torch.Tensor:
    if covariance.numel() == 0:
        return covariance.clone()
    covariance = (covariance + covariance.T) * 0.5
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    largest = eigenvalues[-1].clamp_min(0.0)
    floor = torch.maximum(
        largest * relative_floor,
        covariance.new_tensor(absolute_floor),
    )
    inverse = eigenvalues.clamp_min(floor).rsqrt()
    return (eigenvectors * inverse.unsqueeze(0)) @ eigenvectors.T


def _layout(layers: Sequence[LayerFeatures]) -> Tuple[Tuple[str, int, int], ...]:
    return tuple(
        (str(item.irreps), int(item.scalars.shape[1]), int(item.vectors.shape[1]))
        for item in layers
    )


def _validate_features(layers: Sequence[LayerFeatures], numbers: torch.Tensor) -> None:
    if not layers:
        raise ValueError("At least one MACE layer is required")
    if numbers.ndim != 1 or numbers.dtype not in (
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    ):
        raise ValueError("Atomic numbers must be a one-dimensional integer tensor")
    atom_count = int(numbers.shape[0])
    if atom_count == 0:
        raise ValueError("Cannot fit or transform an empty atom collection")
    for layer_index, item in enumerate(layers):
        if item.scalars.ndim != 2 or item.scalars.shape[0] != atom_count:
            raise ValueError(f"Invalid scalar shape in MACE layer {layer_index}")
        if item.vectors.ndim != 3 or item.vectors.shape[0] != atom_count or item.vectors.shape[2] != 3:
            raise ValueError(f"Invalid vector shape in MACE layer {layer_index}")
        if item.scalars.device != numbers.device or item.vectors.device != numbers.device:
            raise ValueError("Features and atomic numbers must share a device")
        if not torch.isfinite(item.scalars).all() or not torch.isfinite(item.vectors).all():
            raise ValueError(f"Non-finite MACE features in layer {layer_index}")


class ElementIrrepWhitener:
    """Full multiplicity-space covariance whitening for MACE ``l=0/l=1``.

    Scalar means are removed.  Vector means are deliberately retained, while
    vector covariance contracts over the three irrep components.  Applying the
    resulting channel transform identically to every component commutes with
    all rotations.
    """

    VERSION = 1

    def __init__(
        self,
        *,
        statistics: Mapping[Tuple[int, int], _Statistics],
        layout: Tuple[Tuple[str, int, int], ...],
        pool_digest: str,
        checkpoint_digest: str,
        relative_floor: float,
        absolute_floor: float,
    ) -> None:
        self._statistics = dict(statistics)
        self.layout = tuple(layout)
        self.pool_digest = str(pool_digest)
        self.checkpoint_digest = str(checkpoint_digest)
        self.relative_floor = float(relative_floor)
        self.absolute_floor = float(absolute_floor)

    @classmethod
    def fit(
        cls,
        layers: Sequence[LayerFeatures],
        numbers: torch.Tensor,
        *,
        pool_digest: str,
        checkpoint_digest: str,
        relative_floor: float = 1.0e-8,
        absolute_floor: float = 1.0e-12,
    ) -> "ElementIrrepWhitener":
        _validate_features(layers, numbers)
        if not pool_digest or not checkpoint_digest:
            raise ValueError("Pool and checkpoint digests are required")
        if relative_floor <= 0 or absolute_floor <= 0:
            raise ValueError("Eigenvalue floors must be positive")
        statistics: Dict[Tuple[int, int], _Statistics] = {}
        for layer_index, item in enumerate(layers):
            for atomic_number_tensor in torch.unique(numbers, sorted=True):
                atomic_number = int(atomic_number_tensor)
                mask = numbers == atomic_number
                scalar = item.scalars[mask].detach().to(dtype=torch.float64)
                vector = item.vectors[mask].detach().to(dtype=torch.float64)
                scalar_mean = scalar.mean(0)
                scalar_centered = scalar - scalar_mean
                scalar_covariance = scalar_centered.T @ scalar_centered / len(scalar)
                vector_covariance = torch.einsum("ncm,ndm->cd", vector, vector) / (
                    3 * len(vector)
                )
                statistics[(layer_index, atomic_number)] = _Statistics(
                    count=int(mask.sum()),
                    scalar_mean=scalar_mean.cpu(),
                    scalar_whitener=_inverse_sqrt(
                        scalar_covariance, relative_floor, absolute_floor
                    ).cpu(),
                    vector_whitener=_inverse_sqrt(
                        vector_covariance, relative_floor, absolute_floor
                    ).cpu(),
                )
        return cls(
            statistics=statistics,
            layout=_layout(layers),
            pool_digest=pool_digest,
            checkpoint_digest=checkpoint_digest,
            relative_floor=relative_floor,
            absolute_floor=absolute_floor,
        )

    @classmethod
    def fit_batches(
        cls,
        batches,
        *,
        pool_digest: str,
        checkpoint_digest: str,
        relative_floor: float = 1.0e-8,
        absolute_floor: float = 1.0e-12,
    ) -> "ElementIrrepWhitener":
        """Fit from atom batches using float64 sufficient statistics."""

        if not pool_digest or not checkpoint_digest:
            raise ValueError("Pool and checkpoint digests are required")
        if relative_floor <= 0 or absolute_floor <= 0:
            raise ValueError("Eigenvalue floors must be positive")
        expected_layout = None
        accumulators = {}
        batch_count = 0
        for layers, numbers in batches:
            _validate_features(layers, numbers)
            current_layout = _layout(layers)
            if expected_layout is None:
                expected_layout = current_layout
            elif current_layout != expected_layout:
                raise ValueError("MACE irrep layout changed between whitening batches")
            batch_count += 1
            cpu_numbers = numbers.detach().cpu()
            for layer_index, item in enumerate(layers):
                scalar_all = item.scalars.detach().to(device="cpu", dtype=torch.float64)
                vector_all = item.vectors.detach().to(device="cpu", dtype=torch.float64)
                for atomic_number_tensor in torch.unique(cpu_numbers, sorted=True):
                    atomic_number = int(atomic_number_tensor)
                    mask = cpu_numbers == atomic_number
                    scalar = scalar_all[mask]
                    vector = vector_all[mask]
                    key = (layer_index, atomic_number)
                    if key not in accumulators:
                        accumulators[key] = {
                            "count": 0,
                            "scalar_sum": torch.zeros(scalar.shape[1], dtype=torch.float64),
                            "scalar_outer": torch.zeros(
                                scalar.shape[1], scalar.shape[1], dtype=torch.float64
                            ),
                            "vector_outer": torch.zeros(
                                vector.shape[1], vector.shape[1], dtype=torch.float64
                            ),
                        }
                    accumulator = accumulators[key]
                    accumulator["count"] += len(scalar)
                    accumulator["scalar_sum"] += scalar.sum(0)
                    accumulator["scalar_outer"] += scalar.T @ scalar
                    accumulator["vector_outer"] += torch.einsum(
                        "ncm,ndm->cd", vector, vector
                    )
        if not batch_count or expected_layout is None:
            raise ValueError("Cannot fit whitening from an empty batch stream")
        statistics = {}
        for key, accumulator in accumulators.items():
            count = accumulator["count"]
            mean = accumulator["scalar_sum"] / count
            scalar_covariance = accumulator["scalar_outer"] / count - torch.outer(
                mean, mean
            )
            vector_covariance = accumulator["vector_outer"] / (3 * count)
            statistics[key] = _Statistics(
                count=count,
                scalar_mean=mean,
                scalar_whitener=_inverse_sqrt(
                    scalar_covariance, relative_floor, absolute_floor
                ),
                vector_whitener=_inverse_sqrt(
                    vector_covariance, relative_floor, absolute_floor
                ),
            )
        return cls(
            statistics=statistics,
            layout=expected_layout,
            pool_digest=pool_digest,
            checkpoint_digest=checkpoint_digest,
            relative_floor=relative_floor,
            absolute_floor=absolute_floor,
        )

    @property
    def elements(self) -> Tuple[int, ...]:
        return tuple(sorted({atomic_number for _, atomic_number in self._statistics}))

    def transform(
        self, layers: Sequence[LayerFeatures], numbers: torch.Tensor
    ) -> Tuple[LayerFeatures, ...]:
        _validate_features(layers, numbers)
        if _layout(layers) != self.layout:
            raise ValueError(
                f"MACE irrep layout changed: fitted {self.layout}, received {_layout(layers)}"
            )
        received_elements = tuple(map(int, torch.unique(numbers, sorted=True).tolist()))
        for atomic_number in received_elements:
            if atomic_number not in self.elements:
                raise ValueError(f"Unseen element {atomic_number} in whitening transform")
        transformed = []
        for layer_index, item in enumerate(layers):
            scalar_output = torch.empty_like(item.scalars)
            vector_output = torch.empty_like(item.vectors)
            for atomic_number in received_elements:
                mask = numbers == atomic_number
                stats = self._statistics[(layer_index, atomic_number)]
                mean = stats.scalar_mean.to(
                    device=item.scalars.device, dtype=item.scalars.dtype
                )
                scalar_whitener = stats.scalar_whitener.to(
                    device=item.scalars.device, dtype=item.scalars.dtype
                )
                vector_whitener = stats.vector_whitener.to(
                    device=item.vectors.device, dtype=item.vectors.dtype
                )
                scalar_output[mask] = (item.scalars[mask] - mean) @ scalar_whitener.T
                vector_output[mask] = torch.einsum(
                    "dc,ncm->ndm", vector_whitener, item.vectors[mask]
                )
            transformed.append(
                LayerFeatures(scalar_output, vector_output, item.irreps)
            )
        return tuple(transformed)

    def state_dict(self) -> dict:
        entries = []
        for (layer_index, atomic_number), stats in sorted(self._statistics.items()):
            entries.append(
                {
                    "layer": layer_index,
                    "atomic_number": atomic_number,
                    "count": stats.count,
                    "scalar_mean": stats.scalar_mean.clone(),
                    "scalar_whitener": stats.scalar_whitener.clone(),
                    "vector_whitener": stats.vector_whitener.clone(),
                }
            )
        return {
            "version": self.VERSION,
            "layout": [tuple(item) for item in self.layout],
            "pool_digest": self.pool_digest,
            "checkpoint_digest": self.checkpoint_digest,
            "relative_floor": self.relative_floor,
            "absolute_floor": self.absolute_floor,
            "statistics": entries,
        }

    @classmethod
    def from_state_dict(
        cls,
        state: Mapping,
        *,
        expected_pool_digest: Optional[str] = None,
        expected_checkpoint_digest: Optional[str] = None,
    ) -> "ElementIrrepWhitener":
        if int(state.get("version", -1)) != cls.VERSION:
            raise ValueError("Unsupported whitening state version")
        if expected_pool_digest is not None and state.get("pool_digest") != expected_pool_digest:
            raise ValueError("Whitening pool digest changed")
        if (
            expected_checkpoint_digest is not None
            and state.get("checkpoint_digest") != expected_checkpoint_digest
        ):
            raise ValueError("Whitening checkpoint digest changed")
        statistics = {}
        for entry in state["statistics"]:
            key = (int(entry["layer"]), int(entry["atomic_number"]))
            statistics[key] = _Statistics(
                count=int(entry["count"]),
                scalar_mean=torch.as_tensor(entry["scalar_mean"], dtype=torch.float64).clone(),
                scalar_whitener=torch.as_tensor(
                    entry["scalar_whitener"], dtype=torch.float64
                ).clone(),
                vector_whitener=torch.as_tensor(
                    entry["vector_whitener"], dtype=torch.float64
                ).clone(),
            )
        return cls(
            statistics=statistics,
            layout=tuple(tuple(item) for item in state["layout"]),
            pool_digest=str(state["pool_digest"]),
            checkpoint_digest=str(state["checkpoint_digest"]),
            relative_floor=float(state["relative_floor"]),
            absolute_floor=float(state["absolute_floor"]),
        )
