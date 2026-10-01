"""GET configuration encoder adapted to invariant MACE atom states.

The attention, equivariant feed-forward update, and equivariant layer
normalization follow Kong et al., ICML 2024.  Indexed reductions are expressed
with native PyTorch because the frozen MACE environment does not provide
``torch_scatter``.
"""

import hashlib
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence, Tuple

import torch
from torch import nn


def _distance(value: torch.Tensor) -> torch.Tensor:
    """Rotation-invariant norm with finite higher derivatives at self edges."""
    return value.square().sum(dim=-1).clamp_min(1.0e-20).sqrt()


def state_dict_sha256(module: nn.Module) -> str:
    """Deterministically bind training provenance to every parameter/buffer."""

    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _scatter_sum(source: torch.Tensor, index: torch.Tensor, size: int) -> torch.Tensor:
    output = source.new_zeros((size,) + source.shape[1:])
    if len(source):
        output.index_add_(0, index, source)
    return output


def _scatter_mean(source: torch.Tensor, index: torch.Tensor, size: int) -> torch.Tensor:
    total = _scatter_sum(source, index, size)
    count = _scatter_sum(
        source.new_ones((len(source),) + (1,) * (source.ndim - 1)), index, size
    )
    return total / count.clamp_min(1)


def _scatter_softmax(source: torch.Tensor, index: torch.Tensor, size: int) -> torch.Tensor:
    expanded_index = index.reshape((-1,) + (1,) * (source.ndim - 1)).expand_as(source)
    maxima = source.new_full((size,) + source.shape[1:], -torch.inf)
    maxima.scatter_reduce_(0, expanded_index, source, reduce="amax", include_self=True)
    numerator = torch.exp(source - maxima[index])
    denominator = _scatter_sum(numerator, index, size)
    return numerator / denominator[index].clamp_min(torch.finfo(source.dtype).tiny)


class RadialBasis(nn.Module):
    """Official GET Gaussian basis with its fifth-order polynomial envelope."""

    def __init__(self, num_radial: int, cutoff: float) -> None:
        super().__init__()
        if num_radial <= 1 or cutoff <= 0:
            raise ValueError("GET requires at least two radial functions and a positive cutoff")
        offset = torch.linspace(0.0, 1.0, num_radial)
        self.register_buffer("offset", offset)
        self.coefficient = -0.5 / float(offset[1] - offset[0]) ** 2
        self.inverse_cutoff = 1.0 / float(cutoff)

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        # This Python constant must reflect the SAVED offsets, not the ambient
        # construction dtype. It is then functionally bound to the state hash.
        self.coefficient = -0.5 / float(self.offset[1] - self.offset[0]) ** 2

    def forward(self, distance: torch.Tensor) -> torch.Tensor:
        scaled = distance * self.inverse_cutoff
        exponent = 5
        a = -(exponent + 1) * (exponent + 2) / 2
        b = exponent * (exponent + 2)
        c = -exponent * (exponent + 1) / 2
        envelope = 1 + a * scaled**exponent + b * scaled ** (exponent + 1) + c * scaled ** (exponent + 2)
        envelope = torch.where(scaled < 1, envelope, torch.zeros_like(envelope))
        gaussian = torch.exp(self.coefficient * (scaled[..., None] - self.offset) ** 2)
        return envelope[..., None] * gaussian


@dataclass(frozen=True)
class _UnitEdges:
    row: torch.Tensor
    col: torch.Tensor
    block_edge: torch.Tensor
    group: torch.Tensor
    group_source: torch.Tensor
    group_edge: torch.Tensor


def _unit_edges_from_block_edges(
    block_id: torch.Tensor,
    block_edges: torch.Tensor,
    coordinates: torch.Tensor,
    sparse_k: Optional[int],
) -> _UnitEdges:
    """Expand each directed block edge into grouped directed atom edges."""

    rows = []
    cols = []
    edge_ids = []
    group_ids = []
    group_sources = []
    group_edges = []
    group = 0
    for edge_index in range(block_edges.shape[1]):
        source_block = block_edges[0, edge_index]
        target_block = block_edges[1, edge_index]
        source_atoms = torch.nonzero(block_id == source_block, as_tuple=False).flatten()
        target_atoms = torch.nonzero(block_id == target_block, as_tuple=False).flatten()
        if not len(source_atoms) or not len(target_atoms):
            raise ValueError("GET block edge refers to an empty block")
        for source_atom in source_atoms:
            selected_targets = target_atoms
            if sparse_k is not None and len(target_atoms) > sparse_k:
                distances = torch.linalg.vector_norm(
                    coordinates[source_atom].unsqueeze(0) - coordinates[target_atoms], dim=-1
                ).sum(-1)
                boundary = torch.kthvalue(distances, sparse_k).values
                tolerance = 32 * torch.finfo(distances.dtype).eps * boundary.abs().clamp_min(1)
                # Retain every boundary tie; atom indices must not decide geometry.
                selected_targets = target_atoms[distances <= boundary + tolerance]
            rows.append(source_atom.repeat(len(selected_targets)))
            cols.append(selected_targets)
            edge_ids.append(
                torch.full_like(selected_targets, edge_index, dtype=torch.long)
            )
            group_ids.append(torch.full_like(selected_targets, group, dtype=torch.long))
            group_sources.append(source_atom)
            group_edges.append(edge_index)
            group += 1
    device = block_id.device
    return _UnitEdges(
        row=torch.cat(rows) if rows else torch.empty(0, dtype=torch.long, device=device),
        col=torch.cat(cols) if cols else torch.empty(0, dtype=torch.long, device=device),
        block_edge=torch.cat(edge_ids) if edge_ids else torch.empty(0, dtype=torch.long, device=device),
        group=torch.cat(group_ids) if group_ids else torch.empty(0, dtype=torch.long, device=device),
        group_source=torch.stack(group_sources).to(device=device, dtype=torch.long),
        group_edge=torch.tensor(group_edges, device=device, dtype=torch.long),
    )


class GETLayer(nn.Module):
    """Equivariant bilevel attention from the published GET implementation."""

    def __init__(
        self,
        hidden_dim: int,
        radial_dim: int,
        num_channels: int,
        num_rbf: int,
        num_heads: int,
        edge_dim: int,
        cutoff: float,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads or radial_dim % num_heads or num_rbf % num_heads:
            raise ValueError("GET hidden, radial and RBF dimensions must divide by heads")
        self.hidden_dim = hidden_dim
        self.radial_dim = radial_dim
        self.num_channels = num_channels
        self.num_heads = num_heads
        hidden_head = hidden_dim // num_heads
        radial_head = radial_dim // num_heads
        rbf_head = num_rbf // num_heads
        self.linear_qk = nn.Linear(hidden_head, radial_head * 2, bias=False)
        self.linear_value = nn.Linear(hidden_head, radial_head)
        self.radial_basis = RadialBasis(num_rbf, cutoff)
        self.edge_linear = nn.Linear(edge_dim, radial_dim)
        attention_input = radial_head * 3 + num_channels * rbf_head
        self.attention_mlp = nn.Sequential(
            nn.Linear(attention_input, radial_head),
            nn.SiLU(),
            nn.Linear(radial_head, radial_head),
            nn.SiLU(),
        )
        self.unit_attention = nn.Linear(radial_head, 1)
        self.block_attention = nn.Linear(radial_head, 1)
        self.unit_message = nn.Sequential(
            nn.Linear(radial_head + num_channels * rbf_head, radial_head),
            nn.SiLU(),
            nn.Linear(radial_head, radial_head),
            nn.SiLU(),
        )
        self.node_message = nn.Sequential(
            nn.Linear(radial_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.node_output = nn.Linear(hidden_dim, hidden_dim)
        self.coordinate_unit_message = nn.Sequential(
            nn.Linear(radial_head + num_channels * rbf_head, radial_head),
            nn.SiLU(),
            nn.Linear(radial_head, radial_head),
            nn.SiLU(),
        )
        self.coordinate_unit_output = nn.Linear(radial_head, num_channels)
        self.coordinate_message = nn.Sequential(
            nn.Linear(radial_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_heads * num_channels),
            nn.SiLU(),
        )

    def forward(
        self,
        hidden: torch.Tensor,
        coordinates: torch.Tensor,
        block_edges: torch.Tensor,
        edge_attributes: torch.Tensor,
        unit_edges: _UnitEdges,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        heads = self.num_heads
        radial_head = self.radial_dim // heads
        hidden_heads = hidden.reshape(len(hidden), heads, -1)
        query_key = self.linear_qk(hidden_heads)
        query = query_key[..., 0::2][unit_edges.row]
        key = query_key[..., 1::2][unit_edges.col]
        delta = coordinates[unit_edges.row] - coordinates[unit_edges.col]
        distance = _distance(delta)
        radial = self.radial_basis(distance)
        radial = radial.reshape(len(radial), self.num_channels, heads, -1)
        radial = radial.transpose(1, 2).reshape(len(radial), heads, -1)
        edge = self.edge_linear(edge_attributes).reshape(len(edge_attributes), heads, radial_head)
        relation = torch.cat(
            (query, key, radial, edge[unit_edges.block_edge]), dim=-1
        )
        relation = self.attention_mlp(relation)
        unit_score = self.unit_attention(relation).squeeze(-1)
        group_count = len(unit_edges.group_source)
        alpha = _scatter_softmax(unit_score, unit_edges.group, group_count)
        edge_count = block_edges.shape[1]
        block_relation = _scatter_mean(relation, unit_edges.block_edge, edge_count)
        beta_score = self.block_attention(block_relation).squeeze(-1)
        block_count = int(block_edges.max()) + 1
        beta = _scatter_softmax(beta_score, block_edges[0], block_count)
        group_beta = beta[unit_edges.group_edge]

        values = self.linear_value(hidden_heads)
        atom_message = self.unit_message(
            torch.cat((values[unit_edges.col], radial), dim=-1)
        )
        grouped = _scatter_sum(
            alpha.unsqueeze(-1) * atom_message,
            unit_edges.group,
            group_count,
        )
        grouped_hidden = self.node_message(grouped.reshape(group_count, -1))
        grouped_hidden = grouped_hidden.reshape(group_count, heads, -1)
        aggregate = _scatter_sum(
            group_beta.unsqueeze(-1) * grouped_hidden,
            unit_edges.group_source,
            len(hidden),
        ).reshape(len(hidden), -1)
        hidden = hidden + self.node_output(aggregate)

        coordinate_atom_message = self.coordinate_unit_message(
            torch.cat((values[unit_edges.col], radial), dim=-1)
        )
        coefficients = self.coordinate_unit_output(coordinate_atom_message)
        coordinate_group = _scatter_sum(
            (alpha.unsqueeze(-1) * coefficients).unsqueeze(-1)
            * delta.unsqueeze(1),
            unit_edges.group,
            group_count,
        )
        coordinate_hidden = _scatter_sum(
            alpha.unsqueeze(-1) * coordinate_atom_message,
            unit_edges.group,
            group_count,
        )
        coordinate_hidden = self.coordinate_message(
            coordinate_hidden.reshape(group_count, -1)
        ).reshape(group_count, heads, self.num_channels)
        coordinate_aggregate = _scatter_sum(
            (group_beta.unsqueeze(-1) * coordinate_hidden).unsqueeze(-1)
            * coordinate_group,
            unit_edges.group_source,
            len(hidden),
        ).sum(1)
        return hidden, coordinates + coordinate_aggregate


class EquivariantFFN(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_channels: int,
        num_rbf: int,
        cutoff: float,
        dropout: float,
    ) -> None:
        super().__init__()
        width = hidden_dim * 4
        input_dim = hidden_dim * 2 + num_channels * num_rbf
        self.radial_basis = RadialBasis(num_rbf, cutoff)
        self.hidden_mlp = nn.Sequential(
            nn.Linear(input_dim, width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, hidden_dim),
            nn.Dropout(dropout),
        )
        self.coordinate_mlp = nn.Sequential(
            nn.Linear(input_dim, width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, num_channels),
            nn.Dropout(dropout),
        )

    def forward(
        self, hidden: torch.Tensor, coordinates: torch.Tensor, block_id: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        block_count = int(block_id.max()) + 1
        coordinate_center = _scatter_mean(coordinates, block_id, block_count)[block_id]
        offset = coordinates - coordinate_center
        distance = _distance(offset)
        radial = self.radial_basis(distance).reshape(len(hidden), -1)
        hidden_center = _scatter_mean(hidden, block_id, block_count)[block_id]
        inputs = torch.cat((hidden, hidden_center, radial), dim=-1)
        hidden = hidden + self.hidden_mlp(inputs)
        coordinates = coordinate_center + self.coordinate_mlp(inputs).unsqueeze(-1) * offset
        return hidden, coordinates


class EquivariantLayerNorm(nn.Module):
    def __init__(
        self, hidden_dim: int, num_channels: int, num_rbf: int, cutoff: float
    ) -> None:
        super().__init__()
        self.num_channels = num_channels
        self.radial_basis = RadialBasis(num_rbf, cutoff)
        self.scale_fusion = nn.Sequential(
            nn.Linear(num_channels * num_rbf, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.hidden_norm = nn.LayerNorm(hidden_dim)
        self.sigma = nn.Parameter(torch.ones(1, num_channels, 1))

    def forward(
        self,
        hidden: torch.Tensor,
        coordinates: torch.Tensor,
        block_id: torch.Tensor,
        batch_id: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        graph = batch_id[block_id]
        graph_count = len(batch_id.unique())
        center = _scatter_mean(coordinates, graph, graph_count)
        centered = coordinates - center[graph]
        sum_square = _scatter_sum(centered.square(), graph, graph_count).sum(-1, keepdim=True)
        atom_count = _scatter_sum(
            centered.new_ones((len(centered), 1, 1)), graph, graph_count
        )
        standard_deviation = torch.sqrt(
            (sum_square / ((atom_count * 3 - 1).clamp_min(1) + 1.0e-6)).clamp_min(1.0e-12)
        )
        rescale = self.sigma / standard_deviation
        coordinates = center[graph] + centered * rescale[graph]
        radial_scale = self.radial_basis(rescale.reshape(-1)).reshape(graph_count, -1)
        hidden = self.hidden_norm(hidden + self.scale_fusion(radial_scale)[graph])
        return hidden, coordinates, rescale


class GETCore(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        radial_dim: int,
        num_channels: int,
        num_rbf: int,
        num_heads: int,
        edge_dim: int,
        num_layers: int,
        cutoff: float,
        dropout: float,
        sparse_k: Optional[int],
    ) -> None:
        super().__init__()
        self.sparse_k = sparse_k
        self.layers = nn.ModuleList(
            [
                GETLayer(
                    hidden_dim,
                    radial_dim,
                    num_channels,
                    num_rbf,
                    num_heads,
                    edge_dim,
                    cutoff,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm_after_attention = nn.ModuleList(
            [
                EquivariantLayerNorm(hidden_dim, num_channels, num_rbf, cutoff)
                for _ in range(num_layers)
            ]
        )
        self.feed_forward = nn.ModuleList(
            [
                EquivariantFFN(
                    hidden_dim, num_channels, num_rbf, cutoff, dropout
                )
                for _ in range(num_layers)
            ]
        )
        self.norm_after_ffn = nn.ModuleList(
            [
                EquivariantLayerNorm(hidden_dim, num_channels, num_rbf, cutoff)
                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        hidden: torch.Tensor,
        coordinates: torch.Tensor,
        block_id: torch.Tensor,
        batch_id: torch.Tensor,
        block_edges: torch.Tensor,
        edge_attributes: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        unit_edges = _unit_edges_from_block_edges(
            block_id, block_edges, coordinates, self.sparse_k
        )
        graph_count = int(batch_id.max()) + 1
        accumulated_scale = coordinates.new_ones(
            (graph_count, coordinates.shape[1], 1)
        )
        for layer, norm0, ffn, norm1 in zip(
            self.layers,
            self.norm_after_attention,
            self.feed_forward,
            self.norm_after_ffn,
        ):
            hidden, coordinates = layer(
                hidden, coordinates, block_edges, edge_attributes, unit_edges
            )
            hidden, coordinates, scale = norm0(
                hidden, coordinates, block_id, batch_id
            )
            accumulated_scale = accumulated_scale * scale
            hidden, coordinates = ffn(hidden, coordinates, block_id)
            hidden, coordinates, scale = norm1(
                hidden, coordinates, block_id, batch_id
            )
            accumulated_scale = accumulated_scale * scale
        graph = batch_id[block_id]
        center = _scatter_mean(coordinates, graph, graph_count)
        coordinates = center[graph] + (coordinates - center[graph]) / accumulated_scale[graph]
        return hidden, coordinates


@dataclass(frozen=True)
class GETOutput:
    atom_hidden: torch.Tensor
    coordinates: torch.Tensor
    configuration_embedding: torch.Tensor
    block_hidden: Optional[torch.Tensor] = None
    block_batch: Optional[torch.Tensor] = None


class GETConfigurationEncoder(nn.Module):
    """Apply GET to each molecule as one geometric set of MACE-encoded atoms."""

    def __init__(
        self,
        *,
        scalar_dim: int,
        atomic_numbers: Sequence[int],
        hidden_dim: int = 128,
        radial_dim: int = 64,
        num_rbf: int = 32,
        num_heads: int = 4,
        num_layers: int = 3,
        cutoff: float = 7.0,
        sparse_k: Optional[int] = 3,
        dropout: float = 0.1,
        coordinate_channels: int = 1,
    ) -> None:
        super().__init__()
        elements = tuple(sorted(map(int, atomic_numbers)))
        if not elements or len(set(elements)) != len(elements):
            raise ValueError("atomic_numbers must be unique and nonempty")
        self.register_buffer(
            "supported_atomic_numbers", torch.tensor(elements, dtype=torch.long)
        )
        self.scalar_projection = nn.Linear(scalar_dim, hidden_dim)
        self.element_embedding = nn.Embedding(len(elements), hidden_dim)
        self.edge_embedding = nn.Embedding(1, radial_dim)
        self.core = GETCore(
            hidden_dim=hidden_dim,
            radial_dim=radial_dim,
            num_channels=coordinate_channels,
            num_rbf=num_rbf,
            num_heads=num_heads,
            edge_dim=radial_dim,
            num_layers=num_layers,
            cutoff=cutoff,
            dropout=dropout,
            sparse_k=sparse_k,
        )
        self._trained_provenance: Optional[dict] = None
        self._trained_versions: Optional[dict] = None

    def _validate(
        self,
        scalar: torch.Tensor,
        numbers: torch.Tensor,
        positions: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        atom_count = len(numbers)
        if scalar.ndim != 2 or scalar.shape[0] != atom_count:
            raise ValueError("Invalid scalar MACE feature shape")
        if positions.shape != (atom_count, 3) or batch.shape != (atom_count,):
            raise ValueError("Invalid GET coordinate or batch shape")
        if numbers.shape != (atom_count,) or numbers.dtype != torch.long:
            raise ValueError("Atomic numbers must be a one-dimensional int64 tensor")
        if atom_count == 0 or not all(
            torch.isfinite(value).all() for value in (scalar, positions)
        ):
            raise ValueError("GET inputs must be nonempty and finite")
        unique_batch = torch.unique(batch, sorted=True)
        expected_batch = torch.arange(
            len(unique_batch), device=batch.device, dtype=batch.dtype
        )
        if not torch.equal(unique_batch, expected_batch):
            raise ValueError("GET batch ids must be contiguous and start at zero")
        matches = numbers[:, None] == self.supported_atomic_numbers[None, :]
        if not matches.any(1).all():
            unknown = int(numbers[~matches.any(1)][0])
            raise ValueError(f"Unsupported atomic number {unknown}")
        return matches.to(torch.long).argmax(1)

    def forward(
        self,
        scalar: torch.Tensor,
        numbers: torch.Tensor,
        positions: torch.Tensor,
        batch: torch.Tensor,
    ) -> GETOutput:
        element_index = self._validate(scalar, numbers, positions, batch)
        hidden = self.scalar_projection(scalar) + self.element_embedding(element_index)
        coordinates = positions.unsqueeze(1)
        graph_count = int(batch.max()) + 1
        block_id = batch
        batch_id = torch.arange(graph_count, device=batch.device)
        block_edges = torch.stack((batch_id, batch_id))
        edge_attributes = self.edge_embedding(
            torch.zeros(graph_count, dtype=torch.long, device=batch.device)
        )
        hidden, coordinates = self.core(
            hidden,
            coordinates,
            block_id,
            batch_id,
            block_edges,
            edge_attributes,
        )
        configuration = _scatter_mean(hidden, batch, graph_count)
        return GETOutput(hidden, coordinates[:, 0], configuration)

    def mark_trained(self, provenance: Mapping) -> None:
        required = (
            "status",
            "objective",
            "training_digest",
            "checkpoint_digest",
            "state_dict_sha256",
            "step",
        )
        if any(key not in provenance for key in required):
            raise ValueError(f"Trained GET provenance requires {required}")
        if provenance["status"] != "complete" or not str(provenance["objective"]):
            raise ValueError("GET training provenance must declare a completed objective")
        if not str(provenance["training_digest"]) or not str(
            provenance["checkpoint_digest"]
        ):
            raise ValueError("Trained GET provenance digest cannot be empty")
        if int(provenance["step"]) <= 0:
            raise ValueError("Trained GET provenance step must be positive")
        actual_state_digest = state_dict_sha256(self)
        if str(provenance["state_dict_sha256"]) != actual_state_digest:
            raise ValueError("GET training provenance state_dict_sha256 does not match weights")
        self._trained_provenance = {
            "status": "complete",
            "objective": str(provenance["objective"]),
            "training_digest": str(provenance["training_digest"]),
            "checkpoint_digest": str(provenance["checkpoint_digest"]),
            "state_dict_sha256": actual_state_digest,
            "step": int(provenance["step"]),
        }
        for key in ("input_cache_receipt_sha256", "whitener_receipt_sha256"):
            if key in provenance:
                self._trained_provenance[key] = str(provenance[key])
        self._trained_versions = {
            name: value._version for name, value in self.state_dict().items()
        }

    @property
    def trained_provenance(self) -> Optional[dict]:
        return None if self._trained_provenance is None else dict(self._trained_provenance)

    def acquisition_features(
        self,
        scalar: torch.Tensor,
        numbers: torch.Tensor,
        positions: torch.Tensor,
        batch: torch.Tensor,
        vectors: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self._trained_provenance is None:
            raise RuntimeError("Refusing acquisition features from an untrained GET encoder")
        current_versions = {
            name: value._version for name, value in self.state_dict().items()
        }
        if current_versions != self._trained_versions:
            raise RuntimeError("GET weights changed after their training provenance was bound")
        with torch.no_grad():
            args = (scalar, numbers, positions, batch)
            if vectors is not None:
                args += (vectors,)
            return self(*args).configuration_embedding.detach()
