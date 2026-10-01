"""Explicit MACE-vector adaptation of GET's multi-coordinate-channel interface.

All polar-vector channels become anchored coordinate endpoints. They are not
flattened into invariant scalar states. A physical-centroid global block
prevents channel-wise translations from erasing common vector modes.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .get_encoder import GETConfigurationEncoder, GETOutput, _scatter_mean, _scatter_sum


class MACEVectorGET(GETConfigurationEncoder):
    def __init__(self, *, vector_dim: int, vector_scale: float = 1., **kwargs):
        if vector_dim <= 0 or not math.isfinite(vector_scale) or vector_scale <= 0:
            raise ValueError("A positive vector_dim and finite vector_scale are required")
        super().__init__(coordinate_channels=vector_dim + 1, **kwargs)
        self.vector_dim = int(vector_dim)
        self.vector_scale = float(vector_scale)
        self.anchor_embedding = nn.Parameter(torch.zeros(1, self.scalar_projection.out_features))
        self.edge_embedding = nn.Embedding(4, self.edge_embedding.embedding_dim)

    def forward(self, scalar, numbers, positions, batch, vectors=None):
        element_index = self._validate(scalar, numbers, positions, batch)
        if vectors is None or vectors.shape != (len(numbers), self.vector_dim, 3):
            raise ValueError("Missing or incompatible MACE vector channels")
        if vectors.device != positions.device or vectors.dtype != positions.dtype or not torch.isfinite(vectors).all():
            raise ValueError("MACE vectors must be finite and share coordinate dtype/device")
        atom_count = len(numbers)
        graph_count = int(batch.max()) + 1
        graphs = torch.arange(graph_count, device=batch.device)
        atom_hidden = self.scalar_projection(scalar) + self.element_embedding(element_index)
        hidden = torch.cat((atom_hidden, self.anchor_embedding.expand(graph_count, -1)), dim=0)
        endpoints = torch.cat((positions[:, None], positions[:, None] + self.vector_scale * vectors), dim=1)
        centers = _scatter_mean(positions, batch, graph_count)
        anchors = centers[:, None].expand(-1, self.vector_dim + 1, -1)
        coordinates = torch.cat((endpoints, anchors), dim=0)
        block_id = torch.cat((batch, graphs + graph_count))
        block_batch = torch.cat((graphs, graphs))
        # Four directed block edges per molecule: atom/atom, atom/global,
        # global/atom, global/global. No reaction-specific partitioning.
        edges = torch.stack((torch.cat((graphs, graphs, graphs + graph_count, graphs + graph_count)),
                             torch.cat((graphs, graphs + graph_count, graphs, graphs + graph_count))))
        edge_types = torch.cat((torch.zeros_like(graphs), torch.full_like(graphs, 3),
                                torch.full_like(graphs, 3), torch.full_like(graphs, 2)))
        hidden, coordinates = self.core(hidden, coordinates, block_id, block_batch,
                                         edges, self.edge_embedding(edge_types))
        block_hidden = F.normalize(_scatter_sum(hidden, block_id, 2 * graph_count), dim=-1)
        configuration = F.normalize(_scatter_sum(block_hidden, block_batch, graph_count), dim=-1)
        return GETOutput(hidden[:atom_count], coordinates[:atom_count, 0], configuration,
                         block_hidden=block_hidden, block_batch=block_batch)
