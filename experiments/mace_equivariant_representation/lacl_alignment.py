"""Audited LACL/BGRL domain alignment for invariant molecular features."""

import copy
import math
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as functional
from torch import nn


def normalized_cross_view_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """The per-row ``2 - 2 cosine`` loss used by the official LACL code."""

    if x.shape != y.shape or x.ndim != 2:
        raise ValueError("LACL projections must be same-shaped matrices")
    x = functional.normalize(x, dim=-1, p=2)
    y = functional.normalize(y, dim=-1, p=2)
    return 2 - 2 * (x * y).sum(dim=-1)


class BentIdentity(nn.Module):
    """Activation used in LACL's official online predictor."""

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return (torch.sqrt(value.square() + 1) - 1) / 2 + value


class CosineEMA:
    """LACL's base-decay-to-one cosine target-network schedule."""

    def __init__(self, decay: float = 0.99, total_steps: int = 1) -> None:
        if not 0 <= decay <= 1 or total_steps <= 0:
            raise ValueError("EMA decay must be in [0,1] and total_steps positive")
        self.decay = float(decay)
        self.total_steps = int(total_steps)
        self.step = 0

    def coefficient(self) -> float:
        if self.step > self.total_steps:
            raise RuntimeError("LACL EMA advanced beyond its declared total steps")
        return 1 - (1 - self.decay) * (
            math.cos(math.pi * self.step / self.total_steps) + 1
        ) / 2

    @torch.no_grad()
    def update_module(self, target: nn.Module, online: nn.Module) -> float:
        target_parameters = tuple(target.parameters())
        online_parameters = tuple(online.parameters())
        if len(target_parameters) != len(online_parameters):
            raise ValueError("Online and target encoders have different parameters")
        coefficient = self.coefficient()
        for target_parameter, online_parameter in zip(
            target_parameters, online_parameters
        ):
            if target_parameter.shape != online_parameter.shape:
                raise ValueError("Online and target encoder parameter shapes changed")
            target_parameter.mul_(coefficient).add_(
                online_parameter, alpha=1 - coefficient
            )
        self.step += 1
        return coefficient


@dataclass(frozen=True)
class PairAudit:
    status: str
    pair_ids: Tuple[str, ...]
    source_domain: str
    target_domain: str
    reason: str

    @property
    def eligible(self) -> bool:
        return self.status == "eligible"

    def receipt(self) -> dict:
        return {
            "status": self.status,
            "pair_ids": list(self.pair_ids),
            "pair_count": len(self.pair_ids),
            "source_domain": self.source_domain,
            "target_domain": self.target_domain,
            "reason": self.reason,
            "exact_atom_mapping_required": True,
            "nearest_neighbor_fallback": False,
            "feature_similarity_fallback": False,
        }


def _index_rows(rows: Sequence[Mapping], side: str) -> Tuple[dict, str]:
    indexed = {}
    domains = set()
    for row in rows:
        missing = {
            "pair_id",
            "domain",
            "atom_ids",
            "atomic_numbers",
        }.difference(row)
        if missing:
            raise ValueError(f"{side} LACL pair row lacks {sorted(missing)}")
        pair_id = str(row["pair_id"])
        if pair_id in indexed:
            raise ValueError(f"Duplicate {side} LACL pair_id {pair_id}")
        atom_ids = tuple(map(int, row["atom_ids"]))
        atomic_numbers = tuple(map(int, row["atomic_numbers"]))
        if not atom_ids or len(atom_ids) != len(atomic_numbers):
            raise ValueError(f"Invalid {side} atom mapping for {pair_id}")
        indexed[pair_id] = (atom_ids, atomic_numbers)
        domains.add(str(row["domain"]))
    if len(domains) > 1:
        raise ValueError(f"{side} rows mix multiple geometry domains")
    return indexed, next(iter(domains), "")


def audit_geometry_pairs(
    source_rows: Sequence[Mapping], target_rows: Sequence[Mapping]
) -> PairAudit:
    """Require explicit one-to-one domain pairs with identical atom mapping."""

    source, source_domain = _index_rows(source_rows, "source")
    target, target_domain = _index_rows(target_rows, "target")
    if source_domain and source_domain == target_domain:
        raise ValueError("LACL source and target must be different geometry domains")
    if not source or not target or set(source) != set(target):
        return PairAudit(
            status="not_eligible",
            pair_ids=(),
            source_domain=source_domain,
            target_domain=target_domain,
            reason="source and target pair identifiers are not exactly matched",
        )
    for pair_id in sorted(source):
        if source[pair_id] != target[pair_id]:
            raise ValueError(
                f"LACL pair {pair_id} lacks an exact atom mapping across domains"
            )
    return PairAudit(
        status="eligible",
        pair_ids=tuple(sorted(source)),
        source_domain=source_domain,
        target_domain=target_domain,
        reason="all pair identifiers, atom ids, and elements match exactly",
    )


@dataclass(frozen=True)
class LACLOutput:
    loss: torch.Tensor
    online_source: torch.Tensor
    online_target: torch.Tensor


class LACLAlignment(nn.Module):
    """Negative-free online/EMA-target alignment used by LACL."""

    def __init__(
        self,
        encoder: nn.Module,
        embedding_dim: int,
        predictor_dim: int = 256,
        ema_decay: float = 0.99,
        total_steps: int = 1,
        input_provenance: Optional[Mapping] = None,
    ) -> None:
        super().__init__()
        if embedding_dim <= 0 or predictor_dim <= 0:
            raise ValueError("LACL embedding and predictor dimensions must be positive")
        self.online_encoder = encoder
        self.target_encoder = copy.deepcopy(encoder)
        for parameter in self.target_encoder.parameters():
            parameter.requires_grad_(False)
        self.online_predictor = nn.Sequential(
            nn.Linear(embedding_dim, predictor_dim),
            BentIdentity(),
            nn.Linear(predictor_dim, embedding_dim),
        )
        for module in self.online_predictor.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.constant_(module.bias, 0.01)
        self.ema = CosineEMA(ema_decay, total_steps)
        self.input_provenance = dict(input_provenance or {})

    def get_extra_state(self) -> dict:
        return {"ema_step": self.ema.step, "ema_decay": self.ema.decay,
                "ema_total_steps": self.ema.total_steps,
                "input_provenance": dict(self.input_provenance)}

    def set_extra_state(self, state: dict) -> None:
        if state["input_provenance"] != self.input_provenance:
            raise ValueError("LACL input provenance changed")
        if state["ema_decay"] != self.ema.decay or state["ema_total_steps"] != self.ema.total_steps:
            raise ValueError("LACL EMA schedule changed")
        step = int(state["ema_step"])
        if not 0 <= step <= self.ema.total_steps + 1:
            raise ValueError("Invalid LACL EMA step")
        self.ema.step = step

    @staticmethod
    def _embedding(output) -> torch.Tensor:
        if isinstance(output, torch.Tensor):
            embedding = output
        elif hasattr(output, "configuration_embedding"):
            embedding = output.configuration_embedding
        else:
            raise TypeError(
                "LACL encoder must return a Tensor or an object with configuration_embedding"
            )
        if embedding.ndim != 2 or not torch.isfinite(embedding).all():
            raise ValueError("LACL encoder returned invalid invariant embeddings")
        return embedding

    @classmethod
    def _encode(cls, encoder: nn.Module, view: tuple) -> torch.Tensor:
        if not isinstance(view, tuple):
            raise TypeError("Each LACL view must be an argument tuple for its encoder")
        return cls._embedding(encoder(*view))

    def forward(
        self, source_view: tuple, target_view: tuple, pair_audit: PairAudit
    ) -> LACLOutput:
        if not pair_audit.eligible:
            raise RuntimeError(
                f"LACL pair data are not eligible: {pair_audit.reason}"
            )
        online_source = self._encode(self.online_encoder, source_view)
        online_target = self._encode(self.online_encoder, target_view)
        source_prediction = self.online_predictor(online_source)
        target_prediction = self.online_predictor(online_target)
        with torch.no_grad():
            target_source = self._encode(self.target_encoder, source_view)
            target_target = self._encode(self.target_encoder, target_view)
        loss = normalized_cross_view_loss(
            source_prediction, target_target.detach()
        ) + normalized_cross_view_loss(target_prediction, target_source.detach())
        return LACLOutput(loss.mean(), online_source, online_target)

    def update_target(self) -> float:
        return self.ema.update_module(self.target_encoder, self.online_encoder)
