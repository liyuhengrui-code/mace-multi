from math import ceil
from typing import Iterator, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset, Sampler

from mace.tools.torch_geometric.dataloader import Collater


BOOTSTRAP_STRATEGY = "bootstrap"
PARTITION_STRATEGY = "partition"
VALID_STRATEGIES = (BOOTSTRAP_STRATEGY, PARTITION_STRATEGY)
SHUFFLE_BATCH_SCHEDULE = "shuffle"
ROUND_ROBIN_BATCH_SCHEDULE = "round_robin"
VALID_BATCH_SCHEDULES = (SHUFFLE_BATCH_SCHEDULE, ROUND_ROBIN_BATCH_SCHEDULE)


class CommitteeBootstrapDataset(Dataset):
    def __init__(
        self,
        dataset: Sequence,
        committee_size: int,
        samples_per_head: Optional[int] = None,
        sample_fraction: Optional[float] = None,
        strategy: str = BOOTSTRAP_STRATEGY,
        seed: int = 0,
    ) -> None:
        if len(dataset) == 0:
            raise ValueError("dataset must not be empty")
        if committee_size <= 0:
            raise ValueError("committee_size must be positive")
        if strategy not in VALID_STRATEGIES:
            raise ValueError(
                f"strategy must be one of {VALID_STRATEGIES}, got {strategy!r}"
            )

        self.dataset = dataset
        self.committee_size = int(committee_size)
        self.strategy = strategy
        self.seed = int(seed)

        if self.strategy == BOOTSTRAP_STRATEGY:
            if samples_per_head is None:
                samples_per_head = self._resolve_samples_per_head(
                    len(dataset),
                    sample_fraction,
                )
            if samples_per_head <= 0:
                raise ValueError("samples_per_head must be positive")
            self.samples_per_head = int(samples_per_head)
            self.source_indices_by_head = self._draw_bootstrap_indices()
        else:
            if len(dataset) < self.committee_size:
                raise ValueError(
                    "dataset size must be at least committee_size for partition"
                )
            self.samples_per_head = None
            self.source_indices_by_head = self._draw_partition_indices()

        self._head_starts = self._build_head_starts(self.source_indices_by_head)

    @staticmethod
    def _resolve_samples_per_head(
        dataset_size: int,
        sample_fraction: Optional[float],
    ) -> int:
        if sample_fraction is None:
            return dataset_size
        if sample_fraction <= 0 or sample_fraction > 1:
            raise ValueError("sample_fraction must be in the interval (0, 1]")
        return int(ceil(dataset_size * sample_fraction))

    @staticmethod
    def _build_head_starts(source_indices_by_head: Tuple[Tuple[int, ...], ...]) -> tuple:
        starts = []
        current = 0
        for indices in source_indices_by_head:
            starts.append(current)
            current += len(indices)
        return tuple(starts)

    def _draw_bootstrap_indices(self) -> tuple:
        generator = torch.Generator()
        generator.manual_seed(self.seed)
        source_indices = []
        for _ in range(self.committee_size):
            draws = torch.randint(
                low=0,
                high=len(self.dataset),
                size=(self.samples_per_head,),
                generator=generator,
            )
            source_indices.append(tuple(int(index) for index in draws.tolist()))
        return tuple(source_indices)

    def _draw_partition_indices(self) -> tuple:
        generator = torch.Generator()
        generator.manual_seed(self.seed)
        shuffled_indices = torch.randperm(len(self.dataset), generator=generator).tolist()
        base_size = len(self.dataset) // self.committee_size
        remainder = len(self.dataset) % self.committee_size

        source_indices = []
        offset = 0
        for head_idx in range(self.committee_size):
            head_size = base_size + int(head_idx < remainder)
            head_indices = shuffled_indices[offset : offset + head_size]
            source_indices.append(tuple(int(index) for index in head_indices))
            offset += head_size
        return tuple(source_indices)

    def __len__(self) -> int:
        """Return the number of routed sample entries, not the number of batches."""
        return sum(len(indices) for indices in self.source_indices_by_head)

    def head_start(self, head_idx: int) -> int:
        return self._head_starts[head_idx]

    def num_samples_for_head(self, head_idx: int) -> int:
        return len(self.source_indices_by_head[head_idx])

    def head_and_sample_offset(self, index: int) -> tuple:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError("committee bootstrap index out of range")

        for head_idx in range(self.committee_size):
            head_start = self.head_start(head_idx)
            head_end = head_start + self.num_samples_for_head(head_idx)
            if index < head_end:
                return head_idx, index - head_start
        raise IndexError("committee bootstrap index out of range")

    def source_index(self, index: int) -> int:
        head_idx, sample_offset = self.head_and_sample_offset(index)
        return self.source_indices_by_head[head_idx][sample_offset]

    def __getitem__(self, index: int):
        head_idx, _ = self.head_and_sample_offset(index)
        source_index = self.source_index(index)
        data = self.dataset[source_index].clone()
        data.committee_head_idx = torch.tensor(head_idx, dtype=torch.long)
        return data


class CommitteeBootstrapBatchSampler(Sampler[List[int]]):
    def __init__(
        self,
        dataset: CommitteeBootstrapDataset,
        batch_size: int,
        drop_last: bool = True,
        shuffle_batches: bool = True,
        batch_schedule: str = SHUFFLE_BATCH_SCHEDULE,
        seed: int = 0,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if batch_schedule not in VALID_BATCH_SCHEDULES:
            raise ValueError(
                "batch_schedule must be one of "
                f"{VALID_BATCH_SCHEDULES}, got {batch_schedule!r}"
            )
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.drop_last = bool(drop_last)
        self.shuffle_batches = bool(shuffle_batches)
        self.batch_schedule = batch_schedule
        self.seed = int(seed)
        self.epoch = 0

    def _batches_by_head(self, generator: torch.Generator) -> List[List[List[int]]]:
        batches_by_head = []
        for head_idx in range(self.dataset.committee_size):
            head_batches = []
            head_size = self.dataset.num_samples_for_head(head_idx)
            head_start = self.dataset.head_start(head_idx)
            order = torch.randperm(head_size, generator=generator).tolist()
            for start in range(0, head_size, self.batch_size):
                offsets = order[start : start + self.batch_size]
                if len(offsets) < self.batch_size and self.drop_last:
                    continue
                head_batches.append([head_start + int(offset) for offset in offsets])
            batches_by_head.append(head_batches)
        return batches_by_head

    def _scheduled_batches(
        self,
        batches_by_head: List[List[List[int]]],
        generator: torch.Generator,
    ) -> List[List[int]]:
        if self.batch_schedule == ROUND_ROBIN_BATCH_SCHEDULE:
            batches = []
            max_batches = max((len(batches) for batches in batches_by_head), default=0)
            for batch_idx in range(max_batches):
                for head_batches in batches_by_head:
                    if batch_idx < len(head_batches):
                        batches.append(head_batches[batch_idx])
            return batches

        batches = [batch for head_batches in batches_by_head for batch in head_batches]
        if self.shuffle_batches and len(batches) > 1:
            order = torch.randperm(len(batches), generator=generator).tolist()
            batches = [batches[index] for index in order]
        return batches

    def __iter__(self) -> Iterator[List[int]]:
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        self.epoch += 1

        batches_by_head = self._batches_by_head(generator)
        yield from self._scheduled_batches(batches_by_head, generator)

    def __len__(self) -> int:
        """Return the number of batches yielded by this sampler."""
        total_batches = 0
        for head_idx in range(self.dataset.committee_size):
            head_size = self.dataset.num_samples_for_head(head_idx)
            if self.drop_last:
                total_batches += head_size // self.batch_size
            else:
                total_batches += ceil(head_size / self.batch_size)
        return total_batches


def create_committee_bootstrap_loader(
    dataset: CommitteeBootstrapDataset,
    batch_size: int,
    drop_last: bool = True,
    shuffle_batches: bool = True,
    batch_schedule: str = SHUFFLE_BATCH_SCHEDULE,
    seed: int = 0,
    **kwargs,
) -> torch.utils.data.DataLoader:
    batch_sampler = CommitteeBootstrapBatchSampler(
        dataset=dataset,
        batch_size=batch_size,
        drop_last=drop_last,
        shuffle_batches=shuffle_batches,
        batch_schedule=batch_schedule,
        seed=seed,
    )
    return torch.utils.data.DataLoader(
        dataset=dataset,
        batch_sampler=batch_sampler,
        collate_fn=Collater(follow_batch=[None], exclude_keys=[None]),
        **kwargs,
    )


def get_batch_committee_head_idx(batch) -> Optional[int]:
    head_idx = getattr(batch, "committee_head_idx", None)
    if head_idx is None:
        return None
    if not torch.is_tensor(head_idx):
        head_idx = torch.as_tensor(head_idx, dtype=torch.long)
    if head_idx.numel() == 0:
        raise ValueError("committee batch must contain a single committee head")

    unique_head_idx = torch.unique(head_idx.detach().cpu())
    if unique_head_idx.numel() != 1:
        raise ValueError("committee batch must contain a single committee head")
    return int(unique_head_idx.item())
