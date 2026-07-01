import unittest

import torch

from mace.tools import torch_geometric
from mace.tools.committee_bootstrap import (
    CommitteeBootstrapDataset,
    create_committee_bootstrap_loader,
    get_batch_committee_head_idx,
)


def make_base_dataset(size):
    return [
        torch_geometric.Data(
            x=torch.ones((1, 1)) * index,
            sample_id=torch.tensor(index, dtype=torch.long),
        )
        for index in range(size)
    ]


class CommitteeBootstrapTest(unittest.TestCase):
    def test_dataset_draws_reproducible_samples_per_head(self):
        dataset = CommitteeBootstrapDataset(
            make_base_dataset(4),
            committee_size=3,
            samples_per_head=6,
            seed=11,
        )
        same = CommitteeBootstrapDataset(
            make_base_dataset(4),
            committee_size=3,
            samples_per_head=6,
            seed=11,
        )

        self.assertEqual(len(dataset), 18)
        self.assertEqual(
            dataset.source_indices_by_head,
            same.source_indices_by_head,
        )
        for source_indices in dataset.source_indices_by_head:
            self.assertEqual(len(source_indices), 6)
            self.assertTrue(all(0 <= index < 4 for index in source_indices))


    def test_dataset_accepts_sample_fraction(self):
        dataset = CommitteeBootstrapDataset(
            make_base_dataset(10),
            committee_size=2,
            sample_fraction=0.9,
            seed=3,
        )

        self.assertEqual(dataset.samples_per_head, 9)
        self.assertEqual(len(dataset), 18)
        for source_indices in dataset.source_indices_by_head:
            self.assertEqual(len(source_indices), 9)

    def test_sample_fraction_rounds_up(self):
        dataset = CommitteeBootstrapDataset(
            make_base_dataset(11),
            committee_size=1,
            sample_fraction=0.9,
            seed=3,
        )

        self.assertEqual(dataset.samples_per_head, 10)

    def test_samples_per_head_overrides_sample_fraction(self):
        dataset = CommitteeBootstrapDataset(
            make_base_dataset(10),
            committee_size=1,
            samples_per_head=4,
            sample_fraction=0.9,
            seed=3,
        )

        self.assertEqual(dataset.samples_per_head, 4)

    def test_invalid_sample_fraction_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "sample_fraction"):
            CommitteeBootstrapDataset(
                make_base_dataset(10),
                committee_size=1,
                sample_fraction=0.0,
            )


    def test_partition_strategy_splits_indices_without_overlap(self):
        dataset = CommitteeBootstrapDataset(
            make_base_dataset(10),
            committee_size=3,
            strategy="partition",
            seed=17,
        )

        sizes = [len(indices) for indices in dataset.source_indices_by_head]
        flat_indices = [
            index
            for indices in dataset.source_indices_by_head
            for index in indices
        ]

        self.assertEqual(sorted(sizes), [3, 3, 4])
        self.assertEqual(sorted(flat_indices), list(range(10)))
        self.assertEqual(len(flat_indices), len(set(flat_indices)))
        self.assertEqual(len(dataset), 10)

    def test_partition_strategy_items_keep_assigned_head(self):
        dataset = CommitteeBootstrapDataset(
            make_base_dataset(5),
            committee_size=2,
            strategy="partition",
            seed=19,
        )

        first_head_size = len(dataset.source_indices_by_head[0])
        first_head_item = dataset[0]
        second_head_item = dataset[first_head_size]

        self.assertTrue(torch.equal(first_head_item.committee_head_idx, torch.tensor(0)))
        self.assertTrue(torch.equal(second_head_item.committee_head_idx, torch.tensor(1)))

    def test_partition_loader_keeps_each_batch_on_one_head(self):
        dataset = CommitteeBootstrapDataset(
            make_base_dataset(8),
            committee_size=2,
            strategy="partition",
            seed=23,
        )
        loader = create_committee_bootstrap_loader(
            dataset,
            batch_size=2,
            drop_last=True,
            shuffle_batches=False,
            seed=13,
        )

        batch_heads = []
        for batch in loader:
            batch_heads.append(get_batch_committee_head_idx(batch))
            self.assertEqual(torch.unique(batch.committee_head_idx).numel(), 1)

        self.assertEqual(batch_heads, [0, 0, 1, 1])

    def test_unknown_strategy_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "strategy"):
            CommitteeBootstrapDataset(
                make_base_dataset(4),
                committee_size=2,
                strategy="unknown",
            )

    def test_dataset_item_carries_committee_head_idx(self):
        dataset = CommitteeBootstrapDataset(
            make_base_dataset(2),
            committee_size=2,
            samples_per_head=3,
            seed=5,
        )

        first_head_item = dataset[0]
        second_head_item = dataset[3]

        self.assertTrue(torch.equal(first_head_item.committee_head_idx, torch.tensor(0)))
        self.assertTrue(torch.equal(second_head_item.committee_head_idx, torch.tensor(1)))

    def test_loader_keeps_each_batch_on_one_head(self):
        dataset = CommitteeBootstrapDataset(
            make_base_dataset(4),
            committee_size=3,
            samples_per_head=4,
            seed=7,
        )
        loader = create_committee_bootstrap_loader(
            dataset,
            batch_size=2,
            drop_last=True,
            shuffle_batches=False,
            seed=13,
        )

        batch_heads = []
        for batch in loader:
            batch_heads.append(get_batch_committee_head_idx(batch))
            self.assertEqual(batch.committee_head_idx.numel(), 2)
            self.assertEqual(torch.unique(batch.committee_head_idx).numel(), 1)

        self.assertEqual(batch_heads, [0, 0, 1, 1, 2, 2])


    def test_round_robin_schedule_balances_head_batches(self):
        dataset = CommitteeBootstrapDataset(
            make_base_dataset(6),
            committee_size=3,
            samples_per_head=4,
            seed=7,
        )
        loader = create_committee_bootstrap_loader(
            dataset,
            batch_size=2,
            batch_schedule="round_robin",
            drop_last=True,
            seed=13,
        )

        batch_heads = [get_batch_committee_head_idx(batch) for batch in loader]

        self.assertEqual(batch_heads, [0, 1, 2, 0, 1, 2])

    def test_round_robin_schedule_skips_exhausted_heads(self):
        dataset = CommitteeBootstrapDataset(
            make_base_dataset(8),
            committee_size=3,
            strategy="partition",
            seed=23,
        )
        loader = create_committee_bootstrap_loader(
            dataset,
            batch_size=2,
            batch_schedule="round_robin",
            drop_last=False,
            seed=13,
        )

        batch_heads = [get_batch_committee_head_idx(batch) for batch in loader]

        self.assertEqual(batch_heads, [0, 1, 2, 0, 1])

    def test_unknown_batch_schedule_is_rejected(self):
        dataset = CommitteeBootstrapDataset(
            make_base_dataset(4),
            committee_size=2,
            samples_per_head=2,
            seed=7,
        )

        with self.assertRaisesRegex(ValueError, "batch_schedule"):
            create_committee_bootstrap_loader(
                dataset,
                batch_size=1,
                batch_schedule="unknown",
            )

    def test_mixed_head_batch_is_rejected(self):
        batch = torch_geometric.Batch.from_data_list(
            [
                torch_geometric.Data(
                    x=torch.ones((1, 1)),
                    committee_head_idx=torch.tensor(0),
                ),
                torch_geometric.Data(
                    x=torch.ones((1, 1)),
                    committee_head_idx=torch.tensor(1),
                ),
            ]
        )

        with self.assertRaisesRegex(ValueError, "single committee head"):
            get_batch_committee_head_idx(batch)


if __name__ == "__main__":
    unittest.main()
