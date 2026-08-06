"""Stage-3 samplers with deterministic unlabeled coverage."""

import math

import numpy as np
import torch
from torch.utils.data import Sampler


class TwoStreamBatchSampler(Sampler):
    """Visit every unlabeled sample and add a balanced labeled quota.

    The unlabeled stream is shuffled without replacement and sharded by rank.
    In DDP, only the minimal tail needed to give every rank the same number of
    optimizer steps is repeated (the same contract as DistributedSampler).
    Labeled examples are deliberately sampled with replacement because their
    pool is small; classes are cycled uniformly inside every epoch.
    """

    def __init__(
        self,
        labels,
        batch_size,
        labeled_batch_size,
        seed=0,
        rank=0,
        world_size=1,
    ):
        labels = torch.as_tensor(labels, dtype=torch.long).cpu()
        self.unlabeled_indices = torch.nonzero(labels < 0, as_tuple=False).squeeze(1)
        self.labeled_by_class = {
            int(label): torch.nonzero(labels == label, as_tuple=False).squeeze(1)
            for label in torch.unique(labels[labels >= 0]).tolist()
        }
        self.batch_size = int(batch_size)
        self.labeled_batch_size = int(labeled_batch_size)
        self.unlabeled_batch_size = self.batch_size - self.labeled_batch_size
        self.seed = int(seed)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.epoch = 0

        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if not 0 <= self.labeled_batch_size < self.batch_size:
            raise ValueError("labeled_batch_size must be in [0, batch_size).")
        if self.unlabeled_indices.numel() == 0:
            raise ValueError("TwoStreamBatchSampler requires unlabeled samples.")
        if self.labeled_batch_size > 0 and not self.labeled_by_class:
            raise ValueError("A positive labeled quota requires labeled samples.")
        if self.world_size <= 0 or not 0 <= self.rank < self.world_size:
            raise ValueError("Invalid distributed rank/world_size.")

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def _rank_unlabeled_count(self):
        total = int(self.unlabeled_indices.numel())
        return math.ceil(total / self.world_size)

    def __len__(self):
        return math.ceil(self._rank_unlabeled_count() / self.unlabeled_batch_size)

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch * 1009)
        order = torch.randperm(self.unlabeled_indices.numel(), generator=generator)
        ordered = self.unlabeled_indices[order]
        rank_count = self._rank_unlabeled_count()
        padded_count = rank_count * self.world_size
        if padded_count > ordered.numel():
            padding = ordered[: padded_count - ordered.numel()]
            ordered = torch.cat([ordered, padding], dim=0)
        unlabeled = ordered[self.rank:padded_count:self.world_size].tolist()

        rng = np.random.default_rng(self.seed + self.epoch * 1009 + self.rank)
        classes = sorted(self.labeled_by_class)
        class_orders = {}
        class_offsets = {}
        for label, indices in self.labeled_by_class.items():
            values = indices.tolist()
            rng.shuffle(values)
            class_orders[label] = values
            class_offsets[label] = 0

        def next_labeled(label):
            values = class_orders[label]
            offset = class_offsets[label]
            if offset >= len(values):
                rng.shuffle(values)
                offset = 0
            class_offsets[label] = offset + 1
            return values[offset]

        class_cursor = self.epoch % max(len(classes), 1)
        for start in range(0, len(unlabeled), self.unlabeled_batch_size):
            batch = unlabeled[start : start + self.unlabeled_batch_size]
            for _ in range(self.labeled_batch_size):
                label = classes[class_cursor % len(classes)]
                class_cursor += 1
                batch.append(next_labeled(label))
            rng.shuffle(batch)
            yield batch
