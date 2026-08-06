"""CLBert 使用的单一聚类中心头。"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.prototype_grouping import (
    aggregate_group_probabilities,
    canonicalize_group_ids,
)


class CentroidHead(nn.Module):
    """在 projection 空间保存并使用唯一一套非梯度聚类中心。"""

    def __init__(self, feat_dim, num_classes, n_known=0):
        super().__init__()
        self.feat_dim = feat_dim
        self.num_classes = num_classes
        self.n_known = int(n_known)
        if not 0 <= self.n_known <= int(num_classes):
            raise ValueError("n_known must be within the centroid table.")
        initial_centroids = F.normalize(torch.randn(num_classes, feat_dim), dim=1)
        self.register_buffer("centroids", initial_centroids)
        self.register_buffer(
            "unknown_group_ids",
            torch.arange(int(num_classes) - self.n_known, dtype=torch.long),
        )

    def forward(self, feat):
        """返回样本与当前中心的余弦 logits，以及归一化中心。"""
        x = F.normalize(feat, dim=1)
        centroids = self.get_centroids()
        logits = torch.matmul(x, centroids.T)
        return logits, centroids

    @staticmethod
    def _normalize_valid_centroids(vectors):
        if not torch.isfinite(vectors).all():
            raise ValueError("Centroids contain NaN or Inf values.")
        if (vectors.norm(dim=1) <= 1e-8).any():
            raise ValueError("Centroids must have non-zero directions.")
        return F.normalize(vectors, dim=1)

    @torch.no_grad()
    def set_centroids(self, vectors):
        """一次性覆盖全部中心。"""
        if tuple(vectors.shape) != tuple(self.centroids.shape):
            raise ValueError(
                f"Expected centroids with shape {tuple(self.centroids.shape)}, "
                f"got {tuple(vectors.shape)}."
            )
        vectors = vectors.to(self.centroids.device, self.centroids.dtype)
        self.centroids.copy_(self._normalize_valid_centroids(vectors))

    @torch.no_grad()
    def set_centroid_rows(self, start_idx, vectors):
        """覆盖从 ``start_idx`` 开始的连续中心行。"""
        end_idx = start_idx + vectors.size(0)
        if vectors.dim() != 2 or vectors.size(1) != self.feat_dim:
            raise ValueError(f"Expected centroid rows with shape [N, {self.feat_dim}].")
        if start_idx < 0 or end_idx > self.num_classes:
            raise IndexError("Centroid row range is out of bounds.")
        vectors = vectors.to(self.centroids.device, self.centroids.dtype)
        self.centroids[start_idx:end_idx].copy_(self._normalize_valid_centroids(vectors))

    def get_centroids(self):
        """返回归一化后的当前中心。"""
        return F.normalize(self.centroids, dim=1)

    @torch.no_grad()
    def resize_unknown_capacity(self, num_unknown):
        """Resize the non-parametric unknown table before parallel wrapping.

        Stage-3 estimate mode resolves the reliable micro-centroid capacity
        from the initialization features.  The centroid table contains only
        buffers, so it can be resized safely before DDP/DataParallel owns the
        module.  Known rows are preserved; unknown rows are initialized by the
        caller immediately afterwards through ``set_centroids``.
        """
        num_unknown = int(num_unknown)
        if num_unknown <= 0:
            raise ValueError("Unknown centroid capacity must be positive.")
        num_classes = self.n_known + num_unknown
        device = self.centroids.device
        dtype = self.centroids.dtype
        known = self.centroids[: self.n_known].detach().clone()
        unknown = F.normalize(
            torch.randn(num_unknown, self.feat_dim, device=device, dtype=dtype),
            dim=1,
        )
        self.centroids = torch.cat([known, unknown], dim=0)
        self.unknown_group_ids = torch.arange(
            num_unknown, dtype=torch.long, device=device
        )
        self.num_classes = num_classes

    @property
    def num_unknown_groups(self):
        if self.unknown_group_ids.numel() == 0:
            return 0
        return int(self.unknown_group_ids.max().item()) + 1

    @property
    def num_output_groups(self):
        return self.n_known + self.num_unknown_groups

    @torch.no_grad()
    def set_unknown_group_ids(self, group_ids):
        """Replace only the logical unknown partition, never centroid vectors."""
        if self.unknown_group_ids.numel() == 0:
            if torch.as_tensor(group_ids).numel() != 0:
                raise ValueError("This centroid table has no unknown rows.")
            return
        group_ids = canonicalize_group_ids(group_ids)
        if group_ids.shape != self.unknown_group_ids.shape:
            raise ValueError(
                "unknown_group_ids must contain one id per unknown centroid."
            )
        self.unknown_group_ids.copy_(group_ids.to(self.unknown_group_ids.device))

    def get_unknown_group_ids(self):
        return self.unknown_group_ids.clone()

    def group_probabilities(self, prototype_probabilities):
        """Aggregate micro-centroid probabilities into semantic output groups."""
        if self.unknown_group_ids.numel() == 0:
            return prototype_probabilities
        return aggregate_group_probabilities(
            prototype_probabilities,
            self.unknown_group_ids,
            self.n_known,
        )
