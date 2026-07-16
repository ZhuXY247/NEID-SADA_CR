"""CLBert 使用的单一聚类中心头。"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CentroidHead(nn.Module):
    """在 projection 空间保存并使用唯一一套非梯度聚类中心。"""

    def __init__(self, feat_dim, num_classes):
        super().__init__()
        self.feat_dim = feat_dim
        self.num_classes = num_classes
        initial_centroids = F.normalize(torch.randn(num_classes, feat_dim), dim=1)
        self.register_buffer("centroids", initial_centroids)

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
