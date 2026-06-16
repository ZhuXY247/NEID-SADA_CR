"""参数化原型分类头，挂载到 CLBert 上，取代外部 PrototypeManager（KMeans 质心）。

放置位置：models/parametric_head.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ParametricPrototypeHead(nn.Module):
    """参数化原型分类头。

    引用来源：
      - SimGCD model.py → DINOHead.last_layer
        （weight_norm 线性层作为原型；weight_g 固定为 1 并冻结，forward 时对输入特征
         做 L2 归一化后与原型做内积 = 余弦相似度 logits）。
      - ProtoGCD models/model.py → DINOHead.prototype_layer / forward()
        （额外返回归一化后的原型向量，供 prototype_separation_loss 使用）。

    作用：用一组可学习的原型向量替代 KMeans 质心。每个样本经 softmax 后对所有原型
    都有非零概率与梯度，从根本上取消硬路由与置信度门控（删除 route_unlabeled_targets）。

    设计：原型生活在 projection 特征空间（feat_dim 维），与现有 evaluation / SACR /
    可视化 / extract_unlabeled_features 全部一致，改动面最小。输入 feat 期望为已归一化
    的 projection 特征（CLBert.head 输出已 normalize），内部再次 normalize 为幂等操作。
    """

    def __init__(self, feat_dim, num_classes):
        super().__init__()
        self.feat_dim = feat_dim
        self.num_classes = num_classes
        self.prototype_layer = nn.utils.weight_norm(
            nn.Linear(feat_dim, num_classes, bias=False)
        )
        # 与 SimGCD 一致：模长固定为 1 并冻结，只学习方向（weight_v）。
        self.prototype_layer.weight_g.data.fill_(1)
        self.prototype_layer.weight_g.requires_grad = False

    def forward(self, feat):
        """
        Args:
            feat: [B, feat_dim]，projection 特征（已 L2 归一化）。
        Returns:
            logits:     [B, num_classes]，余弦 logits（softmax 的输入）。
            prototypes: [num_classes, feat_dim]，L2 归一化后的原型向量（供 proto_sep）。
        """
        x = F.normalize(feat, dim=-1, p=2)
        logits = self.prototype_layer(x)
        prototypes = F.normalize(self.prototype_layer.weight_v.clone(), dim=-1, p=2)
        return logits, prototypes

    @torch.no_grad()
    def set_prototype_rows(self, start_idx, vectors):
        """将 vectors（单位向量，[m, feat_dim]）写入原型矩阵的 [start_idx:start_idx+m] 行。

        供 _init_prototypes（known/unknown 原型初始化）与 SACR（写回精炼后的 unknown
        原型）使用。weight_g 固定为 1，写入单位向量后原型方向即为该向量。

        注意：写入会重置该参数对应的 Adam 动量状态语义（覆盖 .data），SACR 仅在 refine
        epoch 触发（数量很少），梯度会在随后几个 step 内重新稳定，可接受。
        """
        m = vectors.size(0)
        target = self.prototype_layer.weight_v.data
        target[start_idx:start_idx + m] = vectors.to(target.device, target.dtype)
