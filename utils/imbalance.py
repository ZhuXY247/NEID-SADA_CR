"""长尾自适应处理器：操作A（批级补采样）+ 操作B（损失级加权）+ 自适应 me_max 目标。

设计动机：
  软分配(softmax)虽让所有原型都有非零梯度，但少数类原型的 softmax 概率仍偏小
  （在 44:1 不平衡下梯度量级可相差 ~500 倍），不足以自动均衡。因此需要：
    - 目标层：自适应 me_max 目标（把均匀先验换成反映真实分布的目标）；
    - 梯度层：操作B 逐样本反频率加权；
    - 数据层：操作A 对少数原型样本过采样。

  本组件不引用 SimGCD/ProtoGCD（二者均假设类均衡、用均匀先验），是针对本任务
  长尾背景的原创补充，与参数化原型框架配合使用。

三阶段调度（epoch 维度）：
  stage 1 (epoch < stage1_epochs)                 : 仅建立基础结构，均匀 me_max，不补采不加权
  stage 2 (stage1 <= epoch < stage1+stage2)       : 启动操作A（补采，可选），仍用均匀 me_max
  stage 3 (epoch >= stage1+stage2)                : 启动操作B（加权）+ 自适应 me_max 目标
"""

import torch
import torch.nn.functional as F


class AdaptiveImbalanceHandler:
    """三阶段长尾自适应处理器。"""

    def __init__(self, num_classes, num_known_classes,
                 stage1_epochs=8, stage2_epochs=6,
                 alpha_reweight=0.4, min_count_ratio=0.5, target_smooth=0.3):
        self.num_classes = num_classes
        self.num_known = num_known_classes
        self.stage1_epochs = int(stage1_epochs)
        self.stage2_epochs = int(stage2_epochs)
        self.alpha_reweight = float(alpha_reweight)
        self.min_count_ratio = float(min_count_ratio)
        self.target_smooth = float(target_smooth)

        # 历史 batch 平均分配分布（归一化的 [K] 向量，CPU），用于自适应目标。
        self.assign_history = []
        # 当前识别出的少数原型 id 集合（供操作A使用）。
        self.minority = set()

    def stage(self, epoch):
        """返回当前 epoch 所处阶段（1/2/3）。"""
        if epoch < self.stage1_epochs:
            return 1
        if epoch < self.stage1_epochs + self.stage2_epochs:
            return 2
        return 3

    def target_distribution(self, epoch):
        """计算 me_max 的目标分布。

        stage 1-2：均匀分布（最大熵，强防塌缩）。
        stage 3  ：近期分配分布与均匀分布的平滑混合（支持长尾，又防止某类被忽视）。
        """
        uniform = torch.ones(self.num_classes) / self.num_classes
        if self.stage(epoch) < 3 or len(self.assign_history) == 0:
            return uniform
        recent = torch.stack(self.assign_history[-5:], dim=0).mean(dim=0)
        recent = recent / recent.sum().clamp_min(1e-8)
        target = (1.0 - self.target_smooth) * recent + self.target_smooth * uniform
        return target / target.sum().clamp_min(1e-8)

    def update_counts(self, counts):
        """用（已跨卡聚合的）每原型软分配计数更新历史与少数原型集合。

        Args:
            counts: [K] 张量，batch/epoch 内每个原型的 soft-assignment 计数之和。
        """
        counts = counts.detach().float().cpu()
        norm = counts / counts.sum().clamp_min(1e-8)
        self.assign_history.append(norm)
        median = norm.median()
        mask = norm < self.min_count_ratio * median
        self.minority = set(mask.nonzero(as_tuple=True)[0].tolist())

    def sample_weights(self, logits, epoch, temperature=0.1):
        """操作B：基于当前 batch 软分配频率给每个样本一个反频率权重 (n_max/n_k)^alpha。

        仅在 stage 3 生效；权重归一到均值 1，保证蒸馏损失整体尺度稳定。

        Args:
            logits: [B, K] 当前 batch 的参数化 logits（应已 detach）。
        Returns:
            [B] 逐样本权重。
        """
        if self.stage(epoch) < 3:
            return torch.ones(logits.size(0), device=logits.device)
        with torch.no_grad():
            soft = F.softmax(logits / temperature, dim=1)
            counts = soft.sum(dim=0).clamp_min(1.0)          # [K]
            hard = soft.argmax(dim=1)                        # [B]
            n_max = counts.max()
            w_per_class = (n_max / counts) ** self.alpha_reweight
            w = w_per_class[hard]
            w = w / w.mean().clamp_min(1e-6)                 # 归一到均值 1
        return w
