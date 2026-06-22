"""参数化原型框架的损失函数集合。

本文件实现“用参数化原型 + softmax 软分配替代 KMeans 硬路由”所需的全部损失。
所有样本经 softmax 后对所有原型都有非零概率与梯度，从根本上取消硬路由与置信度门控。

引用来源（每个函数 docstring 进一步标注具体出处）：
  - SimGCD:   https://github.com/CVMI-Lab/SimGCD        （train.py / model.py）
  - ProtoGCD: https://github.com/mashijie1028/ProtoGCD   （train.py / models/loss.py）
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DistillLoss(nn.Module):
    """双视图自蒸馏损失（无标签样本的聚类信号）。

    引用：SimGCD `model.py` 的 `DistillLoss` 类。
      作用：把 teacher 视图经低温 softmax sharpen 后的预测作为软标签，
            用交叉熵监督 student 视图的 logits。这是参数化分类头学习
            unknown 簇结构的核心，替代原框架基于路由的伪标签监督。

    SADA 适配说明：
      SimGCD 的两个视图是同一图片的两次随机增强，做对称交叉蒸馏；
      这里两个视图是 SADA 的“遮蔽视图(view_one)”与“干净视图(view_two)”。
      默认仍按 SimGCD 做双向交叉蒸馏（数值更稳定，强制两视图预测一致），
      并暴露 return_per_sample 以支持长尾的逐样本加权（操作B）。
    """

    def __init__(self, warmup_teacher_temp_epochs, nepochs, ncrops=2,
                 warmup_teacher_temp=0.07, teacher_temp=0.04, student_temp=0.1):
        super().__init__()
        self.student_temp = student_temp
        self.ncrops = ncrops
        # teacher 温度调度：引用 SimGCD DistillLoss.__init__ 的 teacher_temp_schedule，
        # 前 warmup_teacher_temp_epochs 个 epoch 线性从 warmup_teacher_temp 退到 teacher_temp。
        warmup_teacher_temp_epochs = max(1, min(warmup_teacher_temp_epochs, nepochs))
        self.teacher_temp_schedule = np.concatenate((
            np.linspace(warmup_teacher_temp, teacher_temp, warmup_teacher_temp_epochs),
            np.ones(max(nepochs - warmup_teacher_temp_epochs, 1)) * teacher_temp,
        ))

    def forward(self, logits_view_one, logits_view_two, epoch, return_per_sample=False):
        """
        Args:
            logits_view_one: 视图一（SADA: 遮蔽视图）参数化 logits [B, K]。
            logits_view_two: 视图二（SADA: 干净视图）参数化 logits [B, K]。
            epoch:           当前 epoch，用于查 teacher 温度。
            return_per_sample: True 时额外返回逐样本损失 [B]（供操作B加权）。
        Returns:
            标量损失；若 return_per_sample 则返回逐样本损失 [B]。
        """
        temp = self.teacher_temp_schedule[min(int(epoch), len(self.teacher_temp_schedule) - 1)]

        s_one = logits_view_one / self.student_temp
        s_two = logits_view_two / self.student_temp
        # teacher 端 detach + sharpen（引用 SimGCD DistillLoss.forward 的 teacher 处理）
        t_one = F.softmax(logits_view_one / temp, dim=-1).detach()
        t_two = F.softmax(logits_view_two / temp, dim=-1).detach()

        # 双向交叉蒸馏：teacher_one 监督 student_two，teacher_two 监督 student_one。
        loss_12 = torch.sum(-t_one * F.log_softmax(s_two, dim=-1), dim=-1)  # [B]
        loss_21 = torch.sum(-t_two * F.log_softmax(s_one, dim=-1), dim=-1)  # [B]
        per_sample = 0.5 * (loss_12 + loss_21)

        if return_per_sample:
            return per_sample
        return per_sample.mean()


def entropy_regularization_loss(logits, temperature=0.1):
    """边际熵最大化正则（防类别塌缩，均匀先验）。

    引用：SimGCD `train.py` 中的 me_max_loss / ProtoGCD `models/loss.py`
          的 `entropy_regularization_loss`。
      作用：最大化 batch 平均预测分布的熵 = 推向均匀先验，防止所有无标签
            样本塌缩进少数几个原型（即原框架日志里 unknown 簇 hist=[31334,26]
            那种单簇塌缩）。
    """
    probs = F.softmax(logits / temperature, dim=1)
    avg_probs = probs.mean(dim=0)
    # 完全沿用 SimGCD 写法：log(K) - H(avg_probs)，最小化它等价于最大化熵。
    loss = -torch.sum(torch.log(avg_probs ** (-avg_probs))) + math.log(float(len(avg_probs)))
    return loss


def entropy_regularization_loss_with_target(logits, target_dist, temperature=0.1):
    """自适应目标版边际正则（长尾适配——本项目针对 TalkMoves 44:1 的原创改进）。

    背景：SimGCD/ProtoGCD 的 me_max 目标恒为均匀分布，与 TalkMoves 天然长尾对抗
          （KL(true||uniform) 不为零，会把原型强行推向均匀位置）。
    改进：把目标从 uniform 换成 target_dist（训练后期切换为反映真实/补采后分布），
          用 KL(target || avg_probs) 替代“最大熵”。等价于“稳定在目标分布附近、
          但仍防止任何原型被完全忽视”，既防塌缩又不抹平长尾结构。
    与 SimGCD 的关系：当 target_dist=uniform 时，本损失的极小点与 me_max 一致。
    """
    probs = F.softmax(logits / temperature, dim=1)
    avg_probs = probs.mean(dim=0)
    target = target_dist.to(avg_probs.device).clamp_min(1e-8)
    kl = torch.sum(target * (torch.log(target) - torch.log(avg_probs + 1e-8)))
    return kl


def prototype_separation_loss(prototypes, n_known, temperature=0.1, base_temperature=0.1):
    """原型分离损失（known anchor + unknown active）。

    只把 unknown 原型作为主动优化对象：
      - unknown-unknown：互相推开；
      - unknown-known：unknown 远离 known，但 known 作为 detach anchor，不被该损失拉动；
      - known-known：完全不约束。

    这样可以防止 unknown 原型被 known 方向吸收，同时避免分离损失破坏已知类监督
    已经学到的 known 原型边界。
    """
    num_classes = prototypes.size(0)
    n_known = int(max(0, min(int(n_known), num_classes)))
    n_unknown = num_classes - n_known
    if n_unknown <= 0:
        return prototypes.sum() * 0.0

    prototypes = F.normalize(prototypes, dim=1)
    known_anchor = prototypes[:n_known].detach()
    unknown = prototypes[n_known:]

    # 列向量中 known 不回传梯度，unknown 保持可学习；行只取 unknown。
    column_prototypes = torch.cat([known_anchor, unknown], dim=0)
    logits = torch.matmul(unknown, column_prototypes.T) / temperature

    mask = torch.ones(n_unknown, num_classes, dtype=torch.bool, device=prototypes.device)
    row_ids = torch.arange(n_unknown, device=prototypes.device)
    mask[row_ids, n_known + row_ids] = False

    masked_logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
    denom = mask.sum(dim=1).float().clamp_min(1.0)
    mean_prob_neg = torch.logsumexp(masked_logits, dim=1) - torch.log(denom)
    mean_prob_neg = mean_prob_neg[torch.isfinite(mean_prob_neg)]
    if mean_prob_neg.numel() == 0:
        return prototypes.sum() * 0.0
    return (temperature / base_temperature) * mean_prob_neg.mean()
