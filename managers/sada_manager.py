import json
import math
import os
import time
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import umap
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm, trange
from transformers import AdamW, AutoTokenizer, get_linear_schedule_with_warmup
from threadpoolctl import threadpool_limits
from models import CLBert
from utils.build_ml import build_batch_whole_word_token_spans
from utils.cluster_refinement import ClusterRefiner
from utils.imbalance import AdaptiveImbalanceHandler
from utils.output_paths import OutputPaths
from utils.parallel import (
    DistributedWeightedSampler,
    barrier,
    gather_features_labels,
    gather_tensor,
    get_model_backbone,
    is_main_process,
    rank0_broadcast_object,
    unwrap_parallel_model,
    wrap_model,
)
from utils.parametric_losses import (
    DistillLoss,
    entropy_regularization_loss,
    entropy_regularization_loss_with_target,
    prototype_separation_loss,
)
from utils.tools import clustering_score, hungray_aligment, set_seed, view_generator

os.environ["TOKENIZERS_PARALLELISM"] = "false"


class SADAModelManager:
    """管理双视图对比学习、参数化原型聚类、评估与结果保存。

    本版本将阶段三从「KMeans 质心 + 硬路由 + 伪标签监督」迁移到「参数化原型 + 软分配」：
      - 原型 = CLBert.prototype_head 中 weight_norm 线性层的权重，随 backward 自动更新
        （引用 SimGCD model.py DINOHead.last_layer / ProtoGCD models/model.py prototype_layer）；
      - 每个样本经 softmax 对所有原型都有非零梯度，删除原 route_unlabeled_targets 的双门控；
      - 新增 distill / me_max / prototype_separation 三项聚类损失；
      - 长尾由 AdaptiveImbalanceHandler（操作A/B + 自适应 me_max 目标）处理；
      - SACR（LLM 簇细化）保留为 refine_mode 消融，仅在 refine epoch 写回 unknown 原型，
        不再每轮 KMeans 覆盖。
    """

    def __init__(self, args, data, pretrained_model=None, student_model=None):
        """初始化阶段三训练所需模型、增强器与状态。"""
        set_seed(args.seed)
        if getattr(args, "distributed", False):
            self.device = args.device
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.num_labels = data.num_labels
        self.model = CLBert(
            args.bert_model,
            device=self.device,
            num_labels=self.num_labels,
            feat_dim=args.feat_dim,
        )
        self.model = self.model.to(self.device)
        self.model = wrap_model(self.model, self.device, distributed=getattr(args, "distributed", False))

        if not args.disable_pretrain:
            self.pretrained_model = pretrained_model
            self.load_pretrained_model()

        self.num_train_optimization_steps = int(
            len(data.train_semi_dataset) / args.train_batch_size
        ) * args.num_train_epochs
        self.student_model = student_model
        self.optimizer, self.scheduler = self.get_optimizer(args)
        self.tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
        self.mask_token_id = self.tokenizer.mask_token_id
        self.bracket_left_id = self.tokenizer.convert_tokens_to_ids("[")
        self.bracket_right_id = self.tokenizer.convert_tokens_to_ids("]")
        self.generator = view_generator(self.tokenizer, args.rtr_prob, args.seed)
        self.output_paths = OutputPaths(args)
        # 传递已知类别标签列表给 ClusterRefiner，用于构建 LLM 提示词
        # epoch 会在 refresh_unknown_structure 时更新
        self.cluster_refiner = ClusterRefiner(args, known_label_list=data.known_label_list, epoch=-1)
        self.latest_cluster_packets = []
        self.train_dataloader = self.build_train_dataloader(args, data)

        # 长尾自适应处理器，在 train() 中初始化（需要 epoch 调度信息）
        self.imbalance = None

        # 追踪训练过程中的最佳评估结果
        self.best_eval_results = None
        # evaluation() 会在运行中更新该字段；先初始化避免首轮访问时报 AttributeError
        self.test_results = None

    def build_train_dataloader(self, args, data):
        """构建兼顾已标注与未标注样本的训练加载器。"""
        all_labels = data.train_semi_dataset.tensors[3].numpy()
        labeled_mask = all_labels != -1
        unlabeled_mask = all_labels == -1
        n_labeled = labeled_mask.sum()

        if n_labeled == 0:
            return data.train_semi_train_dataloader

        known_labels = all_labels[labeled_mask]
        class_counts = np.bincount(known_labels, minlength=data.n_known_cls) + 1e-6
        class_weights = n_labeled / (len(class_counts) * class_counts)
        weights = np.zeros_like(all_labels, dtype=np.float32)
        weights[labeled_mask] = class_weights[all_labels[labeled_mask]]
        weights[unlabeled_mask] = 1.0
        weights_tensor = torch.FloatTensor(weights)

        if getattr(args, "distributed", False):
            sampler = DistributedWeightedSampler(weights_tensor, replacement=True, seed=args.seed)
        else:
            sampler = WeightedRandomSampler(weights_tensor.tolist(), num_samples=len(weights), replacement=True)

        return DataLoader(
            data.train_semi_dataset,
            batch_size=args.train_batch_size,
            sampler=sampler,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
        )

    def get_global_features_labels(self, dataloader, model, args):
        """获取全局特征与标签（所有 rank 均参与，结果各自一致）。

        分布式模式下 get_features_labels 内部已调用 gather_features_labels，
        每个 rank 执行后本地即持有全量数据，无需额外 broadcast。
        """
        features, labels = self.get_features_labels(dataloader, model, args)
        return features, labels

    # ------------------------------------------------------------------ #
    # 视图构建（SADA 核心，保持原实现不变）
    # ------------------------------------------------------------------ #
    def build_input_view(self, args, batch, epoch, visualize=False):
        """根据配置生成单个训练视图。"""
        input_ids, attention_mask, token_type_ids, _, special_tokens_mask = batch[:5]

        # 两套 tensor：
        #   aug_*  — 仅用于 no_grad 的 teacher/student 推理，detach+clone 完全隔离 autograd
        #   view_* — 用于返回给 grad-enabled 的 self.model(view) forward
        # 注意：torch.no_grad() 不隔离 version counter，若两个阶段共享同一 tensor 对象
        # 则 teacher/student 内部的 inplace 操作（如 HF 内部的 position_ids 等）会导致
        # backward 时出现 "modified by an inplace operation" 错误。
        aug_input_ids        = input_ids.detach().clone()
        aug_attention_mask   = attention_mask.detach().clone()
        aug_token_type_ids   = token_type_ids.detach().clone()
        aug_special_tokens_mask = special_tokens_mask.detach().clone()

        view_input_ids       = input_ids.clone()
        view_attention_mask  = attention_mask.clone()
        view_token_type_ids  = token_type_ids.clone()

        if args.view_strategy == "rtr":
            return {
                "input_ids": self.generator.random_token_replace(aug_input_ids.cpu()).to(self.device),
                "attention_mask": view_attention_mask,
                "token_type_ids": view_token_type_ids,
            }

        if args.view_strategy == "shuffle":
            return {
                "input_ids": self.generator.shuffle_tokens(aug_input_ids.cpu()).to(self.device),
                "attention_mask": view_attention_mask,
                "token_type_ids": view_token_type_ids,
            }

        if args.view_strategy == "none":
            return {
                "input_ids": view_input_ids,
                "attention_mask": view_attention_mask,
                "token_type_ids": view_token_type_ids,
            }

        if args.view_strategy != "SADA":
            raise NotImplementedError(f"View strategy {args.view_strategy} not implemented!")

        if not self.student_model:
            raise ValueError("Student model not found!")
        if self.mask_token_id is None:
            raise ValueError("Tokenizer does not define a [MASK] token for whole-word masking.")

        student_model = self.student_model
        # aug_* 系列完全 detach，确保 teacher/student 推理不会污染 view_* 系列的 autograd graph
        word_spans = build_batch_whole_word_token_spans(
            aug_input_ids.cpu(),
            aug_special_tokens_mask.cpu(),
            self.tokenizer,
        )
        with torch.no_grad():
            backbone = get_model_backbone(self.model)
            teacher_outputs = backbone(
                input_ids=aug_input_ids,
                attention_mask=aug_attention_mask,
                output_hidden_states=True,
            )
            teacher_hidden = teacher_outputs.hidden_states[-1].detach()
            word_probs, word_valid_mask, _ = student_model(
                teacher_hidden,
                attention_mask=aug_attention_mask,
                special_tokens_mask=aug_special_tokens_mask,
                temperature=0.1,
                noise_ratio=args.noise_ratio,
                word_spans=word_spans,
                return_word_probs=True,
                apply_inference_gate=True,
            )
            word_probs = word_probs.squeeze(-1) * word_valid_mask.squeeze(-1)
            unique_vals = word_probs.unique()
            is_binary = torch.all((unique_vals >= 0) & (unique_vals <= 1)) and unique_vals.numel() <= 2
            if is_binary:
                sampled_word_mask = (word_probs > 0.5).long()
            else:
                sampled_word_mask = torch.bernoulli(word_probs).long()

        # 在 view_input_ids（training forward 专用 clone）上做 masking，不触碰 aug_* 系列
        masked_input_ids = view_input_ids
        for batch_idx, spans in enumerate(word_spans):
            for word_idx, span in enumerate(spans):
                if word_idx >= sampled_word_mask.size(1):
                    continue
                if sampled_word_mask[batch_idx, word_idx].item() == 0:
                    continue
                masked_input_ids[batch_idx, span] = self.mask_token_id

        if visualize:
            print(f"\n[Student Augmentation Visualization - Epoch {epoch + 1}]")
            input_id_sample = aug_input_ids[0].cpu().numpy()
            tokens = self.tokenizer.convert_ids_to_tokens(input_id_sample)
            print(f"{'Word':<20} | {'Noise Prob':<12} | {'Action'}")
            print("-" * 45)
            for word_idx, span in enumerate(word_spans[0]):
                word = self.tokenizer.convert_tokens_to_string([tokens[pos] for pos in span])
                score = word_probs[0, word_idx].item() if word_idx < word_probs.size(1) else 0.0
                action = "MASK" if sampled_word_mask[0, word_idx].item() == 1 else "KEEP"
                print(f"{word:<20} | {score:.4f}       | {action}")
            print("-" * 45 + "\n")

        return {
            "input_ids": masked_input_ids,
            "attention_mask": view_attention_mask,
            "token_type_ids": view_token_type_ids,
        }

    def build_dual_views(self, args, batch, epoch, visualize=False):
        """为同一样本生成两份增强视图。

        SADA 模式下：
          view_one — student model 噪声遮蔽（语义感知掩码），蒸馏中作 student
          view_two — 原始输入（不做任何增强），作为干净锚点，蒸馏中作 teacher

        非 SADA 模式：两个视图均由 build_input_view 生成（行为与原来相同）。
        """
        view_one = self.build_input_view(args, batch, epoch, visualize=visualize)

        if args.view_strategy == "SADA":
            # view_two 保持原始 token，作为干净锚点与 view_one 形成对比
            view_two = {
                "input_ids": batch[0].clone(),
                "attention_mask": batch[1].clone(),
                "token_type_ids": batch[2].clone(),
            }
        else:
            view_two = self.build_input_view(args, batch, epoch, visualize=False)

        return view_one, view_two

    def extract_unlabeled_features(self, data, args):
        """提取未标注样本的特征（projection head 输出, feat_dim 维）、索引与样本对象列表。

        只在 rank 0 独占块内调用，因此必须用 unwrap_parallel_model 绕过 DDP wrapper，
        避免触发需要所有 rank 参与的 all_reduce collective 操作导致死锁。
        """
        # 用裸模型（非 DDP wrapper）推理，避免 DDP all_reduce 要求所有 rank 同时调用
        raw_model = unwrap_parallel_model(self.model)
        raw_model.eval()
        features = []
        indices = []
        examples = []
        known_cls_num = data.n_known_cls

        with torch.no_grad():
            for batch in tqdm(data.train_semi_dataloader, desc="Extracting unlabeled features"):
                batch = tuple(t.to(self.device) for t in batch)
                input_ids, input_mask, segment_ids, label_ids, _, batch_indices = batch[:6]
                unlabeled_mask = label_ids == -1
                if unlabeled_mask.sum() == 0:
                    continue
                X = {
                    "input_ids": input_ids[unlabeled_mask],
                    "attention_mask": input_mask[unlabeled_mask],
                    "token_type_ids": segment_ids[unlabeled_mask],
                }
                batch_features = raw_model(X)["features"]
                features.append(batch_features.detach().cpu())
                selected_indices = batch_indices[unlabeled_mask].detach().cpu()
                indices.append(selected_indices)
                for raw_idx in selected_indices.tolist():
                    dataset_idx = raw_idx - len(data.train_labeled_examples) if known_cls_num > 0 else raw_idx
                    examples.append(data.train_unlabeled_examples[dataset_idx])

        if not features:
            return None, None, None

        feature_tensor = torch.cat(features, dim=0).contiguous()  # 保留在 CPU，避免 77k×H GPU 峰值
        index_tensor = torch.cat(indices, dim=0).long()
        return feature_tensor, index_tensor, examples

    def initialize_unknown_centroids(self, args, unlabeled_features, n_unknown,
                                     proto_manager, data, speakers=None):
        """初始化未知类聚类中心（用于原型 KMeans 热身与 SACR 内部分配，保持原实现不变）。

        [修复2.4] 说话人分离初始化：当提供 speakers（每个样本的说话人标记列表）
        且 with_speaker 开启时，按师生角色（[t]/[s]）分组分别 KMeans，再合并。

        speakers 为 None 或 with_speaker 关闭时，退回普通全局 KMeans（原行为）。
        proto_manager 参数仅为兼容签名，本函数内部不使用。
        """
        if n_unknown <= 0:
            return None, None

        # 统一使用 lloyd 算法，避免 elkan 在高维稀疏空间下触发 MKL/OMP native crash
        features_np = unlabeled_features.float().contiguous().numpy()  # 已在 CPU
        N = features_np.shape[0]

        # 是否启用说话人分离初始化
        use_speaker_split = (
            speakers is not None
            and bool(getattr(args, "with_speaker", 0))
            and n_unknown >= 2
        )

        def _plain_kmeans():
            km = KMeans(n_clusters=n_unknown, n_init=10,
                        random_state=args.seed, algorithm="lloyd")
            with threadpool_limits(limits=1):
                assignments = km.fit_predict(features_np)
            centroids = torch.tensor(km.cluster_centers_, dtype=torch.float32)
            centroids = nn.functional.normalize(centroids, dim=1)
            return torch.tensor(assignments, dtype=torch.long), centroids

        if not use_speaker_split:
            return _plain_kmeans()

        # ── 说话人分离初始化 ────────────────────────────────────────────
        spk_arr = np.array([str(s).lower() for s in speakers])
        teacher_pos = np.where(spk_arr == 't')[0]
        student_pos = np.where(spk_arr == 's')[0]
        other_pos = np.where((spk_arr != 't') & (spk_arr != 's'))[0]

        # 按样本量比例分配簇数，各侧至少 1 个
        n_t_samples = len(teacher_pos)
        n_s_samples = len(student_pos)
        denom = max(n_t_samples + n_s_samples, 1)
        k_t = int(round(n_unknown * n_t_samples / denom))
        k_t = max(1, min(k_t, n_unknown - 1))
        k_s = n_unknown - k_t

        assignments = np.zeros(N, dtype=np.int64)
        centroid_list = []
        cluster_offset = 0

        def _run_group(pos_idx, k, offset):
            if len(pos_idx) == 0 or k <= 0:
                return 0
            k_eff = min(k, len(pos_idx))
            sub_feats = features_np[pos_idx]
            km = KMeans(n_clusters=k_eff, n_init=10,
                        random_state=args.seed, algorithm="lloyd")
            with threadpool_limits(limits=1):
                sub_labels = km.fit_predict(sub_feats)
            for local_i, global_i in enumerate(pos_idx):
                assignments[global_i] = offset + int(sub_labels[local_i])
            for c in km.cluster_centers_:
                centroid_list.append(c)
            return k_eff

        used_t = _run_group(teacher_pos, k_t, cluster_offset)
        cluster_offset += used_t
        used_s = _run_group(student_pos, k_s, cluster_offset)
        cluster_offset += used_s

        # 未知 speaker 的样本：归入余弦最近的已有簇
        if len(other_pos) > 0 and cluster_offset > 0:
            cents = np.stack(centroid_list, axis=0)
            cents_norm = cents / (np.linalg.norm(cents, axis=1, keepdims=True) + 1e-8)
            for gi in other_pos:
                f = features_np[gi]
                f_norm = f / (np.linalg.norm(f) + 1e-8)
                sims = cents_norm @ f_norm
                assignments[gi] = int(np.argmax(sims))

        if cluster_offset == 0:
            return _plain_kmeans()

        centroids = torch.tensor(np.stack(centroid_list, axis=0), dtype=torch.float32)
        centroids = nn.functional.normalize(centroids, dim=1)
        if centroids.size(0) < n_unknown:
            return _plain_kmeans()
        return torch.tensor(assignments, dtype=torch.long), centroids

    # ------------------------------------------------------------------ #
    # 参数化原型：初始化、预测、长尾辅助
    # ------------------------------------------------------------------ #
    def _set_unknown_prototypes(self, raw_model, n_known, centroids):
        """把（单位化的）unknown 质心写入参数化原型头的 [n_known:] 行。"""
        raw_model.prototype_head.set_prototype_rows(n_known, F.normalize(centroids.to(self.device), dim=1))

    def _log_unknown_init_composition(self, assignments, examples, n_unknown, data):
        """打印 unknown KMeans 初始化簇中 hidden-known / true-unknown 的成分。"""
        if getattr(data, "known_label_list", None) is None or examples is None:
            return
        known_labels = set(str(x).lower().strip() for x in data.known_label_list)
        all_labels = [str(getattr(ex, "label", "")).lower().strip() for ex in examples]
        assignments = assignments.detach().cpu().long()
        print("[collapse_diag:init] unknown prototype warm-start composition")
        for cid in range(int(n_unknown)):
            mask = assignments == cid
            total = int(mask.sum().item())
            if total == 0:
                print(f"[collapse_diag:init] cluster={cid} total=0")
                continue
            labels = [all_labels[i] for i in mask.nonzero(as_tuple=True)[0].tolist()]
            hidden_known = sum(1 for y in labels if y in known_labels)
            true_unknown = total - hidden_known
            top_items = sorted(
                {y: labels.count(y) for y in set(labels)}.items(),
                key=lambda x: x[1],
                reverse=True,
            )[:3]
            print(
                f"[collapse_diag:init] cluster={cid} total={total} "
                f"hidden_known={hidden_known} true_unknown={true_unknown} "
                f"hidden_known_rate={hidden_known / max(total, 1):.4f} "
                f"top_labels={top_items}"
            )

    def _log_unknown_init_pool_composition(self, tag, examples, data):
        """打印 unknown 初始化候选池在过滤前后的真实组成，仅用于诊断。"""
        if getattr(data, "known_label_list", None) is None or examples is None:
            return
        known_labels = set(str(x).lower().strip() for x in data.known_label_list)
        labels = [str(getattr(ex, "label", "")).lower().strip() for ex in examples]
        total = len(labels)
        if total == 0:
            print(f"[init_filter] {tag}: total=0")
            return
        hidden_known = sum(1 for y in labels if y in known_labels)
        true_unknown = total - hidden_known
        top_items = Counter(labels).most_common(5)
        print(
            f"[init_filter] {tag}: total={total} hidden_known={hidden_known} "
            f"true_unknown={true_unknown} hidden_known_rate={hidden_known / max(total, 1):.4f} "
            f"top_labels={top_items}"
        )

    def _estimate_hidden_known_budgets(self, args, data):
        """用 labeled_ratio 反推 unlabeled 池中各 known 类的 hidden-known 预算。"""
        known_labels = [str(x).lower().strip() for x in data.known_label_list]
        labeled_counts = Counter(
            str(getattr(ex, "label", "")).lower().strip()
            for ex in data.train_labeled_examples
        )
        labeled_ratio = max(float(getattr(args, "labeled_ratio", 0.0)), 1e-6)
        budgets = []
        for label in known_labels:
            n_labeled = float(labeled_counts.get(label, 0))
            est_total = n_labeled / labeled_ratio
            budgets.append(max(est_total - n_labeled, 0.0))
        return torch.tensor(budgets, dtype=torch.float32)

    def _filter_known_like_for_unknown_init(self, args, feats, examples, known_vecs, n_unknown, data):
        """从 unknown KMeans 初始化池中移除最像 known 的样本。

        过滤只用于 unknown 原型出生位置，不删除训练样本。移除预算来自 labeled_ratio
        反推的 hidden-known 先验，避免使用真实标签参与筛选。
        """
        if feats is None or feats.size(0) == 0 or known_vecs is None or known_vecs.size(0) == 0:
            return feats, examples

        strength = float(getattr(args, "init_known_filter_strength", 0.0))
        if strength <= 0:
            return feats, examples
        strength = min(max(strength, 0.0), 1.0)
        min_keep_ratio = min(max(float(getattr(args, "init_min_keep_ratio", 0.35)), 0.0), 1.0)

        total = feats.size(0)
        min_keep = min(total, max(int(math.ceil(total * min_keep_ratio)), 2 * int(n_unknown)))
        max_drop = max(total - min_keep, 0)
        if max_drop <= 0:
            return feats, examples

        self._log_unknown_init_pool_composition("before", examples, data)

        feats_norm = F.normalize(feats.float(), dim=1)
        known_norm = F.normalize(known_vecs.detach().float().cpu(), dim=1)
        sims = torch.matmul(feats_norm, known_norm.T)
        best_known_sim, best_known_cls = sims.max(dim=1)
        budgets = self._estimate_hidden_known_budgets(args, data)

        drop_mask = torch.zeros(total, dtype=torch.bool)
        per_known_removed = []
        known_labels = [str(x) for x in data.known_label_list]
        for k in range(min(len(known_labels), known_norm.size(0))):
            candidate_idx = torch.nonzero(best_known_cls == k, as_tuple=False).squeeze(-1)
            requested = int(math.ceil(float(budgets[k].item()) * strength)) if k < budgets.numel() else 0
            budget = min(requested, int(candidate_idx.numel()))
            if budget <= 0:
                per_known_removed.append((known_labels[k], 0, requested))
                continue
            top_local = torch.topk(best_known_sim[candidate_idx], k=budget, largest=True).indices
            drop_mask[candidate_idx[top_local]] = True
            per_known_removed.append((known_labels[k], budget, requested))

        drop_idx = torch.nonzero(drop_mask, as_tuple=False).squeeze(-1)
        if int(drop_idx.numel()) > max_drop:
            top = torch.topk(best_known_sim[drop_idx], k=max_drop, largest=True).indices
            drop_mask = torch.zeros(total, dtype=torch.bool)
            drop_mask[drop_idx[top]] = True
            drop_idx = torch.nonzero(drop_mask, as_tuple=False).squeeze(-1)

        keep_mask = ~drop_mask
        if int(drop_idx.numel()) == 0:
            print(
                f"[init_filter] skipped: strength={strength:.2f} min_keep_ratio={min_keep_ratio:.2f} "
                "removed=0"
            )
            return feats, examples

        keep_idx = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1).sort().values
        removed_idx = drop_idx.sort().values
        filtered_examples = [examples[i] for i in keep_idx.tolist()] if examples is not None else examples
        removed_examples = [examples[i] for i in removed_idx.tolist()] if examples is not None else None
        filtered_feats = feats[keep_idx]

        print(
            f"[init_filter] budget: strength={strength:.2f} min_keep_ratio={min_keep_ratio:.2f} "
            f"min_keep={min_keep} removed={int(removed_idx.numel())} kept={int(keep_idx.numel())} "
            f"per_known={per_known_removed}"
        )
        self._log_unknown_init_pool_composition("removed", removed_examples, data)
        self._log_unknown_init_pool_composition("after", filtered_examples, data)
        return filtered_feats, filtered_examples

    def _init_prototypes(self, args, data):
        """初始化参数化原型：known = labeled 投影均值，unknown = 未标注 KMeans 热身。

        引用：ProtoGCD models/model.py 的原型 KMeans 初始化思路——用（预训练得到的）
        特征给原型一个好的起点，随后阶段三全程靠梯度优化，不再每轮 KMeans 覆盖。
        所有写入在各 rank 上以一致数值进行（labeled 均值经 gather 一致；unknown 质心
        由 rank0 计算后广播），保证 DDP 参数同步。
        """
        raw = unwrap_parallel_model(self.model)
        n_known = data.n_known_cls
        n_unknown = self.num_labels - n_known

        # known 原型：labeled 投影均值
        if n_known > 0:
            with torch.no_grad():
                feats, labels = self.get_global_features_labels(
                    data.train_labeled_full_dataloader, self.model, args
                )
            known_vecs = torch.zeros(n_known, args.feat_dim, device=self.device)
            for k in range(n_known):
                m = labels == k
                if m.any():
                    known_vecs[k] = F.normalize(feats[m].mean(dim=0), dim=0)
            raw.prototype_head.set_prototype_rows(0, known_vecs)

        # unknown 原型：未标注投影特征 KMeans（rank0 计算 + 广播）
        if n_unknown > 0:
            payload = None
            if not getattr(args, "distributed", False) or is_main_process():
                feats, indices, examples = self.extract_unlabeled_features(data, args)
                if feats is not None:
                    if n_known > 0:
                        feats, examples = self._filter_known_like_for_unknown_init(
                            args, feats, examples, known_vecs.detach().cpu(), n_unknown, data
                        )
                    speakers = None
                    if examples is not None and len(examples) > 0 and not isinstance(examples[0], str):
                        speakers = [getattr(ex, "speaker", "") or "" for ex in examples]
                    assignments, centroids = self.initialize_unknown_centroids(
                        args, feats, n_unknown, None, data, speakers=speakers
                    )
                    if centroids is not None:
                        if assignments is not None:
                            self._log_unknown_init_composition(assignments, examples, n_unknown, data)
                        payload = {"centroids": centroids.cpu()}
            barrier()
            payload = rank0_broadcast_object(payload)
            if payload is not None:
                self._set_unknown_prototypes(raw, n_known, payload["centroids"])
        barrier()

    def _parametric_predict(self, dataloader, args):
        """参数化预测：前向得到 proto_logits 后 argmax 作为簇分配。

        引用：SimGCD train.py / ProtoGCD train.py 的 test()——直接用分类头 argmax，
        无需 KMeans。所有 rank 参与前向（含 gather），返回全量预测与标签。
        """
        model = self.model
        model.eval()
        all_logits = []
        all_labels = []
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Parametric prediction"):
                batch = tuple(t.to(self.device) for t in batch)
                input_ids, input_mask, segment_ids, label_ids = batch[:4]
                X = {"input_ids": input_ids, "attention_mask": input_mask, "token_type_ids": segment_ids}
                proto_logits = model(X)["proto_logits"]
                all_logits.append(proto_logits)
                all_labels.append(label_ids)
        logits = torch.cat(all_logits, dim=0)
        labels = torch.cat(all_labels, dim=0)
        if getattr(args, "distributed", False):
            logits, labels = gather_features_labels(logits, labels)
        preds = logits.argmax(dim=1)
        return preds, labels

    def _gather_counts(self, counts, distributed):
        """跨卡聚合 [K] 计数向量（按 rank 求和）。"""
        if distributed:
            counts = gather_tensor(counts.unsqueeze(0)).sum(dim=0)
        return counts

    def _build_collapse_diag_groups(self, data):
        """构建半监督样本索引到诊断组的映射。

        group=-1: labeled 样本或未知来源；
        group=0 : unlabeled pool 中真实标签属于 known_label_list 的 hidden-known 样本；
        group=1 : unlabeled pool 中真实标签不属于 known_label_list 的 true-unknown 样本。
        """
        n_total = len(data.train_semi_dataset)
        groups = torch.full((n_total,), -1, dtype=torch.long)
        known_labels = set(str(x).lower().strip() for x in data.known_label_list)
        offset = len(data.train_labeled_examples)
        for i, ex in enumerate(data.train_unlabeled_examples):
            idx = offset + i
            if idx >= n_total:
                break
            label = str(getattr(ex, "label", "")).lower().strip()
            groups[idx] = 0 if label in known_labels else 1
        return groups

    def _update_collapse_diag(
        self,
        diag,
        logits,
        sample_indices,
        diag_groups,
        n_known,
        temperature,
    ):
        """用当前 batch 的 clean-view logits 累积 collapse 诊断统计。"""
        if diag is None or sample_indices is None:
            return
        groups = diag_groups[sample_indices.long()]
        valid = groups >= 0
        if not valid.any():
            return

        logits = logits.detach()[valid]
        groups = groups[valid]
        preds = logits.argmax(dim=1)
        to_known = preds < n_known
        known_max = logits[:, :n_known].max(dim=1).values
        unknown_max = logits[:, n_known:].max(dim=1).values
        margin = known_max - unknown_max
        unknown_mass = F.softmax(logits / temperature, dim=1)[:, n_known:].sum(dim=1)

        for group_id in (0, 1):
            m = groups == group_id
            if not m.any():
                continue
            count = m.sum().float()
            diag["counts"][group_id] += count
            diag["to_known"][group_id] += to_known[m].float().sum()
            diag["to_unknown"][group_id] += (~to_known[m]).float().sum()
            diag["margin_sum"][group_id] += margin[m].float().sum()
            diag["unknown_mass_sum"][group_id] += unknown_mass[m].float().sum()
            diag["pred_hist"][group_id] += torch.bincount(
                preds[m], minlength=self.num_labels
            ).to(diag["pred_hist"].dtype)

    def _print_collapse_diag(self, diag, prototypes, n_known, distributed):
        """打印 collapse 根因诊断：分配去向、logit margin、prototype cosine。"""
        if diag is None:
            return

        counts = self._gather_counts(diag["counts"], distributed)
        to_known = self._gather_counts(diag["to_known"], distributed)
        to_unknown = self._gather_counts(diag["to_unknown"], distributed)
        margin_sum = self._gather_counts(diag["margin_sum"], distributed)
        unknown_mass_sum = self._gather_counts(diag["unknown_mass_sum"], distributed)
        pred_hist = self._gather_counts(diag["pred_hist"], distributed)

        if distributed and not is_main_process():
            return

        group_names = ["hidden_known", "true_unknown"]
        for gid, name in enumerate(group_names):
            total = float(counts[gid].item())
            if total <= 0:
                print(f"[collapse_diag] {name}: n=0")
                continue
            known_rate = float(to_known[gid].item()) / total
            unknown_rate = float(to_unknown[gid].item()) / total
            mean_margin = float(margin_sum[gid].item()) / total
            mean_unknown_mass = float(unknown_mass_sum[gid].item()) / total
            hist = pred_hist[gid].long()
            print(
                f"[collapse_diag] {name}: n={int(total)} "
                f"to_known={known_rate:.4f} to_unknown={unknown_rate:.4f} "
                f"margin_k-u={mean_margin:.4f} unknown_mass={mean_unknown_mass:.4f} "
                f"hist_known={hist[:n_known].tolist()} "
                f"hist_unknown={hist[n_known:].tolist()}"
            )

        protos = F.normalize(prototypes.detach().float(), dim=1)
        if n_known > 0 and protos.size(0) > n_known:
            ku = torch.matmul(protos[:n_known], protos[n_known:].T).flatten()
            uu = torch.matmul(protos[n_known:], protos[n_known:].T)
            uu_mask = ~torch.eye(uu.size(0), dtype=torch.bool, device=uu.device)
            uu_vals = uu[uu_mask]
            print(
                f"[collapse_diag] proto_cos: "
                f"known_unknown_mean={ku.mean().item():.4f} "
                f"known_unknown_max={ku.max().item():.4f} "
                f"unknown_unknown_mean={uu_vals.mean().item():.4f} "
                f"unknown_unknown_max={uu_vals.max().item():.4f}"
            )

    def _refresh_resampling_weights(self, args, data, epoch):
        """操作A（可选，默认关）：按参数化原型分配频率重建采样权重，过采样少数原型样本。

        与原框架「路由后识别少数类」不同：这里直接用 softmax/argmax 分配统计，
        单向构建权重后交给 softmax 与损失权重接管，避免「路由→补采→再路由」的循环依赖。
        """
        all_labels = data.train_semi_dataset.tensors[3].numpy()
        labeled_mask_np = all_labels != -1
        unlabeled_mask_np = all_labels == -1
        n_labeled = labeled_mask_np.sum()

        weights = np.ones_like(all_labels, dtype=np.float32)
        if n_labeled > 0:
            known_labels = all_labels[labeled_mask_np]
            class_counts = np.bincount(known_labels, minlength=data.n_known_cls) + 1e-6
            class_weights = n_labeled / (len(class_counts) * class_counts)
            weights[labeled_mask_np] = class_weights[all_labels[labeled_mask_np]]
        weights[unlabeled_mask_np] = 1.0

        payload = None
        if not getattr(args, "distributed", False) or is_main_process():
            feats, indices, _ = self.extract_unlabeled_features(data, args)
            if feats is not None:
                raw = unwrap_parallel_model(self.model)
                with torch.no_grad():
                    logits, _ = raw.prototype_head(feats.to(self.device))
                    assign = logits.argmax(dim=1).cpu()
                counts = torch.bincount(assign, minlength=self.num_labels).float().clamp_min(1.0)
                inv = (counts.max() / counts) ** 0.5  # 温和过采样，避免离群样本权重爆炸
                per_sample = inv[assign]
                payload = {"indices": indices.cpu(), "weights": per_sample.cpu()}
        barrier()
        payload = rank0_broadcast_object(payload)
        if payload is not None:
            idx = payload["indices"].numpy()
            w = payload["weights"].numpy()
            w = w / (w.mean() + 1e-8)  # 归一，使未标注平均权重约为 1
            weights[idx] = w

        weights_tensor = torch.FloatTensor(weights)
        if getattr(args, "distributed", False):
            sampler = DistributedWeightedSampler(weights_tensor, replacement=True, seed=args.seed)
        else:
            sampler = WeightedRandomSampler(weights_tensor.tolist(), num_samples=len(weights), replacement=True)
        self.train_dataloader = DataLoader(
            data.train_semi_dataset,
            batch_size=args.train_batch_size,
            sampler=sampler,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
        )
        barrier()

    # ------------------------------------------------------------------ #
    # SACR：仅在 refine epoch 用 LLM/几何/随机策略写回 unknown 原型
    # ------------------------------------------------------------------ #
    def refresh_unknown_structure(self, args, data, epoch):
        """SACR：仅在 refine epoch 细化 unknown 原型（不再每轮 KMeans 覆盖）。

        与原框架的区别：
          - 原型本体由梯度学习（distill + me_max + proto_sep），本函数仅在 refine epoch
            对 unknown 原型做一次语义重组写回；
          - refine_mode='none' 时完全不介入（纯梯度，等价 SimGCD/ProtoGCD）；
          - 簇分配来自参数化 logits 的 argmax，不再做每轮全局 KMeans。
        """
        mode = getattr(args, "refine_mode", "none")
        n_known = data.n_known_cls
        n_unknown = self.num_labels - n_known
        if n_unknown <= 0 or mode == "none":
            return

        is_llm_refine_epoch = (
            epoch != -1
            and (epoch + 1) >= args.refine_start_epoch
            and ((epoch + 1 - args.refine_start_epoch) % args.refine_every == 0)
        )
        if not is_llm_refine_epoch:
            return

        self.cluster_refiner.epoch = epoch
        raw = unwrap_parallel_model(self.model)

        payload = None
        if not getattr(args, "distributed", False) or is_main_process():
            unlabeled_features, data_indices, examples = self.extract_unlabeled_features(data, args)
            if unlabeled_features is not None and data_indices is not None:
                with torch.no_grad():
                    all_protos = F.normalize(
                        raw.prototype_head.prototype_layer.weight_v.detach(), dim=1
                    ).cpu()

                # [修复1.2] known 污染剔除（沿用门控式过滤；known 原型取自参数化原型头）：
                # 凡与已知原型余弦相似度 >= known_sim_thresh 的样本剔除出 unknown 池，
                # 并保底至少保留 2×n_unknown 个样本。
                if n_known > 0 and unlabeled_features.size(0) > 0:
                    known_protos = all_protos[:n_known]
                    feats_norm = F.normalize(unlabeled_features.float(), dim=1)
                    protos_norm = F.normalize(known_protos.float(), dim=1)
                    best_known_sim = torch.matmul(feats_norm, protos_norm.T).max(dim=1).values
                    total_ul = unlabeled_features.size(0)
                    known_th = float(getattr(args, "known_sim_thresh", 0.40))
                    keep_mask = best_known_sim < known_th
                    min_keep = min(total_ul, max(2 * n_unknown, n_unknown))
                    if int(keep_mask.sum().item()) < min_keep:
                        keep_idx = torch.topk(best_known_sim, k=min_keep, largest=False).indices.sort().values
                    else:
                        keep_idx = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1).sort().values
                    unlabeled_features = unlabeled_features[keep_idx]
                    if examples is not None:
                        examples = [examples[i] for i in keep_idx.tolist()]

                # 当前 unknown 原型作为质心；样本按 unknown 列 argmax 分配（软分配的硬化版）
                cur_unknown_centroids = all_protos[n_known:]
                with torch.no_grad():
                    logits_u, _ = raw.prototype_head(unlabeled_features.to(self.device))
                assignments = logits_u[:, n_known:].argmax(dim=1).cpu().long()

                refined_assignments, refined_centroids, packets, summaries = self.cluster_refiner.refine(
                    unlabeled_features,
                    examples,
                    assignments,
                    cur_unknown_centroids,
                )
                payload = {"refined_centroids": refined_centroids.cpu(), "packets": packets}
        barrier()
        payload = rank0_broadcast_object(payload)
        if payload is None:
            return

        # 可视化在 broadcast 同步之后执行：所有 rank 都参与 DDP forward，rank 0 负责保存图片
        if getattr(args, "visualize_refine", 0):
            self.visualize_Tsne(data, args, epoch=epoch)

        refined_centroids = payload["refined_centroids"].to(self.device)
        # ClusterRefiner 会把簇数归一回 true unknown 数，理应等于 n_unknown；
        # 不等时跳过写回，保持参数化原型层尺寸固定（梯度继续优化原型）。
        if refined_centroids.size(0) == n_unknown:
            self._set_unknown_prototypes(raw, n_known, refined_centroids)
        elif not getattr(args, "distributed", False) or is_main_process():
            print(
                f"[SACR] refined cluster count {refined_centroids.size(0)} != n_unknown "
                f"{n_unknown}; skip writeback to keep prototype layer shape fixed."
            )
        self.latest_cluster_packets = payload["packets"]
        barrier()

    # ------------------------------------------------------------------ #
    # 评估（参数化 argmax + Hungarian 对齐）
    # ------------------------------------------------------------------ #
    def evaluation(self, args, data, save_results=True, plot_cm=True, proto_manager=None):
        """参数化聚类评估：用 proto_logits.argmax 作簇分配，Hungarian 对齐后算 ACC/NMI/ARI。

        所有 rank 参与前向（含 gather），只有 rank 0 计算指标与保存。
        proto_manager 参数仅为兼容旧调用签名，参数化框架下不再使用。
        """
        n_known = data.n_known_cls
        raw = unwrap_parallel_model(self.model)
        with torch.no_grad():
            proto_logits_all, _ = raw.prototype_head(
                self.get_features_labels(data.test_dataloader, self.model, args)[0]
            )
            unknown_mass = proto_logits_all[:, n_known:].softmax(dim=-1).sum(dim=0)
        if unknown_mass.max() < 1.0:  # unknown 原型几乎没有任何分配
            if not getattr(args, "distributed", False) or is_main_process():
                print("[WARN] Unknown prototypes collapsed, skipping eval this epoch.")
            barrier()
            return
        preds, labels = self._parametric_predict(data.test_dataloader, args)

        if not getattr(args, "distributed", False) or is_main_process():
            y_pred = preds.cpu().numpy()
            y_true = labels.cpu().numpy()
            results = clustering_score(y_true, y_pred)
            print("results", results)
            self.test_results = results

            if plot_cm:
                ind, _ = hungray_aligment(y_true, y_pred)
                if ind is None:
                    raise ValueError("Hungarian alignment failed to produce an index mapping.")
                map_ = {i[0]: i[1] for i in ind}
                mapped_pred = [map_.get(idx, idx) for idx in list(np.asarray(y_pred, dtype=np.int64))]
                y_pred = np.asarray(mapped_pred, dtype=np.int64)
                cm = confusion_matrix(y_true, y_pred)
                print("confusion matrix", cm)

            if save_results:
                self.save_results(args)

    # ------------------------------------------------------------------ #
    # 阶段三训练主循环（参数化原型 + 软分配）
    # ------------------------------------------------------------------ #
    def train(self, args, data):
        """执行阶段三的参数化原型聚类训练。

        损失结构（引用见各项注释）：
          L = sup_weight * L_cls(labeled)                                  # SimGCD 监督 CE
            + (1 - sup_weight) * [ L_distill + memax_weight*L_memax        # SimGCD 自蒸馏 + me_max
                                   + proto_sep_weight*L_proto_sep ]        # ProtoGCD 原型分离
            + loss_cl_weight * [ (1-sup_weight)*SimCLR(all) + sup_weight*SupCon(labeled) ]  # 现有 SADA 对比表示
        长尾（操作A/B + 自适应 me_max 目标）由 AdaptiveImbalanceHandler 控制。
        返回 None（参数化框架下不再需要外部 proto_manager）。
        """
        raw = unwrap_parallel_model(self.model)
        criterion = raw.loss_cl  # 现有 SADA SupConLoss
        n_known = data.n_known_cls
        distributed = getattr(args, "distributed", False)
        scaler = torch.cuda.amp.GradScaler()

        # 新增超参数：用 getattr 提供默认值，未在 arguments.py 添加时也能直接运行；
        # 在 arguments.py 添加同名 argparse 项后即可通过命令行/脚本调参（见 INTEGRATION_PATCH.md）。
        sup_weight       = float(getattr(args, "sup_weight", 0.35))
        memax_weight     = float(getattr(args, "memax_weight", 2.0))
        proto_sep_weight = float(getattr(args, "proto_sep_weight", 1.0))
        student_temp     = float(getattr(args, "student_temp", 0.1))
        temp_memax       = float(getattr(args, "temp_memax", 0.1))

        # 自蒸馏损失（引用 SimGCD model.py DistillLoss）
        distill_loss_fn = DistillLoss(
            warmup_teacher_temp_epochs=int(getattr(args, "warmup_teacher_temp_epochs", 10)),
            nepochs=int(args.num_train_epochs),
            ncrops=2,
            warmup_teacher_temp=float(getattr(args, "warmup_teacher_temp", 0.07)),
            teacher_temp=float(getattr(args, "teacher_temp", 0.04)),
            student_temp=student_temp,
        )

        # 长尾自适应处理器（操作A/B + 自适应 me_max 目标）
        self.imbalance = AdaptiveImbalanceHandler(
            num_classes=self.num_labels,
            num_known_classes=n_known,
            stage1_epochs=int(getattr(args, "stage1_epochs", 8)),
            stage2_epochs=int(getattr(args, "stage2_epochs", 6)),
            alpha_reweight=float(getattr(args, "alpha_reweight", 0.4)),
            min_count_ratio=float(getattr(args, "min_count_ratio", 0.5)),
            target_smooth=float(getattr(args, "target_smooth", 0.3)),
        )

        # 原型初始化（known=labeled 均值，unknown=未标注 KMeans 热身），一次性
        print("Initializing parametric prototypes (known=labeled means, unknown=KMeans warm-start)...")
        self._init_prototypes(args, data)
        diag_epochs = int(getattr(args, "collapse_diag_epochs", 12))
        collapse_diag_groups = self._build_collapse_diag_groups(data).to(self.device)

        for epoch in trange(int(args.num_train_epochs), desc="Epoch"):
            data.set_epoch(epoch)

            # 操作A（可选，默认关）：stage2 起按原型分配频率周期性重建采样权重
            if int(getattr(args, "enable_resampling", 0)) and self.imbalance.stage(epoch) >= 2:
                refresh_now = (epoch == self.imbalance.stage1_epochs) or (
                    epoch > self.imbalance.stage1_epochs
                    and (epoch - self.imbalance.stage1_epochs) % max(1, int(args.refine_every)) == 0
                )
                if refresh_now:
                    self._refresh_resampling_weights(args, data, epoch)

            sampler = getattr(self.train_dataloader, "sampler", None)
            if sampler is not None and hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)

            # 同步所有 rank，确保没有死锁
            barrier()

            self.model.train()
            if self.student_model:
                self.student_model.eval()

            target_dist = self.imbalance.target_distribution(epoch).to(self.device)

            tr_loss = tr_cls = tr_distill = tr_memax = tr_sep = tr_repr = 0.0
            nb_tr_steps = 0
            running_soft_counts = torch.zeros(self.num_labels, device=self.device)
            running_hist = torch.zeros(self.num_labels, dtype=torch.long, device=self.device)
            collapse_diag = None
            if epoch < diag_epochs and self.num_labels > n_known:
                collapse_diag = {
                    "counts": torch.zeros(2, device=self.device),
                    "to_known": torch.zeros(2, device=self.device),
                    "to_unknown": torch.zeros(2, device=self.device),
                    "margin_sum": torch.zeros(2, device=self.device),
                    "unknown_mass_sum": torch.zeros(2, device=self.device),
                    "pred_hist": torch.zeros(2, self.num_labels, device=self.device),
                }

            for batch in tqdm(self.train_dataloader, desc="Iteration"):
                batch = tuple(t.to(self.device) for t in batch)
                targets = batch[3]
                labeled_mask = targets >= 0
                visualize_now = nb_tr_steps == 0 and epoch < 5
                view_one, view_two = self.build_dual_views(args, batch, epoch, visualize=visualize_now)

                with torch.set_grad_enabled(True):
                    with torch.cuda.amp.autocast():
                        out_one = self.model(view_one)   # SADA: 遮蔽视图（student）
                        out_two = self.model(view_two)   # SADA: 干净视图（teacher）
                        feat_one, feat_two = out_one["features"], out_two["features"]
                        logits_one, logits_two = out_one["proto_logits"], out_two["proto_logits"]
                        prototypes = out_two["prototypes"]

                        # 1. 监督 CE（引用 SimGCD train.py cls_loss）：labeled 两视图。
                        # 只在 known 原型内部做 CE，避免 labeled-known 样本把 unknown
                        # 原型作为负类整体压低，造成 full-softmax 竞争中 unknown 通道关闭。
                        if labeled_mask.any():
                            sup_logits = torch.cat(
                                [logits_one[labeled_mask], logits_two[labeled_mask]], dim=0
                            )[:, :n_known] / student_temp
                            sup_targets = torch.cat([targets[labeled_mask], targets[labeled_mask]], dim=0)
                            loss_cls = F.cross_entropy(sup_logits, sup_targets)
                        else:
                            loss_cls = feat_one.sum() * 0.0

                        # 2. 双向自蒸馏（引用 SimGCD model.py DistillLoss）：所有样本
                        per_sample_distill = distill_loss_fn(
                            logits_one, logits_two, epoch, return_per_sample=True
                        )
                        # 操作B（可选，默认开）：stage3 起逐样本反频率加权
                        if int(getattr(args, "enable_reweighting", 1)):
                            w = self.imbalance.sample_weights(
                                logits_two.detach(), epoch, temperature=temp_memax
                            )
                            loss_distill = (per_sample_distill * w).sum() / w.sum().clamp_min(1e-6)
                        else:
                            loss_distill = per_sample_distill.mean()

                        # 3. 边际熵正则（引用 SimGCD me_max / ProtoGCD entropy_reg；
                        #    自适应目标为本项目长尾改进）：所有样本
                        
                        temp_sharp = float(getattr(args, "temp_memax_sharp", 0.02))
                        # me_max 只作用于 unknown 原型列，避免压平 known 类的天然聚合。
                        # n_known 在 train() 开头已定义为 data.n_known_cls。
                        all_logits = torch.cat([logits_one, logits_two], dim=0)
                        unknown_logits = all_logits[:, n_known:]
                        if int(getattr(args, "adaptive_memax_target", 1)):
                            target_dist_unk = self.imbalance.target_distribution(epoch)[n_known:].to(self.device)
                            target_dist_unk = target_dist_unk / target_dist_unk.sum().clamp_min(1e-8)
                            loss_memax = entropy_regularization_loss_with_target(
                                unknown_logits, target_dist_unk, temperature=temp_sharp
                            )
                        else:
                            loss_memax = entropy_regularization_loss(unknown_logits, temperature=temp_sharp)

                        # 4. 原型分离（引用 ProtoGCD loss.py prototype_separation_loss）
                        loss_proto_sep = prototype_separation_loss(
                            prototypes, n_known=n_known, temperature=temp_memax, base_temperature=temp_memax
                        )

                        # 5. 表示对比（现有 SADA：SupCon(labeled) + SimCLR(all)）
                        f_pos = torch.stack([feat_one, feat_two], dim=1)
                        loss_infonce = criterion(
                            f_pos, temperature=args.temp, base_temperature=args.temp
                        )
                        if labeled_mask.any():
                            loss_supcon = criterion(
                                f_pos[labeled_mask], label=targets[labeled_mask],
                                temperature=args.temp, base_temperature=args.temp,
                            )
                        else:
                            loss_supcon = feat_one.sum() * 0.0
                        repr_loss = (1 - sup_weight) * loss_infonce + sup_weight * loss_supcon

                        cluster_loss = (
                            loss_distill
                            + memax_weight * loss_memax
                            + proto_sep_weight * loss_proto_sep
                        )
                        loss = (
                            sup_weight * loss_cls
                            + (1 - sup_weight) * cluster_loss
                            + args.loss_cl_weight * repr_loss
                        )

                        tr_loss += loss.item()
                        tr_cls += float(loss_cls)
                        tr_distill += float(loss_distill)
                        tr_memax += float(loss_memax)
                        tr_sep += float(loss_proto_sep)
                        tr_repr += float(repr_loss)

                    if not loss.requires_grad:
                        raise RuntimeError(
                            "Stage3 loss has no grad_fn before backward. "
                            f"epoch={epoch}, step={nb_tr_steps}"
                        )
                    scaler.scale(loss).backward()
                    scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), args.grad_clip)
                    scaler.step(self.optimizer)
                    scaler.update()
                    self.scheduler.step()
                    self.optimizer.zero_grad()

                with torch.no_grad():
                    soft = F.softmax(logits_two.detach() / temp_memax, dim=1)
                    running_soft_counts += soft.sum(dim=0)
                    running_hist += torch.bincount(
                        logits_two.detach().argmax(dim=1), minlength=self.num_labels
                    )
                    sample_indices = batch[5] if len(batch) > 5 else None
                    self._update_collapse_diag(
                        collapse_diag,
                        logits_two,
                        sample_indices,
                        collapse_diag_groups,
                        n_known,
                        temp_memax,
                    )
                nb_tr_steps += 1

            # 跨卡聚合分配统计，更新自适应目标与少数原型集合
            counts = self._gather_counts(running_soft_counts, distributed)
            self.imbalance.update_counts(counts)
            hist = self._gather_counts(running_hist.float(), distributed).long()

            denom = max(nb_tr_steps, 1)
            if not distributed or is_main_process():
                stage = self.imbalance.stage(epoch)
                print(
                    f"train_loss: {tr_loss/denom:.4f}, "
                    f"loss_cls: {tr_cls/denom:.4f}, "
                    f"loss_distill: {tr_distill/denom:.4f}, "
                    f"loss_memax: {tr_memax/denom:.4f}, "
                    f"loss_proto_sep: {tr_sep/denom:.4f}, "
                    f"repr: {tr_repr/denom:.4f}"
                )
                reweight_on = stage >= 3 and int(getattr(args, "enable_reweighting", 1))
                resample_on = stage >= 2 and int(getattr(args, "enable_resampling", 0))
                adaptive_on = stage >= 3 and int(getattr(args, "adaptive_memax_target", 1))
                print(
                    f"imbalance: stage={stage}, "
                    f"reweight={'on' if reweight_on else 'off'}, "
                    f"resample={'on' if resample_on else 'off'}, "
                    f"adaptive_memax={'on' if adaptive_on else 'off(uniform)'}, "
                    f"sup_w={sup_weight}, memax_w={memax_weight}, "
                    f"proto_sep_w={proto_sep_weight}"
                )
                print(
                    f"assign_hist  known={hist[:n_known].tolist()} | "
                    f"unknown={hist[n_known:].tolist()}"
                )
            if collapse_diag is not None:
                raw = unwrap_parallel_model(self.model)
                proto_diag = F.normalize(
                    raw.prototype_head.prototype_layer.weight_v.detach(), dim=1
                )
                self._print_collapse_diag(collapse_diag, proto_diag, n_known, distributed)

            # SACR（仅 refine_mode != none 且到达 refine epoch；不再每轮 KMeans 覆盖）
            self.refresh_unknown_structure(args, data, epoch)

            # 每个 epoch 结束都做一次 evaluation，方便观察训练曲线
            print(f"\n[Eval @ epoch {epoch + 1}]")
            self.evaluation(args, data, save_results=False, plot_cm=False)
            # 追踪最佳 epoch（以 ACC/NMI 均值为准）
            if self.test_results is not None:
                current_score = self.test_results.get('ACC', 0) * 0.5 + self.test_results.get('NMI', 0) * 0.5
                best_score = (self.best_eval_results or {}).get('ACC', 0) * 0.5 + (self.best_eval_results or {}).get('NMI', 0) * 0.5
                if self.best_eval_results is None or current_score > best_score:
                    self.best_eval_results = dict(self.test_results)

        return None

    def get_optimizer(self, args):
        """构建阶段三训练的优化器与调度器。"""
        num_warmup_steps = int(args.warmup_proportion * self.num_train_optimization_steps)
        param_optimizer = list(self.model.named_parameters())
        no_decay = ["bias", "LayerNorm.bias", "LayerNorm.weight"]
        optimizer_grouped_parameters = [
            {
                "params": [p for n, p in param_optimizer if not any(nd in n for nd in no_decay)],
                "weight_decay": 0.01,
            },
            {
                "params": [p for n, p in param_optimizer if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
            },
        ]
        optimizer = AdamW(optimizer_grouped_parameters, lr=args.lr)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=self.num_train_optimization_steps,
        )
        return optimizer, scheduler

    def load_pretrained_model(self):
        """加载预训练模型骨干参数到当前模型。"""
        pretrained_dict = get_model_backbone(self.pretrained_model).state_dict()
        get_model_backbone(self.model).load_state_dict(pretrained_dict, strict=False)

    def get_features_labels(self, dataloader, model, args, use_cls=False):
        """提取给定数据加载器的特征与标签。

        Args:
            use_cls: True 时返回 BERT 最后一层 CLS embedding（768 维），
                     False 时返回 projection head 输出的对比特征（feat_dim 维）。
        """
        model.eval()
        backbone = get_model_backbone(model)
        if use_cls:
            if hasattr(backbone, "config") and hasattr(backbone.config, "hidden_size"):
                feat_dim = backbone.config.hidden_size
            elif hasattr(backbone, "backbone") and hasattr(backbone.backbone, "config"):
                feat_dim = backbone.backbone.config.hidden_size
            else:
                raise AttributeError("Unable to resolve hidden_size from backbone in get_features_labels")
        else:
            feat_dim = args.feat_dim
        total_features = torch.empty((0, feat_dim)).to(self.device)
        total_labels = torch.empty(0, dtype=torch.long).to(self.device)

        for batch in tqdm(dataloader, desc="Extracting representation"):
            batch = tuple(t.to(self.device) for t in batch)
            input_ids, input_mask, segment_ids, label_ids = batch[:4]
            X = {"input_ids": input_ids, "attention_mask": input_mask, "token_type_ids": segment_ids}
            with torch.no_grad():
                output = model(X, output_hidden_states=use_cls)
                feature = output["hidden_states"] if use_cls else output["features"]

            total_features = torch.cat((total_features, feature))
            total_labels = torch.cat((total_labels, label_ids))

        if getattr(args, "distributed", False):
            total_features, total_labels = gather_features_labels(total_features, total_labels)

        return total_features, total_labels

    def evaluate_cluster_stability(self, args, data, n_runs=5):
        """评估多次聚类结果的稳定性。"""
        from sklearn.metrics import normalized_mutual_info_score

        feats_test, labels = self.get_features_labels(data.test_dataloader, self.model, args)
        feats_test = feats_test.cpu().numpy()

        all_preds = []
        for seed in range(n_runs):
            km = KMeans(n_clusters=self.num_labels, n_init=10, random_state=seed).fit(feats_test)
            all_preds.append(km.labels_)

        stability_scores = []
        for i in range(n_runs):
            for j in range(i + 1, n_runs):
                nmi = normalized_mutual_info_score(all_preds[i], all_preds[j])
                stability_scores.append(nmi)

        mean_stability = np.mean(stability_scores)
        std_stability = np.std(stability_scores)
        print(f"Cluster Stability NMI: {mean_stability:.4f} ± {std_stability:.4f}")
        return mean_stability, std_stability

    def save_results(self, args):
        """将测试结果追加保存到结果文件。"""
        if getattr(args, "distributed", False) and not is_main_process():
            return
        self.output_paths.results_dir()

        var = [
            args.internal_dataset,
            args.known_cls_ratio,
            args.labeled_ratio,
            args.view_strategy,
            args.input_strategy,
            args.with_speaker,
            args.noise_ratio,
            args.noise_ratio,
            args.seed,
        ]
        names = [
            "dataset",
            "known_cls_ratio",
            "labeled_ratio",
            "view_strategy",
            "input_strategy",
            "with_speaker",
            "teacher_noise_ratio",
            "student_noise_ratio",
            "seed",
        ]

        vars_dict = {k: v for k, v in zip(names, var)}
        results = dict(self.test_results, **vars_dict)
        keys = list(results.keys())
        values = list(results.values())

        results_path = self.output_paths.results_csv_path()

        if not os.path.exists(results_path):
            df1 = pd.DataFrame([values], columns=keys)
            df1.to_csv(results_path, index=False)
        else:
            df1 = pd.read_csv(results_path)
            if not isinstance(df1, pd.DataFrame):
                raise ValueError("results.csv could not be loaded as a DataFrame")
            df1.loc[len(df1)] = results
            df1.to_csv(results_path, index=False)
        data_diagram = pd.read_csv(results_path)
        print("test_results", data_diagram)

    def visualize_Tsne(self, data, args, n_samples=5000, epoch=None):
        """生成并保存测试表示的 UMAP 可视化，同时输出两张图：

        1. CLS embedding（BERT 最后一层 [CLS]，768 维）——展示 backbone 语义空间的全局结构。
        2. Projection head 输出（feat_dim 维）——展示 loss_cl / 原型损失直接作用的判别空间。
        """
        # 所有 rank 参与 DDP forward 推理（gather 需要全员），计算完特征后汇聚到 rank 0
        # 只有 rank 0 执行 UMAP 计算和图片保存（numba 不支持多进程并发编译）
        is_rank_0 = not getattr(args, "distributed", False) or is_main_process()

        epoch_tag = f" (epoch {epoch})" if epoch is not None else ""
        print(f"Visualizing embeddings{epoch_tag}...")
        self.model.eval()
        dataloader = data.test_dataloader

        cls_reps = []
        proj_reps = []
        labels = []
        speakers = []
        count = 0

        # test_dataloader 使用 SequentialSampler，与 test_examples 严格顺序对齐
        example_iter = iter(data.test_examples)

        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Extracting embeddings for visualization"):
                batch = tuple(t.to(self.device) for t in batch)
                input_ids, input_mask, segment_ids, label_ids = batch[:4]
                X = {
                    "input_ids": input_ids,
                    "attention_mask": input_mask,
                    "token_type_ids": segment_ids,
                }
                # 同时提取 CLS embedding 和 projection head 输出
                outputs = self.model(X, output_hidden_states=True)
                cls_emb  = outputs["hidden_states"].detach().cpu().numpy()   # (B, 768)
                proj_emb = outputs["features"].detach().cpu().numpy()        # (B, feat_dim)
                batch_labels = label_ids.detach().cpu().numpy()

                # 按 batch 大小依次取对应 example 的 speaker 字段
                batch_size = input_ids.size(0)
                for _ in range(batch_size):
                    try:
                        ex = next(example_iter)
                        spk = getattr(ex, "speaker", "") or ""
                        speakers.append(spk.lower())
                    except StopIteration:
                        speakers.append("")

                cls_reps.append(cls_emb)
                proj_reps.append(proj_emb)
                labels.append(batch_labels)

                count += batch_size
                if count >= n_samples:
                    break

        labels_arr = np.concatenate(labels, axis=0)
        cls_arr    = np.concatenate(cls_reps,  axis=0)
        proj_arr   = np.concatenate(proj_reps, axis=0)
        speakers   = speakers[:len(labels_arr)]

        # 所有 rank 的 DDP forward 已完成，在 UMAP 前同步一次
        barrier()

        # 只有 rank 0 执行 UMAP 计算和图片保存（numba 不支持多进程并发 JIT 编译）
        if is_rank_0:
            reducer_kwargs = dict(n_neighbors=15, min_dist=0.05, random_state=args.seed)

            # setup_for_distributed 把 builtins.print 替换成了自定义函数，
            # numba JIT 编译时无法识别非原生 print，临时还原再恢复。
            import builtins
            _patched_print = builtins.print
            _orig_print = getattr(builtins, "_original_print", builtins.print)
            builtins.print = _orig_print
            try:
                for space, embeddings in [("cls", cls_arr), ("proj", proj_arr)]:
                    print(f"Collected {len(labels_arr)} samples. Running UMAP ({space})...")
                    t0 = time.time()
                    reducer = umap.UMAP(**reducer_kwargs)
                    embedding_2d = reducer.fit_transform(embeddings)
                    print(f"UMAP ({space}) finished in {time.time() - t0:.2f}s")

                    space_label = "CLS embedding" if space == "cls" else "Projection Head"
                    title = (
                        f"UMAP [{space_label}] – {args.internal_dataset} "
                        f"(Method: {args.method}){epoch_tag}"
                    )
                    fig = self.plot_embedding(embedding_2d, labels_arr, title, speakers=speakers)

                    if args.save_results_path:
                        save_path = self.output_paths.umap_png_path(epoch=epoch, space=space)
                        plt.savefig(save_path)
                        print(f"Visualization saved to {save_path}")

                    plt.close(fig)
            finally:
                # 无论成功还是失败，都恢复被替换的分布式 print
                builtins.print = _patched_print

        # UMAP 完成后再次同步，确保所有 rank 步调一致后再继续训练
        barrier()

    @staticmethod
    def plot_embedding(data, label, title, speakers=None):
        """绘制二维嵌入散点图。"""
        x_min, x_max = np.min(data, 0), np.max(data, 0)
        data = (data - x_min) / (x_max - x_min)
        fig = plt.figure(figsize=(12, 10))
        plt.subplot(111)
        unique_labels = np.unique(label)
        n_classes = len(unique_labels)
        cmap = plt.cm.get_cmap("tab20" if n_classes <= 20 else "jet", n_classes)

        # speaker → matplotlib marker
        _SPEAKER_MARKER = {"t": "^", "s": "o"}   # 教师=三角形, 学生=圆形
        _SPEAKER_LABEL  = {"t": "T(teacher)", "s": "S(student)"}
        _DEFAULT_MARKER = "s"                     # 未知=正方形

        speakers_arr = np.array(speakers) if speakers is not None else None

        for i, lbl in enumerate(unique_labels):
            class_mask = label == lbl
            color = cmap(i / n_classes)

            if speakers_arr is not None:
                # 按 speaker 细分，分别画不同形状
                drawn_any = False
                for spk_key, marker in _SPEAKER_MARKER.items():
                    spk_mask = class_mask & (speakers_arr == spk_key)
                    if spk_mask.sum() == 0:
                        continue
                    plt.scatter(
                        data[spk_mask, 0],
                        data[spk_mask, 1],
                        c=[color],
                        marker=marker,
                        label=str(lbl) if not drawn_any else "_nolegend_",
                        s=12,
                        alpha=0.7,
                    )
                    drawn_any = True
                # 未知 speaker
                other_mask = class_mask & ~np.isin(speakers_arr, list(_SPEAKER_MARKER.keys()))
                if other_mask.sum() > 0:
                    plt.scatter(
                        data[other_mask, 0],
                        data[other_mask, 1],
                        c=[color],
                        marker=_DEFAULT_MARKER,
                        label=str(lbl) if not drawn_any else "_nolegend_",
                        s=12,
                        alpha=0.7,
                    )
            else:
                plt.scatter(
                    data[class_mask, 0],
                    data[class_mask, 1],
                    c=[color],
                    label=str(lbl),
                    s=10,
                    alpha=0.7,
                )

        # 图例：class label（颜色）+ speaker 角色说明（形状）
        plt.legend(loc="best", fontsize=7, markerscale=2)
        if speakers_arr is not None:
            from matplotlib.lines import Line2D
            shape_legend = [
                Line2D([0], [0], marker="^", color="gray", linestyle="None", markersize=6, label="Teacher (T)"),
                Line2D([0], [0], marker="o", color="gray", linestyle="None", markersize=6, label="Student (S)"),
            ]
            ax = plt.gca()
            leg1 = ax.get_legend()
            ax.add_artist(leg1)
            ax.legend(handles=shape_legend, loc="lower right", fontsize=7, title="Speaker")

        plt.xticks([])
        plt.yticks([])
        plt.title(title)
        return fig

    def generate_intent_profiles(self, args, data, proto_manager=None, top_k=5):
        """为各意图原型生成代表性话语画像（参数化原型版）。

        proto_manager 参数仅为兼容旧调用签名；原型直接取自 CLBert.prototype_head。
        """
        feats_test, labels = self.get_features_labels(data.test_dataloader, self.model, args)

        if getattr(args, "distributed", False) and not is_main_process():
            return {}
        all_texts = []
        for batch in data.test_dataloader:
            indices = batch[-1].numpy()
            for idx in indices:
                example = data.test_examples[idx]
                all_texts.append(example.text_a)

        raw = unwrap_parallel_model(self.model)
        prototypes = F.normalize(
            raw.prototype_head.prototype_layer.weight_v.detach(), dim=1
        ).to(feats_test.device)
        profiles = {}
        for class_idx in range(data.num_labels):
            proto = prototypes[class_idx].unsqueeze(0)
            sims = torch.cosine_similarity(feats_test, proto.expand_as(feats_test), dim=1)
            top_k_indices = sims.topk(min(top_k, len(sims))).indices
            label_name = (
                args.id2label.get(class_idx, f"Class_{class_idx}")
                if class_idx < data.n_known_cls
                else f"NewIntent_{class_idx - data.n_known_cls}"
            )
            profiles[label_name] = {
                "representative_utterances": [
                    all_texts[i] for i in top_k_indices.cpu().numpy() if i < len(all_texts)
                ],
                "is_new_intent": class_idx >= data.n_known_cls,
            }
            print(f"\n{'=' * 50}")
            print(f"Intent: {label_name} ({'NEW' if class_idx >= data.n_known_cls else 'KNOWN'})")
            print("Representative utterances:")
            for utt in profiles[label_name]["representative_utterances"]:
                print(f"  - {utt}")

        output_path = self.output_paths.intent_profiles_json_path()
        with open(output_path, "w", encoding="utf-8") as handle:
            json.dump(profiles, handle, indent=2, ensure_ascii=False)
        print(f"\nIntent profiles saved to {output_path}")
        return profiles
