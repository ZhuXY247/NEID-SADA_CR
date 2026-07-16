import os
import time
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import umap
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm, trange
from transformers import AdamW, AutoTokenizer, get_linear_schedule_with_warmup
from threadpoolctl import threadpool_limits
from models import CLBert
from utils.build_ml import build_batch_whole_word_token_spans
from utils.cluster_refinement import ClusterRefiner
from utils.geometry_diagnostics import build_true_labels_and_groups
from utils.output_paths import OutputPaths
from utils.parallel import (
    DistributedWeightedSampler,
    barrier,
    gather_tensor,
    get_model_backbone,
    get_rank,
    get_world_size,
    is_distributed,
    is_main_process,
    rank0_broadcast_object,
    tqdm_kwargs,
    unwrap_parallel_model,
    wrap_model,
)
from utils.tools import clustering_score, hungray_aligment, set_seed, view_generator

os.environ["TOKENIZERS_PARALLELISM"] = "false"


class SADAModelManager:
    """管理双视图表示学习、单中心聚类、评估与结果保存。

    阶段三使用一套 non-parametric centroid buffer：
      - 初始化、全局软分配、中心更新、batch logits、测试与诊断共享同一张中心表；
      - 每个样本对全部中心计算几何软分配，删除仅由 unknown 中心吸收 unlabeled 的路由；
      - Stage 3 只保留 known_proto_loss 与全局几何软分配驱动的 proto_consistency_loss；
      - anchored residual over-clustering 只生成初始 unknown 行，不增加正式中心数量；
      - 可选重采样只改变取样频率，不改变全局几何软目标或损失公式；
      - SACR（LLM 簇细化）函数保留供后续手动调用，不参与当前训练主线。
    """

    @staticmethod
    def _get_stage3_encoder(model):
        """返回真正参与 Stage 3 表示学习的 Transformer encoder。"""
        raw_model = unwrap_parallel_model(model)
        backbone = raw_model.backbone
        prefix = getattr(backbone, "base_model_prefix", None)
        encoder = getattr(backbone, prefix, None) if prefix else None
        if encoder is None:
            raise AttributeError("Unable to resolve the Transformer encoder for Stage 3.")
        return encoder

    @classmethod
    def _configure_stage3_trainable_modules(cls, model):
        """只开放 BERT encoder 与 projection head，冻结未使用的输出头。"""
        raw_model = unwrap_parallel_model(model)
        raw_model.backbone.requires_grad_(False)
        cls._get_stage3_encoder(raw_model).requires_grad_(True)
        raw_model.head.requires_grad_(True)
        raw_model.classifier.requires_grad_(False)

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
        self._configure_stage3_trainable_modules(self.model)
        self.model = self.model.to(self.device)
        self.model = wrap_model(self.model, self.device, distributed=getattr(args, "distributed", False))

        if pretrained_model is None:
            raise ValueError("Stage 3 requires the pretrained model produced by the preceding stages.")
        self.pretrained_model = pretrained_model
        self.load_pretrained_model()

        self.student_model = student_model
        self.train_dataloader = self.build_train_dataloader(args, data)
        steps_per_epoch = len(self.train_dataloader)
        if steps_per_epoch <= 0:
            raise ValueError("Stage 3 train dataloader must contain at least one batch.")
        self.num_train_optimization_steps = steps_per_epoch * int(args.num_train_epochs)
        self.optimizer, self.scheduler = self.get_optimizer(args)
        self.tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
        self.mask_token_id = self.tokenizer.mask_token_id
        self.generator = view_generator(self.tokenizer, args.rtr_prob, args.seed)
        self.output_paths = OutputPaths(args)
        self.latest_cluster_packets = []
        self.epoch_assignment_targets = None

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
        """从每个 rank 都完整持有的顺序 dataloader 提取特征与标签。"""
        features, labels = self.get_features_labels(dataloader, model, args)
        return features, labels

    # ------------------------------------------------------------------ #
    # 视图构建（SADA 核心）
    # ------------------------------------------------------------------ #
    def build_input_view(self, args, batch):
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
            sampled_word_mask = (word_probs > 0.5).long()

        # 在 view_input_ids（training forward 专用 clone）上做 masking，不触碰 aug_* 系列
        masked_input_ids = view_input_ids
        for batch_idx, spans in enumerate(word_spans):
            for word_idx, span in enumerate(spans):
                if word_idx >= sampled_word_mask.size(1):
                    continue
                if sampled_word_mask[batch_idx, word_idx].item() == 0:
                    continue
                masked_input_ids[batch_idx, span] = self.mask_token_id

        return {
            "input_ids": masked_input_ids,
            "attention_mask": view_attention_mask,
            "token_type_ids": view_token_type_ids,
        }

    def build_dual_views(self, args, batch):
        """为同一样本生成两份增强视图。

        SADA 模式下：
          view_one — student model 噪声遮蔽（语义感知掩码），蒸馏中作 student
          view_two — 原始输入（不做任何增强），作为干净锚点，蒸馏中作 teacher

        非 SADA 模式：两个视图均由 build_input_view 生成。
        """
        view_one = self.build_input_view(args, batch)

        if args.view_strategy == "SADA":
            # view_two 保持原始 token，作为干净锚点与 view_one 形成对比
            view_two = {
                "input_ids": batch[0].clone(),
                "attention_mask": batch[1].clone(),
                "token_type_ids": batch[2].clone(),
            }
        else:
            view_two = self.build_input_view(args, batch)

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
            for batch in tqdm(data.train_semi_dataloader, **tqdm_kwargs(desc="Extracting unlabeled features")):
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

    def extract_semi_features(self, data, args):
        """提取半监督训练集全体样本特征，用于全局分配与中心初始化。"""
        raw_model = unwrap_parallel_model(self.model)
        raw_model.eval()
        features = []
        indices = []
        examples = []
        n_labeled = len(data.train_labeled_examples)

        with torch.no_grad():
            for batch in tqdm(data.train_semi_dataloader, **tqdm_kwargs(desc="Extracting semi features")):
                batch = tuple(t.to(self.device) for t in batch)
                input_ids, input_mask, segment_ids, _, _, batch_indices = batch[:6]
                X = {
                    "input_ids": input_ids,
                    "attention_mask": input_mask,
                    "token_type_ids": segment_ids,
                }
                batch_features = raw_model(X)["features"]
                features.append(batch_features.detach().cpu())
                selected_indices = batch_indices.detach().cpu().long()
                indices.append(selected_indices)
                for raw_idx in selected_indices.tolist():
                    if raw_idx < n_labeled:
                        examples.append(data.train_labeled_examples[raw_idx])
                    else:
                        examples.append(data.train_unlabeled_examples[raw_idx - n_labeled])

        if not features:
            return None, None, None

        feature_tensor = torch.cat(features, dim=0).contiguous()
        index_tensor = torch.cat(indices, dim=0).long()
        return feature_tensor, index_tensor, examples

    # ------------------------------------------------------------------ #
    # 单一中心：初始化、预测、长尾辅助
    # ------------------------------------------------------------------ #
    def _set_unknown_centroids(self, raw_model, n_known, centroids):
        """把 unknown 质心写入唯一中心表的 [n_known:] 行。"""
        raw_model.centroid_head.set_centroid_rows(n_known, centroids)

    def _log_unknown_init_composition(self, assignments, examples, n_unknown, data):
        """打印初始化后被 unknown 中心覆盖的真实样本成分。"""
        if getattr(data, "known_label_list", None) is None or examples is None:
            return
        known_labels = set(str(x).lower().strip() for x in data.known_label_list)
        all_labels = [str(getattr(ex, "label", "")).lower().strip() for ex in examples]
        assignments = assignments.detach().cpu().long()
        print("[collapse_diag:init] anchored unknown assignment composition")
        assigned_hidden_known = 0
        assigned_true_unknown = 0
        for cid in range(int(n_unknown)):
            mask = assignments == cid
            total = int(mask.sum().item())
            if total == 0:
                print(f"[collapse_diag:init] cluster={cid} total=0")
                continue
            labels = [all_labels[i] for i in mask.nonzero(as_tuple=True)[0].tolist()]
            hidden_known = sum(1 for y in labels if y in known_labels)
            true_unknown = total - hidden_known
            assigned_hidden_known += hidden_known
            assigned_true_unknown += true_unknown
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
        total_true_unknown = sum(
            str(getattr(example, "label", "")).lower().strip() not in known_labels
            for example in data.train_unlabeled_examples
        )
        total_assigned = assigned_hidden_known + assigned_true_unknown
        print(
            "[collapse_diag:init] summary "
            f"assigned_unknown={total_assigned} "
            f"hidden_known={assigned_hidden_known} "
            f"true_unknown={assigned_true_unknown} "
            f"purity={assigned_true_unknown / max(total_assigned, 1):.4f} "
            f"true_unknown_coverage={assigned_true_unknown / max(total_true_unknown, 1):.4f}"
        )

    def _semi_true_label_tensor(self, data):
        """构建 train_semi_dataset 顺序对应的真实全类别标签。"""
        labels, _ = build_true_labels_and_groups(data)
        return labels

    def _stratified_diag_sample(self, labels, max_samples, seed):
        """按真实类别分层采样，避免长尾大类淹没诊断。"""
        n = int(labels.numel())
        max_samples = int(max_samples)
        if max_samples <= 0 or n <= max_samples:
            return np.arange(n, dtype=np.int64)

        rng = np.random.default_rng(int(seed))
        labels_np = labels.cpu().numpy()
        valid_classes = [c for c in np.unique(labels_np) if c >= 0]
        if not valid_classes:
            return rng.choice(n, size=max_samples, replace=False)

        base = max(1, max_samples // len(valid_classes))
        selected = []
        leftovers = []
        for cls in valid_classes:
            idx = np.where(labels_np == cls)[0]
            rng.shuffle(idx)
            take = min(base, len(idx))
            selected.extend(idx[:take].tolist())
            leftovers.extend(idx[take:].tolist())

        remaining = max_samples - len(selected)
        if remaining > 0 and leftovers:
            leftovers = np.asarray(leftovers, dtype=np.int64)
            extra = rng.choice(leftovers, size=min(remaining, len(leftovers)), replace=False)
            selected.extend(extra.tolist())

        selected = np.asarray(selected[:max_samples], dtype=np.int64)
        rng.shuffle(selected)
        return selected

    def _extract_semi_feature_spaces(self, data, args, spaces):
        """rank0 专用：提取半监督训练集真实标签、group 与表示空间特征。"""
        raw_model = unwrap_parallel_model(self.model)
        raw_model.eval()

        want_cls = "cls" in spaces
        true_labels_all, groups_all = build_true_labels_and_groups(data)

        true_labels = []
        groups = []
        proj_features = []
        cls_features = []

        with torch.no_grad():
            for batch in tqdm(data.train_semi_dataloader, **tqdm_kwargs(desc="Feature geometry diag")):
                batch = tuple(t.to(self.device) for t in batch)
                input_ids, input_mask, segment_ids, _, _, batch_indices = batch[:6]
                X = {
                    "input_ids": input_ids,
                    "attention_mask": input_mask,
                    "token_type_ids": segment_ids,
                }
                outputs = raw_model(X, output_hidden_states=want_cls)
                idx_cpu = batch_indices.detach().cpu().long()
                batch_true = true_labels_all[idx_cpu]
                valid = batch_true >= 0
                if not valid.any():
                    continue

                true_labels.append(batch_true[valid])
                groups.append(groups_all[idx_cpu][valid])
                proj_features.append(outputs["features"].detach().cpu()[valid])
                if want_cls:
                    cls_features.append(outputs["hidden_states"].detach().cpu()[valid])

        if not true_labels:
            return None

        payload = {
            "labels": torch.cat(true_labels, dim=0),
            "groups": torch.cat(groups, dim=0),
            "features": {"proj": torch.cat(proj_features, dim=0).float()},
        }
        if want_cls:
            payload["features"]["cls"] = torch.cat(cls_features, dim=0).float()
        return payload

    def _print_feature_geometry_for_space(self, args, data, space, features, labels, groups):
        """输出单个表示空间的 oracle 几何诊断。"""
        labels = labels.long()
        groups = groups.long()
        max_samples = int(getattr(args, "feature_diag_max_samples", 8000))
        sample_idx = self._stratified_diag_sample(labels, max_samples, args.seed)
        sample_idx = torch.as_tensor(sample_idx, dtype=torch.long)
        feats = features[sample_idx].float()
        y = labels[sample_idx].long()
        g = groups[sample_idx].long()

        valid = y >= 0
        feats = feats[valid]
        y = y[valid]
        g = g[valid]
        n = int(y.numel())
        if n <= 1:
            print(f"[feature_diag:{space}] skipped: valid samples={n}")
            return

        x = F.normalize(feats, dim=1).cpu().numpy()
        y_np = y.cpu().numpy()
        g_np = g.cpu().numpy()
        label_names = [str(x) for x in data.all_label_list]
        counts = Counter(y_np.tolist())
        count_items = [
            (label_names[int(k)] if int(k) < len(label_names) else str(int(k)), int(v))
            for k, v in counts.most_common()
        ]
        known_n = int((g == 0).sum().item())
        unknown_n = int((g == 1).sum().item())
        print(
            f"[feature_diag:{space}] n={n} known={known_n} true_unknown={unknown_n} "
            f"classes={len(counts)} max_samples={max_samples} counts={count_items}"
        )

        knn_k = max(1, int(getattr(args, "feature_diag_knn_k", 10)))
        k_eff = min(knn_k + 1, n)
        nn = NearestNeighbors(n_neighbors=k_eff, metric="cosine", algorithm="brute")
        nn.fit(x)
        _, neigh = nn.kneighbors(x, return_distance=True)
        neigh = neigh[:, 1:] if k_eff > 1 else neigh[:, :0]
        if neigh.shape[1] > 0:
            same_label = y_np[neigh] == y_np[:, None]
            same_group = g_np[neigh] == g_np[:, None]
            known_mask = g_np == 0
            unknown_mask = g_np == 1
            purity = float(same_label.mean())
            group_purity = float(same_group.mean())
            known_purity = float(same_label[known_mask].mean()) if known_mask.any() else 0.0
            unknown_purity = float(same_label[unknown_mask].mean()) if unknown_mask.any() else 0.0
            print(
                f"[feature_diag:{space}] knn@{neigh.shape[1]} "
                f"label_purity={purity:.4f} known={known_purity:.4f} "
                f"true_unknown={unknown_purity:.4f} group_purity={group_purity:.4f}"
            )

        classes = sorted(counts.keys())
        centers = []
        center_labels = []
        for cls in classes:
            cls_mask = y_np == cls
            if int(cls_mask.sum()) == 0:
                continue
            center = x[cls_mask].mean(axis=0)
            norm = np.linalg.norm(center) + 1e-8
            centers.append(center / norm)
            center_labels.append(int(cls))
        centers = np.stack(centers, axis=0)
        center_labels_np = np.asarray(center_labels, dtype=np.int64)
        center_sims = x @ centers.T
        center_pred = center_labels_np[np.argmax(center_sims, axis=1)]
        center_acc = float((center_pred == y_np).mean())
        own_pos = {cls: i for i, cls in enumerate(center_labels)}
        own_sim = np.asarray([center_sims[i, own_pos[int(cls)]] for i, cls in enumerate(y_np)])
        masked_sims = center_sims.copy()
        for i, cls in enumerate(y_np):
            masked_sims[i, own_pos[int(cls)]] = -np.inf
        nearest_other = np.max(masked_sims, axis=1)
        center_margin = own_sim - nearest_other
        known_mask = g_np == 0
        unknown_mask = g_np == 1
        print(
            f"[feature_diag:{space}] center_nn_acc={center_acc:.4f} "
            f"own_sim={own_sim.mean():.4f} nearest_other={nearest_other.mean():.4f} "
            f"margin={center_margin.mean():.4f} "
            f"margin_known={center_margin[known_mask].mean() if known_mask.any() else 0.0:.4f} "
            f"margin_true_unknown={center_margin[unknown_mask].mean() if unknown_mask.any() else 0.0:.4f}"
        )

        cc = centers @ centers.T
        np.fill_diagonal(cc, -np.inf)
        nearest_pairs = []
        for i, cls in enumerate(center_labels_np):
            j = int(np.argmax(cc[i]))
            nearest_pairs.append((int(cls), int(center_labels_np[j]), float(cc[i, j])))
        nearest_pairs = sorted(nearest_pairs, key=lambda item: item[2], reverse=True)[:5]
        named_pairs = [
            (
                label_names[a] if a < len(label_names) else str(a),
                label_names[b] if b < len(label_names) else str(b),
                round(sim, 4),
            )
            for a, b, sim in nearest_pairs
        ]
        label2id = {str(label).lower().strip(): i for i, label in enumerate(data.all_label_list)}
        known_ids = {
            label2id[str(label).lower().strip()]
            for label in data.known_label_list
            if str(label).lower().strip() in label2id
        }
        ku_vals = []
        uu_vals = []
        for i, a in enumerate(center_labels_np):
            for j, b in enumerate(center_labels_np):
                if i >= j:
                    continue
                if (int(a) in known_ids) != (int(b) in known_ids):
                    ku_vals.append(float(cc[i, j]))
                elif int(a) not in known_ids and int(b) not in known_ids:
                    uu_vals.append(float(cc[i, j]))
        print(
            f"[feature_diag:{space}] center_cos "
            f"known_unknown_mean={np.mean(ku_vals) if ku_vals else 0.0:.4f} "
            f"known_unknown_max={np.max(ku_vals) if ku_vals else 0.0:.4f} "
            f"unknown_unknown_mean={np.mean(uu_vals) if uu_vals else 0.0:.4f} "
            f"unknown_unknown_max={np.max(uu_vals) if uu_vals else 0.0:.4f} "
            f"nearest_pairs={named_pairs}"
        )

        n_clusters = min(self.num_labels, n)
        n_init = max(1, int(getattr(args, "feature_diag_kmeans_n_init", 10)))
        km = KMeans(n_clusters=n_clusters, n_init=n_init, random_state=args.seed, algorithm="lloyd")
        with threadpool_limits(limits=1):
            cluster_ids = km.fit_predict(x)
        cluster_score = clustering_score(y_np, cluster_ids)
        purity_num = 0
        cluster_summaries = []
        for cid in range(n_clusters):
            m = cluster_ids == cid
            total = int(m.sum())
            if total == 0:
                continue
            label_count = Counter(y_np[m].tolist())
            top = label_count.most_common(3)
            purity_num += top[0][1]
            top_named = [
                (label_names[int(lbl)] if int(lbl) < len(label_names) else str(int(lbl)), int(cnt))
                for lbl, cnt in top
            ]
            cluster_summaries.append((cid, total, top[0][1] / max(total, 1), top_named))
        cluster_summaries = sorted(cluster_summaries, key=lambda item: item[1], reverse=True)[:6]
        purity = purity_num / max(n, 1)
        print(
            f"[feature_diag:{space}] oracle_kmeans purity={purity:.4f} "
            f"ACC={cluster_score['ACC']:.2f} ARI={cluster_score['ARI']:.2f} "
            f"NMI={cluster_score['NMI']:.2f} clusters={cluster_summaries}"
        )

    def _run_feature_geometry_diag(self, args, data, tag="stage3_init"):
        """表示空间源头诊断：只观察，不参与训练。"""
        if not int(getattr(args, "feature_geometry_diag", 1)):
            return
        distributed = getattr(args, "distributed", False)
        if distributed and not is_main_process():
            barrier()
            return

        spaces = str(getattr(args, "feature_diag_spaces", "proj,cls")).lower()
        spaces = [s.strip() for s in spaces.split(",") if s.strip() in {"proj", "cls"}]
        if not spaces:
            spaces = ["proj"]
        print(f"[feature_diag] begin tag={tag} spaces={spaces}")
        payload = self._extract_semi_feature_spaces(data, args, spaces)
        if payload is None:
            print("[feature_diag] skipped: no valid semi-train labels")
            if distributed:
                barrier()
            return
        for space in spaces:
            if space not in payload["features"]:
                continue
            self._print_feature_geometry_for_space(
                args,
                data,
                space,
                payload["features"][space],
                payload["labels"],
                payload["groups"],
            )
        print(f"[feature_diag] end tag={tag}")
        if distributed:
            barrier()

    def _anchored_residual_init(
        self,
        args,
        semi_feats,
        semi_indices,
        semi_examples,
        known_vecs,
        data,
    ):
        """用 known 几何边界和临时 micro-cluster 初始化 unknown 中心。"""
        n_known = data.n_known_cls
        n_unknown = self.num_labels - n_known
        if (
            semi_feats is None
            or known_vecs is None
            or n_known <= 0
            or n_unknown <= 0
            or semi_feats.size(0) < self.num_labels
        ):
            raise ValueError("Anchored residual initialization requires known seeds and semi samples.")

        features = F.normalize(semi_feats.float().cpu(), dim=1)
        known_vecs = F.normalize(known_vecs.float().cpu(), dim=1)
        labels = data.train_semi_dataset.tensors[3].detach().cpu().long()[semi_indices]

        radius_quantile = float(getattr(args, "init_known_radius_quantile", 0.95))
        if not 0.0 < radius_quantile <= 1.0:
            raise ValueError("init_known_radius_quantile must be in (0, 1].")
        known_radii = []
        for known_id in range(n_known):
            class_mask = labels == known_id
            if not class_mask.any():
                raise RuntimeError(f"Known class {known_id} has no labeled initialization sample.")
            class_distances = self._pairwise_squared_distances(
                features[class_mask], known_vecs[known_id:known_id + 1]
            ).squeeze(1)
            known_radii.append(torch.quantile(class_distances, radius_quantile))
        known_radii = torch.stack(known_radii).clamp_min(1e-6)

        overcluster_factor = max(1, int(getattr(args, "init_overcluster_factor", 3)))
        micro_count = min(features.size(0), max(self.num_labels, self.num_labels * overcluster_factor))
        with threadpool_limits(limits=1):
            kmeans = KMeans(
                n_clusters=micro_count,
                n_init=max(1, int(getattr(args, "init_kmeans_n_init", 10))),
                max_iter=max(1, int(getattr(args, "init_kmeans_max_iter", 100))),
                random_state=args.seed,
                algorithm="lloyd",
            )
            micro_assignments = kmeans.fit_predict(features.numpy())
        micro_centroids = F.normalize(
            torch.from_numpy(kmeans.cluster_centers_).float(), dim=1
        )
        micro_mass = torch.from_numpy(
            np.bincount(micro_assignments, minlength=micro_count)
        ).float()

        known_distances = self._pairwise_squared_distances(micro_centroids, known_vecs)
        nearest_known_distance, nearest_known = known_distances.min(dim=1)
        residual_scores = nearest_known_distance - known_radii[nearest_known]
        candidate_ids = torch.nonzero(residual_scores > 0, as_tuple=False).squeeze(1)
        if candidate_ids.numel() < n_unknown:
            candidate_ids = torch.topk(
                residual_scores, k=min(micro_count, max(n_unknown, candidate_ids.numel()))
            ).indices

        candidate_residual = residual_scores[candidate_ids]
        residual_weight = candidate_residual - candidate_residual.min() + 1e-4
        median_mass = micro_mass[candidate_ids].median().clamp_min(1.0)
        mass_weight = torch.sqrt((micro_mass[candidate_ids] / median_mass).clamp(max=1.0))
        quality = residual_weight * mass_weight
        selected_positions = [int(torch.argmax(quality).item())]
        while len(selected_positions) < n_unknown:
            selected_centers = micro_centroids[candidate_ids[selected_positions]]
            separation = self._pairwise_squared_distances(
                micro_centroids[candidate_ids], selected_centers
            ).min(dim=1).values
            score = quality * separation
            score[selected_positions] = -1.0
            selected_positions.append(int(torch.argmax(score).item()))
        selected_ids = candidate_ids[selected_positions]
        unknown_centroids = micro_centroids[selected_ids]

        all_centroids = torch.cat([known_vecs, unknown_centroids], dim=0)
        refine_steps = max(1, int(getattr(args, "init_refine_steps", 3)))
        for _ in range(refine_steps):
            assignments = self._compute_geometric_soft_assignments(args, features, all_centroids)
            responsibilities = self._build_centroid_responsibilities(assignments, labels)
            all_centroids = self._update_soft_centroids(
                features, responsibilities, all_centroids, update_start_idx=n_known
            )

        assignments = self._compute_geometric_soft_assignments(args, features, all_centroids)
        responsibilities = self._build_centroid_responsibilities(assignments, labels)
        assigned_mass = responsibilities.sum(dim=0)
        duplicate_threshold = float(getattr(args, "init_duplicate_similarity", 0.98))
        if not 0.0 <= duplicate_threshold < 1.0:
            raise ValueError("init_duplicate_similarity must be in [0, 1).")
        min_mass_ratio = float(getattr(args, "init_min_mass_ratio", 0.01))
        if min_mass_ratio < 0.0:
            raise ValueError("init_min_mass_ratio must be non-negative.")
        minimum_mass = responsibilities.sum() / self.num_labels * min_mass_ratio
        reseeded = []
        reseeded_rows = set()
        for _ in range(n_unknown):
            unknown = F.normalize(all_centroids[n_known:], dim=1)
            cosine = torch.matmul(unknown, unknown.T)
            cosine.fill_diagonal_(-1.0)
            max_similarity, flat_index = cosine.flatten().max(dim=0)
            low_mass_rows = [
                row
                for row in range(n_unknown)
                if assigned_mass[n_known + row] < minimum_mass
                and row not in reseeded_rows
            ]
            if low_mass_rows:
                loser = min(
                    low_mass_rows,
                    key=lambda row: float(assigned_mass[n_known + row].item()),
                )
                reason = "low_mass"
            elif float(max_similarity.item()) > duplicate_threshold:
                left = int(flat_index.item() // n_unknown)
                right = int(flat_index.item() % n_unknown)
                loser = (
                    left
                    if assigned_mass[n_known + left] < assigned_mass[n_known + right]
                    else right
                )
                reason = "overlap"
            else:
                break
            distance_to_active = self._pairwise_squared_distances(
                micro_centroids[candidate_ids], all_centroids
            ).min(dim=1).values
            replacement_position = int(torch.argmax(quality * distance_to_active).item())
            all_centroids[n_known + loser] = micro_centroids[candidate_ids[replacement_position]]
            reseeded.append((loser, reason))
            reseeded_rows.add(loser)
            assignments = self._compute_geometric_soft_assignments(args, features, all_centroids)
            responsibilities = self._build_centroid_responsibilities(assignments, labels)
            assigned_mass = responsibilities.sum(dim=0)

        unknown = F.normalize(all_centroids[n_known:], dim=1)
        final_cosine = torch.matmul(unknown, unknown.T)
        final_cosine.fill_diagonal_(-1.0)
        final_max_similarity = float(final_cosine.max().item())

        selected_summary = [
            (
                int(micro_id),
                int(micro_mass[micro_id].item()),
                round(float(residual_scores[micro_id].item()), 4),
            )
            for micro_id in selected_ids.tolist()
        ]
        print(
            "[seeded_init] anchored residual over-clustering "
            f"micro_clusters={micro_count} residual_candidates={candidate_ids.numel()} "
            f"known_radii={[round(float(x), 4) for x in known_radii.tolist()]} "
            f"selected=(micro_id,mass,residual){selected_summary} reseeded={reseeded} "
            f"unknown_max_cos={final_max_similarity:.4f}"
        )

        n_labeled = len(data.train_labeled_examples)
        unlabeled_mask = semi_indices >= n_labeled
        unlabeled_positions = torch.nonzero(unlabeled_mask, as_tuple=False).squeeze(-1)
        hard_assignments = assignments.argmax(dim=1)
        unknown_log_assignments = []
        unknown_log_examples = []
        for pos in unlabeled_positions.tolist():
            centroid_id = int(hard_assignments[pos].item())
            if centroid_id < n_known:
                continue
            unknown_log_assignments.append(centroid_id - n_known)
            unknown_log_examples.append(semi_examples[pos])

        if unknown_log_assignments:
            unknown_assignments = torch.tensor(unknown_log_assignments, dtype=torch.long)
        else:
            unknown_assignments = torch.empty(0, dtype=torch.long)

        return {
            "centroids": all_centroids[n_known:],
            "assignments": unknown_assignments,
            "examples": unknown_log_examples,
        }

    def _init_centroids(self, args, data):
        """初始化唯一中心表：known 使用 labeled 均值，unknown 使用 anchored residual seeds。"""
        raw = unwrap_parallel_model(self.model)
        n_known = data.n_known_cls
        n_unknown = self.num_labels - n_known
        known_vecs = None

        # known 中心：labeled 投影均值
        if n_known > 0:
            with torch.no_grad():
                feats, labels = self.get_global_features_labels(
                    data.train_labeled_full_dataloader, self.model, args
                )
            known_vecs = torch.zeros(n_known, args.feat_dim, device=self.device)
            for k in range(n_known):
                m = labels == k
                if not m.any():
                    raise RuntimeError(f"Known class {k} has no labeled sample for initialization.")
                known_vecs[k] = F.normalize(feats[m].mean(dim=0), dim=0)

        # unknown 中心：rank0 临时 over-cluster 后选取 residual seeds，再广播正式中心。
        unknown_centroids = None
        if n_unknown > 0:
            if known_vecs is None:
                raise ValueError("Anchored unknown initialization requires known centroids.")
            payload = None
            if not getattr(args, "distributed", False) or is_main_process():
                semi_feats, semi_indices, semi_examples = self.extract_semi_features(data, args)
                seeded = self._anchored_residual_init(
                    args,
                    semi_feats,
                    semi_indices,
                    semi_examples,
                    known_vecs.detach().cpu(),
                    data,
                )
                self._log_unknown_init_composition(
                    seeded["assignments"], seeded["examples"], n_unknown, data
                )
                payload = {"centroids": seeded["centroids"].cpu()}
            barrier()
            payload = rank0_broadcast_object(payload)
            unknown_centroids = payload["centroids"]

        initial_centroids = known_vecs.detach().cpu()
        if unknown_centroids is not None:
            initial_centroids = torch.cat([initial_centroids, unknown_centroids.cpu()], dim=0)
        raw.centroid_head.set_centroids(initial_centroids)
        barrier()

    def _compute_geometric_soft_assignments(self, args, features, centroids):
        """计算每个样本到唯一中心表中全部 known + unknown 中心的软分配。"""
        features = F.normalize(features.float(), dim=1)
        centroids = F.normalize(
            centroids.to(features.device).float(),
            dim=1,
        )
        temperature = float(getattr(args, "assignment_temperature", 0.5))
        chunk_size = max(1, int(getattr(args, "assignment_chunk_size", 4096)))
        if temperature <= 0:
            raise ValueError("assignment_temperature must be positive.")
        if features.size(0) == 0:
            raise ValueError("Soft assignment requires at least one sample.")

        assignments = []
        for start in range(0, features.size(0), chunk_size):
            x = features[start:start + chunk_size]
            geo_cost = self._pairwise_squared_distances(x, centroids)
            assignments.append(F.softmax(-geo_cost / temperature, dim=1))
        assignments = torch.cat(assignments, dim=0)
        if not torch.isfinite(assignments).all():
            raise RuntimeError("Global soft assignments contain NaN or Inf values.")
        if not torch.allclose(
            assignments.sum(dim=1),
            torch.ones(
                assignments.size(0),
                device=assignments.device,
                dtype=assignments.dtype,
            ),
            atol=1e-5,
        ):
            raise RuntimeError("Each global soft assignment row must sum to one.")
        return assignments

    @staticmethod
    def _pairwise_squared_distances(features, centroids):
        """计算归一化样本与中心之间的平方欧氏距离。"""
        features = F.normalize(features.float(), dim=1)
        centroids = F.normalize(
            centroids.to(features.device).float(),
            dim=1,
        )
        return (2.0 - 2.0 * torch.matmul(features, centroids.T)).clamp_min(0.0)

    @torch.no_grad()
    def _refresh_known_centroids_after_step(self, data):
        """用当前 encoder 的全部 labeled-known 特征精确刷新 known 中心。"""
        n_known = int(data.n_known_cls)
        if n_known <= 0:
            return 0.0

        model = self.model
        raw_model = unwrap_parallel_model(model)
        was_training = model.training
        model.eval()
        feat_dim = raw_model.centroid_head.feat_dim
        feature_sums = torch.zeros(n_known, feat_dim, device=self.device)
        class_counts = torch.zeros(n_known, device=self.device)
        distributed = is_distributed()
        rank = get_rank()
        world_size = get_world_size()
        feature_model = raw_model if distributed else model
        invalid_labels = False

        try:
            for batch_index, batch in enumerate(data.train_labeled_full_dataloader):
                if distributed and batch_index % world_size != rank:
                    continue
                batch = tuple(t.to(self.device) for t in batch)
                input_ids, input_mask, segment_ids, labels = batch[:4]
                if labels.numel() == 0:
                    continue
                if labels.min().item() < 0 or labels.max().item() >= n_known:
                    invalid_labels = True
                    continue

                view = {
                    "input_ids": input_ids,
                    "attention_mask": input_mask,
                    "token_type_ids": segment_ids,
                }
                features = feature_model(view)["features"].float()
                feature_sums.index_add_(0, labels, features)
                class_counts.index_add_(
                    0,
                    labels,
                    torch.ones(labels.size(0), device=self.device),
                )

            if distributed:
                invalid_flag = torch.tensor(
                    [int(invalid_labels)], device=self.device, dtype=torch.long
                )
                dist.all_reduce(invalid_flag, op=dist.ReduceOp.SUM)
                if invalid_flag.item() > 0:
                    raise ValueError("Labeled-known refresh received an invalid class index.")
                dist.all_reduce(feature_sums, op=dist.ReduceOp.SUM)
                dist.all_reduce(class_counts, op=dist.ReduceOp.SUM)
            elif invalid_labels:
                raise ValueError("Labeled-known refresh received an invalid class index.")
            if (class_counts <= 0).any():
                missing = torch.nonzero(class_counts <= 0, as_tuple=False).squeeze(1).tolist()
                raise RuntimeError(f"Known centroid refresh found empty classes: {missing}")

            previous = raw_model.centroid_head.get_centroids()[:n_known].detach()
            refreshed = F.normalize(feature_sums / class_counts.unsqueeze(1), dim=1)
            mean_cosine_shift = (
                1.0 - F.cosine_similarity(previous, refreshed, dim=1)
            ).mean()
            raw_model.centroid_head.set_centroid_rows(0, refreshed)
            return float(mean_cosine_shift.item())
        finally:
            model.train(was_training)

    @staticmethod
    def _build_centroid_responsibilities(soft_assignments, labels):
        """构造责任度；labeled 样本固定为 known 真值，unlabeled 保留全中心 q。"""
        responsibilities = soft_assignments.float().cpu().clone()
        labels = labels.long().cpu()
        if responsibilities.size(0) != labels.numel():
            raise ValueError("Assignments and labels must contain the same number of samples.")

        labeled_mask = labels >= 0
        if labeled_mask.any():
            labeled_targets = labels[labeled_mask]
            if labeled_targets.max().item() >= responsibilities.size(1):
                raise ValueError("A labeled target is outside the centroid table.")
            responsibilities[labeled_mask] = 0.0
            responsibilities[labeled_mask, labeled_targets] = 1.0
        return responsibilities

    @staticmethod
    def _update_soft_centroids(
        features,
        responsibilities,
        old_centroids,
        update_start_idx=0,
    ):
        """从指定行开始，将非空中心更新为 spherical soft-KMeans 加权均值。"""
        features = F.normalize(features.float().cpu(), dim=1)
        responsibilities = responsibilities.float().cpu()
        old_centroids = F.normalize(old_centroids.float().cpu(), dim=1)
        if responsibilities.shape != (features.size(0), old_centroids.size(0)):
            raise ValueError("Responsibilities must have shape [num_samples, num_centroids].")

        assigned_mass = responsibilities.sum(dim=0)
        weighted_sums = torch.matmul(responsibilities.T, features)
        updated = old_centroids.clone()

        if update_start_idx < 0 or update_start_idx > old_centroids.size(0):
            raise IndexError("Centroid update_start_idx is out of bounds.")
        active_indices = torch.nonzero(
            assigned_mass[update_start_idx:] > 1e-8,
            as_tuple=False,
        ).squeeze(1) + update_start_idx
        if active_indices.numel() > 0:
            means = weighted_sums[active_indices] / assigned_mass[active_indices].unsqueeze(1)
            valid_direction = means.norm(dim=1) > 1e-8
            valid_indices = active_indices[valid_direction]
            updated[valid_indices] = F.normalize(means[valid_direction], dim=1)
        return updated

    @staticmethod
    def _soft_kmeans_objective(features, responsibilities, centroids, temperature):
        """计算带熵项的 spherical soft-KMeans 目标及其 distortion 项。"""
        features = F.normalize(features.float().cpu(), dim=1)
        responsibilities = responsibilities.float().cpu()
        centroids = F.normalize(centroids.float().cpu(), dim=1)
        distances = torch.cdist(features, centroids, p=2).pow(2)
        sample_count = max(features.size(0), 1)
        distortion = torch.sum(responsibilities * distances) / sample_count
        entropy_term = torch.sum(
            responsibilities * torch.log(responsibilities.clamp_min(1e-8))
        ) / sample_count
        objective = distortion + float(temperature) * entropy_term
        return objective, distortion

    @staticmethod
    def _assert_non_increasing(before, after, metric_name):
        """在允许浮点误差的范围内检查聚类目标没有上升。"""
        before_value = float(before.item())
        after_value = float(after.item())
        tolerance = 1e-5 * max(1.0, abs(before_value), abs(after_value))
        if after_value > before_value + tolerance:
            raise RuntimeError(
                f"{metric_name} increased: "
                f"{before_value:.8f} -> {after_value:.8f}."
            )

    def _refresh_global_soft_assignments(self, args, data, epoch):
        """执行全局 E-M-E，并保存按 dataset index 对齐的当轮固定软目标。"""
        raw = unwrap_parallel_model(self.model)
        current_centroids = raw.centroid_head.get_centroids().detach().cpu()

        payload = None
        if not getattr(args, "distributed", False) or is_main_process():
            features, indices, _ = self.extract_semi_features(data, args)
            if features is None or indices is None:
                raise RuntimeError("No semi-supervised features were extracted for soft assignment.")

            num_samples = len(data.train_semi_dataset)
            if indices.numel() != num_samples or torch.unique(indices).numel() != num_samples:
                raise RuntimeError(
                    "Global soft assignment requires exactly one feature for every semi sample."
                )
            all_labels = data.train_semi_dataset.tensors[3].detach().cpu().long()
            labels = all_labels[indices]

            first_assignments = self._compute_geometric_soft_assignments(
                args, features, current_centroids
            )
            first_responsibilities = self._build_centroid_responsibilities(
                first_assignments, labels
            )
            temperature = float(getattr(args, "assignment_temperature", 0.5))
            objective_before, distortion_before = self._soft_kmeans_objective(
                features, first_responsibilities, current_centroids, temperature
            )
            updated_centroids = self._update_soft_centroids(
                features,
                first_responsibilities,
                current_centroids,
                update_start_idx=data.n_known_cls,
            )
            objective_after_update, distortion_after_update = self._soft_kmeans_objective(
                features, first_responsibilities, updated_centroids, temperature
            )
            self._assert_non_increasing(
                distortion_before,
                distortion_after_update,
                "Centroid-update distortion",
            )
            self._assert_non_increasing(
                objective_before,
                objective_after_update,
                "Centroid-update soft KMeans objective",
            )

            final_assignments = self._compute_geometric_soft_assignments(
                args, features, updated_centroids
            )
            final_responsibilities = self._build_centroid_responsibilities(
                final_assignments, labels
            )
            objective_final, _ = self._soft_kmeans_objective(
                features, final_responsibilities, updated_centroids, temperature
            )
            self._assert_non_increasing(
                objective_after_update,
                objective_final,
                "Reassignment soft KMeans objective",
            )

            assignment_table = torch.empty_like(final_responsibilities)
            assignment_table[indices] = final_responsibilities
            if not torch.allclose(
                assignment_table.sum(dim=1),
                torch.ones(num_samples),
                atol=1e-5,
            ):
                raise RuntimeError("Epoch assignment targets are not valid probabilities.")
            payload = {
                "centroids": updated_centroids,
                "assignments": assignment_table,
            }
            avg_entropy = -torch.sum(
                final_responsibilities
                * torch.log(final_responsibilities.clamp_min(1e-8)),
                dim=1,
            ).mean()
            print(
                f"[soft_kmeans] epoch={epoch + 1} "
                f"objective={objective_before.item():.6f}->"
                f"{objective_after_update.item():.6f}->{objective_final.item():.6f} "
                f"distortion={distortion_before.item():.6f}->"
                f"{distortion_after_update.item():.6f} "
                f"updated_rows=unknown[{data.n_known_cls}:]"
            )
            print(
                f"[soft_assignment] epoch={epoch + 1} E-M-E complete "
                f"mean_entropy={avg_entropy.item():.4f} "
                f"mass={final_responsibilities.sum(dim=0).tolist()}"
            )

        barrier()
        payload = rank0_broadcast_object(payload)
        raw.centroid_head.set_centroids(payload["centroids"])
        self.epoch_assignment_targets = payload["assignments"].to(
            self.device, non_blocking=True
        )
        barrier()

    def _centroid_predict(self, dataloader):
        """按样本与唯一中心表的余弦 logits 做 argmax 分配。"""
        model = self.model
        model.eval()
        all_logits = []
        all_labels = []
        with torch.no_grad():
            for batch in tqdm(dataloader, **tqdm_kwargs(desc="Centroid prediction")):
                batch = tuple(t.to(self.device) for t in batch)
                input_ids, input_mask, segment_ids, label_ids = batch[:4]
                X = {"input_ids": input_ids, "attention_mask": input_mask, "token_type_ids": segment_ids}
                centroid_logits = model(X)["centroid_logits"]
                all_logits.append(centroid_logits)
                all_labels.append(label_ids)
        logits = torch.cat(all_logits, dim=0)
        labels = torch.cat(all_labels, dim=0)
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

    def _print_collapse_diag(self, diag, centroids, n_known, distributed):
        """打印 collapse 根因诊断：分配去向、logit margin、centroid cosine。"""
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

        centers = F.normalize(centroids.detach().float(), dim=1)
        if n_known > 0 and centers.size(0) > n_known:
            ku = torch.matmul(centers[:n_known], centers[n_known:].T).flatten()
            uu = torch.matmul(centers[n_known:], centers[n_known:].T)
            uu_mask = ~torch.eye(uu.size(0), dtype=torch.bool, device=uu.device)
            uu_vals = uu[uu_mask]
            print(
                f"[collapse_diag] centroid_cos: "
                f"known_unknown_mean={ku.mean().item():.4f} "
                f"known_unknown_max={ku.max().item():.4f} "
                f"unknown_unknown_mean={uu_vals.mean().item():.4f} "
                f"unknown_unknown_max={uu_vals.max().item():.4f}"
            )

    def _refresh_resampling_weights(self, args, data, epoch):
        """可选：按中心分配频率重建采样权重，过采样少数簇样本。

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
                    logits, _ = raw.centroid_head(feats.to(self.device))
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

    def _compute_stage3_batch_loss(
        self,
        view_one,
        view_two,
        targets,
        labeled_mask,
        assignment_targets,
        known_proto_weight,
        student_temp,
    ):
        """计算一个 Stage 3 batch 的主线损失。"""
        batch_size = targets.size(0)
        paired_view = {
            key: torch.cat([view_one[key], view_two[key]], dim=0)
            for key in view_one
        }
        paired_output = self.model(paired_view)
        features_one, features_two = paired_output["features"].split(batch_size)
        logits_one, logits_two = paired_output["centroid_logits"].split(batch_size)
        zero = logits_one.sum() * 0.0

        # 1. labeled-known 在全部中心上建立 known 类内和 known/unknown 边界。
        if labeled_mask.any():
            sup_logits = torch.cat(
                [logits_one[labeled_mask], logits_two[labeled_mask]], dim=0
            ) / student_temp
            sup_targets = torch.cat([targets[labeled_mask], targets[labeled_mask]], dim=0)
            known_proto_loss = F.cross_entropy(sup_logits, sup_targets)
        else:
            known_proto_loss = zero

        unlabeled_mask = ~labeled_mask

        # 2. 使用当轮固定的全局 q；q 越分散，原型吸引越弱，实例一致性越强。
        if unlabeled_mask.any():
            centroids = paired_output["centroids"].detach()
            assignment_targets = assignment_targets[unlabeled_mask].detach()
            if assignment_targets.shape != (
                int(unlabeled_mask.sum().item()),
                logits_one.size(1),
            ):
                raise ValueError("Batch assignment targets have an invalid shape.")
            distance_one = self._pairwise_squared_distances(
                features_one[unlabeled_mask],
                centroids,
            )
            distance_two = self._pairwise_squared_distances(
                features_two[unlabeled_mask],
                centroids,
            )
            prototype_weights = assignment_targets.square()
            concentration = prototype_weights.sum(dim=1).clamp(0.0, 1.0)
            prototype_attraction = torch.sum(
                prototype_weights * 0.5 * (distance_one + distance_two), dim=1
            )
            instance_consistency = (
                1.0
                - F.cosine_similarity(
                    features_one[unlabeled_mask], features_two[unlabeled_mask], dim=1
                )
            ).clamp_min(0.0)
            per_sample_consistency = (
                prototype_attraction
                + (1.0 - concentration) * instance_consistency
            )
            proto_consistency_loss = per_sample_consistency.mean()

            target_entropy = -torch.sum(
                assignment_targets * torch.log(assignment_targets.clamp_min(1e-8)), dim=1
            )
            target_max = assignment_targets.max(dim=1).values
            consistency_stats = {
                "assignment_target_mass": assignment_targets.sum(dim=0).detach(),
                "assignment_target_entropy_sum": target_entropy.sum().detach(),
                "assignment_target_max_sum": target_max.sum().detach(),
                "assignment_target_concentration_sum": concentration.sum().detach(),
                "assignment_target_n": assignment_targets.new_tensor(float(assignment_targets.size(0))),
            }
        else:
            proto_consistency_loss = zero
            consistency_stats = {
                "assignment_target_mass": logits_one.new_zeros(logits_one.size(1)).detach(),
                "assignment_target_entropy_sum": zero.detach(),
                "assignment_target_max_sum": zero.detach(),
                "assignment_target_concentration_sum": zero.detach(),
                "assignment_target_n": zero.detach(),
            }

        loss = (
            known_proto_weight * known_proto_loss
            + (1 - known_proto_weight) * proto_consistency_loss
        )
        metrics = {
            "known_proto_loss": known_proto_loss,
            "proto_consistency_loss": proto_consistency_loss,
            "assignment_target_mass": consistency_stats["assignment_target_mass"].detach(),
            "assignment_target_entropy_sum": consistency_stats["assignment_target_entropy_sum"].detach(),
            "assignment_target_max_sum": consistency_stats["assignment_target_max_sum"].detach(),
            "assignment_target_concentration_sum": consistency_stats[
                "assignment_target_concentration_sum"
            ].detach(),
            "assignment_target_n": consistency_stats["assignment_target_n"].detach(),
        }
        return loss, metrics, logits_two

    # ------------------------------------------------------------------ #
    # SACR：仅在手动调用时用 LLM/几何/随机策略写回 unknown 中心
    # ------------------------------------------------------------------ #
    def refresh_unknown_structure(self, args, data, epoch):
        """SACR：保留供手动调用，不参与当前 Stage 3 训练主循环。

        手动调用时，先在全部 known + unknown 动态质心上做全局软分配；只有最终
        更偏向 unknown 的样本才会进入 unknown 簇精炼，避免 hidden-known 污染 unknown。
        """
        mode = getattr(args, "refine_mode", "none")
        n_known = data.n_known_cls
        n_unknown = self.num_labels - n_known
        if n_unknown <= 0 or mode == "none":
            return

        cluster_refiner = getattr(self, "cluster_refiner", None)
        if cluster_refiner is None:
            cluster_refiner = ClusterRefiner(
                args,
                known_label_list=data.known_label_list,
                epoch=epoch,
            )
            self.cluster_refiner = cluster_refiner
        else:
            cluster_refiner.epoch = epoch
        raw = unwrap_parallel_model(self.model)

        payload = None
        if not getattr(args, "distributed", False) or is_main_process():
            unlabeled_features, data_indices, examples = self.extract_unlabeled_features(data, args)
            if unlabeled_features is not None and data_indices is not None:
                global_centroids = raw.centroid_head.get_centroids().detach().cpu()
                soft_assignments = self._compute_geometric_soft_assignments(
                    args, unlabeled_features, global_centroids
                )
                global_hard_assignments = soft_assignments.argmax(dim=1)
                unknown_mask = global_hard_assignments >= n_known
                if unknown_mask.any():
                    unknown_features = unlabeled_features[unknown_mask]
                    unknown_examples = [
                        example for example, keep in zip(examples, unknown_mask.tolist()) if keep
                    ]
                    unknown_assignments = global_hard_assignments[unknown_mask] - n_known
                    cur_unknown_centroids = global_centroids[n_known:]

                    _, refined_centroids, packets, _ = cluster_refiner.refine(
                        unknown_features,
                        unknown_examples,
                        unknown_assignments,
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
        # 不等时跳过写回，保持唯一中心表尺寸固定。
        if refined_centroids.size(0) == n_unknown:
            self._set_unknown_centroids(raw, n_known, refined_centroids)
        elif not getattr(args, "distributed", False) or is_main_process():
            print(
                f"[SACR] refined cluster count {refined_centroids.size(0)} != n_unknown "
                f"{n_unknown}; skip writeback to keep centroid table shape fixed."
            )
        self.latest_cluster_packets = payload["packets"]
        barrier()

    # ------------------------------------------------------------------ #
    # 评估（单中心 argmax + Hungarian 对齐）
    # ------------------------------------------------------------------ #
    def evaluation(self, args, data, save_results=True, plot_cm=True):
        """使用唯一中心表做簇分配，Hungarian 对齐后计算 ACC/NMI/ARI。

        所有 rank 参与前向（含 gather），只有 rank 0 计算指标与保存。
        """
        preds, labels = self._centroid_predict(data.test_dataloader)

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
    # 阶段三训练主循环（单中心 + 软分配）
    # ------------------------------------------------------------------ #
    def train(self, args, data):
        """执行阶段三的全局几何软分配 + 单中心训练。

        每个 epoch 先执行一次全局 E-M-E：分配 -> 更新动态质心 -> 再分配。
        损失结构：
          L = known_proto_weight * known_proto_loss
            + (1 - known_proto_weight) * proto_consistency_loss
        """
        n_known = data.n_known_cls
        distributed = getattr(args, "distributed", False)
        scaler = torch.cuda.amp.GradScaler()

        target_known_proto_weight = float(getattr(args, "known_proto_weight", 0.35))
        known_proto_warmup_epochs = max(
            0, int(getattr(args, "known_proto_warmup_epochs", 5))
        )
        student_temp = float(getattr(args, "student_temp", 0.2))
        assignment_temperature = float(getattr(args, "assignment_temperature", 0.5))
        if not 0.0 <= target_known_proto_weight <= 1.0:
            raise ValueError("known_proto_weight must be in [0, 1].")
        if student_temp <= 0:
            raise ValueError("student_temp must be positive.")
        if assignment_temperature <= 0:
            raise ValueError("assignment_temperature must be positive.")

        resampling_start_epoch = int(getattr(args, "resampling_start_epoch", 8))

        # 表示空间源头诊断：先看样本在 Stage 3 初始表示里是否本来就混合。
        self._run_feature_geometry_diag(args, data, tag="stage3_init")

        # 唯一正式中心表：known=labeled 均值，unknown=anchored residual seeds。
        print("Initializing centroids (known=labeled means, unknown=anchored residual seeds)...")
        self._init_centroids(args, data)
        diag_epochs = int(getattr(args, "collapse_diag_epochs", 12))
        collapse_diag_groups = self._build_collapse_diag_groups(data).to(self.device)

        for epoch in trange(int(args.num_train_epochs), **tqdm_kwargs(desc="Epoch")):
            data.set_epoch(epoch)

            # 全体样本执行 E-M-E；最终 q 固定为当前 epoch 的 batch 监督。
            self._refresh_global_soft_assignments(args, data, epoch)
            if self.epoch_assignment_targets is None:
                raise RuntimeError("Global assignment targets were not initialized.")
            if known_proto_warmup_epochs > 0:
                known_proto_weight = target_known_proto_weight * min(
                    1.0, float(epoch + 1) / known_proto_warmup_epochs
                )
            else:
                known_proto_weight = target_known_proto_weight

            # 可选：从指定 epoch 起按中心分配频率周期性重建采样权重。
            if int(getattr(args, "enable_resampling", 0)) and epoch >= resampling_start_epoch:
                refresh_now = (epoch == resampling_start_epoch) or (
                    epoch > resampling_start_epoch
                    and (epoch - resampling_start_epoch)
                    % max(1, int(args.resampling_every))
                    == 0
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

            tr_loss = tr_known_proto = tr_proto_consistency = 0.0
            nb_tr_steps = 0
            known_centroid_shift_sum = 0.0
            known_centroid_refresh_steps = 0
            running_soft_counts = torch.zeros(self.num_labels, device=self.device)
            running_hist = torch.zeros(self.num_labels, dtype=torch.long, device=self.device)
            running_assignment_target_mass = torch.zeros(self.num_labels, device=self.device)
            # entropy_sum, max_prob_sum, concentration_sum, sample_count
            running_assignment_target_aux = torch.zeros(4, device=self.device)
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

            for batch in tqdm(self.train_dataloader, **tqdm_kwargs(desc="Iteration")):
                batch = tuple(t.to(self.device) for t in batch)
                targets = batch[3]
                batch_indices = batch[5] if len(batch) > 5 else None
                if batch_indices is None:
                    raise RuntimeError("Stage 3 requires dataset indices for global q lookup.")
                labeled_mask = targets >= 0
                batch_assignment_targets = self.epoch_assignment_targets[
                    batch_indices.long()
                ]
                view_one, view_two = self.build_dual_views(args, batch)

                with torch.set_grad_enabled(True):
                    with torch.cuda.amp.autocast():
                        loss, step_metrics, logits_two = self._compute_stage3_batch_loss(
                            view_one=view_one,
                            view_two=view_two,
                            targets=targets,
                            labeled_mask=labeled_mask,
                            assignment_targets=batch_assignment_targets,
                            known_proto_weight=known_proto_weight,
                            student_temp=student_temp,
                        )

                        tr_loss += loss.item()
                        tr_known_proto += float(step_metrics["known_proto_loss"])
                        tr_proto_consistency += float(step_metrics["proto_consistency_loss"])
                        running_assignment_target_mass += step_metrics["assignment_target_mass"].float()
                        running_assignment_target_aux += torch.stack([
                            step_metrics["assignment_target_entropy_sum"].float(),
                            step_metrics["assignment_target_max_sum"].float(),
                            step_metrics["assignment_target_concentration_sum"].float(),
                            step_metrics["assignment_target_n"].float(),
                        ])

                    if not loss.requires_grad:
                        raise RuntimeError(
                            "Stage3 loss has no grad_fn before backward. "
                            f"epoch={epoch}, step={nb_tr_steps}"
                        )
                    scaler.scale(loss).backward()
                    scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), args.grad_clip)
                    scale_before_step = scaler.get_scale()
                    scaler.step(self.optimizer)
                    scaler.update()
                    optimizer_stepped = scaler.get_scale() >= scale_before_step
                    if distributed:
                        step_votes = torch.tensor(
                            [int(optimizer_stepped)], device=self.device, dtype=torch.long
                        )
                        dist.all_reduce(step_votes, op=dist.ReduceOp.SUM)
                        if step_votes.item() not in (0, get_world_size()):
                            raise RuntimeError("AMP optimizer-step status differs across ranks.")
                        optimizer_stepped = step_votes.item() == get_world_size()
                    if optimizer_stepped:
                        self.scheduler.step()
                        known_centroid_shift_sum += self._refresh_known_centroids_after_step(
                            data
                        )
                        known_centroid_refresh_steps += 1
                    self.optimizer.zero_grad()

                with torch.no_grad():
                    soft = F.softmax(logits_two.detach() / student_temp, dim=1)
                    running_soft_counts += soft.sum(dim=0)
                    running_hist += torch.bincount(
                        logits_two.detach().argmax(dim=1), minlength=self.num_labels
                    )
                    self._update_collapse_diag(
                        collapse_diag,
                        logits_two,
                        batch_indices,
                        collapse_diag_groups,
                        n_known,
                        student_temp,
                    )
                nb_tr_steps += 1

            # 跨卡聚合分配统计，仅用于日志诊断。
            counts = self._gather_counts(running_soft_counts, distributed)
            hist = self._gather_counts(running_hist.float(), distributed).long()
            assignment_target_mass = self._gather_counts(running_assignment_target_mass, distributed)
            assignment_target_aux = self._gather_counts(running_assignment_target_aux, distributed)

            denom = max(nb_tr_steps, 1)
            if not distributed or is_main_process():
                print(
                    f"train_loss: {tr_loss/denom:.4f}, "
                    f"known_proto_loss: {tr_known_proto/denom:.4f}, "
                    f"proto_consistency_loss: {tr_proto_consistency/denom:.4f}"
                )
                mean_known_shift = known_centroid_shift_sum / max(
                    known_centroid_refresh_steps, 1
                )
                print(
                    "known_centroid_sync: "
                    f"refresh_steps={known_centroid_refresh_steps} "
                    f"mean_cosine_shift={mean_known_shift:.6f}"
                )
                resample_on = epoch >= resampling_start_epoch and int(getattr(args, "enable_resampling", 0))
                print(
                    f"resample={'on' if resample_on else 'off'}, "
                    f"known_proto_w={known_proto_weight:.4f}/"
                    f"{target_known_proto_weight:.4f}"
                )
                known_hard = int(hist[:n_known].sum().item())
                unknown_hard = int(hist[n_known:].sum().item())
                print(
                    f"assign_diag: known_total={known_hard} unknown_total={unknown_hard} "
                    f"known={hist[:n_known].tolist()} | "
                    f"unknown={hist[n_known:].tolist()}"
                )
                proto_diag_epochs = int(getattr(args, "prototype_diag_epochs", 34))
                if proto_diag_epochs > 0 and epoch < proto_diag_epochs:
                    low_ratio = float(getattr(args, "prototype_diag_low_ratio", 0.05))
                    soft_total = counts.sum().clamp_min(1e-8)
                    target_total = assignment_target_mass.sum().clamp_min(1e-8)
                    soft_pct = (counts / soft_total).detach().cpu()
                    target_pct = (assignment_target_mass / target_total).detach().cpu()
                    soft_mean = counts.mean().clamp_min(1e-8)
                    target_mean = assignment_target_mass.mean().clamp_min(1e-8)
                    hard_zero = torch.nonzero(hist == 0, as_tuple=False).squeeze(-1).detach().cpu().tolist()
                    soft_low = torch.nonzero(counts < low_ratio * soft_mean, as_tuple=False).squeeze(-1).detach().cpu().tolist()
                    target_low = torch.nonzero(
                        assignment_target_mass < low_ratio * target_mean,
                        as_tuple=False,
                    ).squeeze(-1).detach().cpu().tolist()
                    n_targets = assignment_target_aux[3].clamp_min(1e-8)
                    target_entropy = float((assignment_target_aux[0] / n_targets).item())
                    target_max = float((assignment_target_aux[1] / n_targets).item())
                    target_concentration = float(
                        (assignment_target_aux[2] / n_targets).item()
                    )
                    soft_known_total = float(soft_pct[:n_known].sum().item())
                    soft_unknown_total = float(soft_pct[n_known:].sum().item())
                    target_known_total = float(target_pct[:n_known].sum().item())
                    target_unknown_total = float(target_pct[n_known:].sum().item())
                    print(
                        f"mass_diag: soft_known={soft_known_total:.4f} "
                        f"soft_unknown={soft_unknown_total:.4f} "
                        f"target_known={target_known_total:.4f} "
                        f"target_unknown={target_unknown_total:.4f} "
                        f"target_entropy={target_entropy:.4f} "
                        f"target_max={target_max:.4f} "
                        f"target_concentration={target_concentration:.4f}"
                    )
                    print(
                        f"util_diag: low_ratio={low_ratio:.3f} "
                        f"hard_zero={hard_zero} soft_low={soft_low} target_low={target_low}"
                    )
            if collapse_diag is not None:
                raw = unwrap_parallel_model(self.model)
                centroid_diag = raw.centroid_head.get_centroids().detach()
                self._print_collapse_diag(collapse_diag, centroid_diag, n_known, distributed)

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
        backbone_lr = float(args.stage3_backbone_lr)
        projection_lr = float(args.stage3_projection_lr)
        if backbone_lr <= 0 or projection_lr <= 0:
            raise ValueError("Stage 3 learning rates must be positive.")

        num_warmup_steps = int(args.warmup_proportion * self.num_train_optimization_steps)
        raw_model = unwrap_parallel_model(self.model)
        encoder = self._get_stage3_encoder(raw_model)
        trainable_modules = (
            ("backbone", encoder, backbone_lr),
            ("projection", raw_model.head, projection_lr),
        )
        no_decay = ["bias", "LayerNorm.bias", "LayerNorm.weight"]
        optimizer_grouped_parameters = []
        trainable_counts = {}
        for module_name, module, learning_rate in trainable_modules:
            named_parameters = [
                (name, parameter)
                for name, parameter in module.named_parameters()
                if parameter.requires_grad
            ]
            trainable_counts[module_name] = sum(
                parameter.numel() for _, parameter in named_parameters
            )
            for use_decay in (True, False):
                parameters = [
                    parameter
                    for name, parameter in named_parameters
                    if (not any(item in name for item in no_decay)) == use_decay
                ]
                if parameters:
                    optimizer_grouped_parameters.append(
                        {
                            "params": parameters,
                            "weight_decay": 0.01 if use_decay else 0.0,
                            "lr": learning_rate,
                        }
                    )

        if not optimizer_grouped_parameters:
            raise RuntimeError("Stage 3 optimizer has no trainable parameters.")
        if is_main_process():
            print(
                "[scheduler:stage3] "
                f"world_size={int(getattr(args, 'world_size', 1))} "
                f"steps_per_epoch={len(self.train_dataloader)} "
                f"epochs={int(args.num_train_epochs)} "
                f"total_steps={self.num_train_optimization_steps} "
                f"warmup_steps={num_warmup_steps}"
            )
            print(
                "[optimizer:stage3] "
                f"backbone_lr={backbone_lr:g} "
                f"projection_lr={projection_lr:g} "
                f"backbone_params={trainable_counts['backbone']} "
                f"projection_params={trainable_counts['projection']} "
                "classifier_frozen=True mlm_head_frozen=True"
            )
        optimizer = AdamW(optimizer_grouped_parameters, lr=projection_lr)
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
        source = unwrap_parallel_model(self.pretrained_model)
        target = unwrap_parallel_model(self.model)
        if hasattr(source, "head") and hasattr(target, "head"):
            source_head = source.head.state_dict()
            target_head = target.head.state_dict()
            shapes_match = all(
                key in target_head and target_head[key].shape == value.shape
                for key, value in source_head.items()
            )
            if shapes_match:
                target.head.load_state_dict(source_head, strict=True)
                print("[Stage 3] Projection head initialized from representation warm-up.")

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

        for batch in tqdm(dataloader, **tqdm_kwargs(desc="Extracting representation")):
            batch = tuple(t.to(self.device) for t in batch)
            input_ids, input_mask, segment_ids, label_ids = batch[:4]
            X = {"input_ids": input_ids, "attention_mask": input_mask, "token_type_ids": segment_ids}
            with torch.no_grad():
                output = model(X, output_hidden_states=use_cls)
                feature = output["hidden_states"] if use_cls else output["features"]

            total_features = torch.cat((total_features, feature))
            total_labels = torch.cat((total_labels, label_ids))

        return total_features, total_labels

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
        2. Projection head 输出（feat_dim 维）——展示 Stage 3 loss 直接作用的判别空间。
        """
        # 所有 rank 以相同顺序完成推理，只有 rank 0 执行 UMAP 与图片保存。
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
            for batch in tqdm(dataloader, **tqdm_kwargs(desc="Extracting embeddings for visualization")):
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
