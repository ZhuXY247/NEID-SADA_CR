import json
import math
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
from torch.utils.data import DataLoader
from tqdm import tqdm, trange
from transformers import AdamW, AutoTokenizer, get_linear_schedule_with_warmup
from threadpoolctl import threadpool_limits
from models import CLBert
from utils.augmentation import (
    AugmentationViewGenerator,
    select_ranked_word_mask,
)
from utils.augmentation_policy import (
    TOKEN_AUGMENTATIONS,
    effective_augmentation_ratio,
)
from utils.assignment_statistics import (
    known_conditional_confidence,
    normalized_categorical_confidence,
    unknown_conditional_confidence,
)
from utils.build_ml import build_batch_whole_word_token_spans
from utils.centroid_refinement import (
    build_anchored_known_responsibilities,
    known_soft_mean_m_step,
    reseed_unknown_rows,
    unknown_occupancy_stats,
    unknown_soft_mean_m_step,
)
from utils.geometry_diagnostics import build_true_labels_and_groups
from utils.initialization_capacity import initial_micro_cluster_count
from utils.output_paths import OutputPaths
from utils.prototype_grouping import (
    PrototypeGroupingState,
    aggregate_group_probabilities,
    canonicalize_group_ids,
)
from utils.parallel import (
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
from utils.samplers import TwoStreamBatchSampler
from utils.semantic_pairs import (
    build_reciprocal_semantic_pairs,
)
from utils.unknown_k import estimate_active_unknown_set
from utils.unknown_cluster_health import (
    UnknownClusterHealthController,
    UnknownCapacitySnapshot,
    unknown_semantic_score,
)
from utils.tools import (
    clustering_score,
    constrained_clustering_score,
    detailed_clustering_score,
    hungray_aligment,
    open_set_branch_diagnostics,
    set_seed,
    unmerged_centroid_redundancy_diagnostics,
)

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# P4 exploration-only threshold.  It is reported by the shadow observer and
# never participates in the P3 merge decision or configuration fingerprint.
P4_SHADOW_AFFINITY_FLOOR = 0.60


def stage3_scheduler_steps(args, steps_per_epoch):
    """Return the Stage-3 schedule with a horizon-independent warmup."""
    steps_per_epoch = int(steps_per_epoch)
    num_epochs = int(args.num_train_epochs)
    warmup_epochs = float(args.stage3_warmup_epochs)
    if steps_per_epoch <= 0 or num_epochs <= 0:
        raise ValueError("Stage-3 steps_per_epoch and num_train_epochs must be positive.")
    if not math.isfinite(warmup_epochs) or warmup_epochs < 0.0:
        raise ValueError("stage3_warmup_epochs must be finite and non-negative.")
    total_steps = steps_per_epoch * num_epochs
    warmup_steps = min(
        int(round(warmup_epochs * steps_per_epoch)),
        total_steps,
    )
    return total_steps, warmup_steps


class SADAModelManager:
    """管理双视图表示学习、单中心聚类、评估与结果保存。

    阶段三使用一套 non-parametric centroid buffer：
      - 初始化、全局软分配、中心更新、batch logits、测试与诊断共享同一张中心表；
      - 每个样本对全部中心计算几何软分配，删除仅由 unknown 中心吸收 unlabeled 的路由；
      - labeled-known 只在 known 行内做 CE，避免把 unknown 行持续当负类压低；
      - 每轮只构造一次 q 及其连续可靠性，中心与网络共享该加权目标；
      - unknown 中心只做 soft-mean/EMA，容量恢复与停止只由集中控制器管理；
      - anchored residual over-clustering 生成正式的过量 unknown 微质心；
      - 微质心独立 EMA 更新，prototype-to-group 映射负责动态类别发现；
      - 所有增强策略共享同一套干净近邻多正样本目标；SADA 不参与
        q、中心更新、近邻判断或健康控制，只提供语义保持视图。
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
        """开放 encoder、实际使用的表示头与 context，冻结分类输出头。"""
        raw_model = unwrap_parallel_model(model)
        raw_model.backbone.requires_grad_(False)
        cls._get_stage3_encoder(raw_model).requires_grad_(True)
        raw_model.head.requires_grad_(raw_model.cluster_feature_mode == "projection")
        raw_model.context_pooler.requires_grad_(True)
        raw_model.classifier.requires_grad_(False)

    def __init__(
        self,
        args,
        data,
        pretrained_model=None,
        sada_token_masks=None,
    ):
        """初始化阶段三训练所需模型、增强器与状态。"""
        set_seed(args.seed)
        self.args = args
        if getattr(args, "distributed", False):
            self.device = args.device
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.num_true_labels = int(data.num_labels)
        self.n_known_cls = int(data.n_known_cls)
        self.with_speaker = bool(int(getattr(args, "with_speaker", 0)))
        capacity_mode = str(getattr(args, "unknown_k_mode", "estimate"))
        configured_unknown = int(getattr(args, "unknown_prototype_count", 0))
        if capacity_mode not in {"estimate", "fixed"}:
            raise ValueError("unknown_k_mode must be 'estimate' or 'fixed'.")
        if configured_unknown < 0:
            raise ValueError("unknown_prototype_count must be non-negative.")
        if capacity_mode == "estimate":
            # One provisional row is only a construction placeholder; the
            # configured fixed-K ablation cannot influence estimate mode.
            self.n_unknown_prototypes = 1
        else:
            if configured_unknown <= 0:
                raise ValueError(
                    "fixed unknown_k_mode requires a positive "
                    "unknown_prototype_count. Zero never falls back to the "
                    "oracle number of unknown labels."
                )
            self.n_unknown_prototypes = configured_unknown
        if self.n_unknown_prototypes <= 0:
            raise ValueError(
                "Stage 3 discovery requires at least one unknown prototype."
            )
        self.num_prototypes = self.n_known_cls + self.n_unknown_prototypes
        # Internal compatibility alias: this is now prototype capacity, never
        # the oracle number of semantic labels.
        self.num_labels = self.num_prototypes
        self.model = CLBert(
            args.bert_model,
            device=self.device,
            num_labels=self.num_prototypes,
            n_known=self.n_known_cls,
            classifier_num_labels=max(self.n_known_cls, 1),
            feat_dim=args.feat_dim,
            context_fusion_enabled=bool(
                int(getattr(args, "context_fusion_enabled", 1))
            ),
            with_speaker=self.with_speaker,
            cluster_feature_mode="projection",
        )
        self._configure_stage3_trainable_modules(self.model)
        self.model = self.model.to(self.device)
        # Dynamic unknown-capacity discovery must finish before DDP captures
        # the centroid buffers.  ``train`` wraps the model immediately after
        # rank-synchronous centroid initialization.
        self._model_wrapped = False

        if pretrained_model is None:
            raise ValueError("Stage 3 requires the pretrained model produced by the preceding stages.")
        self.pretrained_model = pretrained_model
        self.load_pretrained_model()

        self.sada_token_masks = sada_token_masks
        self.train_dataloader = self.build_train_dataloader(args, data)
        steps_per_epoch = len(self.train_dataloader)
        if steps_per_epoch <= 0:
            raise ValueError("Stage 3 train dataloader must contain at least one batch.")
        (
            self.num_train_optimization_steps,
            self.num_stage3_warmup_steps,
        ) = stage3_scheduler_steps(args, steps_per_epoch)
        # Step 1.5 and centroid discovery have different objectives and never
        # share optimizer momentum or scheduler progress.
        self.optimizer = None
        self.scheduler = None
        self.tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
        self.mask_token_id = self.tokenizer.mask_token_id
        self.generator = AugmentationViewGenerator(self.tokenizer, args.seed)
        self.output_paths = OutputPaths(args)
        self.epoch_assignment_targets = None
        self.epoch_assignment_weights = None
        self.epoch_novelty_scores = None
        self.epoch_semantic_pair_indices = None
        self.epoch_semantic_pair_weights = None
        self.epoch_semantic_pair_stats = None
        self.novelty_anchor_table = None
        self.augmentation_rate_history = []
        self.prototype_grouping_state = PrototypeGroupingState(
            self.n_unknown_prototypes
        )

        # evaluation() 默认每轮都会更新，仅用于观察训练曲线；测试标签
        # 不参与 checkpoint 选择，最终保留最后一个健康完成轮次。
        self.test_results = None

    @classmethod
    def from_inference_bundle(cls, args, data, bundle_dir):
        """Build an evaluation-only manager from a completed Stage-3 bundle.

        This path intentionally bypasses ``__init__`` so it cannot construct a
        training dataloader, optimizer, scheduler, Stage-2 mask table, or any
        train-time controller.
        """
        bundle_dir = os.path.abspath(bundle_dir)
        components_path = os.path.join(bundle_dir, "stage3_components.pt")
        metadata_path = os.path.join(bundle_dir, "inference_config.json")
        with open(metadata_path, "r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        components = torch.load(components_path, map_location="cpu")

        expected_all_labels = [str(label) for label in data.all_label_list]
        expected_known_labels = [str(label) for label in data.known_label_list]
        bundle_all_labels = [str(label) for label in metadata.get("all_labels", [])]
        bundle_known_labels = [
            str(label) for label in metadata.get("known_labels", [])
        ]
        n_known = int(components.get("n_known", -1))
        num_prototypes = int(components.get("num_labels", -1))
        num_unknown = int(
            components.get("num_unknown_prototypes", num_prototypes - n_known)
        )
        mismatches = []
        if bundle_all_labels != expected_all_labels:
            mismatches.append("all-label ordering")
        if bundle_known_labels != expected_known_labels:
            mismatches.append("known-label split/order")
        if n_known != int(data.n_known_cls):
            mismatches.append(
                f"known-class count bundle={n_known} data={data.n_known_cls}"
            )
        for metadata_key, argument_name, normalizer in (
            ("input_strategy", "input_strategy", str),
            ("with_speaker", "with_speaker", int),
            ("max_seq_length", "internal_max_seq_length", int),
            ("view_strategy", "view_strategy", str),
        ):
            if metadata_key not in metadata:
                continue
            saved = normalizer(metadata[metadata_key])
            current = normalizer(getattr(args, argument_name))
            if saved != current:
                mismatches.append(
                    f"{argument_name} bundle={saved!r} args={current!r}"
                )
        component_checks = (
            ("feat_dim", int(getattr(args, "feat_dim")), int(components["feat_dim"])),
            (
                "context_fusion_enabled",
                int(getattr(args, "context_fusion_enabled")),
                int(bool(components.get("context_fusion_enabled", False))),
            ),
        )
        for name, current, saved in component_checks:
            if current != saved:
                mismatches.append(f"{name} bundle={saved} args={current}")
        configured_unknown = int(getattr(args, "unknown_prototype_count", 0))
        if (
            str(getattr(args, "unknown_k_mode", "estimate")) == "fixed"
            and configured_unknown != num_unknown
        ):
            mismatches.append(
                "unknown_prototype_count "
                f"bundle={num_unknown} args={configured_unknown}"
            )

        output_paths = OutputPaths(args)
        saved_fingerprint = metadata.get("config_fingerprint")
        if (
            saved_fingerprint is not None
            and str(saved_fingerprint) != output_paths.config_fingerprint()
        ):
            mismatches.append(
                "config_fingerprint "
                f"bundle={saved_fingerprint} args={output_paths.config_fingerprint()}"
            )
        if mismatches:
            raise ValueError(
                "Stage-3 inference bundle is incompatible with the requested "
                "evaluation data/config: " + "; ".join(mismatches)
            )

        manager = cls.__new__(cls)
        manager.args = args
        manager.device = args.device
        manager.with_speaker = bool(int(getattr(args, "with_speaker", 0)))
        manager.model = CLBert.load_inference_bundle(
            bundle_dir, device=manager.device
        )
        manager.model = wrap_model(
            manager.model,
            manager.device,
            distributed=getattr(args, "distributed", False),
        )
        manager._model_wrapped = True
        # Data already loaded the original training tokenizer from run_config.
        # Re-loading from the bundle root breaks on older Transformers because
        # its model config lives in bundle/backbone/config.json.
        manager.tokenizer = getattr(data, "_tokenizer", None)
        if manager.tokenizer is None:
            manager.tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
        manager.output_paths = output_paths
        manager.num_labels = num_prototypes
        manager.num_prototypes = num_prototypes
        manager.num_true_labels = int(
            components.get("num_true_labels", len(expected_all_labels))
        )
        manager.n_known_cls = n_known
        manager.n_unknown_prototypes = num_unknown
        manager.augmentation_rate_history = []
        manager.saved_realized_token_change_rate = metadata.get(
            "realized_token_change_rate"
        )
        manager.evaluation_source_bundle = bundle_dir
        manager.stage3_run_summary = {
            "selected_epoch": metadata.get("stage3_selected_epoch"),
            "checkpoint_selection_metric": metadata.get(
                "checkpoint_selection_metric"
            ),
            "estimated_unknown_k": int(
                components.get(
                    "estimated_unknown_k",
                    unwrap_parallel_model(manager.model)
                    .centroid_head.num_unknown_groups,
                )
            ),
            "unknown_group_ids": unwrap_parallel_model(manager.model)
            .centroid_head.get_unknown_group_ids()
            .detach()
            .cpu()
            .tolist(),
            "evaluation_source_bundle": bundle_dir,
        }
        manager.test_results = None
        return manager

    def build_train_dataloader(self, args, data):
        """Build a two-stream loader with exact unlabeled epoch coverage."""
        all_labels = data.train_semi_dataset.tensors[3].numpy()
        n_labeled = int((all_labels >= 0).sum())
        if n_labeled == 0:
            return data.train_semi_train_dataloader
        labeled_batch_size = int(
            round(float(args.train_batch_size) * float(
                getattr(args, "stage3_labeled_batch_ratio", 0.10)
            ))
        )
        labeled_batch_size = min(max(labeled_batch_size, 1), int(args.train_batch_size) - 1)
        rank = get_rank() if getattr(args, "distributed", False) else 0
        world_size = get_world_size() if getattr(args, "distributed", False) else 1
        batch_sampler = TwoStreamBatchSampler(
            all_labels,
            batch_size=int(args.train_batch_size),
            labeled_batch_size=labeled_batch_size,
            seed=int(args.seed),
            rank=rank,
            world_size=world_size,
        )
        return DataLoader(
            data.train_semi_dataset,
            batch_sampler=batch_sampler,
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
        view_speaker_ids = (
            batch[6].clone()
            if self.with_speaker and len(batch) > 6
            else None
        )

        def base_view(ids=view_input_ids, mask=view_attention_mask):
            view = {
                "input_ids": ids,
                "attention_mask": mask,
                "token_type_ids": view_token_type_ids,
                "special_tokens_mask": aug_special_tokens_mask,
            }
            if view_speaker_ids is not None:
                view["speaker_ids"] = view_speaker_ids
            return view

        if args.view_strategy == "random_replace":
            return base_view(
                self.generator.random_token_replace(
                    aug_input_ids.cpu(), effective_augmentation_ratio(args)
                ).to(self.device)
            )

        if args.view_strategy == "random_mask":
            word_spans = build_batch_whole_word_token_spans(
                aug_input_ids.cpu(), aug_special_tokens_mask.cpu(), self.tokenizer
            )
            max_words = max((len(spans) for spans in word_spans), default=1)
            random_scores = torch.rand(
                len(word_spans), max_words, device=self.device
            )
            valid_words = torch.zeros_like(random_scores)
            word_segments = torch.zeros_like(random_scores, dtype=torch.long)
            for batch_idx, spans in enumerate(word_spans):
                for word_idx, span in enumerate(spans):
                    valid_words[batch_idx, word_idx] = 1
                    word_segments[batch_idx, word_idx] = int(
                        view_token_type_ids[batch_idx, span[0]].item()
                    )
            if str(args.input_strategy).upper() == "ORIGINAL":
                word_segments.fill_(1)
            ratio = effective_augmentation_ratio(args)
            selected = select_ranked_word_mask(
                random_scores,
                valid_words,
                ratio,
                word_segment_ids=word_segments,
            )
            for batch_idx, spans in enumerate(word_spans):
                for word_idx, span in enumerate(spans):
                    if selected[batch_idx, word_idx] > 0:
                        view_input_ids[batch_idx, span] = self.mask_token_id
            return base_view()

        if args.view_strategy == "context_dropout":
            drop_prob = float(getattr(args, "context_dropout_prob", 0.20))
            sep_id = self.tokenizer.sep_token_id
            for batch_idx in range(view_input_ids.size(0)):
                seps = torch.nonzero(
                    view_input_ids[batch_idx].eq(sep_id), as_tuple=False
                ).squeeze(1)
                if seps.numel() < 3:
                    continue
                if torch.rand((), device=self.device) < drop_prob:
                    view_attention_mask[batch_idx, 1 : int(seps[0])] = 0
                if torch.rand((), device=self.device) < drop_prob:
                    view_attention_mask[
                        batch_idx, int(seps[1]) + 1 : int(seps[2])
                    ] = 0
            return base_view()

        if args.view_strategy == "random_swap":
            return base_view(
                self.generator.random_token_swap(
                    aug_input_ids.cpu(), effective_augmentation_ratio(args)
                ).to(self.device)
            )

        if args.view_strategy in {"none", "dropout"}:
            return base_view()

        if args.view_strategy != "SADA":
            raise NotImplementedError(f"View strategy {args.view_strategy} not implemented!")

        if self.mask_token_id is None:
            raise ValueError("Tokenizer does not define a [MASK] token for whole-word masking.")
        if self.sada_token_masks is None:
            raise RuntimeError(
                "SADA requires the immutable token-mask artifact produced by Stage 2."
            )
        if len(batch) <= 5:
            raise RuntimeError("Cached SADA masks require semi dataset indices.")
        cached = self.sada_token_masks[batch[5].detach().cpu().long()].to(
            self.device
        )
        cached = cached & aug_attention_mask.bool() & ~aug_special_tokens_mask.bool()
        view_input_ids[cached] = self.mask_token_id
        return base_view()

    def build_dual_views(self, args, batch):
        """为同一样本生成两份增强视图。

        SADA 模式下：
          view_one — Stage 2 固化的语义感知 token mask
          view_two — 原始输入（不做任何增强），作为干净锚点，蒸馏中作 teacher

        token 增强统一使用“增强 + 干净”协议；dropout 使用两份
        相同 token 产生独立随机前向；none 在 loss 端只执行一次干净
        前向并复用其结果，不构造双视图增强。
        """
        view_one = self.build_input_view(args, batch)

        if args.view_strategy in TOKEN_AUGMENTATIONS:
            # All ratio-controlled methods use the same augmented-vs-clean
            # protocol.  Their comparison therefore isolates which tokens are
            # changed, not whether one method happened to retain a clean view.
            view_two = {
                "input_ids": batch[0].clone(),
                "attention_mask": batch[1].clone(),
                "token_type_ids": batch[2].clone(),
                "special_tokens_mask": batch[4].clone(),
            }
            if self.with_speaker and len(batch) > 6:
                view_two["speaker_ids"] = batch[6].clone()
        else:
            view_two = self.build_input_view(args, batch)

        active = view_one["attention_mask"].bool() | view_two["attention_mask"].bool()
        active_columns = torch.nonzero(active.any(dim=0), as_tuple=False).squeeze(1)
        if active_columns.numel() > 0:
            effective_length = int(active_columns[-1].item()) + 1
            for view in (view_one, view_two):
                for key, value in list(view.items()):
                    if value.dim() == 2 and value.size(1) >= effective_length:
                        view[key] = value[:, :effective_length]

        return view_one, view_two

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
                input_ids, input_mask, segment_ids, _, special_mask, batch_indices = batch[:6]
                X = {
                    "input_ids": input_ids,
                    "attention_mask": input_mask,
                    "token_type_ids": segment_ids,
                    "special_tokens_mask": special_mask,
                }
                if self.with_speaker:
                    X["speaker_ids"] = batch[6]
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

    def _p4_shadow_grouping_diagnostics(
        self,
        grouping_update,
        *,
        semantic_enabled,
        semantic_shadow_mode=False,
        merge_threshold,
        min_relative_margin,
    ):
        """Report P4 candidate gates without changing P3 grouping decisions.

        P4 is intentionally rolled back.  This observer reconstructs the
        exploratory ``agree/conflict/weak/unobserved`` table from the current
        P3 semantic cache and reports which already accepted edges P4 would
        have blocked.  It never updates preference streaks or group ids.
        """
        decisions = list(grouping_update.assignment_decisions)
        evidence = getattr(self.prototype_grouping_state, "semantic_evidence", {})
        accepted_pairs = {
            tuple(sorted((tuple(left), tuple(right))))
            for left, right in grouping_update.assignment_accepted_group_pairs
        }
        floor = max(float(merge_threshold), P4_SHADOW_AFFINITY_FLOOR)
        state_counts = Counter()
        reason_counts = Counter()
        accepted_state_counts = Counter()
        accepted_blocked_counts = Counter()
        state_affinity = {}
        gate_pass = 0
        margin_pass = 0
        floor_pass = 0
        observed = 0
        unobserved = 0
        accepted_blocked = 0
        shadow_rows = []

        for decision in decisions:
            left = tuple(decision["left_group"])
            right = tuple(decision["right_group"])
            pair = tuple(sorted((left, right)))
            observed_pair = bool(semantic_enabled and pair in evidence)
            raw_state = str(decision.get("semantic_state", "missing"))
            if not bool(semantic_enabled):
                state = "disabled"
            elif raw_state in ("agree", "conflict"):
                state = raw_state
            elif observed_pair:
                state = "weak"
            else:
                state = "unobserved"

            affinity = float(decision["affinity"])
            margins_passed = (
                float(decision["left_margin"]) >= float(min_relative_margin)
                and float(decision["right_margin"]) >= float(min_relative_margin)
            )
            absolute_floor_passed = affinity >= floor
            if margins_passed:
                margin_pass += 1
            if absolute_floor_passed:
                floor_pass += 1

            if bool(semantic_shadow_mode) and state in ("agree", "conflict"):
                p4_gate_passed = margins_passed and absolute_floor_passed
                reason = (
                    "shadow_floor_pass"
                    if p4_gate_passed
                    else "shadow_floor_or_margin_reject"
                )
            elif state == "agree":
                p4_gate_passed = True
                reason = "agree_base_threshold"
            elif state == "conflict":
                p4_gate_passed = False
                reason = "conflict_veto"
            elif state == "weak":
                p4_gate_passed = margins_passed and absolute_floor_passed
                reason = (
                    "weak_floor_pass"
                    if p4_gate_passed
                    else "weak_floor_or_margin_reject"
                )
            elif state == "unobserved":
                p4_gate_passed = False
                reason = "awaiting_fresh_semantic_audit"
            else:
                p4_gate_passed = margins_passed and absolute_floor_passed
                reason = (
                    "disabled_floor_pass"
                    if p4_gate_passed
                    else "disabled_floor_or_margin_reject"
                )

            state_counts[state] += 1
            reason_counts[reason] += 1
            if state == "weak" or state == "agree" or state == "conflict":
                observed += 1
            elif state == "unobserved":
                unobserved += 1
            if p4_gate_passed:
                gate_pass += 1
            summary = state_affinity.setdefault(
                state, {"count": 0, "sum": 0.0, "min": affinity, "max": affinity}
            )
            summary["count"] += 1
            summary["sum"] += affinity
            summary["min"] = min(summary["min"], affinity)
            summary["max"] = max(summary["max"], affinity)

            if pair in accepted_pairs:
                accepted_state_counts[state] += 1
                if not p4_gate_passed:
                    accepted_blocked += 1
                    accepted_blocked_counts[state] += 1
            shadow_rows.append(
                {
                    "left_group": left,
                    "right_group": right,
                    "affinity": round(affinity, 6),
                    "state": state,
                    "observed": int(observed_pair),
                    "margin_pass": int(margins_passed),
                    "floor_pass": int(absolute_floor_passed),
                    "p4_gate": int(p4_gate_passed),
                    "reason": reason,
                    "p3_decision": decision.get("decision", ""),
                }
            )

        for summary in state_affinity.values():
            summary["mean"] = round(
                summary.pop("sum") / max(summary["count"], 1), 6
            )
            summary["min"] = round(summary["min"], 6)
            summary["max"] = round(summary["max"], 6)

        return {
            "floor": round(floor, 6),
            "candidate_count": len(decisions),
            "observed_count": int(observed),
            "unobserved_count": int(unobserved),
            "state_counts": dict(sorted(state_counts.items())),
            "reason_counts": dict(sorted(reason_counts.items())),
            "margin_pass_count": int(margin_pass),
            "floor_pass_count": int(floor_pass),
            "gate_pass_count": int(gate_pass),
            "gate_pass_rate": round(gate_pass / max(len(decisions), 1), 6),
            "accepted_state_counts": dict(sorted(accepted_state_counts.items())),
            "accepted_blocked_count": int(accepted_blocked),
            "accepted_blocked_state_counts": dict(
                sorted(accepted_blocked_counts.items())
            ),
            "state_affinity": dict(sorted(state_affinity.items())),
            "decisions": shadow_rows,
        }

    @staticmethod
    def _group_edge_oracle_diagnostics(
        group_pairs,
        assignments,
        n_known,
        true_labels,
        true_groups,
    ):
        """Score logical-group edges by dominant unknown label for diagnostics."""
        pairs = tuple(
            (
                tuple(int(row) for row in left),
                tuple(int(row) for row in right),
            )
            for left, right in group_pairs
        )
        if not pairs:
            return {"pairs": 0, "same": 0, "purity": 0.0, "details": ()}
        unknown = assignments[:, int(n_known) :]
        hard_micro = unknown.argmax(dim=1).cpu()
        labels = torch.as_tensor(true_labels, dtype=torch.long).cpu()
        groups = torch.as_tensor(true_groups, dtype=torch.long).cpu()
        dominant = {}
        for group in {members for pair in pairs for members in pair}:
            member_mask = torch.zeros_like(hard_micro, dtype=torch.bool)
            for micro in group:
                member_mask |= hard_micro == int(micro)
            mask = member_mask & (groups == 1) & (labels >= 0)
            if not bool(mask.any()):
                continue
            values, counts = torch.unique(labels[mask], return_counts=True)
            best = int(counts.argmax())
            dominant[group] = (
                int(values[best]),
                float(counts[best].item() / counts.sum().item()),
                int(counts.sum().item()),
            )
        valid = 0
        same = 0
        details = []
        for left, right in pairs:
            left_info = dominant.get(left)
            right_info = dominant.get(right)
            if left_info is None or right_info is None:
                details.append((left, right, -1, -1, 0, 0.0, 0.0))
                continue
            is_same = int(left_info[0] == right_info[0])
            valid += 1
            same += is_same
            details.append(
                (
                    left,
                    right,
                    left_info[0],
                    right_info[0],
                    is_same,
                    left_info[1],
                    right_info[1],
                )
            )
        return {
            "pairs": int(valid),
            "same": int(same),
            "purity": float(same / max(valid, 1)),
            "details": tuple(details),
        }

    @staticmethod
    def _assignment_edge_oracle_diagnostics(
        micro_pairs,
        assignments,
        n_known,
        true_labels,
        true_groups,
    ):
        """Compatibility wrapper for singleton micro-edge diagnostics."""
        return SADAModelManager._group_edge_oracle_diagnostics(
            tuple(((int(left),), (int(right),)) for left, right in micro_pairs),
            assignments,
            n_known,
            true_labels,
            true_groups,
        )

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
                input_ids, input_mask, segment_ids, _, special_mask, batch_indices = batch[:6]
                X = {
                    "input_ids": input_ids,
                    "attention_mask": input_mask,
                    "token_type_ids": segment_ids,
                    "special_tokens_mask": special_mask,
                }
                if self.with_speaker:
                    X["speaker_ids"] = batch[6]
                outputs = raw_model(X, output_hidden_states=want_cls)
                idx_cpu = batch_indices.detach().cpu().long()
                batch_true = true_labels_all[idx_cpu]
                valid = batch_true >= 0
                if not valid.any():
                    continue

                true_labels.append(batch_true[valid])
                groups.append(groups_all[idx_cpu][valid])
                proj_features.append(
                    outputs.get("projected_features", outputs["features"])
                    .detach()
                    .cpu()[valid]
                )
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

        n_clusters = min(self.num_true_labels, n)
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
        estimate_capacity = str(
            getattr(args, "unknown_k_mode", "estimate")
        ) == "estimate"
        configured_unknown = int(
            getattr(args, "unknown_prototype_count", 0)
        )
        if (
            semi_feats is None
            or known_vecs is None
            or n_known <= 0
            or (not estimate_capacity and configured_unknown <= 0)
            or semi_feats.size(0) <= n_known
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

        overcluster_factor = int(getattr(args, "init_overcluster_factor", 3))
        configured_micro_count = int(
            getattr(args, "init_micro_cluster_count", 60)
        )
        if configured_micro_count < 0:
            raise ValueError("init_micro_cluster_count must be non-negative.")
        if configured_micro_count > 0:
            # Explicit model capacity is an experimental hyperparameter, not
            # an oracle derived from the test set's total intent count.
            micro_count = min(
                int(features.size(0)),
                max(
                    1 if estimate_capacity else int(configured_unknown),
                    configured_micro_count,
                ),
            )
        else:
            # Keep the factor-based ablation, but derive it only from known
            # training information when the explicit count is disabled.
            micro_count = initial_micro_cluster_count(
                num_samples=features.size(0),
                reference_class_count=n_known,
                n_unknown_prototypes=(
                    1 if estimate_capacity else configured_unknown
                ),
                overcluster_factor=overcluster_factor,
            )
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
        positive_candidate_count = int(candidate_ids.numel())
        if positive_candidate_count == 0:
            raise RuntimeError(
                "Dynamic unknown initialization found no micro-cluster outside "
                "the labeled-known support. Improve the representation or "
                "adjust init_known_radius_quantile; negative-residual seeds "
                "are never used as fallback."
            )
        if not estimate_capacity and positive_candidate_count < configured_unknown:
            raise RuntimeError(
                "Fixed unknown capacity exceeds reliable initialization support: "
                f"positive_candidates={positive_candidate_count}, "
                f"requested={configured_unknown}. Negative-residual seeds are "
                "never used as fallback."
            )

        candidate_residual = residual_scores[candidate_ids]
        residual_weight = candidate_residual - candidate_residual.min() + 1e-4
        # Head classes produce many dense micro-clusters.  Rewarding raw support
        # therefore lets one large intent monopolize the finite unknown seeds.
        # A bounded inverse-density correction gives a small non-redundant tail
        # mode a fair candidate rank without imposing equal final capacities.
        candidate_mass = micro_mass[candidate_ids].clamp_min(1.0)
        median_mass = candidate_mass.median().clamp_min(1.0)
        density_correction = torch.sqrt(median_mass / candidate_mass).clamp(
            2.0 / 3.0, 1.5
        )
        quality = residual_weight * density_correction
        if estimate_capacity:
            # Every reliable local mode remains eligible.  There is no top-N
            # truncation, so a small non-redundant tail mode cannot be evicted
            # merely because head modes consumed a configured slot budget.
            selected_ids = candidate_ids.clone()
        else:
            selected_positions = [int(torch.argmax(quality).item())]
            while len(selected_positions) < configured_unknown:
                selected_centers = micro_centroids[
                    candidate_ids[selected_positions]
                ]
                candidate_spread = self._pairwise_squared_distances(
                    micro_centroids[candidate_ids], selected_centers
                ).min(dim=1).values
                score = quality * candidate_spread
                score[selected_positions] = -1.0
                selected_positions.append(int(torch.argmax(score).item()))
            selected_ids = candidate_ids[selected_positions]
        n_unknown = int(selected_ids.numel())
        unknown_centroids = micro_centroids[selected_ids]

        all_centroids = torch.cat([known_vecs, unknown_centroids], dim=0)
        refine_steps = max(1, int(getattr(args, "init_refine_steps", 3)))
        assignment_temperature = float(getattr(args, "assignment_temperature", 0.2))
        for _ in range(refine_steps):
            init_costs = self._pairwise_squared_distances(features, all_centroids)
            assignments, novelty = self._novelty_gated_assignments(
                args,
                init_costs,
                labels,
                n_known,
                assignment_temperature,
            )
            assignment_weights = unknown_conditional_confidence(
                assignments, n_known
            )
            assignment_weights[labels >= 0] = 1.0
            candidate_centroids = self._update_soft_centroids(
                features,
                assignments * assignment_weights.unsqueeze(1),
                all_centroids,
                update_start_idx=n_known,
            )
            seed_momentum = float(getattr(args, "init_seed_momentum", 0.7))
            candidate_centroids[n_known:] = F.normalize(
                seed_momentum * all_centroids[n_known:]
                + (1.0 - seed_momentum) * candidate_centroids[n_known:],
                dim=1,
            )
            all_centroids = candidate_centroids

        init_costs = self._pairwise_squared_distances(features, all_centroids)
        assignments, novelty = self._novelty_gated_assignments(
            args,
            init_costs,
            labels,
            n_known,
            assignment_temperature,
        )
        assignment_weights = unknown_conditional_confidence(assignments, n_known)
        assignment_weights[labels >= 0] = 1.0
        assigned_mass = (
            assignments * assignment_weights.unsqueeze(1)
        ).sum(dim=0)
        reseeded = []
        pruned_rows = []
        if estimate_capacity:
            decision = estimate_active_unknown_set(
                all_centroids,
                assigned_mass,
                n_known,
                duplicate_similarity=float(
                    getattr(args, "unknown_k_duplicate_similarity", 0.97)
                ),
                low_mass_ratio=float(
                    getattr(args, "unknown_k_low_mass_ratio", 0.02)
                ),
            )
            active_rows = torch.tensor(
                decision.active_unknown_rows, dtype=torch.long
            )
            if active_rows.numel() == 0:
                raise RuntimeError(
                    "Dynamic unknown initialization pruned every reliable "
                    "candidate; no active unknown micro-centroid remains."
                )
            inactive = sorted(
                set(range(n_unknown)) - set(active_rows.tolist())
            )
            pruned_rows = inactive
            selected_ids = selected_ids[active_rows]
            all_centroids = torch.cat(
                [known_vecs, all_centroids[n_known:][active_rows]], dim=0
            )
            n_unknown = int(active_rows.numel())
            init_costs = self._pairwise_squared_distances(features, all_centroids)
            assignments, novelty = self._novelty_gated_assignments(
                args,
                init_costs,
                labels,
                n_known,
                assignment_temperature,
            )
            assignment_weights = unknown_conditional_confidence(
                assignments, n_known
            )
            assignment_weights[labels >= 0] = 1.0
            assigned_mass = (
                assignments * assignment_weights.unsqueeze(1)
            ).sum(dim=0)
        else:
            duplicate_threshold = float(
                getattr(args, "init_duplicate_similarity", 0.98)
            )
            if not 0.0 <= duplicate_threshold < 1.0:
                raise ValueError("init_duplicate_similarity must be in [0, 1).")
            min_mass_ratio = float(getattr(args, "init_min_mass_ratio", 0.01))
            if min_mass_ratio < 0.0:
                raise ValueError("init_min_mass_ratio must be non-negative.")
            unknown_mean_mass = assigned_mass[n_known:].mean().clamp_min(1e-8)
            minimum_mass = unknown_mean_mass * min_mass_ratio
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
                        key=lambda row: float(
                            assigned_mass[n_known + row].item()
                        ),
                    )
                    reason = "low_mass"
                elif float(max_similarity.item()) > duplicate_threshold:
                    left = int(flat_index.item() // n_unknown)
                    right = int(flat_index.item() % n_unknown)
                    loser = (
                        left
                        if assigned_mass[n_known + left]
                        < assigned_mass[n_known + right]
                        else right
                    )
                    reason = "overlap"
                else:
                    break
                distance_to_active = self._pairwise_squared_distances(
                    micro_centroids[candidate_ids], all_centroids
                ).min(dim=1).values
                replacement_position = int(
                    torch.argmax(quality * distance_to_active).item()
                )
                all_centroids[n_known + loser] = micro_centroids[
                    candidate_ids[replacement_position]
                ]
                reseeded.append((loser, reason))
                reseeded_rows.add(loser)
                init_costs = self._pairwise_squared_distances(
                    features, all_centroids
                )
                assignments, novelty = self._novelty_gated_assignments(
                    args,
                    init_costs,
                    labels,
                    n_known,
                    assignment_temperature,
                )
                assignment_weights = unknown_conditional_confidence(
                    assignments, n_known
                )
                assignment_weights[labels >= 0] = 1.0
                assigned_mass = (
                    assignments * assignment_weights.unsqueeze(1)
                ).sum(dim=0)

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
            f"micro_clusters={micro_count} "
            f"configured_micro_clusters={configured_micro_count} "
            f"known_reference_classes={n_known} "
            f"capacity_mode={'estimate' if estimate_capacity else 'fixed'} "
            f"configured_unknown_prototypes={configured_unknown} "
            f"realized_unknown_prototypes={n_unknown} "
            f"positive_residual_candidates={positive_candidate_count} "
            f"active_set_pruned_rows={pruned_rows} "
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

    def _apply_resolved_unknown_capacity(self, num_unknown):
        """Commit the rank-synchronous initialization capacity before DDP."""
        if self._model_wrapped:
            raise RuntimeError(
                "Unknown capacity must be resolved before parallel wrapping."
            )
        num_unknown = int(num_unknown)
        if num_unknown <= 0:
            raise ValueError("Resolved unknown capacity must be positive.")
        raw = unwrap_parallel_model(self.model)
        raw.centroid_head.resize_unknown_capacity(num_unknown)
        raw.num_labels = self.n_known_cls + num_unknown
        self.n_unknown_prototypes = num_unknown
        self.num_prototypes = self.n_known_cls + num_unknown
        self.num_labels = self.num_prototypes
        self.prototype_grouping_state = PrototypeGroupingState(num_unknown)

    def _init_centroids(self, args, data):
        """初始化唯一中心表：known 使用 labeled 均值，unknown 使用 anchored residual seeds。"""
        raw = unwrap_parallel_model(self.model)
        n_known = data.n_known_cls
        known_vecs = None

        # known 中心：labeled 样本在当前聚类空间中的均值
        if n_known > 0:
            with torch.no_grad():
                feats, labels = self.get_global_features_labels(
                    data.train_labeled_full_dataloader, self.model, args
                )
            known_vecs = torch.zeros(
                n_known, raw.centroid_head.feat_dim, device=self.device
            )
            for k in range(n_known):
                m = labels == k
                if not m.any():
                    raise RuntimeError(f"Known class {k} has no labeled sample for initialization.")
                known_vecs[k] = F.normalize(feats[m].mean(dim=0), dim=0)

        # unknown 中心：rank0 临时 over-cluster 后选取 residual seeds，再广播正式中心。
        unknown_centroids = None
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
            realized_unknown = int(seeded["centroids"].size(0))
            self._log_unknown_init_composition(
                seeded["assignments"],
                seeded["examples"],
                realized_unknown,
                data,
            )
            payload = {
                "centroids": seeded["centroids"].cpu(),
                "num_unknown": realized_unknown,
            }
        barrier()
        payload = rank0_broadcast_object(payload)
        unknown_centroids = payload["centroids"]
        realized_unknown = int(payload["num_unknown"])
        if tuple(unknown_centroids.shape) != (
            realized_unknown,
            int(raw.centroid_head.feat_dim),
        ):
            raise RuntimeError(
                "Broadcast dynamic centroid payload has inconsistent shape."
            )
        self._apply_resolved_unknown_capacity(realized_unknown)
        raw = unwrap_parallel_model(self.model)

        initial_centroids = known_vecs.detach().cpu()
        if unknown_centroids is not None:
            initial_centroids = torch.cat([initial_centroids, unknown_centroids.cpu()], dim=0)
        raw.centroid_head.set_centroids(initial_centroids)
        print(
            "[dynamic_unknown_capacity] "
            f"mode={getattr(args, 'unknown_k_mode', 'estimate')} "
            f"configured={getattr(args, 'unknown_prototype_count', 0)} "
            f"realized_micro_centroids={realized_unknown} "
            f"initial_logical_groups={raw.centroid_head.num_unknown_groups}"
        )
        barrier()

    def _compute_geometric_soft_assignments(
        self, args, features, centroids, temperature=None
    ):
        """计算每个样本到唯一中心表中全部 known + unknown 中心的软分配。"""
        features = F.normalize(features.float(), dim=1)
        centroids = F.normalize(
            centroids.to(features.device).float(),
            dim=1,
        )
        if temperature is None:
            temperature = getattr(args, "assignment_temperature", 0.2)
        temperature = float(temperature)
        chunk_size = max(1, int(getattr(args, "assignment_chunk_size", 4096)))
        if temperature <= 0:
            raise ValueError("assignment_temperature must be positive.")
        if features.size(0) == 0:
            raise ValueError("Soft assignment requires at least one sample.")

        assignments = []
        for start in range(0, features.size(0), chunk_size):
            x = features[start:start + chunk_size]
            geo_cost = self._pairwise_squared_distances(x, centroids)
            assignments.append(F.softmax(-geo_cost / (2.0 * temperature), dim=1))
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

    @staticmethod
    def _soft_assignments_from_costs(costs, temperature):
        temperature = float(temperature)
        if temperature <= 0:
            raise ValueError("Assignment temperature must be positive.")
        # costs are squared distances between normalized vectors: 2 - 2*cos.
        # Dividing by 2*T makes T an actual cosine-logit temperature, matching
        # the student distribution softmax(cosine / T).
        assignments = F.softmax(-costs.float() / (2.0 * temperature), dim=1)
        if not torch.isfinite(assignments).all():
            raise RuntimeError("Soft assignments contain NaN or Inf values.")
        return assignments

    @staticmethod
    def _normalized_assignment_confidence(probabilities):
        """Return confidence in [0, 1] from normalized categorical entropy."""
        return normalized_categorical_confidence(probabilities)

    def _novelty_gated_assignments(
        self,
        args,
        costs,
        labels,
        n_known,
        temperature,
        gate_costs=None,
        novelty_anchor=None,
    ):
        """Build all-center q with a known-support calibrated novelty branch."""
        costs = costs.float().cpu()
        gate_costs = costs if gate_costs is None else gate_costs.float().cpu()
        labels = labels.long().cpu()
        num_classes = costs.size(1)
        n_unknown = num_classes - int(n_known)
        base = self._soft_assignments_from_costs(costs, temperature)
        novelty = torch.zeros(costs.size(0), dtype=costs.dtype)
        if (
            not int(getattr(args, "novelty_gate_enabled", 1))
            or n_known <= 0
            or n_unknown <= 0
        ):
            return self._build_centroid_responsibilities(base, labels), novelty

        quantile = float(getattr(args, "novelty_known_quantile", 0.95))
        gate_temperature = float(getattr(args, "novelty_gate_temperature", 0.05))
        margin = float(getattr(args, "novelty_gate_margin", 0.0))
        if not 0.0 < quantile <= 1.0:
            raise ValueError("novelty_known_quantile must be in (0, 1].")
        if gate_temperature <= 0:
            raise ValueError("novelty_gate_temperature must be positive.")

        radii = []
        robust_scales = []
        min_scale = float(getattr(args, "novelty_min_robust_scale", 0.02))
        for known_id in range(n_known):
            class_mask = labels == known_id
            if not class_mask.any():
                raise RuntimeError(
                    f"Known class {known_id} has no labeled sample for novelty calibration."
                )
            class_distances = gate_costs[class_mask, known_id]
            radii.append(torch.quantile(class_distances, quantile))
            q25 = torch.quantile(class_distances, 0.25)
            q75 = torch.quantile(class_distances, 0.75)
            median = torch.median(class_distances)
            mad = torch.median(torch.abs(class_distances - median)) * 1.4826
            robust_scales.append(torch.maximum(q75 - q25, mad))
        radii = torch.stack(radii).clamp_min(1e-6)
        robust_scales = torch.stack(robust_scales).clamp_min(min_scale)

        gate_known_costs = gate_costs[:, :n_known]
        nearest_cost, nearest_known = gate_known_costs.min(dim=1)
        residual = nearest_cost - radii[nearest_known] - margin
        standardized_residual = residual / robust_scales[nearest_known]
        dynamic_novelty = torch.sigmoid(standardized_residual / gate_temperature)
        novelty = dynamic_novelty
        if (
            int(getattr(args, "novelty_anchor_enabled", 1))
            and novelty_anchor is not None
        ):
            novelty_anchor = novelty_anchor.detach().float().cpu()
            if novelty_anchor.shape != dynamic_novelty.shape:
                raise ValueError("Novelty anchor is not aligned with assignment rows.")
            anchor_weight = float(getattr(args, "novelty_anchor_weight", 0.7))
            novelty = (
                anchor_weight * novelty_anchor
                + (1.0 - anchor_weight) * dynamic_novelty
            ).clamp(0.0, 1.0)

        known_costs = costs[:, :n_known]
        known_q = self._soft_assignments_from_costs(known_costs, temperature)
        unknown_q = self._soft_assignments_from_costs(
            costs[:, n_known:], temperature
        )
        assignments = torch.cat(
            [
                (1.0 - novelty).unsqueeze(1) * known_q,
                novelty.unsqueeze(1) * unknown_q,
            ],
            dim=1,
        )
        assignments = self._build_centroid_responsibilities(assignments, labels)
        return assignments, novelty

    def _refresh_global_soft_assignments(self, args, data, epoch):
        """Build the sole q, then update known and unknown centroid rows."""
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
            novelty_anchor = (
                self.novelty_anchor_table[indices]
                if self.novelty_anchor_table is not None
                else None
            )
            assignment_temperature = float(
                getattr(args, "assignment_temperature", 0.2)
            )
            costs = self._pairwise_squared_distances(features, current_centroids)
            assignments, novelty = self._novelty_gated_assignments(
                args,
                costs,
                labels,
                data.n_known_cls,
                assignment_temperature,
                novelty_anchor=novelty_anchor,
            )
            assignment_weights = unknown_conditional_confidence(
                assignments, data.n_known_cls
            )
            assignment_weights[labels >= 0] = 1.0
            effective_responsibilities = (
                assignments * assignment_weights.unsqueeze(1)
            )
            known_assignment_weights = known_conditional_confidence(
                assignments, data.n_known_cls
            )
            known_assignment_weights[labels >= 0] = 1.0
            known_responsibilities, known_anchor_stats = (
                build_anchored_known_responsibilities(
                    assignments,
                    labels,
                    known_assignment_weights,
                    data.n_known_cls,
                    labeled_anchor_weight=float(
                        getattr(
                            args,
                            "known_centroid_labeled_anchor_weight",
                            0.5,
                        )
                    ),
                )
            )
            known_updated_centroids, known_m_step_stats = known_soft_mean_m_step(
                features,
                known_responsibilities,
                current_centroids,
                data.n_known_cls,
                centroid_ema=float(getattr(args, "known_centroid_ema", 0.9)),
            )
            normalized_features = F.normalize(features.float().cpu(), dim=1)
            normalized_known = F.normalize(
                known_updated_centroids[: data.n_known_cls].float().cpu(), dim=1
            )
            centroid_to_labeled_cos = []
            centroid_to_pseudo_cos = []
            unlabeled_mask = labels < 0
            for known_row in range(data.n_known_cls):
                labeled_row_mask = labels == known_row
                labeled_mean = F.normalize(
                    normalized_features[labeled_row_mask].mean(dim=0), dim=0
                )
                centroid_to_labeled_cos.append(
                    float(normalized_known[known_row] @ labeled_mean)
                )
                pseudo_weights = (
                    assignments[:, known_row] * known_assignment_weights
                )
                pseudo_weights = pseudo_weights * unlabeled_mask.float()
                if float(pseudo_weights.sum().item()) > 1e-8:
                    pseudo_mean = F.normalize(
                        torch.sum(
                            normalized_features
                            * pseudo_weights.unsqueeze(1),
                            dim=0,
                        )
                        / pseudo_weights.sum(),
                        dim=0,
                    )
                    centroid_to_pseudo_cos.append(
                        float(normalized_known[known_row] @ pseudo_mean)
                    )
                else:
                    centroid_to_pseudo_cos.append(None)
            known_m_step_stats.update(
                known_anchor_stats,
                centroid_to_labeled_cos=centroid_to_labeled_cos,
                centroid_to_pseudo_cos=centroid_to_pseudo_cos,
                labeled_anchor_drift=[
                    1.0 - value for value in centroid_to_labeled_cos
                ],
            )
            updated_centroids, unknown_m_step_stats = unknown_soft_mean_m_step(
                features,
                effective_responsibilities,
                known_updated_centroids,
                data.n_known_cls,
                centroid_ema=float(getattr(args, "centroid_ema", 0.9)),
            )
            m_step_stats = dict(unknown_m_step_stats)
            m_step_stats.update(
                valid=bool(
                    known_m_step_stats["valid"]
                    and unknown_m_step_stats["valid"]
                ),
                invalid_reason=(
                    f"known:{known_m_step_stats['invalid_reason']}"
                    if not known_m_step_stats["valid"]
                    else unknown_m_step_stats["invalid_reason"]
                ),
                known_m_step=known_m_step_stats,
                unknown_m_step=unknown_m_step_stats,
            )

            num_samples = int(features.size(0))
            pair_indices_table = torch.full((num_samples,), -1, dtype=torch.long)
            pair_weight_table = torch.zeros(num_samples, dtype=torch.float32)
            fresh_pair_partners = None
            fresh_pair_weights = None
            pair_stats = {
                "enabled": 0,
                "refreshed": 0,
                "valid_pairs": 0,
                "cross_micro_pairs": 0,
                "mean_weight": 0.0,
                "mined_samples": 0,
                "common_valid_anchors": 0,
                "stable_partner_pairs": 0,
                "stable_partner_rate": 0.0,
                "oracle_same_label_pairs": 0,
                "oracle_same_label_rate": 0.0,
            }
            multi_positive_weight = float(
                getattr(args, "semantic_multi_positive_weight", 0.0)
            )
            prototype_grouping_enabled = bool(
                int(getattr(args, "prototype_grouping_enabled", 1))
            )
            semantic_grouping_enabled = (
                prototype_grouping_enabled
                and bool(
                    int(getattr(args, "grouping_semantic_evidence_enabled", 1))
                )
            )
            pair_refresh_epochs = max(
                1, int(getattr(args, "semantic_pair_refresh_epochs", 4))
            )
            pair_enabled = multi_positive_weight > 0.0
            pair_mining_enabled = pair_enabled or semantic_grouping_enabled
            should_refresh_pairs = (
                self.epoch_semantic_pair_indices is None
                or self.epoch_semantic_pair_weights is None
                or int(epoch) % pair_refresh_epochs == 0
            )
            if pair_mining_enabled and should_refresh_pairs:
                pair_table = build_reciprocal_semantic_pairs(
                    features,
                    assignments,
                    labels,
                    novelty,
                    assignment_weights,
                    data.n_known_cls,
                    neighbor_k=int(
                        getattr(args, "semantic_pair_neighbor_k", 10)
                    ),
                    chunk_size=int(
                        getattr(args, "semantic_pair_neighbor_chunk_size", 256)
                    ),
                    min_novelty=float(
                        getattr(args, "semantic_pair_min_novelty", 0.5)
                    ),
                    min_feature_similarity=float(
                        getattr(
                            args, "semantic_pair_min_feature_similarity", 0.5
                        )
                    ),
                    min_assignment_similarity=float(
                        getattr(
                            args,
                            "semantic_pair_min_assignment_similarity",
                            0.3,
                        )
                    ),
                    max_samples=int(
                        getattr(args, "semantic_pair_max_samples", 8192)
                    ),
                    selection_round=int(epoch) // pair_refresh_epochs,
                    compute_device=self.device,
                )
                fresh_pair_partners = pair_table.partner_indices
                fresh_pair_weights = pair_table.weights
                valid_partner = pair_table.partner_indices >= 0
                ordered_partners = torch.full_like(pair_table.partner_indices, -1)
                ordered_partners[valid_partner] = indices[
                    pair_table.partner_indices[valid_partner]
                ]
                pair_indices_table[indices] = ordered_partners
                pair_weight_table[indices] = pair_table.weights
                current_valid = pair_indices_table >= 0
                previous_pairs = self.epoch_semantic_pair_indices
                if previous_pairs is not None:
                    previous_pairs = previous_pairs.detach().cpu().long()
                    common_valid = current_valid & previous_pairs.ge(0)
                    stable_pairs = common_valid & pair_indices_table.eq(
                        previous_pairs
                    )
                else:
                    common_valid = torch.zeros_like(current_valid)
                    stable_pairs = torch.zeros_like(current_valid)

                # Oracle labels are read only for diagnostics. They never feed
                # pair mining, assignment targets, grouping, or any loss.
                true_labels = self._semi_true_label_tensor(data).cpu().long()
                anchor_indices = torch.nonzero(
                    current_valid, as_tuple=False
                ).squeeze(1)
                partner_indices = pair_indices_table[anchor_indices]
                valid_oracle = (
                    true_labels[anchor_indices].ge(0)
                    & true_labels[partner_indices].ge(0)
                )
                oracle_same_label = (
                    true_labels[anchor_indices[valid_oracle]]
                    == true_labels[partner_indices[valid_oracle]]
                )
                common_valid_count = int(common_valid.sum().item())
                stable_pair_count = int(stable_pairs.sum().item())
                oracle_pair_count = int(valid_oracle.sum().item())
                oracle_same_count = int(oracle_same_label.sum().item())
                pair_stats.update(
                    enabled=1,
                    refreshed=1,
                    valid_pairs=int(pair_table.valid_pairs),
                    cross_micro_pairs=int(pair_table.cross_micro_pairs),
                    mean_weight=float(pair_table.mean_weight),
                    mined_samples=int(pair_table.mined_samples),
                    common_valid_anchors=common_valid_count,
                    stable_partner_pairs=stable_pair_count,
                    stable_partner_rate=(
                        stable_pair_count / max(common_valid_count, 1)
                    ),
                    oracle_same_label_pairs=oracle_same_count,
                    oracle_same_label_rate=(
                        oracle_same_count / max(oracle_pair_count, 1)
                    ),
                )
            elif pair_mining_enabled:
                pair_indices_table = (
                    self.epoch_semantic_pair_indices.detach().cpu().clone()
                )
                pair_weight_table = (
                    self.epoch_semantic_pair_weights.detach().cpu().clone()
                )
                valid = pair_indices_table >= 0
                previous_pair_stats = self.epoch_semantic_pair_stats or {}
                pair_stats.update(
                    enabled=1,
                    valid_pairs=int(valid.sum().item()),
                    cross_micro_pairs=int(
                        previous_pair_stats.get("cross_micro_pairs", 0)
                    ),
                    mined_samples=int(
                        previous_pair_stats.get("mined_samples", 0)
                    ),
                    mean_weight=(
                        float(pair_weight_table[valid].mean().item())
                        if bool(valid.any())
                        else 0.0
                    ),
                    common_valid_anchors=int(
                        previous_pair_stats.get("common_valid_anchors", 0)
                    ),
                    stable_partner_pairs=int(
                        previous_pair_stats.get("stable_partner_pairs", 0)
                    ),
                    stable_partner_rate=float(
                        previous_pair_stats.get("stable_partner_rate", 0.0)
                    ),
                    oracle_same_label_pairs=int(
                        previous_pair_stats.get("oracle_same_label_pairs", 0)
                    ),
                    oracle_same_label_rate=float(
                        previous_pair_stats.get("oracle_same_label_rate", 0.0)
                    ),
                )
            m_step_stats["semantic_pairs"] = pair_stats

            grouping_reliability = assignment_weights.clone()
            grouping_reliability[labels >= 0] = 0.0
            grouping_update = self.prototype_grouping_state.step(
                assignments,
                novelty,
                grouping_reliability,
                data.n_known_cls,
                epoch,
                enabled=prototype_grouping_enabled,
                min_novelty=float(
                    getattr(args, "grouping_min_novelty", 0.5)
                ),
                assignment_overlap_weight=float(
                    getattr(
                        args, "grouping_assignment_overlap_weight", 0.7
                    )
                ),
                semantic_overlap_weight=float(
                    getattr(
                        args, "grouping_semantic_overlap_weight", 0.7
                    )
                ),
                merge_threshold=float(
                    getattr(args, "grouping_merge_threshold", 0.5)
                ),
                min_common_mass=float(
                    getattr(args, "grouping_min_common_mass", 2.0)
                ),
                min_relative_margin=float(
                    getattr(
                        args, "grouping_min_relative_margin", 0.1
                    )
                ),
                preference_patience=int(
                    getattr(args, "grouping_preference_patience", 2)
                ),
                warmup_epochs=int(
                    getattr(args, "grouping_warmup_epochs", 3)
                ),
                freeze_epoch=int(
                    getattr(args, "grouping_freeze_epoch", 0)
                ),
                stability_patience=int(
                    getattr(args, "grouping_stability_patience", 3)
                ),
                freeze_on_stability=bool(
                    int(getattr(args, "grouping_freeze_on_stability", 0))
                ),
                semantic_partner_indices=fresh_pair_partners,
                semantic_pair_weights=fresh_pair_weights,
                semantic_refreshed=bool(pair_stats["refreshed"]),
                semantic_enabled=semantic_grouping_enabled,
                semantic_confirm_threshold=float(
                    getattr(
                        args, "grouping_semantic_confirm_threshold", 0.1
                    )
                ),
                semantic_min_common_mass=float(
                    getattr(args, "grouping_semantic_min_common_mass", 2.0)
                ),
                semantic_shadow_mode=bool(
                    int(getattr(args, "grouping_semantic_shadow_mode", 0))
                ),
            )
            # Hidden labels are read only after grouping has made its decision.
            # They diagnose irreversible group proposals/merges but never feed
            # affinity, partner ranking, preference streak, loss, or stopping.
            diag_true_labels, diag_true_groups = build_true_labels_and_groups(data)
            diag_true_labels = diag_true_labels[indices]
            diag_true_groups = diag_true_groups[indices]
            assignment_proposed_oracle = (
                self._group_edge_oracle_diagnostics(
                    grouping_update.assignment_proposed_group_pairs,
                    assignments,
                    data.n_known_cls,
                    diag_true_labels,
                    diag_true_groups,
                )
            )
            assignment_accepted_oracle = (
                self._group_edge_oracle_diagnostics(
                    grouping_update.assignment_accepted_group_pairs,
                    assignments,
                    data.n_known_cls,
                    diag_true_labels,
                    diag_true_groups,
                )
            )
            semantic_proposed_oracle = self._group_edge_oracle_diagnostics(
                grouping_update.semantic_proposed_group_pairs,
                assignments,
                data.n_known_cls,
                diag_true_labels,
                diag_true_groups,
            )
            semantic_accepted_oracle = self._group_edge_oracle_diagnostics(
                grouping_update.semantic_accepted_group_pairs,
                assignments,
                data.n_known_cls,
                diag_true_labels,
                diag_true_groups,
            )
            p4_shadow_stats = self._p4_shadow_grouping_diagnostics(
                grouping_update,
                semantic_enabled=semantic_grouping_enabled,
                semantic_shadow_mode=bool(
                    int(getattr(args, "grouping_semantic_shadow_mode", 0))
                ),
                merge_threshold=float(
                    getattr(args, "grouping_merge_threshold", 0.5)
                ),
                min_relative_margin=float(
                    getattr(args, "grouping_min_relative_margin", 0.1)
                ),
            )
            grouping_stats = {
                "group_count": int(grouping_update.group_count),
                "group_ids": grouping_update.group_ids.tolist(),
                "changed": int(grouping_update.changed),
                "frozen": int(grouping_update.frozen),
                "stable_epochs": int(grouping_update.stable_epochs),
                "active_edges": int(grouping_update.active_edges),
                "max_affinity": float(grouping_update.max_affinity),
                "mean_affinity": float(grouping_update.mean_affinity),
                "assignment_overlap_max": float(
                    grouping_update.assignment_overlap_max
                ),
                "assignment_overlap_mean": float(
                    grouping_update.assignment_overlap_mean
                ),
                "assignment_jaccard_max": float(
                    grouping_update.assignment_jaccard_max
                ),
                "assignment_jaccard_mean": float(
                    grouping_update.assignment_jaccard_mean
                ),
                "assignment_candidate_edges": int(
                    grouping_update.assignment_candidate_edges
                ),
                "assignment_proposed_edges": int(
                    grouping_update.assignment_proposed_edges
                ),
                "assignment_accepted_edges": int(
                    grouping_update.assignment_accepted_edges
                ),
                "assignment_proposed_oracle_pairs": int(
                    assignment_proposed_oracle["pairs"]
                ),
                "assignment_proposed_oracle_same_label": int(
                    assignment_proposed_oracle["same"]
                ),
                "assignment_proposed_oracle_purity": float(
                    assignment_proposed_oracle["purity"]
                ),
                "assignment_accepted_oracle_pairs": int(
                    assignment_accepted_oracle["pairs"]
                ),
                "assignment_accepted_oracle_same_label": int(
                    assignment_accepted_oracle["same"]
                ),
                "assignment_accepted_oracle_purity": float(
                    assignment_accepted_oracle["purity"]
                ),
                "assignment_accepted_evidence": list(
                    grouping_update.assignment_accepted_evidence
                ),
                "assignment_decisions": list(
                    grouping_update.assignment_decisions
                ),
                "assignment_proposed_group_pairs": list(
                    grouping_update.assignment_proposed_group_pairs
                ),
                "assignment_accepted_group_pairs": list(
                    grouping_update.assignment_accepted_group_pairs
                ),
                "merge_provenance": list(
                    grouping_update.merge_provenance
                ),
                "accepted_group_max_degree": int(
                    grouping_update.accepted_group_max_degree
                ),
                "support": list(grouping_update.support),
                "semantic_refreshed": int(grouping_update.semantic_refreshed),
                "semantic_refresh_count": int(
                    grouping_update.semantic_refresh_count
                ),
                "semantic_unique_pairs": int(
                    grouping_update.semantic_unique_pairs
                ),
                "semantic_cross_micro_pairs": int(
                    grouping_update.semantic_cross_micro_pairs
                ),
                "semantic_candidate_edges": int(
                    grouping_update.semantic_candidate_edges
                ),
                "semantic_proposed_edges": int(
                    grouping_update.semantic_proposed_edges
                ),
                "semantic_accepted_edges": int(
                    grouping_update.semantic_accepted_edges
                ),
                "semantic_proposed_oracle_pairs": int(
                    semantic_proposed_oracle["pairs"]
                ),
                "semantic_proposed_oracle_same_label": int(
                    semantic_proposed_oracle["same"]
                ),
                "semantic_proposed_oracle_purity": float(
                    semantic_proposed_oracle["purity"]
                ),
                "semantic_accepted_oracle_pairs": int(
                    semantic_accepted_oracle["pairs"]
                ),
                "semantic_accepted_oracle_same_label": int(
                    semantic_accepted_oracle["same"]
                ),
                "semantic_accepted_oracle_purity": float(
                    semantic_accepted_oracle["purity"]
                ),
                "semantic_max_affinity": float(
                    grouping_update.semantic_max_affinity
                ),
                "semantic_mean_affinity": float(
                    grouping_update.semantic_mean_affinity
                ),
                "semantic_support": list(grouping_update.semantic_support),
                "p4_shadow": p4_shadow_stats,
            }
            m_step_stats["grouping"] = grouping_stats

            assignment_table = torch.empty_like(assignments)
            assignment_table[indices] = assignments
            assignment_weight_table = torch.empty(
                num_samples, dtype=assignment_weights.dtype
            )
            assignment_weight_table[indices] = assignment_weights
            novelty_table = torch.empty(num_samples, dtype=novelty.dtype)
            novelty_table[indices] = novelty
            if self.novelty_anchor_table is None:
                self.novelty_anchor_table = novelty_table.detach().cpu().clone()
            if not torch.allclose(
                assignment_table.sum(dim=1),
                torch.ones(num_samples),
                atol=1e-5,
            ):
                raise RuntimeError("Epoch assignment targets are not valid probabilities.")
            payload = {
                "centroids": updated_centroids,
                "assignments": assignment_table,
                "assignment_weights": assignment_weight_table,
                "novelty": novelty_table,
                "novelty_anchor": self.novelty_anchor_table,
                "unknown_group_ids": grouping_update.group_ids,
                "semantic_pair_indices": pair_indices_table,
                "semantic_pair_weights": pair_weight_table,
                "semantic_pair_stats": pair_stats,
                "m_step_stats": m_step_stats,
            }
            avg_entropy = -torch.sum(
                assignments * torch.log(assignments.clamp_min(1e-8)),
                dim=1,
            ).mean()
            unlabeled_mask = labels < 0
            mean_known_reliability = (
                known_assignment_weights[unlabeled_mask].mean().item()
                if unlabeled_mask.any()
                else 0.0
            )
            print(
                f"[known_m_step] epoch={epoch + 1} "
                "source=class_balanced_labeled_anchor+unlabeled_soft_q "
                f"distortion={known_m_step_stats['distortion_before']:.6f}->"
                f"{known_m_step_stats['distortion_candidate']:.6f}->"
                f"{known_m_step_stats['distortion_after']:.6f} "
                f"valid={int(known_m_step_stats['valid'])} "
                f"reason={known_m_step_stats['invalid_reason']} "
                f"zero_mass_rows={known_m_step_stats['zero_mass_rows']} "
                f"mean_known_reliability={mean_known_reliability:.4f} "
                f"known_candidate_shift={known_m_step_stats['candidate_shift']:.6f} "
                f"known_ema={known_m_step_stats['centroid_ema']:.4f} "
                f"labeled_anchor_weight="
                f"{known_m_step_stats['labeled_anchor_weight']:.4f} "
                f"effective_labeled_fraction="
                f"{known_m_step_stats['effective_labeled_fraction']} "
                f"raw_labeled_mass={known_m_step_stats['raw_labeled_mass']} "
                f"raw_pseudo_mass={known_m_step_stats['raw_pseudo_mass']} "
                f"pseudo_missing_rows="
                f"{known_m_step_stats['pseudo_missing_rows']} "
                f"centroid_to_labeled_cos="
                f"{known_m_step_stats['centroid_to_labeled_cos']} "
                f"centroid_to_pseudo_cos="
                f"{known_m_step_stats['centroid_to_pseudo_cos']}"
            )
            print(
                f"[unknown_m_step] epoch={epoch + 1} "
                f"distortion={unknown_m_step_stats['distortion_before']:.6f}->"
                f"{unknown_m_step_stats['distortion_candidate']:.6f}->"
                f"{unknown_m_step_stats['distortion_after']:.6f} "
                f"valid={int(unknown_m_step_stats['valid'])} "
                f"reason={unknown_m_step_stats['invalid_reason']} "
                f"min_nn_distance="
                f"{unknown_m_step_stats['min_nn_distance_before']}->"
                f"{unknown_m_step_stats['min_nn_distance_candidate']}->"
                f"{unknown_m_step_stats['min_nn_distance_after']} "
                f"zero_mass_rows={unknown_m_step_stats['zero_mass_rows']} "
                f"mean_novelty={novelty[labels < 0].mean().item():.4f} "
                f"mean_reliability="
                f"{assignment_weights[labels < 0].mean().item():.4f} "
                f"unknown_candidate_shift="
                f"{unknown_m_step_stats['candidate_shift']:.6f} "
                f"unknown_ema={unknown_m_step_stats['centroid_ema']:.4f} "
                f"assignment_temp={assignment_temperature:.4f}"
            )
            print(
                f"[soft_assignment] epoch={epoch + 1} single-q complete "
                f"mean_entropy={avg_entropy.item():.4f} "
                f"mass={assignments.sum(dim=0).tolist()}"
            )
            print(
                f"[prototype_grouping] epoch={epoch + 1} "
                f"groups={grouping_stats['group_count']}/"
                f"{self.n_unknown_prototypes} changed={grouping_stats['changed']} "
                f"frozen={grouping_stats['frozen']} "
                f"stable={grouping_stats['stable_epochs']} "
                f"edges={grouping_stats['active_edges']} "
                f"assignment_affinity(mean/max)="
                f"{grouping_stats['mean_affinity']:.4f}/"
                f"{grouping_stats['max_affinity']:.4f} "
                f"assignment_overlap(mean/max)="
                f"{grouping_stats['assignment_overlap_mean']:.4f}/"
                f"{grouping_stats['assignment_overlap_max']:.4f} "
                f"assignment_jaccard(mean/max)="
                f"{grouping_stats['assignment_jaccard_mean']:.4f}/"
                f"{grouping_stats['assignment_jaccard_max']:.4f} "
                "assignment_edges(candidate/proposed/accepted)="
                f"{grouping_stats['assignment_candidate_edges']}/"
                f"{grouping_stats['assignment_proposed_edges']}/"
                f"{grouping_stats['assignment_accepted_edges']} "
                "assignment_accepted_oracle="
                f"{grouping_stats['assignment_accepted_oracle_same_label']}/"
                f"{grouping_stats['assignment_accepted_oracle_pairs']} "
                "assignment_accepted_oracle_purity="
                f"{grouping_stats['assignment_accepted_oracle_purity']:.4f} "
                "accepted_group_max_degree="
                f"{grouping_stats['accepted_group_max_degree']} "
                f"semantic_refresh="
                f"{grouping_stats['semantic_refreshed']}/"
                f"{grouping_stats['semantic_refresh_count']} "
                f"semantic_pairs(unique/cross)="
                f"{grouping_stats['semantic_unique_pairs']}/"
                f"{grouping_stats['semantic_cross_micro_pairs']} "
                f"semantic_edges(candidate/proposed/accepted)="
                f"{grouping_stats['semantic_candidate_edges']}/"
                f"{grouping_stats['semantic_proposed_edges']}/"
                f"{grouping_stats['semantic_accepted_edges']} "
                f"proposed_oracle_same="
                f"{grouping_stats['semantic_proposed_oracle_same_label']}/"
                f"{grouping_stats['semantic_proposed_oracle_pairs']} "
                f"proposed_oracle_purity="
                f"{grouping_stats['semantic_proposed_oracle_purity']:.4f} "
                f"accepted_oracle_same="
                f"{grouping_stats['semantic_accepted_oracle_same_label']}/"
                f"{grouping_stats['semantic_accepted_oracle_pairs']} "
                f"accepted_oracle_purity="
                f"{grouping_stats['semantic_accepted_oracle_purity']:.4f} "
                f"semantic_affinity(mean/max)="
                f"{grouping_stats['semantic_mean_affinity']:.4f}/"
                f"{grouping_stats['semantic_max_affinity']:.4f} "
                f"merge_provenance={grouping_stats['merge_provenance']} "
                "assignment_evidence="
                f"{grouping_stats['assignment_accepted_evidence']} "
                "decisions="
                f"{grouping_stats['assignment_decisions']} "
                f"mapping={grouping_stats['group_ids']}"
            )
            print(
                f"[prototype_grouping_p4_shadow] epoch={epoch + 1} "
                f"floor={grouping_stats['p4_shadow']['floor']:.4f} "
                f"refresh={grouping_stats['semantic_refreshed']} "
                f"candidates={grouping_stats['p4_shadow']['candidate_count']} "
                f"observed/unobserved="
                f"{grouping_stats['p4_shadow']['observed_count']}/"
                f"{grouping_stats['p4_shadow']['unobserved_count']} "
                f"states={grouping_stats['p4_shadow']['state_counts']} "
                f"margin_pass={grouping_stats['p4_shadow']['margin_pass_count']} "
                f"floor_pass={grouping_stats['p4_shadow']['floor_pass_count']} "
                f"gate_pass={grouping_stats['p4_shadow']['gate_pass_count']} "
                f"gate_rate={grouping_stats['p4_shadow']['gate_pass_rate']:.4f} "
                f"accepted_states="
                f"{grouping_stats['p4_shadow']['accepted_state_counts']} "
                f"accepted_blocked="
                f"{grouping_stats['p4_shadow']['accepted_blocked_count']} "
                f"blocked_states="
                f"{grouping_stats['p4_shadow']['accepted_blocked_state_counts']} "
                f"reasons={grouping_stats['p4_shadow']['reason_counts']} "
                f"affinity={grouping_stats['p4_shadow']['state_affinity']}"
            )
            if pair_mining_enabled:
                print(
                    f"[semantic_multi_positive_pairs] epoch={epoch + 1} "
                    f"refreshed={pair_stats['refreshed']} "
                    f"valid={pair_stats['valid_pairs']} "
                    f"cross_micro={pair_stats['cross_micro_pairs']} "
                    f"mined_samples={pair_stats['mined_samples']} "
                    f"mean_weight={pair_stats['mean_weight']:.4f} "
                    f"stable_partner="
                    f"{pair_stats['stable_partner_pairs']}/"
                    f"{pair_stats['common_valid_anchors']} "
                    f"stable_rate={pair_stats['stable_partner_rate']:.4f} "
                    f"oracle_same_label="
                    f"{pair_stats['oracle_same_label_pairs']} "
                    f"oracle_purity={pair_stats['oracle_same_label_rate']:.4f}"
                )
            if str(getattr(args, "unknown_k_mode", "estimate")) == "estimate":
                decision = estimate_active_unknown_set(
                    updated_centroids,
                    assignments.sum(dim=0),
                    data.n_known_cls,
                    duplicate_similarity=float(
                        getattr(args, "unknown_k_duplicate_similarity", 0.97)
                    ),
                    low_mass_ratio=float(
                        getattr(args, "unknown_k_low_mass_ratio", 0.02)
                    ),
                )
                print(
                    "[unknown_k] "
                    f"estimated={decision.estimated_unknown_k} "
                    f"active_rows={decision.active_unknown_rows} "
                    f"redundant_pairs={decision.redundant_pairs} "
                    f"low_mass_rows={decision.low_mass_rows}"
                )

        barrier()
        payload = rank0_broadcast_object(payload)
        raw.centroid_head.set_centroids(payload["centroids"])
        raw.centroid_head.set_unknown_group_ids(payload["unknown_group_ids"])
        self.epoch_assignment_targets = payload["assignments"].to(
            self.device, non_blocking=True
        )
        self.epoch_assignment_weights = payload["assignment_weights"].to(
            self.device, non_blocking=True
        )
        self.epoch_novelty_scores = payload["novelty"].to(
            self.device, non_blocking=True
        )
        self.novelty_anchor_table = payload["novelty_anchor"].detach().cpu()
        self.epoch_semantic_pair_indices = payload[
            "semantic_pair_indices"
        ].detach().cpu()
        self.epoch_semantic_pair_weights = payload[
            "semantic_pair_weights"
        ].detach().cpu()
        self.epoch_semantic_pair_stats = dict(payload["semantic_pair_stats"])
        barrier()
        return payload["m_step_stats"]

    def _centroid_predict(self, dataloader):
        """Predict singleton known classes and dynamic unknown prototype groups."""
        model = self.model
        model.eval()
        all_logits = []
        all_labels = []
        with torch.no_grad():
            for batch in tqdm(dataloader, **tqdm_kwargs(desc="Centroid prediction")):
                batch = tuple(t.to(self.device) for t in batch)
                input_ids, input_mask, segment_ids, label_ids, special_mask = batch[:5]
                X = {
                    "input_ids": input_ids,
                    "attention_mask": input_mask,
                    "token_type_ids": segment_ids,
                    "special_tokens_mask": special_mask,
                }
                if self.with_speaker:
                    X["speaker_ids"] = batch[6]
                centroid_logits = model(X)["centroid_logits"]
                all_logits.append(centroid_logits)
                all_labels.append(label_ids)
        logits = torch.cat(all_logits, dim=0)
        labels = torch.cat(all_labels, dim=0)
        temperature = float(getattr(self.args, "student_temp", 0.2))
        micro_probabilities = F.softmax(logits / temperature, dim=1)
        raw = unwrap_parallel_model(self.model)
        group_probabilities = raw.centroid_head.group_probabilities(
            micro_probabilities
        )
        preds = group_probabilities.argmax(dim=1)
        return preds, labels, group_probabilities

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

    @staticmethod
    def _hierarchical_assignment_kl(
        log_probabilities,
        targets,
        n_known,
        unknown_group_ids,
    ):
        """Exactly decompose ``KL(q_micro || p_micro)`` by hierarchy.

        The returned terms do not overlap:

        - ``branch`` selects known versus unknown;
        - ``known_conditional`` selects a known class inside the known branch;
        - ``unknown_group_conditional`` selects a logical group inside the
          unknown branch;
        - ``within_group_micro`` selects a micro prototype inside its current
          logical group.

        With unit weights their sum is the original full micro KL.  In
        particular, the final term is exactly zero while every unknown group
        is a singleton.  This makes each configured coefficient own one
        structural level instead of counting group KL once directly and once
        again through full micro KL.
        """
        if log_probabilities.shape != targets.shape or targets.ndim != 2:
            raise ValueError(
                "Assignment KL expects aligned [samples, prototypes] tensors."
            )
        n_known = int(n_known)
        if not 0 < n_known < targets.size(1):
            raise ValueError("KL decomposition requires known and unknown rows.")
        if not torch.isfinite(log_probabilities).all() or not torch.isfinite(
            targets
        ).all():
            raise ValueError("Assignment KL inputs must be finite.")
        if bool((targets < 0).any()):
            raise ValueError("Assignment targets must be non-negative.")

        probabilities = log_probabilities.exp()
        eps = 1e-8

        target_known_mass = targets[:, :n_known].sum(dim=1)
        target_unknown_mass = targets[:, n_known:].sum(dim=1)
        predicted_known_mass = probabilities[:, :n_known].sum(dim=1)
        predicted_unknown_mass = probabilities[:, n_known:].sum(dim=1)
        target_branch = torch.stack(
            [target_known_mass, target_unknown_mass], dim=1
        )
        predicted_branch = torch.stack(
            [predicted_known_mass, predicted_unknown_mass], dim=1
        )
        branch_kl = F.kl_div(
            torch.log(predicted_branch.clamp_min(eps)),
            target_branch,
            reduction="none",
        ).sum(dim=1)

        target_known_conditional = (
            targets[:, :n_known]
            / target_known_mass.unsqueeze(1).clamp_min(eps)
        )
        predicted_known_conditional = (
            probabilities[:, :n_known]
            / predicted_known_mass.unsqueeze(1).clamp_min(eps)
        )
        known_conditional_kl = target_known_mass * F.kl_div(
            torch.log(predicted_known_conditional.clamp_min(eps)),
            target_known_conditional,
            reduction="none",
        ).sum(dim=1)

        group_targets = aggregate_group_probabilities(
            targets, unknown_group_ids, n_known
        )
        group_probabilities = aggregate_group_probabilities(
            probabilities, unknown_group_ids, n_known
        )
        target_unknown_groups = group_targets[:, n_known:]
        predicted_unknown_groups = group_probabilities[:, n_known:]
        target_group_conditional = (
            target_unknown_groups
            / target_unknown_mass.unsqueeze(1).clamp_min(eps)
        )
        predicted_group_conditional = (
            predicted_unknown_groups
            / predicted_unknown_mass.unsqueeze(1).clamp_min(eps)
        )
        unknown_group_conditional_kl = target_unknown_mass * F.kl_div(
            torch.log(predicted_group_conditional.clamp_min(eps)),
            target_group_conditional,
            reduction="none",
        ).sum(dim=1)

        group_ids = canonicalize_group_ids(unknown_group_ids).to(
            targets.device
        )
        within_group_micro_kl = targets.new_zeros(targets.size(0))
        for group_id in range(int(group_ids.max().item()) + 1):
            group_mask = group_ids == group_id
            target_micro = targets[:, n_known:][:, group_mask]
            predicted_micro = probabilities[:, n_known:][:, group_mask]
            target_group_mass = target_micro.sum(dim=1)
            predicted_group_mass = predicted_micro.sum(dim=1)
            target_micro_conditional = (
                target_micro
                / target_group_mass.unsqueeze(1).clamp_min(eps)
            )
            predicted_micro_conditional = (
                predicted_micro
                / predicted_group_mass.unsqueeze(1).clamp_min(eps)
            )
            within_group_micro_kl = (
                within_group_micro_kl
                + target_group_mass
                * F.kl_div(
                    torch.log(predicted_micro_conditional.clamp_min(eps)),
                    target_micro_conditional,
                    reduction="none",
                ).sum(dim=1)
            )

        full_kl = F.kl_div(
            log_probabilities, targets, reduction="none"
        ).sum(dim=1)
        return {
            "full": full_kl,
            "branch": branch_kl,
            "known_conditional": known_conditional_kl,
            "unknown_group_conditional": unknown_group_conditional_kl,
            "within_group_micro": within_group_micro_kl,
        }

    def _forward_training_views(
        self, view_one, view_two, *, return_features=False
    ):
        """Return augmented/clean logits and optionally cluster features.

        ``none`` keeps ordinary model dropout as training regularization, but
        performs one clean forward and reuses it, so no stochastic dual-view
        signal is introduced.  ``dropout`` and token augmentations encode two
        batch copies and therefore receive independent dropout masks.  Token
        augmentations always use ``view_one`` as augmented and ``view_two`` as
        clean; dropout uses the same ordering for its two stochastic passes.
        """
        if str(self.args.view_strategy) == "none":
            output = self.model(view_two)
            logits = output["centroid_logits"]
            if return_features:
                features = output["features"]
                return logits, logits, features, features
            return logits, logits

        batch_size = int(view_one["input_ids"].size(0))
        paired_view = {
            key: torch.cat([view_one[key], view_two[key]], dim=0)
            for key in view_one
        }
        output = self.model(paired_view)
        logits_aug, logits_clean = output["centroid_logits"].split(batch_size)
        if return_features:
            features_aug, features_clean = output["features"].split(batch_size)
            return logits_aug, logits_clean, features_aug, features_clean
        return logits_aug, logits_clean

    def _concatenate_view_batches(self, primary, additional):
        """Concatenate two token-view batches after right-padding sequence keys."""
        if set(primary) != set(additional):
            raise ValueError("Semantic partner views must have identical keys.")
        merged = {}
        for key in primary:
            left = primary[key]
            right = additional[key]
            if left.ndim != right.ndim:
                raise ValueError(f"View rank mismatch for {key}.")
            if left.shape[1:] != right.shape[1:]:
                if left.ndim != 2:
                    raise ValueError(f"View shape mismatch for {key}.")
                target_length = max(int(left.size(1)), int(right.size(1)))
                if key == "input_ids":
                    pad_value = int(self.tokenizer.pad_token_id or 0)
                elif key == "special_tokens_mask":
                    pad_value = 1
                else:
                    pad_value = 0
                left = F.pad(
                    left, (0, target_length - int(left.size(1))), value=pad_value
                )
                right = F.pad(
                    right, (0, target_length - int(right.size(1))), value=pad_value
                )
            merged[key] = torch.cat([left, right], dim=0)
        return merged

    @staticmethod
    def _weighted_same_sample_view_positive_loss(
        clean_features,
        augmented_features,
        sample_weights,
        temperature,
    ):
        """Use the clean sentence as teacher for its semantic-preserving view.

        This is the direct contrastive role of SADA: ``aug(x)`` is a positive
        view of the same sample ``x``. The augmented view is always the
        student, so even a poor augmentation cannot move the clean teacher.
        The objective is positive-only because other long-tail unknown samples
        cannot safely be treated as negatives.
        """
        if clean_features.ndim != 2 or clean_features.shape != augmented_features.shape:
            raise ValueError("Clean and augmented feature matrices must match.")
        if sample_weights.shape != (clean_features.size(0),):
            raise ValueError("View-positive weights must match the batch size.")
        if not torch.isfinite(sample_weights).all() or bool(
            (sample_weights < 0).any()
        ):
            raise ValueError("View-positive weights must be finite and non-negative.")
        temperature = float(temperature)
        if temperature <= 0.0:
            raise ValueError("View-positive temperature must be positive.")
        if clean_features.size(0) == 0:
            return augmented_features.sum() * 0.0
        clean_teacher = F.normalize(clean_features, dim=1).detach()
        augmented_student = F.normalize(augmented_features, dim=1)
        positive_logits = torch.sum(
            augmented_student * clean_teacher, dim=1
        ) / temperature
        per_sample = F.softplus(-positive_logits)
        weights = sample_weights.detach().float()
        return torch.sum(per_sample * weights) / weights.sum().clamp_min(1e-12)

    @staticmethod
    def _weighted_semantic_multi_positive_loss(
        anchor_clean,
        anchor_augmented,
        partner_clean,
        partner_augmented,
        pair_weights,
        temperature,
    ):
        """Align a clean semantic pair and its two student augmentations.

        Clean A--B is the only symmetric cross-sample relation. ``aug(A)`` and
        ``aug(B)`` learn from detached clean A/B teachers, so a destructive
        view cannot become a teacher for either clean representation. The loss
        is positive-only: other unknown samples are not presumed to be
        negatives because their intent labels are unavailable and imbalanced.
        No pseudo-label is transferred between A and B.
        """
        views = (
            anchor_clean,
            anchor_augmented,
            partner_clean,
            partner_augmented,
        )
        if any(value.ndim != 2 for value in views):
            raise ValueError("Semantic multi-positive features must be matrices.")
        pair_count = int(anchor_clean.size(0))
        feature_dim = int(anchor_clean.size(1))
        if any(value.shape != (pair_count, feature_dim) for value in views):
            raise ValueError("Semantic multi-positive feature shapes must match.")
        if pair_weights.shape != (pair_count,):
            raise ValueError("Semantic pair weights must match the pair count.")
        if not torch.isfinite(pair_weights).all() or bool(
            (pair_weights < 0).any()
        ):
            raise ValueError("Semantic pair weights must be finite and non-negative.")
        temperature = float(temperature)
        if temperature <= 0.0:
            raise ValueError("Semantic alignment temperature must be positive.")
        if pair_count == 0:
            return anchor_clean.sum() * 0.0

        clean_a = F.normalize(anchor_clean, dim=1)
        clean_b = F.normalize(partner_clean, dim=1)
        augmented_a = F.normalize(anchor_augmented, dim=1)
        augmented_b = F.normalize(partner_augmented, dim=1)
        teacher_a = clean_a.detach()
        teacher_b = clean_b.detach()
        # The same-sample aug(A)->A and aug(B)->B terms live in the dedicated
        # all-sample view-positive loss. This cross-sample objective therefore
        # contains only one clean bridge plus two cross-endpoint students.
        positive_logits = torch.stack(
            [
                torch.sum(clean_a * clean_b, dim=1),
                torch.sum(augmented_a * teacher_b, dim=1),
                torch.sum(augmented_b * teacher_a, dim=1),
            ],
            dim=1,
        ) / temperature
        # Logistic positive alignment remains meaningful for a single edge and
        # avoids false negatives among other unknown samples in the minibatch.
        per_pair = F.softplus(-positive_logits).mean(dim=1)
        weights = pair_weights.detach()
        return torch.sum(per_pair * weights) / weights.sum().clamp_min(1e-12)

    def _compute_stage3_batch_loss(
        self,
        view_one,
        view_two,
        targets,
        labeled_mask,
        assignment_targets,
        assignment_weights,
        known_proto_weight,
        student_temp,
        augmentation_weight,
        view_positive_weight=0.0,
        view_positive_temperature=0.2,
        positive_view_one=None,
        positive_view_two=None,
        positive_anchor_positions=None,
        positive_pair_weights=None,
        semantic_multi_positive_weight=0.0,
        semantic_multi_positive_temperature=0.2,
    ):
        """Fit structure on clean inputs and distill it one-way to augmentation.

        ``view_two`` is the clean structural path.  Labels and the epoch's
        single frozen q supervise only that path.  ``view_one`` is an
        augmented student and receives KL(stopgrad(p_clean) || p_aug) plus an
        explicit positive-only feature alignment to its own clean sentence.
        Therefore SADA is used directly to construct ``x--aug(x)`` positives,
        while a destructive augmentation can never become a second structure
        teacher. When clean-space reciprocal neighbors are supplied, clean
        A--B forms the trainable bridge and augmented views may follow that
        already-established bridge. No sample ever receives another sample's
        q, and unrelated unlabeled samples are never assumed to be negatives.
        """
        batch_size = int(targets.size(0))
        same_sample_weight = float(view_positive_weight)
        if same_sample_weight < 0.0:
            raise ValueError("view_positive_weight must be non-negative.")
        if float(view_positive_temperature) <= 0.0:
            raise ValueError("view_positive_temperature must be positive.")
        multi_positive_weight = float(semantic_multi_positive_weight)
        if multi_positive_weight < 0.0:
            raise ValueError("semantic_multi_positive_weight must be non-negative.")
        pair_inputs = (
            positive_view_one,
            positive_view_two,
            positive_anchor_positions,
            positive_pair_weights,
        )
        required_pair_inputs = (
            positive_view_one,
            positive_view_two,
            positive_pair_weights,
        )
        pair_count = 0
        use_semantic_partners = False
        if any(value is not None for value in pair_inputs):
            if not all(value is not None for value in required_pair_inputs):
                raise ValueError(
                    "Semantic multi-positive inputs must be provided together."
                )
            if positive_anchor_positions is None:
                positive_anchor_positions = torch.arange(
                    batch_size, device=targets.device
                )
            positive_anchor_positions = positive_anchor_positions.to(
                targets.device
            ).long()
            pair_count = int(positive_anchor_positions.numel())
            if positive_anchor_positions.ndim != 1 or bool(
                (positive_anchor_positions < 0).any()
            ) or bool((positive_anchor_positions >= batch_size).any()):
                raise ValueError("Positive anchor positions are invalid.")
            positive_pair_weights = positive_pair_weights.to(
                targets.device
            ).float()
            if positive_pair_weights.shape != (pair_count,):
                raise ValueError(
                    "Positive pair weights must match selected anchors."
                )
            if not torch.isfinite(positive_pair_weights).all() or bool(
                (positive_pair_weights < 0).any()
            ):
                raise ValueError(
                    "Positive pair weights must be finite and non-negative."
                )
            for partner_view in (positive_view_one, positive_view_two):
                if int(partner_view["input_ids"].size(0)) != pair_count:
                    raise ValueError(
                        "Semantic partner view rows must match selected anchors."
                    )
            use_semantic_partners = (
                multi_positive_weight > 0.0 and pair_count > 0
            )

        forward_view_one = view_one
        forward_view_two = view_two
        if use_semantic_partners:
            # One combined DDP forward is safe even when ranks have different
            # numbers of semantic pairs. A second partner-only DDP forward
            # before the same backward would make reducer behavior fragile.
            forward_view_one = self._concatenate_view_batches(
                view_one, positive_view_one
            )
            forward_view_two = self._concatenate_view_batches(
                view_two, positive_view_two
            )
        (
            all_logits_aug,
            all_logits_clean,
            all_features_aug,
            all_features_clean,
        ) = self._forward_training_views(
            forward_view_one, forward_view_two, return_features=True
        )
        expected_rows = batch_size + (pair_count if use_semantic_partners else 0)
        if int(all_logits_clean.size(0)) != expected_rows:
            raise ValueError("Combined semantic view batch has an invalid size.")
        logits_aug = all_logits_aug[:batch_size]
        logits_clean = all_logits_clean[:batch_size]
        features_aug = all_features_aug[:batch_size]
        features_clean = all_features_clean[:batch_size]
        partner_features_aug = (
            all_features_aug[batch_size:] if use_semantic_partners else None
        )
        partner_features_clean = (
            all_features_clean[batch_size:] if use_semantic_partners else None
        )
        zero = logits_clean.sum() * 0.0
        if assignment_targets.shape != (batch_size, logits_clean.size(1)):
            raise ValueError("Batch assignment targets have an invalid shape.")
        if assignment_weights.shape != (batch_size,):
            raise ValueError("Batch assignment weights must have shape [batch_size].")
        if not torch.isfinite(assignment_weights).all() or bool(
            (assignment_weights < 0).any()
        ):
            raise ValueError("Batch assignment weights must be finite and non-negative.")

        temperature = float(student_temp)
        log_prob_aug_all = F.log_softmax(logits_aug / temperature, dim=1)
        log_prob_clean_all = F.log_softmax(logits_clean / temperature, dim=1)
        prob_aug_all = log_prob_aug_all.exp()
        prob_clean_all = log_prob_clean_all.exp()
        raw_model = unwrap_parallel_model(self.model)
        centroid_head = getattr(raw_model, "centroid_head", None)
        if (
            centroid_head is not None
            and getattr(centroid_head, "unknown_group_ids", None) is not None
            and centroid_head.unknown_group_ids.numel()
            == logits_clean.size(1) - self.n_known_cls
        ):
            unknown_group_ids = centroid_head.get_unknown_group_ids()
        else:
            # Unit-test and legacy-model compatibility: singleton groups are
            # mathematically identical to the old micro-prototype objective.
            unknown_group_ids = torch.arange(
                logits_clean.size(1) - self.n_known_cls,
                dtype=torch.long,
                device=logits_clean.device,
            )
        group_prob_aug_all = aggregate_group_probabilities(
            prob_aug_all, unknown_group_ids, self.n_known_cls
        )
        group_prob_clean_all = aggregate_group_probabilities(
            prob_clean_all, unknown_group_ids, self.n_known_cls
        )
        group_prob_clean_teacher = group_prob_clean_all.detach()
        augmentation_kl_all = torch.sum(
            group_prob_clean_teacher
            * (
                torch.log(group_prob_clean_teacher.clamp_min(1e-8))
                - torch.log(group_prob_aug_all.clamp_min(1e-8))
            ),
            dim=1,
        )

        # Labels own the known structure and supervise the clean path only.
        # Restricting CE to known rows avoids suppressing discovery centroids.
        if labeled_mask.any():
            known_proto_loss = F.cross_entropy(
                logits_clean[labeled_mask, : self.n_known_cls] / temperature,
                targets[labeled_mask],
            )
            known_augmentation_loss = augmentation_kl_all[labeled_mask].mean()
        else:
            known_proto_loss = zero
            known_augmentation_loss = zero

        unlabeled_mask = ~labeled_mask
        # The complete frozen q owns unlabeled structure and supervises only
        # the clean path.  Reliability is the Assignment Builder's one
        # continuous sample weight, not another target or hard gate.
        if unlabeled_mask.any():
            unlabeled_assignments = assignment_targets[unlabeled_mask].detach()
            unlabeled_weights = assignment_weights[unlabeled_mask].detach()
            weight_total = unlabeled_weights.sum()

            def reliability_mean(values):
                return torch.sum(values * unlabeled_weights) / weight_total.clamp_min(
                    1e-12
                )

            log_prob_clean = log_prob_clean_all[unlabeled_mask]
            prob_clean = log_prob_clean.exp()
            hierarchy = self._hierarchical_assignment_kl(
                log_prob_clean,
                unlabeled_assignments,
                self.n_known_cls,
                unknown_group_ids,
            )
            routing_weight = float(
                getattr(self.args, "routing_assignment_loss_weight", 1.0)
            )
            unknown_group_weight = float(
                getattr(
                    self.args,
                    "unknown_group_assignment_loss_weight",
                    0.5,
                )
            )
            within_group_micro_weight = float(
                getattr(self.args, "within_group_micro_loss_weight", 0.25)
            )
            if min(
                routing_weight,
                unknown_group_weight,
                within_group_micro_weight,
            ) < 0.0:
                raise ValueError(
                    "Hierarchical assignment loss weights must be non-negative."
                )
            if (
                routing_weight
                + unknown_group_weight
                + within_group_micro_weight
                <= 0.0
            ):
                raise ValueError(
                    "At least one hierarchical assignment loss weight must be positive."
                )

            assignment_kl_loss = reliability_mean(hierarchy["full"])
            branch_assignment_kl_loss = reliability_mean(hierarchy["branch"])
            known_conditional_kl_loss = reliability_mean(
                hierarchy["known_conditional"]
            )
            routing_assignment_kl_loss = (
                branch_assignment_kl_loss + known_conditional_kl_loss
            )
            unknown_group_assignment_kl_loss = reliability_mean(
                hierarchy["unknown_group_conditional"]
            )
            within_group_micro_kl_loss = reliability_mean(
                hierarchy["within_group_micro"]
            )
            structural_assignment_loss = (
                routing_weight * routing_assignment_kl_loss
                + unknown_group_weight * unknown_group_assignment_kl_loss
                + within_group_micro_weight * within_group_micro_kl_loss
            )
            unlabeled_augmentation_loss = reliability_mean(
                augmentation_kl_all[unlabeled_mask]
            )
            proto_consistency_loss = (
                structural_assignment_loss
                + float(augmentation_weight) * unlabeled_augmentation_loss
            )

            target_model_js = reliability_mean(
                0.5
                * (
                    torch.sum(
                        unlabeled_assignments
                        * (
                            torch.log(unlabeled_assignments.clamp_min(1e-8))
                            - torch.log(
                                (
                                    0.5 * (unlabeled_assignments + prob_clean)
                                ).clamp_min(1e-8)
                            )
                        ),
                        dim=1,
                    )
                    + torch.sum(
                        prob_clean
                        * (
                            torch.log(prob_clean.clamp_min(1e-8))
                            - torch.log(
                                (
                                    0.5 * (unlabeled_assignments + prob_clean)
                                ).clamp_min(1e-8)
                            )
                        ),
                        dim=1,
                    )
                )
            )

            target_entropy = -torch.sum(
                unlabeled_assignments
                * torch.log(unlabeled_assignments.clamp_min(1e-8)),
                dim=1,
            )
            target_max = unlabeled_assignments.max(dim=1).values
            concentration = unlabeled_assignments.square().sum(dim=1)
            consistency_stats = {
                "assignment_target_mass": unlabeled_assignments.sum(dim=0).detach(),
                "assignment_target_entropy_sum": target_entropy.sum().detach(),
                "assignment_target_max_sum": target_max.sum().detach(),
                "assignment_target_concentration_sum": concentration.sum().detach(),
                "assignment_target_n": unlabeled_assignments.new_tensor(
                    float(unlabeled_assignments.size(0))
                ),
                "assignment_kl_loss": assignment_kl_loss.detach(),
                "structural_assignment_loss": structural_assignment_loss.detach(),
                "routing_assignment_kl_loss": routing_assignment_kl_loss.detach(),
                "branch_assignment_kl_loss": branch_assignment_kl_loss.detach(),
                "known_conditional_kl_loss": known_conditional_kl_loss.detach(),
                "unknown_group_assignment_kl_loss": (
                    unknown_group_assignment_kl_loss.detach()
                ),
                "within_group_micro_kl_loss": within_group_micro_kl_loss.detach(),
                "weighted_routing_assignment_loss": (
                    routing_weight * routing_assignment_kl_loss
                ).detach(),
                "weighted_unknown_group_assignment_loss": (
                    unknown_group_weight * unknown_group_assignment_kl_loss
                ).detach(),
                "weighted_within_group_micro_loss": (
                    within_group_micro_weight * within_group_micro_kl_loss
                ).detach(),
                "target_model_js": target_model_js.detach(),
                "confidence_mean": self._normalized_assignment_confidence(
                    unlabeled_assignments
                ).mean().detach(),
            }
        else:
            proto_consistency_loss = zero
            unlabeled_augmentation_loss = zero
            consistency_stats = {
                "assignment_target_mass": logits_clean.new_zeros(logits_clean.size(1)).detach(),
                "assignment_target_entropy_sum": zero.detach(),
                "assignment_target_max_sum": zero.detach(),
                "assignment_target_concentration_sum": zero.detach(),
                "assignment_target_n": zero.detach(),
                "assignment_kl_loss": zero.detach(),
                "structural_assignment_loss": zero.detach(),
                "routing_assignment_kl_loss": zero.detach(),
                "branch_assignment_kl_loss": zero.detach(),
                "known_conditional_kl_loss": zero.detach(),
                "unknown_group_assignment_kl_loss": zero.detach(),
                "within_group_micro_kl_loss": zero.detach(),
                "weighted_routing_assignment_loss": zero.detach(),
                "weighted_unknown_group_assignment_loss": zero.detach(),
                "weighted_within_group_micro_loss": zero.detach(),
                "target_model_js": zero.detach(),
                "confidence_mean": zero.detach(),
            }

        semantic_multi_positive_loss = zero
        if use_semantic_partners:
            if partner_features_clean.shape != (
                pair_count,
                features_clean.size(1),
            ) or partner_features_aug.shape != (
                pair_count,
                features_clean.size(1),
            ):
                raise ValueError(
                    "Partner feature shapes must match selected anchors."
                )
            semantic_multi_positive_loss = (
                self._weighted_semantic_multi_positive_loss(
                    features_clean[positive_anchor_positions],
                    features_aug[positive_anchor_positions],
                    partner_features_clean,
                    partner_features_aug,
                    positive_pair_weights,
                    semantic_multi_positive_temperature,
                )
            )

        same_sample_view_positive_loss = zero
        if (
            same_sample_weight > 0.0
            and str(self.args.view_strategy) != "none"
        ):
            view_weights = torch.where(
                labeled_mask,
                torch.ones_like(assignment_weights),
                assignment_weights,
            )
            same_sample_view_positive_loss = (
                self._weighted_same_sample_view_positive_loss(
                    features_clean,
                    features_aug,
                    view_weights,
                    view_positive_temperature,
                )
            )

        known_objective = (
            known_proto_loss
            + float(augmentation_weight) * known_augmentation_loss
        )
        loss = (
            known_proto_weight * known_objective
            + (1 - known_proto_weight)
            * (
                proto_consistency_loss
                + multi_positive_weight * semantic_multi_positive_loss
            )
            + same_sample_weight * same_sample_view_positive_loss
        )
        augmentation_consistency_loss = (
            known_proto_weight * known_augmentation_loss
            + (1 - known_proto_weight) * unlabeled_augmentation_loss
        )
        metrics = {
            "known_proto_loss": known_proto_loss,
            "proto_consistency_loss": proto_consistency_loss,
            "augmentation_consistency_loss": augmentation_consistency_loss,
            "semantic_multi_positive_loss": semantic_multi_positive_loss.detach(),
            "same_sample_view_positive_loss": (
                same_sample_view_positive_loss.detach()
            ),
            "assignment_target_mass": consistency_stats["assignment_target_mass"].detach(),
            "assignment_target_entropy_sum": consistency_stats["assignment_target_entropy_sum"].detach(),
            "assignment_target_max_sum": consistency_stats["assignment_target_max_sum"].detach(),
            "assignment_target_concentration_sum": consistency_stats[
                "assignment_target_concentration_sum"
            ].detach(),
            "assignment_target_n": consistency_stats["assignment_target_n"].detach(),
            "assignment_kl_loss": consistency_stats["assignment_kl_loss"],
            "structural_assignment_loss": consistency_stats[
                "structural_assignment_loss"
            ],
            "routing_assignment_kl_loss": consistency_stats[
                "routing_assignment_kl_loss"
            ],
            "branch_assignment_kl_loss": consistency_stats[
                "branch_assignment_kl_loss"
            ],
            "known_conditional_kl_loss": consistency_stats[
                "known_conditional_kl_loss"
            ],
            "unknown_group_assignment_kl_loss": consistency_stats[
                "unknown_group_assignment_kl_loss"
            ],
            "within_group_micro_kl_loss": consistency_stats[
                "within_group_micro_kl_loss"
            ],
            "weighted_routing_assignment_loss": consistency_stats[
                "weighted_routing_assignment_loss"
            ],
            "weighted_unknown_group_assignment_loss": consistency_stats[
                "weighted_unknown_group_assignment_loss"
            ],
            "weighted_within_group_micro_loss": consistency_stats[
                "weighted_within_group_micro_loss"
            ],
            "target_model_js": consistency_stats["target_model_js"],
            "confidence_mean": consistency_stats["confidence_mean"],
        }
        return loss, metrics, logits_clean

    # ------------------------------------------------------------------ #
    # 评估（known singleton + unknown prototype groups + Hungarian 对齐）
    # ------------------------------------------------------------------ #
    def evaluation(self, args, data, save_results=True, plot_cm=True):
        """使用动态类别组做簇分配，Hungarian 对齐后计算 ACC/NMI/ARI。

        所有 rank 参与前向，只有 rank 0 计算指标与保存；指标会广播给
        所有 rank 用于一致诊断。test 指标不选择或回载 Stage 3 checkpoint。
        """
        preds, labels, group_probabilities = self._centroid_predict(
            data.test_dataloader
        )
        results = None

        if not getattr(args, "distributed", False) or is_main_process():
            y_pred = preds.cpu().numpy()
            y_true = labels.cpu().numpy()
            label_to_id = {
                str(label).lower().strip(): index
                for index, label in enumerate(data.all_label_list)
            }
            known_class_ids = [
                label_to_id[str(label).lower().strip()]
                for label in data.known_label_list
            ]
            results, per_class_recall, globally_mapped = detailed_clustering_score(
                y_true, y_pred, known_class_ids=known_class_ids
            )
            known_prediction_ids = list(range(self.n_known_cls))
            (
                constrained_results,
                constrained_per_class_recall,
                _,
                constrained_diagnostics,
            ) = constrained_clustering_score(
                y_true,
                y_pred,
                known_class_ids=known_class_ids,
                known_prediction_ids=known_prediction_ids,
            )
            branch_diagnostics = open_set_branch_diagnostics(
                y_true,
                y_pred,
                group_probabilities.detach().cpu().numpy(),
                known_class_ids=known_class_ids,
                known_prediction_ids=known_prediction_ids,
            )
            raw = unwrap_parallel_model(self.model)
            redundancy_diagnostics = unmerged_centroid_redundancy_diagnostics(
                raw.centroid_head.get_centroids(),
                raw.centroid_head.get_unknown_group_ids(),
                n_known=self.n_known_cls,
                similarity_threshold=float(
                    getattr(args, "unknown_k_duplicate_similarity", 0.97)
                ),
            )
            results.update(constrained_results)
            results.update(branch_diagnostics)
            results.update(redundancy_diagnostics)
            print("results", results)
            print("per_class_recall", per_class_recall)
            print(
                "constrained_per_class_recall",
                constrained_per_class_recall,
            )
            print(
                "[evaluation_diag]",
                json.dumps(
                    {
                        "evaluation_schema": self.output_paths.evaluation_schema(),
                        **constrained_diagnostics,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            )
            novel_class_ids = sorted(
                set(int(value) for value in np.unique(y_true).tolist())
                - set(int(value) for value in known_class_ids)
            )
            groups_per_novel_class = {
                int(label): int(count)
                for label, count in constrained_diagnostics.get(
                    "groups_per_novel_class", {}
                ).items()
            }
            supported_unknown_groups = [
                detail
                for detail in constrained_diagnostics.get(
                    "unknown_group_details", []
                )
                if int(detail.get("novel_true_count", 0)) > 0
            ]
            covered_novel_classes = {
                int(label)
                for detail in supported_unknown_groups
                for label in detail.get("novel_label_counts", {})
            }
            dominant_covered_novel_count = sum(
                groups_per_novel_class.get(label, 0) > 0
                for label in novel_class_ids
            )
            p4_eval_shadow = {
                "Novel_Class_Unknown_Group_Coverage": round(
                    len(covered_novel_classes) / max(len(novel_class_ids), 1),
                    6,
                ),
                "Novel_Dominant_Group_Coverage": round(
                    dominant_covered_novel_count / max(len(novel_class_ids), 1),
                    6,
                ),
                "Novel_Classes_Without_Dominant_Group": int(
                    len(novel_class_ids) - dominant_covered_novel_count
                ),
                "underclustering_deficit_classes": [
                    label
                    for label in novel_class_ids
                    if groups_per_novel_class.get(label, 0) == 0
                ],
                "Novel_Fragmentation_Excess_Groups": max(
                    len(supported_unknown_groups) - len(covered_novel_classes),
                    0,
                ),
            }
            print(
                "[evaluation_p4_shadow]",
                json.dumps(p4_eval_shadow, ensure_ascii=False, sort_keys=True),
            )
            self.test_results = results
            self.per_class_recall = per_class_recall
            self.constrained_per_class_recall = constrained_per_class_recall
            self.evaluation_diagnostics = {
                "evaluation_schema": self.output_paths.evaluation_schema(),
                **constrained_diagnostics,
                "branch": branch_diagnostics,
                "centroid_redundancy": redundancy_diagnostics,
                "p4_shadow": p4_eval_shadow,
            }

            if plot_cm:
                ind, _ = hungray_aligment(y_true, y_pred)
                if ind is None:
                    raise ValueError("Hungarian alignment failed to produce an index mapping.")
                map_ = {i[0]: i[1] for i in ind}
                y_pred = globally_mapped
                cm = confusion_matrix(y_true, y_pred)
                print("confusion matrix", cm)

            if save_results:
                self.save_results(args)

        return rank0_broadcast_object(results)

    def save_inference_bundle(self, args, data, output_dir):
        """Save every component needed to reproduce centroid predictions."""
        raw = unwrap_parallel_model(self.model)
        os.makedirs(output_dir, exist_ok=True)
        backbone_dir = os.path.join(output_dir, "backbone")
        raw.backbone.save_pretrained(backbone_dir)
        self.tokenizer.save_pretrained(output_dir)
        torch.save(
            {
                "projection_head": raw.head.state_dict(),
                "context_pooler": raw.context_pooler.state_dict(),
                "classifier": raw.classifier.state_dict(),
                "centroids": raw.centroid_head.get_centroids().detach().cpu(),
                "unknown_group_ids": raw.centroid_head.get_unknown_group_ids()
                .detach()
                .cpu(),
                "feat_dim": int(raw.centroid_head.feat_dim),
                "projection_feat_dim": int(raw.head[-1].out_features),
                "cluster_feature_mode": str(raw.cluster_feature_mode),
                "num_labels": int(self.num_labels),
                "num_true_labels": int(self.num_true_labels),
                "n_known": int(self.n_known_cls),
                "num_unknown_prototypes": int(self.n_unknown_prototypes),
                "unknown_capacity_mode": str(
                    getattr(args, "unknown_k_mode", "estimate")
                ),
                "configured_unknown_prototype_count": int(
                    getattr(args, "unknown_prototype_count", 0)
                ),
                "estimated_unknown_k": int(
                    raw.centroid_head.num_unknown_groups
                ),
                "classifier_num_labels": int(raw.classifier_num_labels),
                "context_fusion_enabled": bool(raw.context_fusion_enabled),
                "with_speaker": bool(self.with_speaker),
            },
            os.path.join(output_dir, "stage3_components.pt"),
        )
        metadata = {
            "implementation_schema": self.output_paths.implementation_schema(),
            "evaluation_schema": self.output_paths.evaluation_schema(),
            "config_fingerprint": self.output_paths.config_fingerprint(),
            "comparison_fingerprint": self.output_paths.comparison_fingerprint(),
            "all_labels": [str(label) for label in data.all_label_list],
            "known_labels": [str(label) for label in data.known_label_list],
            "known_class_count": int(data.n_known_cls),
            "unknown_prototype_count": int(self.n_unknown_prototypes),
            "unknown_capacity_mode": str(
                getattr(args, "unknown_k_mode", "estimate")
            ),
            "configured_unknown_prototype_count": int(
                getattr(args, "unknown_prototype_count", 0)
            ),
            "estimated_unknown_k": int(raw.centroid_head.num_unknown_groups),
            "unknown_group_ids": raw.centroid_head.get_unknown_group_ids()
            .detach()
            .cpu()
            .tolist(),
            "input_strategy": str(args.input_strategy),
            "with_speaker": int(args.with_speaker),
            "max_seq_length": int(args.internal_max_seq_length),
            "view_strategy": str(args.view_strategy),
            "seed": int(args.seed),
            "known_cls_ratio": float(args.known_cls_ratio),
            "labeled_ratio": float(args.labeled_ratio),
            "realized_token_change_rate": float(
                np.mean(self.augmentation_rate_history)
                if self.augmentation_rate_history
                else 0.0
            ),
            "stage3_selected_epoch": getattr(
                self, "stage3_run_summary", {}
            ).get("selected_epoch"),
            "checkpoint_selection_metric": getattr(
                self, "stage3_run_summary", {}
            ).get("checkpoint_selection_metric"),
        }
        with open(
            os.path.join(output_dir, "inference_config.json"),
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(metadata, handle, ensure_ascii=False, indent=2)

    # ------------------------------------------------------------------ #
    # 阶段三训练主循环（过量微质心 + 逻辑类别组 + 软分配）
    # ------------------------------------------------------------------ #
    def _capture_stage3_state(self):
        """Capture every trainable Stage-3 tensor and the formal centroid table."""
        raw = unwrap_parallel_model(self.model)
        backbone_prefix = getattr(raw.backbone, "base_model_prefix", "")
        mutable_prefixes = (
            f"backbone.{backbone_prefix}.",
            "head.",
            "context_pooler.",
            "centroid_head.",
        )
        state = {
            key: value.detach().cpu().clone()
            for key, value in raw.state_dict().items()
            if key.startswith(mutable_prefixes)
        }
        required = {
            name for name, parameter in raw.named_parameters() if parameter.requires_grad
        }
        missing = sorted(required - set(state))
        if missing:
            raise RuntimeError(
                f"Stage-3 checkpoint omits trainable parameters: {missing}"
            )
        if not any(key.startswith("centroid_head.") for key in state):
            raise RuntimeError("Stage-3 checkpoint omits the centroid table.")
        return state

    def _restore_stage3_state(self, state):
        raw = unwrap_parallel_model(self.model)
        restored = raw.state_dict()
        restored.update(state)
        raw.load_state_dict(restored, strict=True)

    def _canonical_unknown_health_snapshot(self, args, data):
        """Build deterministic post-training p on original unlabeled inputs."""
        snapshot = None
        context = None
        if not getattr(args, "distributed", False) or is_main_process():
            features, indices, _ = self.extract_semi_features(data, args)
            if features is None or indices is None:
                raise RuntimeError("No canonical features were extracted for cluster health.")
            num_samples = len(data.train_semi_dataset)
            if indices.numel() != num_samples or torch.unique(indices).numel() != num_samples:
                raise RuntimeError(
                    "Cluster health requires one canonical feature per semi sample."
                )
            order = torch.argsort(indices)
            indices = indices[order]
            features = features[order]
            expected = torch.arange(num_samples, dtype=indices.dtype)
            if not torch.equal(indices, expected):
                raise RuntimeError("Canonical health rows are not aligned by dataset index.")
            labels = data.train_semi_dataset.tensors[3].detach().cpu().long()[indices]
            unlabeled = labels < 0
            if not bool(unlabeled.any()):
                raise RuntimeError("Cluster health requires unlabeled samples.")
            centroids = (
                unwrap_parallel_model(self.model)
                .centroid_head.get_centroids()
                .detach().cpu()
            )
            costs = self._pairwise_squared_distances(features, centroids)
            probabilities = self._soft_assignments_from_costs(
                costs[unlabeled], float(getattr(args, "student_temp", 0.2))
            )
            snapshot = UnknownCapacitySnapshot(probabilities, data.n_known_cls)
            context = {
                "features": features[unlabeled],
                "dataset_indices": indices[unlabeled],
                "centroids": centroids,
                "probabilities": probabilities,
            }
        barrier()
        snapshot = rank0_broadcast_object(snapshot)
        barrier()
        return snapshot, context

    def _recover_unknown_clusters(self, args, data, epoch, unknown_rows, context):
        """Reseed controller-selected rows; the next epoch alone rebuilds q."""
        payload = None
        if not getattr(args, "distributed", False) or is_main_process():
            if context is None:
                raise RuntimeError("Rank 0 has no canonical recovery context.")
            recovered_centroids, recovery_stats = reseed_unknown_rows(
                context["features"],
                context["probabilities"],
                context["centroids"],
                data.n_known_cls,
                unknown_rows,
                max_relative_distortion=float(
                    getattr(args, "unknown_reseed_distortion_cap", 0.01)
                ),
            )
            for collection in (
                recovery_stats["reseeded"],
                recovery_stats["reseed_rejected"],
            ):
                for item in collection:
                    if "sample_index" in item:
                        item["dataset_index"] = int(
                            context["dataset_indices"][item["sample_index"]]
                        )
            changed = bool(recovery_stats["reseeded"])
            payload = {
                "changed": changed,
                "centroids": recovered_centroids,
                "stats": recovery_stats,
            }

        barrier()
        payload = rank0_broadcast_object(payload)
        if payload["changed"]:
            raw = unwrap_parallel_model(self.model)
            raw.centroid_head.set_centroids(payload["centroids"])
        barrier()
        if not getattr(args, "distributed", False) or is_main_process():
            print(
                f"[cluster_recovery] epoch={epoch + 1} requested={list(unknown_rows)} "
                f"reseeded={payload['stats']['reseeded']} "
                f"rejected={payload['stats']['reseed_rejected']} "
                f"distortion={payload['stats'].get('distortion_before', 0.0):.6f}->"
                f"{payload['stats'].get('distortion_after', 0.0):.6f}"
            )
        return payload["changed"], payload["stats"]

    def _set_backbone_trainable(self, trainable):
        encoder = self._get_stage3_encoder(self.model)
        encoder.requires_grad_(bool(trainable))

    def train(self, args, data):
        """Run centroid updates and clean-anchored q-to-p training.

        Every epoch builds q and its sample reliability once, commits one
        centroid update, and keeps both fixed for every optimizer step.  Only
        clean inputs learn structure from q/y; augmented inputs learn one-way
        consistency from detached clean predictions and their own clean
        feature. Reliable clean-space neighbors contribute a clean A--B bridge
        plus cross-endpoint augmented students under every view strategy; no q
        is transferred across samples. SADA differs only in how aug(.) is
        generated. Known and unknown centers each receive one branch-specific
        soft-mean/EMA update per epoch.
        """
        n_known = data.n_known_cls
        distributed = getattr(args, "distributed", False)
        scaler = torch.cuda.amp.GradScaler()

        target_known_proto_weight = float(getattr(args, "known_proto_weight", 0.08))
        known_proto_warmup_epochs = max(
            0, int(getattr(args, "known_proto_warmup_epochs", 0))
        )
        student_temp = float(getattr(args, "student_temp", 0.2))
        augmentation_weight = float(
            getattr(args, "augmentation_weight", 1.0)
        )
        view_positive_weight = float(
            getattr(args, "view_positive_weight", 0.0)
        )
        view_positive_temperature = float(
            getattr(args, "view_positive_temperature", 0.2)
        )
        semantic_multi_positive_weight = float(
            getattr(args, "semantic_multi_positive_weight", 0.0)
        )
        semantic_multi_positive_temperature = float(
            getattr(args, "semantic_multi_positive_temperature", 0.2)
        )
        assignment_temperature = float(getattr(args, "assignment_temperature", 0.2))
        if not 0.0 <= target_known_proto_weight <= 1.0:
            raise ValueError("known_proto_weight must be in [0, 1].")
        if student_temp <= 0:
            raise ValueError("student_temp must be positive.")
        if augmentation_weight < 0:
            raise ValueError("augmentation_weight must be non-negative.")
        if view_positive_weight < 0:
            raise ValueError("view_positive_weight must be non-negative.")
        if view_positive_temperature <= 0:
            raise ValueError("view_positive_temperature must be positive.")
        if semantic_multi_positive_weight < 0:
            raise ValueError("semantic_multi_positive_weight must be non-negative.")
        if semantic_multi_positive_temperature <= 0:
            raise ValueError(
                "semantic_multi_positive_temperature must be positive."
            )
        if assignment_temperature <= 0:
            raise ValueError("assignment_temperature must be positive.")

        # 唯一正式中心表：known=labeled 均值，unknown=anchored residual seeds。
        self._run_feature_geometry_diag(args, data, tag="before_stage3_init")
        print("Initializing centroids (known=labeled means, unknown=anchored residual seeds)...")
        self._init_centroids(args, data)
        if not self._model_wrapped:
            self.model = wrap_model(
                self.model,
                self.device,
                distributed=getattr(args, "distributed", False),
            )
            self._model_wrapped = True

        # Discovery owns a new optimizer and never inherits Step-1.5 momentum
        # or scheduler progress.  It is created only after the dynamically
        # resolved centroid table has its final shape.
        self._configure_stage3_trainable_modules(self.model)
        self.optimizer, self.scheduler = self.get_optimizer(args)
        diag_epochs = int(getattr(args, "collapse_diag_epochs", 12))
        collapse_diag_groups = self._build_collapse_diag_groups(data).to(self.device)
        capacity_anchor, _ = self._canonical_unknown_health_snapshot(args, data)
        anchor_issues = capacity_anchor.anchor_issues(
            min_soft_share=float(
                getattr(args, "capacity_anchor_min_soft_share", 1e-4)
            ),
            min_branch_fraction=float(
                getattr(args, "capacity_anchor_min_branch_fraction", 1e-4)
            ),
            require_all_rows=not bool(
                int(getattr(args, "prototype_grouping_enabled", 1))
            ),
        )
        if anchor_issues:
            raise RuntimeError(
                "Stage-3 capacity anchor initialization failed: "
                + ", ".join(anchor_issues)
            )
        cluster_health = UnknownClusterHealthController.from_args(args, capacity_anchor)
        health_grace_epochs = max(
            int(math.ceil(float(getattr(args, "stage3_warmup_epochs", 0.0)))),
            int(getattr(args, "stage3_freeze_backbone_epochs", 0)),
            (
                int(getattr(args, "grouping_warmup_epochs", 0))
                if bool(int(getattr(args, "prototype_grouping_enabled", 0)))
                else 0
            ),
        )
        last_healthy_state = self._capture_stage3_state()
        self.stage3_run_summary = {
            "termination_reason": "completed",
            "selected_epoch": 0,
            "last_completed_epoch": 0,
            "recovered_rows": [],
            "rollback_used": 0,
            "capacity_anchor_epoch": 0,
            "capacity_grace_epochs": int(health_grace_epochs),
            "semantic_score": unknown_semantic_score(capacity_anchor),
            "semantic_score_used_for_control": 0,
            "checkpoint_selection_metric": "last_healthy_completed_epoch",
            "initial_unknown_prototypes": int(self.n_unknown_prototypes),
            "estimated_unknown_k": int(self.n_unknown_prototypes),
            "unknown_group_ids": list(range(self.n_unknown_prototypes)),
            "grouping_frozen": 0,
        }

        for epoch in trange(int(args.num_train_epochs), **tqdm_kwargs(desc="Epoch")):
            data.set_epoch(epoch)

            freeze_epochs = max(
                0, int(getattr(args, "stage3_freeze_backbone_epochs", 2))
            )
            self._set_backbone_trainable(epoch >= freeze_epochs)

            # Build one q, update known/unknown rows from their branch-specific
            # soft responsibilities, then freeze both q and centroids for all
            # minibatches in this epoch.
            m_step_stats = self._refresh_global_soft_assignments(args, data, epoch)
            grouping_stats = m_step_stats["grouping"]
            self.stage3_run_summary.update(
                estimated_unknown_k=int(grouping_stats["group_count"]),
                unknown_group_ids=list(grouping_stats["group_ids"]),
                grouping_frozen=int(grouping_stats["frozen"]),
                grouping_stable_epochs=int(grouping_stats["stable_epochs"]),
            )
            if not m_step_stats["valid"]:
                self._restore_stage3_state(last_healthy_state)
                self.stage3_run_summary.update(
                    termination_reason=f"learner_invariant:{m_step_stats['invalid_reason']}",
                    selected_epoch=self.stage3_run_summary["selected_epoch"],
                    rollback_used=1,
                )
                if not distributed or is_main_process():
                    print(
                        "[stage3_stop] learner candidate was not committed; "
                        "restored last healthy state."
                    )
                barrier()
                break
            if self.epoch_assignment_targets is None:
                raise RuntimeError("Global assignment targets were not initialized.")
            if self.epoch_assignment_weights is None:
                raise RuntimeError("Global assignment weights were not initialized.")
            if self.epoch_novelty_scores is None:
                raise RuntimeError("Global assignment diagnostics were not initialized.")
            if known_proto_warmup_epochs > 0:
                known_proto_weight = target_known_proto_weight * min(
                    1.0, float(epoch + 1) / known_proto_warmup_epochs
                )
            else:
                known_proto_weight = target_known_proto_weight

            sampler = getattr(self.train_dataloader, "batch_sampler", None)
            if sampler is None or not hasattr(sampler, "set_epoch"):
                sampler = getattr(self.train_dataloader, "sampler", None)
            if sampler is not None and hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)

            # 同步所有 rank，确保没有死锁
            barrier()

            self.model.train()

            tr_loss = tr_known_proto = tr_proto_consistency = 0.0
            tr_augmentation_consistency = 0.0
            tr_same_sample_view_positive = 0.0
            tr_semantic_multi_positive = 0.0
            tr_assignment_kl = tr_structural_assignment = 0.0
            tr_routing_kl = tr_branch_kl = tr_known_conditional_kl = 0.0
            tr_unknown_group_kl = tr_within_group_micro_kl = 0.0
            tr_weighted_routing = tr_weighted_unknown_group = 0.0
            tr_weighted_within_group_micro = 0.0
            tr_target_model_js = tr_confidence = 0.0
            nb_tr_steps = 0
            running_soft_counts = torch.zeros(self.num_labels, device=self.device)
            running_hist = torch.zeros(self.num_labels, dtype=torch.long, device=self.device)
            running_assignment_target_mass = torch.zeros(self.num_labels, device=self.device)
            running_assignment_target_hist = torch.zeros(
                self.num_labels, dtype=torch.long, device=self.device
            )
            # entropy_sum, max_prob_sum, concentration_sum, sample_count
            running_assignment_target_aux = torch.zeros(4, device=self.device)
            # changed ordinary tokens, eligible ordinary tokens
            running_augmentation_counts = torch.zeros(2, device=self.device)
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
                batch_assignment_weights = self.epoch_assignment_weights[
                    batch_indices.long()
                ]
                view_one, view_two = self.build_dual_views(args, batch)
                positive_view_one = None
                positive_view_two = None
                positive_anchor_positions = None
                positive_pair_weights = None
                if semantic_multi_positive_weight > 0.0:
                    if (
                        self.epoch_semantic_pair_indices is None
                        or self.epoch_semantic_pair_weights is None
                    ):
                        raise RuntimeError(
                            "Semantic pair tables were not initialized."
                        )
                    batch_indices_cpu = batch_indices.detach().cpu().long()
                    partner_indices = self.epoch_semantic_pair_indices[
                        batch_indices_cpu
                    ]
                    pair_weights = self.epoch_semantic_pair_weights[
                        batch_indices_cpu
                    ].float()
                    valid_pairs = partner_indices >= 0
                    pair_weights = (
                        pair_weights
                        * valid_pairs.float()
                        * (~labeled_mask.detach().cpu()).float()
                    )
                    positive_anchor_positions_cpu = torch.nonzero(
                        pair_weights > 0, as_tuple=False
                    ).squeeze(1)
                    if positive_anchor_positions_cpu.numel() > 0:
                        # Reciprocal edges can repeat the same sample inside a
                        # minibatch (A->B and B->A). Keep the strongest
                        # disjoint matching to avoid counting one semantic
                        # sample several times in the same positive set.
                        ordered_positions = sorted(
                            positive_anchor_positions_cpu.tolist(),
                            key=lambda position: float(pair_weights[position]),
                            reverse=True,
                        )
                        used_sample_ids = set()
                        kept_positions = []
                        for position in ordered_positions:
                            anchor_id = int(batch_indices_cpu[position])
                            partner_id = int(partner_indices[position])
                            if (
                                anchor_id == partner_id
                                or anchor_id in used_sample_ids
                                or partner_id in used_sample_ids
                            ):
                                continue
                            kept_positions.append(position)
                            used_sample_ids.update((anchor_id, partner_id))
                        positive_anchor_positions_cpu = torch.tensor(
                            kept_positions, dtype=torch.long
                        )
                    if positive_anchor_positions_cpu.numel() > 0:
                        selected_partner_indices = partner_indices[
                            positive_anchor_positions_cpu
                        ]
                        pair_batch = tuple(
                            tensor[selected_partner_indices].to(
                                self.device, non_blocking=True
                            )
                            for tensor in data.train_semi_dataset.tensors
                        )
                        (
                            positive_view_one,
                            positive_view_two,
                        ) = self.build_dual_views(args, pair_batch)
                        positive_anchor_positions = (
                            positive_anchor_positions_cpu.to(self.device)
                        )
                        positive_pair_weights = pair_weights[
                            positive_anchor_positions_cpu
                        ].to(self.device, non_blocking=True)
                view_length = int(view_one["input_ids"].size(1))
                eligible_tokens = (
                    batch[1][:, :view_length].bool()
                    & ~batch[4][:, :view_length].bool()
                )
                changed_tokens = (
                    view_one["input_ids"]
                    != batch[0][:, :view_length]
                ) & eligible_tokens
                running_augmentation_counts += torch.stack(
                    [changed_tokens.sum(), eligible_tokens.sum()]
                ).float()

                with torch.set_grad_enabled(True):
                    with torch.cuda.amp.autocast():
                        loss, step_metrics, logits_clean = self._compute_stage3_batch_loss(
                            view_one=view_one,
                            view_two=view_two,
                            targets=targets,
                            labeled_mask=labeled_mask,
                            assignment_targets=batch_assignment_targets,
                            assignment_weights=batch_assignment_weights,
                            known_proto_weight=known_proto_weight,
                            student_temp=student_temp,
                            augmentation_weight=augmentation_weight,
                            view_positive_weight=view_positive_weight,
                            view_positive_temperature=view_positive_temperature,
                            positive_view_one=positive_view_one,
                            positive_view_two=positive_view_two,
                            positive_anchor_positions=positive_anchor_positions,
                            positive_pair_weights=positive_pair_weights,
                            semantic_multi_positive_weight=(
                                semantic_multi_positive_weight
                            ),
                            semantic_multi_positive_temperature=(
                                semantic_multi_positive_temperature
                            ),
                        )

                        tr_loss += loss.item()
                        tr_known_proto += float(
                            step_metrics["known_proto_loss"]
                        )
                        tr_proto_consistency += float(
                            step_metrics["proto_consistency_loss"]
                        )
                        tr_augmentation_consistency += float(
                            step_metrics["augmentation_consistency_loss"]
                        )
                        tr_same_sample_view_positive += float(
                            step_metrics["same_sample_view_positive_loss"]
                        )
                        tr_semantic_multi_positive += float(
                            step_metrics["semantic_multi_positive_loss"]
                        )
                        tr_assignment_kl += float(step_metrics["assignment_kl_loss"])
                        tr_structural_assignment += float(
                            step_metrics["structural_assignment_loss"]
                        )
                        tr_routing_kl += float(
                            step_metrics["routing_assignment_kl_loss"]
                        )
                        tr_branch_kl += float(
                            step_metrics["branch_assignment_kl_loss"]
                        )
                        tr_known_conditional_kl += float(
                            step_metrics["known_conditional_kl_loss"]
                        )
                        tr_unknown_group_kl += float(
                            step_metrics["unknown_group_assignment_kl_loss"]
                        )
                        tr_within_group_micro_kl += float(
                            step_metrics["within_group_micro_kl_loss"]
                        )
                        tr_weighted_routing += float(
                            step_metrics["weighted_routing_assignment_loss"]
                        )
                        tr_weighted_unknown_group += float(
                            step_metrics[
                                "weighted_unknown_group_assignment_loss"
                            ]
                        )
                        tr_weighted_within_group_micro += float(
                            step_metrics["weighted_within_group_micro_loss"]
                        )
                        tr_target_model_js += float(step_metrics["target_model_js"])
                        tr_confidence += float(step_metrics["confidence_mean"])
                        running_assignment_target_mass += step_metrics["assignment_target_mass"].float()
                        unlabeled_targets = batch_assignment_targets[~labeled_mask]
                        if unlabeled_targets.numel() > 0:
                            running_assignment_target_hist += torch.bincount(
                                unlabeled_targets.argmax(dim=1),
                                minlength=self.num_labels,
                            )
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
                    self.optimizer.zero_grad()

                with torch.no_grad():
                    unlabeled_batch = ~labeled_mask
                    if unlabeled_batch.any():
                        soft = F.softmax(
                            logits_clean.detach()[unlabeled_batch] / student_temp,
                            dim=1,
                        )
                        running_soft_counts += soft.sum(dim=0)
                        running_hist += torch.bincount(
                            logits_clean.detach()[unlabeled_batch].argmax(dim=1),
                            minlength=self.num_labels,
                        )
                    self._update_collapse_diag(
                        collapse_diag,
                        logits_clean,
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
            assignment_target_hist = self._gather_counts(
                running_assignment_target_hist.float(), distributed
            ).long()
            assignment_target_aux = self._gather_counts(running_assignment_target_aux, distributed)
            augmentation_counts = self._gather_counts(
                running_augmentation_counts, distributed
            )
            realized_augmentation_rate = float(
                (
                    augmentation_counts[0]
                    / augmentation_counts[1].clamp_min(1.0)
                ).item()
            )
            self.augmentation_rate_history.append(realized_augmentation_rate)

            denom = max(nb_tr_steps, 1)
            if not distributed or is_main_process():
                routing_structure_weight = float(
                    getattr(args, "routing_assignment_loss_weight", 1.0)
                )
                unknown_group_structure_weight = float(
                    getattr(
                        args,
                        "unknown_group_assignment_loss_weight",
                        0.5,
                    )
                )
                within_group_micro_structure_weight = float(
                    getattr(args, "within_group_micro_loss_weight", 0.25)
                )
                print(
                    f"train_loss: {tr_loss/denom:.4f}, "
                    f"known_proto_ce: {tr_known_proto/denom:.4f}, "
                    f"proto_consistency: {tr_proto_consistency/denom:.4f}, "
                    f"assignment_full_kl: {tr_assignment_kl/denom:.4f}, "
                    "assignment_structural: "
                    f"{tr_structural_assignment/denom:.4f}, "
                    f"routing_kl: {tr_routing_kl/denom:.4f}, "
                    f"branch_kl: {tr_branch_kl/denom:.4f}, "
                    "known_conditional_kl: "
                    f"{tr_known_conditional_kl/denom:.4f}, "
                    "unknown_group_kl: "
                    f"{tr_unknown_group_kl/denom:.4f}, "
                    "within_group_micro_kl: "
                    f"{tr_within_group_micro_kl/denom:.4f}, "
                    f"q_p_js: {tr_target_model_js/denom:.4f}, "
                    f"q_confidence: {tr_confidence/denom:.4f}, "
                    "augmentation_consistency: "
                    f"{tr_augmentation_consistency/denom:.4f}, "
                    "same_sample_view_positive: "
                    f"{tr_same_sample_view_positive/denom:.4f}, "
                    "semantic_multi_positive: "
                    f"{tr_semantic_multi_positive/denom:.4f}"
                )
                print(
                    "assignment_structure_weights: "
                    f"routing={routing_structure_weight:.4f} "
                    f"unknown_group={unknown_group_structure_weight:.4f} "
                    "within_group_micro="
                    f"{within_group_micro_structure_weight:.4f} "
                    "weighted_contributions(routing/group/micro)="
                    f"{tr_weighted_routing/denom:.4f}/"
                    f"{tr_weighted_unknown_group/denom:.4f}/"
                    f"{tr_weighted_within_group_micro/denom:.4f}"
                )
                print(
                    f"known_proto_w={known_proto_weight:.4f}/"
                    f"{target_known_proto_weight:.4f}, "
                    f"augmentation_w={augmentation_weight:.4f}, "
                    f"view_positive_w={view_positive_weight:.4f}, "
                    f"view_positive_temp={view_positive_temperature:.4f}, "
                    "semantic_multi_positive_w="
                    f"{semantic_multi_positive_weight:.4f}, "
                    "semantic_multi_positive_temp="
                    f"{semantic_multi_positive_temperature:.4f}"
                )
                print(
                    "augmentation_diag: "
                    f"view={args.view_strategy} "
                    f"nominal_ratio={effective_augmentation_ratio(args):.4f} "
                    f"realized_token_change={realized_augmentation_rate:.4f}"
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

                    hard_unknown_occupancy = unknown_occupancy_stats(
                        hist[n_known:].float()
                    )
                    soft_unknown_occupancy = unknown_occupancy_stats(
                        counts[n_known:].float()
                    )
                    target_unknown_occupancy = unknown_occupancy_stats(
                        assignment_target_mass[n_known:].float()
                    )
                    target_hard_unknown_occupancy = unknown_occupancy_stats(
                        assignment_target_hist[n_known:].float()
                    )
                    print(
                        "unknown_occupancy: "
                        f"hard_share={hard_unknown_occupancy['conditional_shares']} "
                        f"target_hard_share="
                        f"{target_hard_unknown_occupancy['conditional_shares']} "
                        f"soft_share={soft_unknown_occupancy['conditional_shares']} "
                        f"target_share={target_unknown_occupancy['conditional_shares']} "
                        f"effective_k(h/th/s/t)="
                        f"{hard_unknown_occupancy['effective_k']:.3f}/"
                        f"{target_hard_unknown_occupancy['effective_k']:.3f}/"
                        f"{soft_unknown_occupancy['effective_k']:.3f}/"
                        f"{target_unknown_occupancy['effective_k']:.3f} "
                        f"top1(h/th/s/t)="
                        f"{hard_unknown_occupancy['top1_share']:.4f}/"
                        f"{target_hard_unknown_occupancy['top1_share']:.4f}/"
                        f"{soft_unknown_occupancy['top1_share']:.4f}/"
                        f"{target_unknown_occupancy['top1_share']:.4f}"
                    )

            # The controller reads exactly one deterministic post-training p.
            health_snapshot, recovery_context = (
                self._canonical_unknown_health_snapshot(args, data)
            )
            capacity_enforced = epoch >= health_grace_epochs
            decision = cluster_health.step(
                health_snapshot,
                enforce=capacity_enforced,
            )
            health_status = decision.status
            semantic_score = unknown_semantic_score(health_snapshot)
            self.stage3_run_summary.update(
                last_completed_epoch=epoch + 1,
                semantic_score=semantic_score,
            )
            if not distributed or is_main_process():
                print(
                    "unknown_cluster_health: source=canonical_model_p "
                    f"action={decision.action} reason={decision.reason} "
                    f"hard/soft_branch="
                    f"{health_status['hard_unknown_fraction']:.4f}/"
                    f"{health_status['soft_unknown_fraction']:.4f} "
                    f"hard/soft_anchor="
                    f"{health_status['hard_branch_anchor_ratio']:.4f}/"
                    f"{health_status['soft_branch_anchor_ratio']:.4f} "
                    f"below(hard/soft/joint)="
                    f"{int(health_status['hard_branch_below_threshold'])}/"
                    f"{int(health_status['soft_branch_below_threshold'])}/"
                    f"{int(health_status['global_bad'])} "
                    f"enforced={int(capacity_enforced)} "
                    f"grace_epochs={health_grace_epochs} "
                    f"hard_share="
                    f"{health_status['hard_unknown_stats']['conditional_shares']} "
                    f"soft_share="
                    f"{health_status['soft_unknown_stats']['conditional_shares']} "
                    f"bad_rows={health_status['bad_rows']} "
                    f"row_control={int(health_status['row_control_enabled'])} "
                    f"semantic_score={semantic_score:.4f} "
                    "semantic_score_used_for_control=0"
                )

            stop_reason = None
            if decision.update_last_healthy:
                last_healthy_state = self._capture_stage3_state()
                self.stage3_run_summary["selected_epoch"] = epoch + 1
            elif decision.action == "recover":
                changed, recovery_stats = self._recover_unknown_clusters(
                    args, data, epoch, decision.rows, recovery_context
                )
                self.stage3_run_summary["recovered_rows"].extend(decision.rows)
                if not changed or recovery_stats["reseed_rejected"]:
                    stop_reason = "capacity_recovery_failed"
                elif epoch + 1 == int(args.num_train_epochs):
                    stop_reason = "unconfirmed_final_epoch_recovery"
            elif decision.action == "stop":
                stop_reason = f"capacity:{decision.reason}"

            if stop_reason is not None:
                self._restore_stage3_state(last_healthy_state)
                self.stage3_run_summary.update(
                    termination_reason=stop_reason,
                    rollback_used=1,
                )
                if not distributed or is_main_process():
                    print(
                        f"[stage3_stop] reason={stop_reason}; "
                        "restored last healthy state and ended Step 3."
                    )
                barrier()
                break
            if collapse_diag is not None:
                raw = unwrap_parallel_model(self.model)
                centroid_diag = raw.centroid_head.get_centroids().detach()
                self._print_collapse_diag(collapse_diag, centroid_diag, n_known, distributed)

            if int(getattr(args, "test_eval_every_epoch", 1)):
                print(f"\n[Per-epoch test eval @ epoch {epoch + 1}]")
                self.evaluation(
                    args, data, save_results=False, plot_cm=False
                )

        if (
            self.stage3_run_summary["termination_reason"] == "completed"
            and cluster_health.recovering
        ):
            self._restore_stage3_state(last_healthy_state)
            self.stage3_run_summary.update(
                termination_reason="unconfirmed_recovery_at_training_end",
                rollback_used=1,
            )
        if self.stage3_run_summary["termination_reason"] == "completed":
            self.stage3_run_summary["selected_epoch"] = self.stage3_run_summary[
                "last_completed_epoch"
            ]
        # Any rollback path may restore an older logical partition.  Derive
        # the persisted cardinality/mapping from the actual restored model,
        # never from the final loop iteration's grouping diagnostics.
        selected_head = unwrap_parallel_model(self.model).centroid_head
        self.stage3_run_summary.update(
            estimated_unknown_k=int(selected_head.num_unknown_groups),
            unknown_group_ids=(
                selected_head.get_unknown_group_ids().detach().cpu().tolist()
            ),
        )
        return None

    def get_optimizer(self, args):
        """构建阶段三训练的优化器与调度器。"""
        backbone_lr = float(args.stage3_backbone_lr)
        projection_lr = float(args.stage3_projection_lr)
        if backbone_lr <= 0 or projection_lr <= 0:
            raise ValueError("Stage 3 learning rates must be positive.")

        num_warmup_steps = int(self.num_stage3_warmup_steps)
        raw_model = unwrap_parallel_model(self.model)
        encoder = self._get_stage3_encoder(raw_model)
        trainable_modules = (
            ("backbone", encoder, backbone_lr),
            ("projection", raw_model.head, projection_lr),
            ("context_pooler", raw_model.context_pooler, projection_lr),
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
                f"warmup_epochs={float(args.stage3_warmup_epochs):g} "
                f"warmup_steps={num_warmup_steps} "
                "warmup_source=fixed_stage3_epochs"
            )
            print(
                "[optimizer:stage3] "
                f"backbone_lr={backbone_lr:g} "
                f"projection_lr={projection_lr:g} "
                f"backbone_params={trainable_counts['backbone']} "
                f"projection_params={trainable_counts['projection']} "
                f"context_pooler_params={trainable_counts['context_pooler']} "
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
        if getattr(source, "centroid_head", None) is not None:
            raise ValueError(
                "Stage 3 must initialize from the centroid-free Step-1.5 model."
            )
        if int(source.classifier.out_features) != self.n_known_cls:
            raise ValueError(
                "Step-1.5 known classifier cardinality does not match Stage 3."
            )
        loaded_components = ["backbone"]
        if hasattr(source, "head") and hasattr(target, "head"):
            source_head = source.head.state_dict()
            target_head = target.head.state_dict()
            shapes_match = all(
                key in target_head and target_head[key].shape == value.shape
                for key, value in source_head.items()
            )
            if shapes_match:
                target.head.load_state_dict(source_head, strict=True)
                loaded_components.append("projection_head")
        if hasattr(source, "context_pooler") and hasattr(target, "context_pooler"):
            source_pooler = source.context_pooler.state_dict()
            target_pooler = target.context_pooler.state_dict()
            shapes_match = all(
                key in target_pooler and target_pooler[key].shape == value.shape
                for key, value in source_pooler.items()
            )
            if shapes_match:
                target.context_pooler.load_state_dict(source_pooler, strict=True)
                loaded_components.append("context_pooler")
        if hasattr(source, "classifier") and hasattr(target, "classifier"):
            source_classifier = source.classifier.state_dict()
            target_classifier = target.classifier.state_dict()
            shapes_match = all(
                key in target_classifier
                and target_classifier[key].shape == value.shape
                for key, value in source_classifier.items()
            )
            if not shapes_match:
                raise ValueError(
                    "Step-1.5/Step-3 known-classifier shapes do not match."
                )
            target.classifier.load_state_dict(source_classifier, strict=True)
            loaded_components.append("known_classifier")
        print(
            "[Stage 3] initialized components="
            f"{loaded_components} cluster_feature_mode={target.cluster_feature_mode}"
        )

    def get_features_labels(self, dataloader, model, args, use_cls=False):
        """提取给定数据加载器的特征与标签。

        Args:
            use_cls: True 时返回 current/context pooler 后的 CLS 表示；
                     False 时返回模型实际使用的聚类空间特征。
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
            feat_dim = unwrap_parallel_model(model).centroid_head.feat_dim
        total_features = []
        total_labels = []

        for batch in tqdm(dataloader, **tqdm_kwargs(desc="Extracting representation")):
            batch = tuple(t.to(self.device) for t in batch)
            input_ids, input_mask, segment_ids, label_ids, special_mask = batch[:5]
            X = {
                "input_ids": input_ids,
                "attention_mask": input_mask,
                "token_type_ids": segment_ids,
                "special_tokens_mask": special_mask,
            }
            if self.with_speaker:
                X["speaker_ids"] = batch[6]
            with torch.no_grad():
                output = model(X, output_hidden_states=use_cls)
                feature = output["hidden_states"] if use_cls else output["features"]

            total_features.append(feature)
            total_labels.append(label_ids)

        if not total_features:
            return (
                torch.empty(0, feat_dim, device=self.device),
                torch.empty(0, dtype=torch.long, device=self.device),
            )
        return torch.cat(total_features, dim=0), torch.cat(total_labels, dim=0)

    def save_results(self, args):
        """将测试结果追加保存到结果文件。"""
        if getattr(args, "distributed", False) and not is_main_process():
            return
        self.output_paths.results_dir()

        recorded_fields = (
            "known_cls_ratio",
            "labeled_ratio",
            "seed",
            "view_strategy",
            "input_strategy",
            "with_speaker",
            "noise_ratio",
            "random_mask_ratio",
            "random_replace_ratio",
            "random_swap_ratio",
            "external_pretrain_enabled",
            "use_transformer_student",
            "unknown_reseed_enabled",
            "novelty_gate_enabled",
            "novelty_anchor_enabled",
            "known_centroid_ema",
            "known_centroid_labeled_anchor_weight",
            "centroid_ema",
            "unknown_prototype_count",
            "prototype_grouping_enabled",
            "grouping_min_novelty",
            "grouping_assignment_overlap_weight",
            "grouping_semantic_overlap_weight",
            "grouping_merge_threshold",
            "grouping_min_common_mass",
            "grouping_min_relative_margin",
            "grouping_preference_patience",
            "grouping_warmup_epochs",
            "grouping_freeze_epoch",
            "grouping_stability_patience",
            "grouping_freeze_on_stability",
            "grouping_semantic_evidence_enabled",
            "grouping_semantic_confirm_threshold",
            "grouping_semantic_min_common_mass",
            "grouping_semantic_shadow_mode",
            "routing_assignment_loss_weight",
            "unknown_group_assignment_loss_weight",
            "within_group_micro_loss_weight",
            "init_micro_cluster_count",
            "init_overcluster_factor",
            "semantic_multi_positive_weight",
            "semantic_multi_positive_temperature",
            "view_positive_weight",
            "view_positive_temperature",
            "semantic_pair_refresh_epochs",
            "semantic_pair_neighbor_k",
            "semantic_pair_neighbor_chunk_size",
            "semantic_pair_max_samples",
            "semantic_pair_min_novelty",
            "semantic_pair_min_feature_similarity",
            "semantic_pair_min_assignment_similarity",
            "context_fusion_enabled",
            "attribution_target",
            "capacity_patience",
            "capacity_recovery_confirm_epochs",
            "stage3_warmup_epochs",
        )
        experiment = {
            "dataset": args.internal_dataset,
            "implementation_schema": self.output_paths.implementation_schema(),
            "evaluation_schema": self.output_paths.evaluation_schema(),
            "config_fingerprint": self.output_paths.config_fingerprint(),
            "comparison_fingerprint": self.output_paths.comparison_fingerprint(),
            "cluster_feature_mode": str(
                unwrap_parallel_model(self.model).cluster_feature_mode
            ),
            "augmentation_family": {
                "SADA": "semantic_mask",
                "random_mask": "random_mask",
                "random_replace": "random_replace",
                "random_swap": "random_swap",
                "dropout": "dropout_control",
                "none": "clean_control",
                "context_dropout": "context_control",
            }[str(args.view_strategy)],
            "augmentation_ratio": effective_augmentation_ratio(args),
            "realized_token_change_rate": (
                float(self.saved_realized_token_change_rate)
                if getattr(self, "saved_realized_token_change_rate", None)
                is not None
                else (
                    float(np.mean(self.augmentation_rate_history))
                    if self.augmentation_rate_history
                    else float("nan")
                )
            ),
            "evaluation_source_bundle": getattr(
                self, "evaluation_source_bundle", "final_training_state"
            ),
        }
        experiment.update(
            {field: getattr(args, field) for field in recorded_fields}
        )
        experiment.update(getattr(self, "stage3_run_summary", {}))
        if isinstance(experiment.get("recovered_rows"), list):
            experiment["recovered_rows"] = json.dumps(
                experiment["recovered_rows"], ensure_ascii=False
            )
        results = dict(self.test_results, **experiment)
        new_row = pd.DataFrame([results])

        def upsert_result(path):
            candidate = new_row
            table = candidate
            if os.path.exists(path):
                previous = pd.read_csv(path)
                if not isinstance(previous, pd.DataFrame):
                    raise ValueError(f"{path} could not be loaded as a DataFrame")
                if {"dataset", "config_fingerprint"}.issubset(previous.columns):
                    duplicate = (
                        previous["dataset"].astype(str).eq(str(args.internal_dataset))
                        & previous["config_fingerprint"].astype(str).eq(
                            str(experiment["config_fingerprint"])
                        )
                    )
                    if bool(duplicate.any()):
                        # Eval-only may load an older bundle that predates a
                        # metadata field. Preserve the last training row's
                        # non-null provenance while replacing its metrics.
                        merged = previous.loc[duplicate].iloc[-1].to_dict()
                        for key, value in new_row.iloc[0].to_dict().items():
                            missing = value is None or (
                                isinstance(value, (float, np.floating))
                                and np.isnan(value)
                            )
                            if not missing:
                                merged[key] = value
                        candidate = pd.DataFrame([merged])
                    previous = previous.loc[~duplicate]
                table = pd.concat(
                    [previous, candidate], ignore_index=True, sort=False
                )
            temporary_path = path + ".tmp"
            table.to_csv(temporary_path, index=False)
            os.replace(temporary_path, path)
            return len(table)

        results_path = self.output_paths.results_csv_path()
        result_count = upsert_result(results_path)
        augmentation_path = self.output_paths.augmentation_results_csv_path()
        augmentation_count = upsert_result(augmentation_path)
        print(
            "[results] "
            f"view={args.view_strategy} "
            f"ratio={effective_augmentation_ratio(args):.2f} "
            f"all_rows={result_count} augmentation_rows={augmentation_count} "
            f"comparison_csv={augmentation_path}"
        )
        if hasattr(self, "per_class_recall"):
            per_class_path = os.path.join(
                self.output_paths.experiment_results_dir(),
                "per_class_recall.json",
            )
            with open(per_class_path, "w", encoding="utf-8") as handle:
                json.dump(self.per_class_recall, handle, ensure_ascii=False, indent=2)
        if hasattr(self, "constrained_per_class_recall"):
            constrained_per_class_path = os.path.join(
                self.output_paths.experiment_results_dir(),
                "constrained_per_class_recall.json",
            )
            with open(
                constrained_per_class_path, "w", encoding="utf-8"
            ) as handle:
                json.dump(
                    self.constrained_per_class_recall,
                    handle,
                    ensure_ascii=False,
                    indent=2,
                )
        if hasattr(self, "evaluation_diagnostics"):
            evaluation_diagnostics_path = os.path.join(
                self.output_paths.experiment_results_dir(),
                "evaluation_diagnostics.json",
            )
            with open(
                evaluation_diagnostics_path, "w", encoding="utf-8"
            ) as handle:
                json.dump(
                    self.evaluation_diagnostics,
                    handle,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )

    def visualize_Tsne(self, data, args, n_samples=5000, epoch=None):
        """生成并保存测试表示的 UMAP 可视化，同时输出两张图：

        1. current/context pooler 后的 CLS 表示——展示主语义空间的全局结构。
        2. Projection head 输出（feat_dim 维）——用于检查 Stage 1.5/projection 几何。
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
                input_ids, input_mask, segment_ids, label_ids, special_mask = batch[:5]
                X = {
                    "input_ids": input_ids,
                    "attention_mask": input_mask,
                    "token_type_ids": segment_ids,
                    "special_tokens_mask": special_mask,
                }
                if self.with_speaker:
                    X["speaker_ids"] = batch[6]
                # 同时提取当前 CLS/context 表示和 projection head 输出
                outputs = self.model(X, output_hidden_states=True)
                cls_emb  = outputs["hidden_states"].detach().cpu().numpy()   # (B, 768)
                proj_emb = outputs["projected_features"].detach().cpu().numpy()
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
