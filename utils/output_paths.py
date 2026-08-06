"""统一管理项目输出目录与实验级文件命名。"""

import hashlib
import json
import os
import re

from utils.augmentation_policy import effective_augmentation_ratio


class OutputPaths:
    """从稳定的根目录派生同一次实验的全部输出路径。"""

    _STEP15_ARTIFACT_SCHEMA = "shared-step15-v9-unified-speaker-switch"
    _STAGE2_SCORE_ARTIFACT_SCHEMA = "step2-teacher-scores-v8-raw-word-importance"
    _STAGE2_RANKER_ARTIFACT_SCHEMA = (
        "step2-student-ranker-v13-kfold-early-stop-final-refit"
    )
    _STAGE3_MASK_ARTIFACT_SCHEMA = "stage3-sada-mask-budget-v8-pairwise-ranker"
    _STAGE1_ARTIFACT_SCHEMA = "internal-pretrain-v3-replay-normalized-ce"
    _TRAINING_IMPLEMENTATION_SCHEMA = "stage3-dynamic-positive-residual-capacity-v26"
    _EVALUATION_SCHEMA = "stage3-evaluation-v1-known-fixed-novel-hungarian"

    _COMPARISON_EXCLUDED_FIELDS = {
        "seed",
        "view_strategy",
        "noise_ratio",
        "random_mask_ratio",
        "random_replace_ratio",
        "random_swap_ratio",
    }

    _NON_TRAINING_FIELDS = {
        "log_dir",
        "model_dir",
        "visualization_dir",
        "results_dir",
        "cache_dir",
        "gpu_ids",
        "local_rank",
        "distributed",
        "rank",
        "world_size",
        "assignment_chunk_size",
        "visualize_refine",
        "collapse_diag_epochs",
        "prototype_diag_epochs",
        "prototype_diag_low_ratio",
        "feature_geometry_diag",
        "feature_diag_spaces",
        "feature_diag_max_samples",
        "feature_diag_knn_k",
        "feature_diag_kmeans_n_init",
        "llm_decisions",
        "llm_url",
        "llm_model",
        "llm_key",
        "llm_key_env",
        "llm_url_env",
        "llm_model_env",
        "llm_env_file",
        "llm_timeout",
        "llm_headers",
        "llm_fallback",
        "llm_fail_open",
        "llm_semantic_replay",
        "test_eval_every_epoch",
        "stage3_eval_only",
        "stage3_eval_model_dir",
    }

    def __init__(self, args):
        self.args = args
        self.experiment_name = self._build_experiment_name()
        self.run_name = self.experiment_name

    @staticmethod
    def ensure_dir(path):
        """确保目录存在并返回原路径。"""
        if path:
            os.makedirs(path, exist_ok=True)
        return path

    @staticmethod
    def ensure_parent_dir(file_path):
        """确保文件所在父目录存在并返回原路径。"""
        parent_dir = os.path.dirname(file_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        return file_path

    @staticmethod
    def _slug(value):
        """将参数值转换为可读且稳定的路径片段。"""
        return re.sub(r"[^A-Za-z0-9._-]+", "-", str(value)).strip("-_") or "default"

    def _build_experiment_name(self):
        return (
            f"{self._slug(self.args.internal_dataset)}"
            f"_l{self._slug(self.args.labeled_ratio)}"
            f"_k{self._slug(self.args.known_cls_ratio)}"
            f"_i{self._slug(self.args.input_strategy)}"
            f"_w{int(self.args.with_speaker)}"
            f"_s{int(self.args.seed)}"
            f"_v{self._slug(self.args.view_strategy)}"
            f"_r{self._slug(effective_augmentation_ratio(self.args))}"
            f"_ext{int(self.args.external_pretrain_enabled)}"
        )

    def training_config(self):
        """返回决定训练结果的稳定参数，不包含路径、运行设备和纯诊断项。"""
        config = {}
        for key, value in vars(self.args).items():
            if key in self._NON_TRAINING_FIELDS:
                continue
            if value is None or isinstance(value, (bool, int, float, str)):
                config[key] = value
        return dict(sorted(config.items()))

    def config_fingerprint(self):
        """返回训练配置与实现版本的短指纹。"""
        payload = json.dumps(
            {
                "implementation_schema": self._TRAINING_IMPLEMENTATION_SCHEMA,
                "training_config": self.training_config(),
            },
            sort_keys=True,
            ensure_ascii=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:10]

    def implementation_schema(self):
        return self._TRAINING_IMPLEMENTATION_SCHEMA

    def evaluation_schema(self):
        """Return the metric contract independently of training artifacts."""
        return self._EVALUATION_SCHEMA

    def comparison_fingerprint(self):
        """Identify runs that differ only by seed or augmentation policy."""
        config = {
            key: value
            for key, value in self.training_config().items()
            if key not in self._COMPARISON_EXCLUDED_FIELDS
        }
        payload = json.dumps(
            {
                "implementation_schema": self._TRAINING_IMPLEMENTATION_SCHEMA,
                "comparison_config": config,
            },
            sort_keys=True,
            ensure_ascii=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:10]

    def write_run_config(self):
        """把完整训练参数保存到实验模型目录。"""
        path = os.path.join(self.model_dir(), "run_config.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "experiment_name": self.experiment_name,
                    "run_name": self.run_name,
                    "implementation_schema": self.implementation_schema(),
                    "evaluation_schema": self.evaluation_schema(),
                    "config_fingerprint": self.config_fingerprint(),
                    "comparison_fingerprint": self.comparison_fingerprint(),
                    "artifact_fingerprints": {
                        "stage1": self.internal_pretrain_fingerprint(),
                        "step1_5": self.representation_fingerprint(),
                        "step2_teacher_scores": self.teacher_score_fingerprint(),
                        "step2_noise_ranker": self.stage2_fingerprint(),
                        "stage3_sada_masks": self.stage3_mask_fingerprint(),
                    },
                    "training_config": self.training_config(),
                },
                handle,
                indent=2,
                ensure_ascii=False,
            )
        return path

    def prepare_base_dirs(self):
        """创建固定的输出分类根目录。"""
        for path in (
            self.args.log_dir,
            self.args.model_dir,
            self.args.visualization_dir,
            self.args.results_dir,
            self.args.cache_dir,
        ):
            self.ensure_dir(path)

    def log_file_path(self):
        """返回当前实验的日志文件路径。"""
        return os.path.join(self.ensure_dir(self.args.log_dir), f"{self.run_name}.log")

    def evaluation_log_file_path(self):
        """Keep eval-only output separate from the original training log."""
        schema = self._slug(self.evaluation_schema())
        return os.path.join(
            self.ensure_dir(self.args.log_dir),
            f"{self.run_name}.{schema}.log",
        )

    def write_evaluation_run_config(self, bundle_dir):
        """Record an eval-only invocation without rewriting training config."""
        path = os.path.join(
            self.experiment_results_dir(), "evaluation_run_config.json"
        )
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "experiment_name": self.experiment_name,
                    "evaluation_schema": self.evaluation_schema(),
                    "source_bundle": os.path.abspath(bundle_dir),
                    "implementation_schema": self.implementation_schema(),
                    "config_fingerprint": self.config_fingerprint(),
                    "comparison_fingerprint": self.comparison_fingerprint(),
                },
                handle,
                indent=2,
                ensure_ascii=False,
            )
        return path

    def model_dir(self):
        """返回当前实验的各阶段模型目录。"""
        return self.ensure_dir(os.path.join(self.args.model_dir, self.experiment_name))

    def external_pretrain_cache_path(self):
        """返回可跨实验复用的阶段一外部预训练模型路径。"""
        shared_dir = self.ensure_dir(os.path.join(self.args.model_dir, "_shared"))
        model_name = self._slug(os.path.basename(os.path.normpath(self.args.bert_model)))
        file_name = (
            f"stage1_external_{self._slug(self.args.external_dataset)}_"
            f"{model_name}_len{int(self.args.external_max_seq_length)}_"
            f"s{int(self.args.seed)}_ep{int(self.args.num_pretrain_epochs)}_"
            f"lr{self._slug(self.args.lr_pre)}_bs{int(self.args.pretrain_batch_size)}_"
            f"ga{int(self.args.pretrain_grad_accum_steps)}.pth"
        )
        return os.path.join(shared_dir, file_name)

    def _stage_fingerprint(self, fields):
        payload = {
            field: getattr(self.args, field, None)
            for field in fields
        }
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=True)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:10]

    def internal_pretrain_fingerprint(self):
        """Fingerprint Stage 1 independently of augmentation experiments."""
        arguments = self._stage_fingerprint(
            (
                "internal_dataset",
                "internal_max_seq_length",
                "known_cls_ratio",
                "labeled_ratio",
                "seed",
                "bert_model",
                "input_strategy",
                "with_speaker",
                "external_pretrain_enabled",
                "external_dataset",
                "external_max_seq_length",
                "num_pretrain_epochs",
                "lr_pre",
                "pretrain_batch_size",
                "pretrain_grad_accum_steps",
                "warmup_proportion",
                "wait_patient",
                "internal_pretrain_patience",
            )
        )
        encoded = f"{self._STAGE1_ARTIFACT_SCHEMA}:{arguments}"
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:10]

    def internal_pretrain_checkpoint_path(self):
        shared_dir = self.ensure_dir(os.path.join(self.args.model_dir, "_shared"))
        return os.path.join(
            shared_dir,
            f"stage1_internal_pretrain_{self.internal_pretrain_fingerprint()}.pth",
        )

    def representation_fingerprint(self):
        """Fingerprint exactly the inputs that define the Step-1.5 artifact."""
        arguments = self._stage_fingerprint(
            (
                "internal_dataset",
                "internal_max_seq_length",
                "known_cls_ratio",
                "labeled_ratio",
                "seed",
                "bert_model",
                "feat_dim",
                "input_strategy",
                "with_speaker",
                "context_fusion_enabled",
                "external_pretrain_enabled",
                "num_pretrain_epochs",
                "lr_pre",
                "repr_warmup_epochs",
                "repr_warmup_schedule_epochs",
                "lr_repr_warmup",
                "repr_warmup_temp",
                "repr_warmup_discovery_weight",
                "repr_warmup_sup_weight",
                "repr_warmup_ce_weight",
                "stage3_labeled_batch_ratio",
                "train_batch_size",
                "warmup_proportion",
                "grad_clip",
            )
        )
        encoded = (
            f"{self._STEP15_ARTIFACT_SCHEMA}:"
            f"{self.internal_pretrain_fingerprint()}:{arguments}"
        )
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:10]

    def teacher_score_fingerprint(self):
        """Fingerprint only the frozen teacher and its IG score definition."""
        own = self._stage_fingerprint(
            (
                "attribution_target",
                "tokenizer",
            )
        )
        encoded = (
            f"{self._STAGE2_SCORE_ARTIFACT_SCHEMA}:"
            f"{self.representation_fingerprint()}:{own}"
        )
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:10]

    def stage2_fingerprint(self):
        """Fingerprint the ratio-independent Student training artifact."""
        own = self._stage_fingerprint(
            (
                "use_transformer_student",
                "student_num_heads",
                "student_num_layers",
                "num_distillate_epochs",
                "lr_distill",
                "sada_mask_cv_folds",
                "distillation_patience",
                "distillation_rank_margin",
                "distillation_batch_size",
            )
        )
        encoded = (
            f"{self._STAGE2_RANKER_ARTIFACT_SCHEMA}:"
            f"{self.teacher_score_fingerprint()}:{own}"
        )
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:10]

    def stage3_mask_fingerprint(self):
        """Fingerprint the ratio-aware policy that derives Stage-3 masks."""
        policy = self._stage_fingerprint(("noise_ratio",))
        encoded = (
            f"{self._STAGE3_MASK_ARTIFACT_SCHEMA}:"
            f"{self.stage2_fingerprint()}:{policy}"
        )
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:10]

    def representation_warmup_checkpoint_path(self):
        """Mandatory Step-1.5 model shared by both downstream stages."""
        shared_dir = self.ensure_dir(os.path.join(self.args.model_dir, "_shared"))
        return os.path.join(
            shared_dir,
            f"stage1_5_shared_representation_{self.representation_fingerprint()}.pth",
        )

    def student_checkpoint_path(self):
        shared_dir = self.ensure_dir(os.path.join(self.args.model_dir, "_shared"))
        return os.path.join(
            shared_dir,
            f"stage2_noise_student_from_step1_5_{self.stage2_fingerprint()}.pth",
        )

    def stage3_sada_token_mask_path(self):
        """Cached SADA masks produced from the shared Step-1.5 teacher."""
        return self.ensure_parent_dir(
            os.path.join(
                self.cache_dir(),
                f"stage3_sada_masks_from_step1_5_{self.stage3_mask_fingerprint()}.pt",
            )
        )

    def final_model_dir(self):
        return os.path.join(self.model_dir(), "stage3_final")

    def results_dir(self):
        """返回汇总结果根目录。"""
        return self.ensure_dir(self.args.results_dir)

    def experiment_results_dir(self):
        """返回当前实验的详细结果目录。"""
        return self.ensure_dir(os.path.join(self.args.results_dir, self.run_name))

    def cache_dir(self):
        """返回当前实验的可重建缓存目录。"""
        return self.ensure_dir(os.path.join(self.args.cache_dir, self.experiment_name))

    def visualization_dir(self):
        """返回当前实验的可视化目录。"""
        return self.ensure_dir(os.path.join(self.args.visualization_dir, self.run_name))

    def teacher_score_cache_path(self):
        """Return the shared, ratio-independent Step-2 teacher scores."""
        shared_dir = self.ensure_dir(os.path.join(self.args.cache_dir, "_shared"))
        return os.path.join(
            shared_dir,
            f"step1_5_teacher_noise_scores_{self.teacher_score_fingerprint()}.pt",
        )

    def attribution_viz_dir(self):
        """返回教师归因 HTML 可视化目录。"""
        return self.ensure_dir(os.path.join(self.visualization_dir(), "attribution"))

    def attribution_viz_file(self, viz_index):
        return os.path.join(self.attribution_viz_dir(), f"sample_{viz_index}.html")

    def results_csv_path(self):
        """返回跨实验汇总 CSV 路径。"""
        return os.path.join(self.results_dir(), "results.csv")

    def augmentation_results_csv_path(self):
        """Return the dedicated SADA-vs-random augmentation comparison table."""
        return os.path.join(self.results_dir(), "augmentation_comparison.csv")

    def umap_png_path(self, epoch=None, space="cls"):
        """返回当前实验在指定特征空间的 UMAP 图片路径。"""
        epoch_tag = f"_epoch{epoch}" if epoch is not None else ""
        return os.path.join(self.visualization_dir(), f"umap_{space}{epoch_tag}.png")

    def refinement_dir(self):
        """返回当前实验的簇细化结果目录。"""
        return self.ensure_dir(os.path.join(self.experiment_results_dir(), "refinement"))

    def cluster_packets_path(self, epoch=None):
        file_name = f"cluster_packets_epoch{epoch}.json" if epoch is not None else "cluster_packets.json"
        return os.path.join(self.refinement_dir(), file_name)

    def llm_decisions_write_path(self, epoch=None):
        """返回 LLM 决策路径；显式传参时保留覆盖能力。"""
        base_path = self.args.llm_decisions or os.path.join(
            self.refinement_dir(), "llm_cluster_decisions.json"
        )
        if epoch is not None:
            dir_name = os.path.dirname(base_path)
            base_name = os.path.basename(base_path)
            name, ext = os.path.splitext(base_name)
            base_path = os.path.join(dir_name, f"{name}_epoch{epoch}{ext}")
        return self.ensure_parent_dir(base_path)

    def llm_semantic_artifact_path(self, epoch=None):
        """Return the cached DCS/canonicalization request-response artifact path."""
        base_path = getattr(self.args, "llm_semantic_replay", None) or os.path.join(
            self.refinement_dir(), "llm_semantic_artifact.json"
        )
        if epoch is not None:
            directory = os.path.dirname(base_path)
            name, extension = os.path.splitext(os.path.basename(base_path))
            base_path = os.path.join(directory, f"{name}_epoch{epoch}{extension}")
        return self.ensure_parent_dir(base_path)
