"""统一管理项目输出目录与实验级文件命名。"""

import hashlib
import json
import os
import re


class OutputPaths:
    """从稳定的根目录派生同一次实验的全部输出路径。"""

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
        "repr_warmup_force_rerun",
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
    }

    def __init__(self, args):
        self.args = args
        self.experiment_name = self._build_experiment_name()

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
            f"_n{self._slug(self.args.noise_ratio)}"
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
        """返回训练配置的短指纹，仅记录在 run_config.json 中。"""
        payload = json.dumps(self.training_config(), sort_keys=True, ensure_ascii=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:10]

    def write_run_config(self):
        """把完整训练参数保存到实验模型目录。"""
        path = os.path.join(self.model_dir(), "run_config.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "experiment_name": self.experiment_name,
                    "config_fingerprint": self.config_fingerprint(),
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
        return os.path.join(self.ensure_dir(self.args.log_dir), f"{self.experiment_name}.log")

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

    def internal_pretrain_checkpoint_path(self):
        return os.path.join(self.model_dir(), "stage1_internal_pretrain.pth")

    def representation_warmup_checkpoint_path(self):
        return os.path.join(self.model_dir(), "stage1_5_representation_warmup.pth")

    def student_checkpoint_path(self):
        return os.path.join(self.model_dir(), "stage2_noise_student.pth")

    def final_model_dir(self):
        return os.path.join(self.model_dir(), "stage3_final")

    def results_dir(self):
        """返回汇总结果根目录。"""
        return self.ensure_dir(self.args.results_dir)

    def experiment_results_dir(self):
        """返回当前实验的详细结果目录。"""
        return self.ensure_dir(os.path.join(self.args.results_dir, self.experiment_name))

    def cache_dir(self):
        """返回当前实验的可重建缓存目录。"""
        return self.ensure_dir(os.path.join(self.args.cache_dir, self.experiment_name))

    def visualization_dir(self):
        """返回当前实验的可视化目录。"""
        return self.ensure_dir(os.path.join(self.args.visualization_dir, self.experiment_name))

    def mask_cache_path(self, noise_ratio, with_abs, with_pos, is_continuous):
        """返回教师掩码缓存文件路径。"""
        return os.path.join(
            self.cache_dir(),
            f"teacher_masks_r{self._slug(noise_ratio)}_abs{int(bool(with_abs))}_"
            f"pos{int(bool(with_pos))}_span{int(bool(is_continuous))}.pt",
        )

    def attribution_viz_dir(self):
        """返回教师归因 HTML 可视化目录。"""
        return self.ensure_dir(os.path.join(self.visualization_dir(), "attribution"))

    def attribution_viz_file(self, viz_index):
        return os.path.join(self.attribution_viz_dir(), f"sample_{viz_index}.html")

    def results_csv_path(self):
        """返回跨实验汇总 CSV 路径。"""
        return os.path.join(self.results_dir(), "results.csv")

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
