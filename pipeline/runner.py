"""训练流水线编排。

该模块负责串联三阶段训练流程，并处理分布式初始化、缓存加载与最终评估。
"""

import copy
import gc
import json
import os
import sys

import torch

from data_modules import Data
from config.arguments import init_model
from managers.external_pretrain_manager import ExternalPretrainModelManager
from managers.internal_pretrain_manager import InternalPretrainModelManager
from managers.noise_manager import NoiseManager
from managers.representation_warmup_manager import RepresentationWarmupManager
from utils.output_paths import OutputPaths
from utils.parallel import (
    barrier,
    cleanup_distributed,
    get_model_backbone,
    init_distributed_mode,
    is_main_process,
    load_wrapped_model,
    save_wrapped_model,
    unwrap_parallel_model,
)


class _TeeStream:
    """把 rank-0 输出同时写入终端和实验日志。"""

    def __init__(self, terminal, log_file):
        self.terminal = terminal
        self.log_file = log_file

    @property
    def encoding(self):
        return getattr(self.terminal, "encoding", "utf-8")

    def write(self, text):
        self.terminal.write(text)
        self.log_file.write(text)
        return len(text)

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()

    def isatty(self):
        # 避免 tqdm 的控制字符污染持久化日志。
        return False


def _resolve_stage3_eval_bundle(args):
    """Resolve and validate the read-only source for eval-only execution."""
    configured = str(getattr(args, "stage3_eval_model_dir", "")).strip()
    bundle_dir = configured or OutputPaths(args).final_model_dir()
    bundle_dir = os.path.abspath(bundle_dir)
    required = (
        bundle_dir,
        os.path.join(bundle_dir, "backbone"),
        os.path.join(bundle_dir, "stage3_components.pt"),
        os.path.join(bundle_dir, "inference_config.json"),
        os.path.join(bundle_dir, "tokenizer_config.json"),
    )
    missing = [path for path in required if not os.path.exists(path)]
    if missing:
        raise FileNotFoundError(
            "Stage-3 eval-only bundle is incomplete; missing: "
            + ", ".join(missing)
        )
    return bundle_dir


def _hydrate_eval_args_from_training_config(args):
    """Restore the bundle's training identity before building data/results."""
    bundle_dir = _resolve_stage3_eval_bundle(args)
    run_config_path = os.path.join(
        os.path.dirname(bundle_dir), "run_config.json"
    )
    if not os.path.isfile(run_config_path):
        # Compatibility checks in from_inference_bundle still protect label and
        # architecture identity for older/moved bundles without this sidecar.
        args.stage3_eval_model_dir = bundle_dir
        return bundle_dir, None

    with open(run_config_path, "r", encoding="utf-8") as handle:
        run_config = json.load(handle)
    training_config = run_config.get("training_config")
    if not isinstance(training_config, dict):
        raise ValueError(
            f"Invalid training_config in Stage-3 run config: {run_config_path}"
        )

    runtime_fields = {
        "stage3_eval_only": args.stage3_eval_only,
        "stage3_eval_model_dir": bundle_dir,
        "log_dir": args.log_dir,
        "model_dir": args.model_dir,
        "visualization_dir": args.visualization_dir,
        "results_dir": args.results_dir,
        "cache_dir": args.cache_dir,
        "gpu_ids": args.gpu_ids,
        "local_rank": args.local_rank,
        "distributed": args.distributed,
    }
    for name, value in training_config.items():
        if hasattr(args, name):
            setattr(args, name, value)
    for name, value in runtime_fields.items():
        setattr(args, name, value)
    return bundle_dir, run_config_path


def _configure_rank0_logging(args):
    """在 DDP 初始化前为全局 rank 0 建立统一日志。"""
    if int(os.environ.get("RANK", "0")) != 0:
        return None

    output_paths = OutputPaths(args)
    output_paths.prepare_base_dirs()
    eval_only = bool(int(getattr(args, "stage3_eval_only", 0)))
    bundle_dir = _resolve_stage3_eval_bundle(args) if eval_only else None
    log_path = (
        output_paths.evaluation_log_file_path()
        if eval_only
        else output_paths.log_file_path()
    )
    log_file = open(log_path, "w", encoding="utf-8", buffering=1)
    sys.stdout = _TeeStream(sys.stdout, log_file)
    sys.stderr = _TeeStream(sys.stderr, log_file)
    config_path = (
        output_paths.write_evaluation_run_config(bundle_dir)
        if eval_only
        else output_paths.write_run_config()
    )
    print(f"[Output] Log: {log_path}")
    print(f"[Output] Models: {output_paths.model_dir()}")
    print(f"[Output] Visualizations: {output_paths.visualization_dir()}")
    print(f"[Output] Run config: {config_path}")
    if eval_only:
        print(f"[Output] Evaluation source bundle: {bundle_dir}")
        run_config_path = os.path.join(
            os.path.dirname(bundle_dir), "run_config.json"
        )
        print(
            "[Output] Training identity source: "
            f"{run_config_path if os.path.isfile(run_config_path) else 'bundle metadata'}"
        )
    return log_file


def _release_wrapped_model_from_gpu(model):
    """把不再参与训练的包装模型移出 GPU，降低后续阶段显存峰值。"""
    if model is None:
        return
    unwrap_parallel_model(model).to("cpu")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _run_stage1_pretraining(args, data):
    """执行阶段一的外部与内部预训练流程。"""
    output_paths = OutputPaths(args)
    internal_pretrain = output_paths.internal_pretrain_checkpoint_path()
    if os.path.exists(internal_pretrain):
        print('\n[Step 1] Internal checkpoint found; external pre-training is not loaded.')
        manager_p = InternalPretrainModelManager(args, data)
        print(f"Loading cached internal pretrain model from: {internal_pretrain}")
        load_wrapped_model(manager_p.model, internal_pretrain)
        manager_p.eval(args, data)
        if is_main_process():
            print(f"[Step 1 preflight] {manager_p.last_eval_metrics}")
        return manager_p.model

    external_model = None
    if int(args.external_pretrain_enabled):
        external_train_loader, external_eval_loader, external_num_labels = data.load_external_data(args)
        external_pretrain = output_paths.external_pretrain_cache_path()
        manager_ext = ExternalPretrainModelManager(
            args,
            external_train_loader,
            external_eval_loader,
            external_num_labels,
        )
        if os.path.exists(external_pretrain):
            print(f"\n[Step 1] Loading cached external pretrain model: {external_pretrain}")
            load_wrapped_model(manager_ext.model, external_pretrain)
        else:
            print('\n[Step 1] External Pre-training begin...')
            manager_ext.train(args)
            if is_main_process():
                save_wrapped_model(unwrap_parallel_model(manager_ext.model), external_pretrain)
            barrier()
            load_wrapped_model(manager_ext.model, external_pretrain)
            print('[Step 1] External Pre-training finished.')
        external_model = manager_ext.model
    else:
        print('\n[Step 1] External Pre-training disabled; using bert_model initialization directly.')

    print('\n[Step 1] Internal Pre-training begin...')
    manager_p = InternalPretrainModelManager(args, data)
    if external_model is not None:
        # 消融开启时，仅用外部预训练的 backbone 初始化内部模型；外部分类头不迁移。
        pretrained_dict = get_model_backbone(external_model).state_dict()
        get_model_backbone(manager_p.model).load_state_dict(pretrained_dict, strict=True)
        del pretrained_dict
        _release_wrapped_model_from_gpu(external_model)

    manager_p.train(args, data)

    print(f"Saving internal pretrain model to: {internal_pretrain}")
    if is_main_process():
        save_wrapped_model(unwrap_parallel_model(manager_p.model), internal_pretrain)
    barrier()
    # 所有进程重新从磁盘加载，确保权重完全一致。
    load_wrapped_model(manager_p.model, internal_pretrain)
    manager_p.eval(args, data)
    if is_main_process():
        print(f"[Step 1 preflight] {manager_p.last_eval_metrics}")

    print('Internal Pre-training finished!')
    return manager_p.model


def _run_stage2_distillation(args, data, final_pretrained_model):
    """Generate views from the frozen, shared Step-1.5 representation."""
    if final_pretrained_model is None:
        raise ValueError("The Step-1.5 teacher is required for Stage 2.")
    if args.view_strategy != "SADA":
        print(f"Strategy is '{args.view_strategy}', skipping Step 2.")
        return None

    output_paths = OutputPaths(args)
    student_checkpoint = output_paths.student_checkpoint_path()
    manager_d = NoiseManager(args, data, final_pretrained_model)
    if os.path.exists(student_checkpoint):
        print(f"\n[Step 2] Found cached Student Model at: {student_checkpoint}")
        checkpoint_payload = torch.load(student_checkpoint, map_location="cpu")
        if (
            isinstance(checkpoint_payload, dict)
            and "model_state" in checkpoint_payload
            and checkpoint_payload.get("schema")
            != manager_d.CHECKPOINT_SCHEMA
        ):
                raise RuntimeError(
                    "Cached Step-2 Student schema does not match the active "
                    "stratified K-fold/final-refit lifecycle."
                )
        state_dict = (
            checkpoint_payload["model_state"]
            if isinstance(checkpoint_payload, dict)
            and "model_state" in checkpoint_payload
            else checkpoint_payload
        )
        if isinstance(checkpoint_payload, dict):
            manager_d.training_summary = checkpoint_payload.get(
                "training_summary"
            )
        unwrap_parallel_model(manager_d.student_model).load_state_dict(state_dict)
    else:
        print('\n[Step 2] Distillation begin...')
        manager_d.train_noise_ranker(args, data)
        print('\n[Step 2] Distillation finish...')

        print(f"Saving Step 2 Student Model to: {student_checkpoint}")
        if is_main_process():
            torch.save(manager_d.checkpoint_payload(), student_checkpoint)
        barrier()
        # 所有进程统一从磁盘加载，确保多卡权重一致且 map_location 安全。
        checkpoint_payload = torch.load(student_checkpoint, map_location="cpu")
        state_dict = checkpoint_payload.get("model_state", checkpoint_payload)
        unwrap_parallel_model(manager_d.student_model).load_state_dict(state_dict)

    manager_d.validate_student_model(data, args)
    sada_token_masks = manager_d.cache_stage3_token_masks(data, args)
    _release_wrapped_model_from_gpu(manager_d.student_model)
    return sada_token_masks


def _run_stage15_representation_warmup(args, data, stage1_model):
    """Run mandatory Step 1.5 and return its one shared representation."""
    if stage1_model is None:
        raise ValueError("Step 1.5 requires the Step-1 model.")
    manager = RepresentationWarmupManager(args, data)
    checkpoint_path = OutputPaths(args).representation_warmup_checkpoint_path()
    if os.path.exists(checkpoint_path):
        print(
            "\n[Step 1.5] Loading shared representation model from: "
            f"{checkpoint_path}"
        )
        load_wrapped_model(manager.model, checkpoint_path)
    else:
        print("\n[Step 1.5] Shared representation warm-up begin...")
        manager.load_pretrained_model(stage1_model)
        manager.train(args, data)
        if is_main_process():
            save_wrapped_model(
                unwrap_parallel_model(manager.model), checkpoint_path
            )
        barrier()
        load_wrapped_model(manager.model, checkpoint_path)
        print("[Step 1.5] Shared representation warm-up finished.")
    _release_wrapped_model_from_gpu(stage1_model)
    return manager.model


def _run_stage3_training_eval(
    args,
    data,
    final_pretrained_model,
    sada_token_masks,
    sada_manager_cls,
):
    """执行阶段三训练、保存与评估流程。"""
    manager_sada = sada_manager_cls(
        args,
        data,
        final_pretrained_model,
        sada_token_masks=sada_token_masks,
    )
    _release_wrapped_model_from_gpu(final_pretrained_model)

    print('\n[Step 3] SADA Training begin...')
    manager_sada.train(args, data)
    print('[Step 3] Finished.')

    # train() 每轮 test 只输出诊断曲线；此处在最后一个健康完成状态上正式记录一次。
    print('\n Final Evaluation begin...')
    manager_sada.evaluation(args, data, save_results=True)
    barrier()

    # 保存最后一个健康完成轮次，测试标签不参与 checkpoint 选择。
    print('\n Saving Final Model...')
    final_model_dir = OutputPaths(args).final_model_dir()
    try:
        if is_main_process():
            manager_sada.save_inference_bundle(args, data, final_model_dir)
        barrier()
        print(f"\n Final model saved to {final_model_dir}")
    except Exception as e:
        print(f"\n[Warning] Model save failed: {e}. Evaluation results are already logged above.")

    print("\n Visualizing learned features...")
    manager_sada.visualize_Tsne(data=data, args=args)
    barrier()


def _run_stage3_eval_only(args, data, sada_manager_cls, bundle_dir):
    """Load the persisted Stage-3 state and evaluate without training."""
    print("\n[Step 3 eval-only] Loading completed inference bundle...")
    manager_sada = sada_manager_cls.from_inference_bundle(
        args, data, bundle_dir
    )
    print(f"[Step 3 eval-only] Loaded: {bundle_dir}")
    print("[Step 3 eval-only] No optimizer or training loop was constructed.")
    results = manager_sada.evaluation(args, data, save_results=True)
    barrier()
    if is_main_process():
        print("[Step 3 eval-only] Finished.")
    return results


def run_pipeline(sada_manager_cls):
    """串联整个项目的训练与评估流水线。"""
    parser = init_model()
    args = parser.parse_args()
    if int(getattr(args, "stage3_eval_only", 0)):
        _hydrate_eval_args_from_training_config(args)
    if not 0.0 < args.known_cls_ratio <= 1.0:
        parser.error("--known_cls_ratio must be in (0, 1].")
    if not 0.0 < args.labeled_ratio <= 1.0:
        parser.error("--labeled_ratio must be in (0, 1].")
    if not 0.0 <= args.noise_ratio <= 1.0:
        parser.error("--noise_ratio must be in [0, 1].")
    if args.view_strategy == "SADA" and args.sada_mask_cv_folds < 2:
        parser.error("--sada_mask_cv_folds must be at least 2 for SADA.")
    bounded_unit_args = (
        "known_proto_weight",
        "centroid_ema",
        "known_centroid_ema",
        "known_centroid_labeled_anchor_weight",
        "stage3_labeled_batch_ratio",
        "novelty_known_quantile",
        "novelty_anchor_weight",
        "capacity_branch_min_anchor_ratio",
        "capacity_row_severe_anchor_ratio",
        "capacity_row_joint_anchor_ratio",
        "capacity_anchor_min_soft_share",
        "capacity_anchor_min_branch_fraction",
        "init_seed_momentum",
        "context_dropout_prob",
        "random_mask_ratio",
        "random_replace_ratio",
        "random_swap_ratio",
        "grouping_min_novelty",
        "grouping_assignment_overlap_weight",
        "grouping_semantic_overlap_weight",
        "grouping_merge_threshold",
        "grouping_min_relative_margin",
        "grouping_semantic_confirm_threshold",
        "semantic_pair_min_novelty",
        "semantic_pair_min_assignment_similarity",
    )
    for name in bounded_unit_args:
        value = float(getattr(args, name))
        if not 0.0 <= value <= 1.0:
            parser.error(f"--{name} must be in [0, 1].")
    positive_args = (
        "student_temp",
        "assignment_temperature",
        "novelty_gate_temperature",
        "novelty_min_robust_scale",
        "repr_warmup_temp",
        "view_positive_temperature",
        "semantic_multi_positive_temperature",
        "lr_repr_warmup",
        "lr_distill",
        "train_batch_size",
        "distillation_batch_size",
        "eval_batch_size",
    )
    for name in positive_args:
        if float(getattr(args, name)) <= 0:
            parser.error(f"--{name} must be positive.")
    if args.view_strategy == "SADA" and args.noise_ratio <= 0:
        parser.error("SADA requires --noise_ratio > 0.")
    if not 0.0 < args.stage3_labeled_batch_ratio < 1.0:
        parser.error("--stage3_labeled_batch_ratio must be in (0, 1).")
    if args.novelty_known_quantile <= 0.0:
        parser.error("--novelty_known_quantile must be in (0, 1].")
    if args.centroid_ema >= 1.0:
        parser.error("--centroid_ema must be in [0, 1).")
    if args.known_centroid_ema >= 1.0:
        parser.error("--known_centroid_ema must be in [0, 1).")
    if args.known_centroid_labeled_anchor_weight <= 0.0:
        parser.error(
            "--known_centroid_labeled_anchor_weight must be in (0, 1]."
        )
    if not -1.0 <= args.semantic_pair_min_feature_similarity <= 1.0:
        parser.error(
            "--semantic_pair_min_feature_similarity must be in [-1, 1]."
        )
    if args.capacity_row_severe_anchor_ratio > args.capacity_row_joint_anchor_ratio:
        parser.error(
            "--capacity_row_severe_anchor_ratio must not exceed "
            "--capacity_row_joint_anchor_ratio."
        )
    nonnegative_args = (
        "known_proto_warmup_epochs",
        "augmentation_weight",
        "view_positive_weight",
        "semantic_multi_positive_weight",
        "routing_assignment_loss_weight",
        "unknown_group_assignment_loss_weight",
        "within_group_micro_loss_weight",
        "repr_warmup_discovery_weight",
        "repr_warmup_sup_weight",
        "repr_warmup_ce_weight",
        "distillation_rank_margin",
        "stage3_freeze_backbone_epochs",
        "unknown_reseed_distortion_cap",
        "unknown_prototype_count",
        "grouping_min_common_mass",
        "grouping_semantic_min_common_mass",
        "grouping_warmup_epochs",
        "grouping_freeze_epoch",
        "init_micro_cluster_count",
    )
    for name in nonnegative_args:
        if float(getattr(args, name)) < 0:
            parser.error(f"--{name} must be non-negative.")
    if args.unknown_k_mode == "fixed" and args.unknown_prototype_count <= 0:
        parser.error(
            "--unknown_prototype_count must be positive when "
            "--unknown_k_mode=fixed; zero never uses oracle unknown K."
        )
    if (
        args.routing_assignment_loss_weight
        + args.unknown_group_assignment_loss_weight
        + args.within_group_micro_loss_weight
        <= 0.0
    ):
        parser.error(
            "At least one hierarchical assignment loss weight must be positive."
        )
    positive_integer_args = (
        "distillation_patience",
        "num_distillate_epochs",
        "sada_mask_cv_folds",
        "student_num_heads",
        "student_num_layers",
        "capacity_patience",
        "capacity_recovery_confirm_epochs",
        "repr_warmup_epochs",
        "repr_warmup_schedule_epochs",
        "internal_pretrain_patience",
        "init_overcluster_factor",
        "grouping_preference_patience",
        "grouping_stability_patience",
        "semantic_pair_refresh_epochs",
        "semantic_pair_neighbor_k",
        "semantic_pair_neighbor_chunk_size",
        "semantic_pair_max_samples",
    )
    for name in positive_integer_args:
        if int(getattr(args, name)) <= 0:
            parser.error(f"--{name} must be a positive integer.")
    if args.repr_warmup_schedule_epochs < args.repr_warmup_epochs:
        parser.error(
            "--repr_warmup_schedule_epochs must be greater than or equal to "
            "--repr_warmup_epochs."
        )
    # 仅在非 torchrun 场景设置 CUDA_VISIBLE_DEVICES。
    # DDP（torchrun）会通过 LOCAL_RANK/WORLD_SIZE 管理设备映射；
    # 子进程内再次改写 CUDA_VISIBLE_DEVICES 可能导致 local_rank 映射异常，
    # 进而引发多进程初始化阶段崩溃（含 SIGSEGV）。
    world_size_env = os.environ.get("WORLD_SIZE")
    is_torchrun = world_size_env is not None and world_size_env != "1"
    if getattr(args, "gpu_ids", None) and not is_torchrun:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_ids

    log_file = _configure_rank0_logging(args)
    init_distributed_mode(args)

    try:
        print('[Init] Data and Parameters Initialization...')
        if getattr(args, "distributed", False):
            args.device = torch.device(f"cuda:{args.local_rank}")
        else:
            args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if int(getattr(args, "stage3_eval_only", 0)):
            bundle_dir = _resolve_stage3_eval_bundle(args)
            # Use the exact tokenizer path restored from run_config. Older
            # Transformers releases require config.json beside tokenizer files,
            # while Stage-3 bundles keep the model config under backbone/.
            data_args = copy.copy(args)
            data = Data(data_args)
            args.label2id = {
                label: i for i, label in enumerate(data.all_label_list)
            }
            args.id2label = {
                i: label for i, label in enumerate(data.all_label_list)
            }
            print(args)
            _run_stage3_eval_only(
                args, data, sada_manager_cls, bundle_dir
            )
            print("\n Evaluation Finished! No training stage was executed.")
            cleanup_distributed()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0)

        data = Data(args)
        args.label2id = {label: i for i, label in enumerate(data.all_label_list)}
        args.id2label = {i: label for i, label in enumerate(data.all_label_list)}

        print(args)

        stage1_model = _run_stage1_pretraining(args, data)
        final_pretrained_model = _run_stage15_representation_warmup(
            args, data, stage1_model
        )
        sada_token_masks = _run_stage2_distillation(
            args, data, final_pretrained_model
        )
        _run_stage3_training_eval(
            args,
            data,
            final_pretrained_model,
            sada_token_masks,
            sada_manager_cls,
        )

        print("\n All Finished!")
        # numba/LLVM JIT 的析构在 torchrun 多进程退出时会触发 SIGSEGV（numba#3749）。
        # cleanup_distributed 完成后直接 os._exit(0) 跳过 Python GC 析构链，
        # 确保所有分布式 collective 已完成但不触发 native 析构 crash。
        cleanup_distributed()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    finally:
        # 仅在 try 块内抛异常时执行（正常路径已由上方 os._exit 终止）
        cleanup_distributed()
        if log_file is not None:
            log_file.flush()
