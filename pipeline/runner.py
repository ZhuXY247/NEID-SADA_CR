"""训练流水线编排。

该模块负责串联三阶段训练流程，并处理分布式初始化、缓存加载与最终评估。
"""

import gc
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
    get_wrapped_state_dict,
    init_distributed_mode,
    is_main_process,
    load_wrapped_model,
    save_wrapped_backbone,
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


def _configure_rank0_logging(args):
    """在 DDP 初始化前为全局 rank 0 建立统一日志。"""
    if int(os.environ.get("RANK", "0")) != 0:
        return None

    output_paths = OutputPaths(args)
    output_paths.prepare_base_dirs()
    log_path = output_paths.log_file_path()
    log_file = open(log_path, "w", encoding="utf-8", buffering=1)
    sys.stdout = _TeeStream(sys.stdout, log_file)
    sys.stderr = _TeeStream(sys.stderr, log_file)
    config_path = output_paths.write_run_config()
    print(f"[Output] Log: {log_path}")
    print(f"[Output] Models: {output_paths.model_dir()}")
    print(f"[Output] Visualizations: {output_paths.visualization_dir()}")
    print(f"[Output] Run config: {config_path}")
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

    print('Internal Pre-training finished!')
    return manager_p.model


def _run_stage2_distillation(args, data, final_pretrained_model):
    """执行阶段二教师到学生的蒸馏流程。"""
    if final_pretrained_model is None:
        raise ValueError("Final pretrained model is required for stage 2.")

    output_paths = OutputPaths(args)
    student_checkpoint = output_paths.student_checkpoint_path()
    manager_d = NoiseManager(args, data)
    if args.view_strategy == "SADA":
        print('\nLoading Teacher model backbone...')
        pretrained_final = get_model_backbone(final_pretrained_model).state_dict()
        get_model_backbone(manager_d.teacher_model).load_state_dict(pretrained_final, strict=True)

        final_model_dict = get_wrapped_state_dict(final_pretrained_model)

        if 'classifier.weight' in final_model_dict:
            print("Loading classifier...")
            ckpt_weight = final_model_dict['classifier.weight']
            ckpt_bias = final_model_dict.get('classifier.bias', None)
            model_classifier = unwrap_parallel_model(manager_d.teacher_model).classifier

            # 教师模型分类头维度 == n_known_cls，Stage1 checkpoint 也是 n_known_cls 行，
            # 形状完全匹配，直接整体加载即可，无需按标签名逐行对齐。
            if model_classifier.weight.shape == ckpt_weight.shape:
                with torch.no_grad():
                    model_classifier.weight.copy_(ckpt_weight)
                    if ckpt_bias is not None and model_classifier.bias is not None:
                        model_classifier.bias.copy_(ckpt_bias)
                print(f"Teacher Classifier Head: all {ckpt_weight.shape[0]} known classes loaded successfully.")
            else:
                # 形状不符时按相同标签顺序复制可对齐的行（兜底）
                print(f"[Warning] Classifier shape mismatch "
                      f"(model={model_classifier.weight.shape}, ckpt={ckpt_weight.shape}), "
                      f"falling back to aligned-row loading.")
                src_label_list = data.known_label_list
                loaded_count = 0
                with torch.no_grad():
                    for src_idx in range(len(src_label_list)):
                        if src_idx < ckpt_weight.shape[0] and src_idx < model_classifier.weight.shape[0]:
                            if model_classifier.weight.shape[1] == ckpt_weight.shape[1]:
                                model_classifier.weight[src_idx] = ckpt_weight[src_idx]
                                if ckpt_bias is not None and model_classifier.bias is not None:
                                    model_classifier.bias[src_idx] = ckpt_bias[src_idx]
                                loaded_count += 1
                print(f"Teacher Classifier Head: {loaded_count}/{len(src_label_list)} known classes loaded.")
        else:
            print("[Warning] No classifier found in checkpoint. Using random initialization for Head.")

        if os.path.exists(student_checkpoint):
            print(f"\n[Step 2] Found cached Student Model at: {student_checkpoint}")
            state_dict = torch.load(student_checkpoint, map_location="cpu")
            unwrap_parallel_model(manager_d.student_model).load_state_dict(state_dict)
        else:
            print('\n[Step 2] Distillation begin...')
            manager_d.Mask_BERT_with_ratio(args, data)
            print('\n[Step 2] Distillation finish...')

            print(f"Saving Step 2 Student Model to: {student_checkpoint}")
            if is_main_process():
                torch.save(get_wrapped_state_dict(manager_d.student_model), student_checkpoint)
            barrier()
            # 所有进程统一从磁盘加载，确保多卡权重一致且 map_location 安全。
            state_dict = torch.load(student_checkpoint, map_location="cpu")
            unwrap_parallel_model(manager_d.student_model).load_state_dict(state_dict)
    else:
        print(f"Strategy is '{args.view_strategy}', skipping Step 2.")

    if args.view_strategy == "SADA":
        return manager_d.student_model
    return None


def _run_stage15_representation_warmup(args, data, final_pretrained_model):
    """执行阶段一点五：用半监督数据热身表示空间。"""
    enabled = int(getattr(args, "repr_warmup_enabled", 0))
    epochs = int(getattr(args, "repr_warmup_epochs", 0))
    if not enabled or epochs <= 0:
        print("\n[Step 1.5] Representation warm-up skipped.")
        return final_pretrained_model

    manager = RepresentationWarmupManager(args, data)
    output_paths = OutputPaths(args)
    ckpt_path = output_paths.representation_warmup_checkpoint_path()
    force_rerun = int(getattr(args, "repr_warmup_force_rerun", 0))
    if force_rerun:
        stale_checkpoints = (ckpt_path, output_paths.student_checkpoint_path())
        if is_main_process():
            for stale_path in stale_checkpoints:
                if os.path.exists(stale_path):
                    print(f"\n[Step 1.5] Force rerun enabled. Removing downstream cache: {stale_path}")
                    os.remove(stale_path)
        barrier()

    if os.path.exists(ckpt_path):
        print(f"\n[Step 1.5] Loading cached representation warm-up model from: {ckpt_path}")
        load_wrapped_model(manager.model, ckpt_path)
        _release_wrapped_model_from_gpu(final_pretrained_model)
    else:
        print("\n[Step 1.5] Representation warm-up begin...")
        manager.load_pretrained_model(final_pretrained_model)
        _release_wrapped_model_from_gpu(final_pretrained_model)
        manager.train(args, data)
        print("[Step 1.5] Representation warm-up finished.")

        print(f"Saving representation warm-up model to: {ckpt_path}")
        if is_main_process():
            save_wrapped_model(unwrap_parallel_model(manager.model), ckpt_path)
        barrier()
        load_wrapped_model(manager.model, ckpt_path)

    return manager.model


def _run_stage3_training_eval(args, data, final_pretrained_model, student_model, sada_manager_cls):
    """执行阶段三训练、保存与评估流程。"""
    manager_sada = sada_manager_cls(args, data, final_pretrained_model, student_model=student_model)

    print('\n[Step 3] SADA Training begin...')
    manager_sada.train(args, data)
    print('[Step 3] Finished.')

    # 保存训练过程中的最佳评估结果到 CSV。
    if manager_sada.best_eval_results is not None:
        manager_sada.test_results = manager_sada.best_eval_results
        manager_sada.save_results(args)
        print(f"\n[Best eval results saved] {manager_sada.best_eval_results}")

    # 最终评估仅打印输出，不重复写 CSV。
    print('\n Final Evaluation begin...')
    manager_sada.evaluation(args, data, save_results=False)
    barrier()

    # 保存最终模型。
    print('\n Saving Final Model...')
    final_model_dir = OutputPaths(args).final_model_dir()
    try:
        if is_main_process():
            save_wrapped_backbone(manager_sada.model, final_model_dir)
        barrier()
        print(f"\n Final model saved to {final_model_dir}")
    except Exception as e:
        print(f"\n[Warning] Model save failed: {e}. Evaluation results are already logged above.")

    print("\n Visualizing learned features...")
    manager_sada.visualize_Tsne(data=data, args=args)
    barrier()


def run_pipeline(sada_manager_cls):
    """串联整个项目的训练与评估流水线。"""
    parser = init_model()
    args = parser.parse_args()
    if not 0.0 < args.known_cls_ratio <= 1.0:
        parser.error("--known_cls_ratio must be in (0, 1].")
    if not 0.0 < args.labeled_ratio <= 1.0:
        parser.error("--labeled_ratio must be in (0, 1].")
    if not 0.0 <= args.noise_ratio <= 1.0:
        parser.error("--noise_ratio must be in [0, 1].")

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
        data = Data(args)
        args.label2id = {label: i for i, label in enumerate(data.all_label_list)}
        args.id2label = {i: label for i, label in enumerate(data.all_label_list)}

        print(args)

        final_pretrained_model = _run_stage1_pretraining(args, data)
        final_pretrained_model = _run_stage15_representation_warmup(args, data, final_pretrained_model)
        student_model = _run_stage2_distillation(args, data, final_pretrained_model)
        _run_stage3_training_eval(args, data, final_pretrained_model, student_model, sada_manager_cls)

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
