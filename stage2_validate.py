"""Standalone entry for the isolated Step-2 ranking experiment."""

import os
import sys
import warnings

# These limits must be set before numpy/torch/transformers are imported.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["GOTO_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings(
    "ignore",
    message="Converting mask without torch.bool dtype to bool.*",
    category=UserWarning,
)

import torch

from config.arguments import init_model
from data_modules import Data
from experiments.stage2_ab_runner import Stage2EndToEndAB
from experiments.stage2_validation import (
    Stage2ValidationExperiment,
    parse_architectures,
)
from managers.noise_manager import NoiseManager
from pipeline.runner import (
    _release_wrapped_model_from_gpu,
    _run_stage15_representation_warmup,
    _run_stage1_pretraining,
)
from utils.parallel import cleanup_distributed, init_distributed_mode


def run_stage2_validation():
    parser = init_model()
    isolated = parser.add_argument_group("isolated Step-2 validation")
    isolated.add_argument(
        "--stage2_validation_dir",
        default="outputs/stage2_validation",
        help="Output root used only by isolated Step-2 candidates.",
    )
    isolated.add_argument(
        "--stage2_candidate_architectures",
        default="transformer",
        help="Fixed architecture for the pairwise-refit A/B: transformer.",
    )
    isolated.add_argument(
        "--sada_mask_dev_ratio",
        default=0.1,
        type=float,
        help="Per-label dev ratio used only by the isolated Step-2 A/B.",
    )
    args = parser.parse_args()
    try:
        architectures = parse_architectures(args.stage2_candidate_architectures)
    except ValueError as exc:
        parser.error(str(exc))
    if not 0.0 < float(args.sada_mask_dev_ratio) < 1.0:
        parser.error("--sada_mask_dev_ratio must be in (0, 1).")
    if int(args.num_distillate_epochs) <= 0:
        parser.error("--num_distillate_epochs must be positive.")
    if int(args.distillation_patience) <= 0:
        parser.error("--distillation_patience must be positive.")
    if float(args.lr_distill) <= 0:
        parser.error("--lr_distill must be positive.")
    if float(args.distillation_rank_margin) < 0:
        parser.error("--distillation_rank_margin must be non-negative.")
    if int(args.use_transformer_student) != 1:
        parser.error("The pairwise-refit A/B requires --use_transformer_student 1.")

    world_size = os.environ.get("WORLD_SIZE")
    is_torchrun = world_size is not None and world_size != "1"
    if getattr(args, "gpu_ids", None) and not is_torchrun:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_ids

    init_distributed_mode(args)
    try:
        args.device = (
            torch.device(f"cuda:{args.local_rank}")
            if getattr(args, "distributed", False)
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        print("[Isolated Step 2] Initializing data and reusable teacher...")
        data = Data(args)
        args.label2id = {label: index for index, label in enumerate(data.all_label_list)}
        args.id2label = {index: label for index, label in enumerate(data.all_label_list)}
        stage1_model = _run_stage1_pretraining(args, data)
        teacher_model = _run_stage15_representation_warmup(args, data, stage1_model)
        score_provider = NoiseManager(args, data, teacher_model)
        experiment = Stage2ValidationExperiment(
            args, data, score_provider, architectures
        )
        stage2_summary = experiment.run()
        ab_runner = Stage2EndToEndAB(
            args,
            data,
            teacher_model,
            score_provider,
            experiment,
        )
        ab_runner.run(stage2_summary)
        _release_wrapped_model_from_gpu(teacher_model)
        print(
            "[Isolated Step 2 A/B] Finished. Production checkpoints, masks, "
            "results, and launchers were not modified."
        )
        cleanup_distributed()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    run_stage2_validation()
