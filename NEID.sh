#!/usr/bin/env bash
set -euo pipefail

# =========================
# Usage:
#   bash NEID.sh 0,1,2,5
# =========================

GPU_IDS=${1:-0}
export CUDA_VISIBLE_DEVICES="$GPU_IDS"

# 必要线程限制（避免多进程下 BLAS 线程爆炸）
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export GOTO_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:128}

# 单机 DDP rendezvous
export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
export MASTER_PORT=${MASTER_PORT:-29509}

IFS=',' read -r -a GPU_ARRAY <<< "$GPU_IDS"
NPROC_PER_NODE=${#GPU_ARRAY[@]}

# =========================
# Ablation Switches
# 0=关闭，1=开启；VIEW_STRATEGY 为多选一消融。
# SACR 当前不进入训练主线，因此不在此处提供无效开关。
# =========================
EXTERNAL_PRETRAIN_ENABLED=0
REPRESENTATION_WARMUP_ENABLED=0
WITH_POS=1
WITH_ABS=0
CONTINUOUS_MASKING=0
TRANSFORMER_STUDENT=1
ENABLE_RESAMPLING=0
VIEW_STRATEGY=SADA

# =========================
# Experiment Grid
# =========================
for d in talkmoves; do
  for l in 0.1; do
    for k in 0.5; do
      for i in CONTEXT; do
        for w in 0; do
          for s in 42; do
            NOISE_RATIO=0.35
            torchrun \
              --nnodes=1 \
              --node_rank=0 \
              --nproc_per_node="${NPROC_PER_NODE}" \
              --rdzv_backend=c10d \
              --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
              --max_restarts=0 \
              main.py \
              --internal_dataset "${d}" \
              --internal_max_seq_length 100 \
              --external_pretrain_enabled "${EXTERNAL_PRETRAIN_ENABLED}" \
              --external_dataset clinc \
              --external_max_seq_length 30 \
              --known_cls_ratio "${k}" \
              --labeled_ratio "${l}" \
              --seed "${s}" \
              --num_pretrain_epochs 100 \
              --num_distillate_epochs 100 \
              --num_train_epochs 34 \
              --pretrain_batch_size 32 \
              --pretrain_grad_accum_steps 2 \
              --train_batch_size 96 \
              --view_strategy "${VIEW_STRATEGY}" \
              --stage3_backbone_lr 1e-6 \
              --stage3_projection_lr 1e-5 \
              --lr_distill 1e-3 \
              --bert_model ./model/bert-base-uncased \
              --tokenizer ./model/bert-base-uncased \
              --input_strategy "${i}" \
              --with_speaker "${w}" \
              --noise_ratio "${NOISE_RATIO}" \
              --distributed \
              --with_pos "${WITH_POS}" \
              --with_abs "${WITH_ABS}" \
              --is_continuous "${CONTINUOUS_MASKING}" \
              --use_transformer_student "${TRANSFORMER_STUDENT}" \
              --student_num_heads 4 \
              --student_num_layers 2 \
              --repr_warmup_enabled "${REPRESENTATION_WARMUP_ENABLED}" \
              --repr_warmup_force_rerun 0 \
              --repr_warmup_epochs 5 \
              --repr_warmup_instance_epochs 2 \
              --lr_repr_warmup 1e-5 \
              --repr_warmup_discovery_weight 1.0 \
              --repr_warmup_neighbor_k 10 \
              --repr_warmup_neighbor_chunk_size 512 \
              --repr_warmup_sup_weight 0.35 \
              --repr_warmup_ce_weight 0.1 \
              --repr_warmup_temp 0.07 \
              --known_proto_weight 0.35 \
              --known_proto_warmup_epochs 5 \
              --student_temp 0.2 \
              --assignment_temperature 0.5 \
              --enable_resampling "${ENABLE_RESAMPLING}" \
              --collapse_diag_epochs 24 \
              --prototype_diag_epochs 34 \
              --prototype_diag_low_ratio 0.05 \
              --feature_geometry_diag 1 \
              --feature_diag_spaces proj,cls \
              --feature_diag_max_samples 8000 \
              --feature_diag_knn_k 10 \
              --feature_diag_kmeans_n_init 10

            echo "Done: dataset=${d}, seed=${s}"
          done
        done
      done
    done
  done
done
