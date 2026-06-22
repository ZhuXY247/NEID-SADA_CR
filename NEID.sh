#!/usr/bin/env bash
set -e

# =========================
# Usage:
#   bash SADA_talkmoves.sh 0,1,2,5
#
# 四组对照实验通过环境变量 REFINE_MODE 切换（默认 none）：
#   REFINE_MODE=none      bash SADA_talkmoves.sh 0    # w/o Refine
#   REFINE_MODE=random    bash SADA_talkmoves.sh 0    # +Random Refine
#   REFINE_MODE=geometric bash SADA_talkmoves.sh 0    # +Geometric Refine
#   REFINE_MODE=llm       bash SADA_talkmoves.sh 0    # +LLM Refine (ours)
# 仅 REFINE_MODE=llm 时才会启用并调用在线 LLM。
# =========================

GPU_IDS=${1:-0}
export CUDA_VISIBLE_DEVICES="$GPU_IDS"

# 簇细化模式：none|random|geometric|llm
REFINE_MODE=${REFINE_MODE:-none}

# 仅 llm 模式启用 LLM 相关开关
LLM_ARGS=""
if [ "$REFINE_MODE" = "llm" ]; then
  LLM_ARGS="--llm_enabled --llm_mode online"
fi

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

mkdir -p logs save_models/checkpoints outputs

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
            SAVE_DIR="./save_models/${d}_l${l}_k${k}_i${i}_w${w}_s${s}_rf${REFINE_MODE}"
            LOG_FILE="logs/${d}_l${l}_k${k}_i${i}_w${w}_s${s}_rf${REFINE_MODE}.log"
            S2_CKPT="./save_models/checkpoints/${d}_l${l}_k${k}_s${s}_in${i}_spk${w}_step2.pth"
            S3_CKPT="./save_models/checkpoints/${d}_l${l}_k${k}_s${s}_in${i}_spk${w}_r${NOISE_RATIO}_step3_student.pth"
            mkdir -p "$SAVE_DIR"
            torchrun \
              --nnodes=1 \
              --node_rank=0 \
              --nproc_per_node=${NPROC_PER_NODE} \
              --rdzv_backend=c10d \
              --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT} \
              --max_restarts=0 \
              main.py \
              --internal_dataset ${d} \
              --internal_max_seq_length 100 \
              --external_dataset clinc \
              --external_max_seq_length 30 \
              --known_cls_ratio ${k} \
              --labeled_ratio ${l} \
              --seed ${s} \
              --num_pretrain_epochs 100 \
              --num_distillate_epochs 50 \
              --num_train_epochs 34 \
              --pretrain_batch_size 32 \
              --pretrain_grad_accum_steps 2 \
              --train_batch_size 96 \
              --view_strategy SADA \
              --lr 1e-5 \
              --lr_distill 1e-3 \
              --bert_model ./model/bert-base-uncased \
              --tokenizer ./model/bert-base-uncased \
              --input_strategy ${i} \
              --with_speaker ${w} \
              --noise_ratio ${NOISE_RATIO} \
              --save_model_path ${SAVE_DIR}/final \
              --step2_ckpt ${S2_CKPT} \
              --step3_ckpt ${S3_CKPT} \
              --distributed \
              --with_mask --with_pos \
              --use_transformer_student \
              --student_num_heads 4 \
              --student_num_layers 2 \
              --confidence_gate_threshold 0.2 \
              --loss_cl_weight 0.8 \
              --proto_loss_weight 1.0 \
              --pseudo_weight_known 1.0 \
              --pseudo_weight_unknown 0.8 \
              --speaker_mask_prob 0.3 \
              --warmup_ucl_weight 0.05 \
              --proto_momentum 0.9 \
              --use_proto_init_kmeans \
              --refine_start_epoch 10 \
              --refine_every 10 \
              --warmup_refresh_every 2 \
              --packet_topk_representatives 8 \
              --known_sim_thresh 0.40 \
              --known_conf_thresh 0.15 \
              --unknown_sim_thresh 0.35 \
              --unknown_conf_thresh 0.10 \
              --init_known_filter_strength 0.65 \
              --init_min_keep_ratio 0.35 \
              --compete_bias 0.0 \
              --proto_sep_weight 0.1 \
              --temp_memax_sharp 0.02 \
              --collapse_diag_epochs 12 \
              --refine_mode ${REFINE_MODE} \
              ${LLM_ARGS} \
              > "${LOG_FILE}" 2>&1

            echo "Done: ${LOG_FILE}"
          done
        done
      done
    done
  done
done
