#!/usr/bin/env bash
set -uo pipefail

# Isolated end-to-end A/B. It reuses Step 1/1.5 and Teacher IG, compares the
# calibration-only Student against a reinitialized full-IG refit Student, and
# writes every candidate mask and Step-3 result under outputs/stage2_validation.
# Usage: bash NEID_stage2_validate.sh 0,1,2,5

GPU_IDS=${1:-0}
export CUDA_VISIBLE_DEVICES="${GPU_IDS}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export GOTO_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:128}
export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
export MASTER_PORT=${MASTER_PORT:-29519}

IFS=',' read -r -a GPU_ARRAY <<< "${GPU_IDS}"
NPROC_PER_NODE=${#GPU_ARRAY[@]}

DATASET=${DATASET:-talkmoves}
LABELED_RATIO=${LABELED_RATIO:-0.1}
KNOWN_RATIO=${KNOWN_RATIO:-0.5}
SEEDS=${SEEDS:-${SEED:-42,43,44}}
DISTILL_EPOCHS=${DISTILL_EPOCHS:-100}
DISTILL_PATIENCE=${DISTILL_PATIENCE:-8}
STAGE3_EPOCHS=${STAGE3_EPOCHS:-16}
NOISE_RATIO=${NOISE_RATIO:-0.35}
VALIDATION_DIR=${VALIDATION_DIR:-outputs/stage2_validation}
LOG_DIR="${VALIDATION_DIR}/logs"
STATUS_CSV="${VALIDATION_DIR}/stage3_ab_run_status.csv"
mkdir -p "${LOG_DIR}"
printf 'seed,status,exit_code,log_file\n' > "${STATUS_CSV}"

run_seed() {
  local seed=$1
  local log_file="${LOG_DIR}/${DATASET}_l${LABELED_RATIO}_k${KNOWN_RATIO}_s${seed}_pairwise_ab.log"
  torchrun \
  --nnodes=1 \
  --node_rank=0 \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --rdzv_backend=c10d \
  --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
  --max_restarts=0 \
  stage2_validate.py \
  --internal_dataset "${DATASET}" \
  --internal_max_seq_length 100 \
  --external_pretrain_enabled 0 \
  --external_dataset clinc \
  --external_max_seq_length 30 \
  --known_cls_ratio "${KNOWN_RATIO}" \
  --labeled_ratio "${LABELED_RATIO}" \
  --seed "${seed}" \
  --num_pretrain_epochs 100 \
  --internal_pretrain_patience 5 \
  --num_distillate_epochs "${DISTILL_EPOCHS}" \
  --num_train_epochs "${STAGE3_EPOCHS}" \
  --distillation_patience "${DISTILL_PATIENCE}" \
  --pretrain_batch_size 32 \
  --pretrain_grad_accum_steps 2 \
  --distillation_batch_size 128 \
  --train_batch_size 96 \
  --view_strategy SADA \
  --noise_ratio "${NOISE_RATIO}" \
  --repr_warmup_epochs 3 \
  --repr_warmup_schedule_epochs 8 \
  --lr_repr_warmup 1e-5 \
  --repr_warmup_discovery_weight 1.0 \
  --repr_warmup_sup_weight 0.35 \
  --repr_warmup_ce_weight 0.1 \
  --repr_warmup_temp 0.07 \
  --stage3_backbone_lr 1e-6 \
  --stage3_projection_lr 1e-5 \
  --known_proto_weight 0.08 \
  --known_proto_warmup_epochs 0 \
  --assignment_temperature 0.20 \
  --student_temp 0.20 \
  --augmentation_weight 0.50 \
  --centroid_ema 0.80 \
  --known_centroid_ema 0.90 \
  --init_overcluster_factor 6 \
  --lr_distill 1e-3 \
  --distillation_rank_margin 0.1 \
  --bert_model ./model/bert-base-uncased \
  --tokenizer ./model/bert-base-uncased \
  --input_strategy CONTEXT \
  --with_speaker 0 \
  --novelty_gate_enabled 1 \
  --novelty_anchor_enabled 1 \
  --unknown_reseed_enabled 1 \
  --capacity_patience 2 \
  --capacity_recovery_confirm_epochs 2 \
  --context_fusion_enabled 1 \
  --attribution_target true_margin \
  --sada_mask_dev_ratio 0.1 \
  --use_transformer_student 1 \
  --student_num_heads 4 \
  --student_num_layers 2 \
  --stage2_candidate_architectures transformer \
  --stage2_validation_dir "${VALIDATION_DIR}" \
  --test_eval_every_epoch 0 \
  --distributed \
  2>&1 | tee "${log_file}"
}

IFS=',' read -r -a SEED_ARRAY <<< "${SEEDS}"
FAILED_RUNS=0
for seed in "${SEED_ARRAY[@]}"; do
  log_file="${LOG_DIR}/${DATASET}_l${LABELED_RATIO}_k${KNOWN_RATIO}_s${seed}_pairwise_ab.log"
  if run_seed "${seed}"; then
    printf '%s,completed,0,%s\n' "${seed}" "${log_file}" >> "${STATUS_CSV}"
  else
    exit_code=$?
    FAILED_RUNS=$((FAILED_RUNS + 1))
    printf '%s,failed,%s,%s\n' \
      "${seed}" "${exit_code}" "${log_file}" >> "${STATUS_CSV}"
    echo "Seed ${seed} failed with exit ${exit_code}; continuing." >&2
  fi
done

python3 utils/summarize_stage2_ab.py \
  --input-root "${VALIDATION_DIR}" \
  --output "${VALIDATION_DIR}/stage3_ab_multi_seed_summary.json" \
  --status-file "${STATUS_CSV}" \
  --minimum-seeds 3

if (( FAILED_RUNS > 0 )); then
  echo "Completed all requested seeds with ${FAILED_RUNS} failed run(s)." >&2
  exit 1
fi
