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
# =========================
EXTERNAL_PRETRAIN_ENABLED=0       # 外部语料预训练：1=先使用 external_dataset 预训练编码器，0=仅使用内部教育文本流程。
# Step 1.5 为必经表征阶段；同一模型同时作为 Step 2 归因教师和 Step 3 初始化源。
INPUT_STRATEGY=CONTEXT           # 输入范围：CONTEXT=前文+当前句+后文，ORIGINAL=仅当前句。
WITH_SPEAKER=0                   # 全流程唯一角色开关：1=Step 1-3 启用文本标记与角色 ID，0=全部关闭。
TRANSFORMER_STUDENT=1            # Stage 2 归因学生结构：1=Transformer 学生，0=MLP 学生。
DISTILLATION_RANK_MARGIN=0.10    # Step 2 teacher 有序 word pair 的 Student 最小分数间隔。
SADA_MASK_CV_FOLDS=5             # Step 2 分层 K-fold 选择训练轮数；之后从头使用全部有标签 IG 样本训练最终 Student。
DISTILLATION_PATIENCE=8          # 每个 Step 2 fold 的标签宏平均 dev loss 连续 8 轮未改善即停止。
UNKNOWN_RESEED_ENABLED=1         # 兼容旧路径；prototype grouping 开启时逐行重播种自动停用，只监控 unknown 总分支坍缩。
NOVELTY_GATE_ENABLED=1           # 新意图软门控：1=依据 known 支持半径分配 unknown 责任度，0=不使用 novelty gate。
NOVELTY_ANCHOR_ENABLED=1         # novelty 稳定锚点：1=融合首轮证据以抑制自训练吸收，0=仅使用每轮动态 novelty。
CONTEXT_FUSION_ENABLED=1         # 当前句—上下文语义融合：1=启用零初始化残差池化，0=使用原始 CLS 表示。
ATTRIBUTION_TARGET=true_margin   # SADA 归因目标：true_margin/true_class/predicted，控制解释和遮蔽依据。
STAGE3_EPOCHS=25                 # Step 3 最大轮数；逐轮 test 只诊断，最终保留最后健康完成轮。
STAGE3_WARMUP_EPOCHS=2.0         # Step 3 固定 warmup 两轮；不随最大训练轮数或全局 warmup_proportion 改变。
KNOWN_PROTO_WEIGHT=0.08          # labeled-known 锚点仅约束 known 分支。
KNOWN_PROTO_WARMUP_EPOCHS=0
ASSIGNMENT_TEMPERATURE=0.20      # Assignment Builder 唯一 q 的温度。
STUDENT_TEMPERATURE=0.20         # Learner 拟合 q 时的温度。
CENTROID_EMA=0.90                # 过量 unknown 微质心样本更少，保留 90% 旧方向以降低抖动。
KNOWN_CENTROID_EMA=0.90          # known 中心吸收 hidden-known soft q 时保留 90% 旧方向。
KNOWN_CENTROID_LABELED_ANCHOR_WEIGHT=0.50 # 每个 known M-step 固定 50% 来自本类 labeled 均值，不受 unlabeled 数量支配。
AUGMENTATION_WEIGHT=0.50         # clean 预测作为教师，单向约束增强视图的权重。
VIEW_POSITIVE_WEIGHT=0.25        # clean(x) 作为教师拉近同一样本 aug(x)；none 自动无效。
VIEW_POSITIVE_TEMPERATURE=0.20
SEMANTIC_MULTI_POSITIVE_WEIGHT=0.50 # 全部视图策略共享同一清洁语义邻居目标；SADA 只决定增强视图。
INIT_OVERCLUSTER_FACTOR=6        # 为长尾小类保留更细的候选局部模态。
INIT_MICRO_CLUSTER_COUNT=60      # 显式实验容量，不再由测试真实总类别数推导。
UNKNOWN_K_MODE=estimate          # 由正 residual 临时模式自动决定初始微质心容量。
UNKNOWN_PROTOTYPE_COUNT=0        # 仅 fixed 消融使用；estimate 模式不读取人为 K。
PROTOTYPE_GROUPING_ENABLED=1     # 训练中只逻辑分组，不物理融合微质心向量。
GROUPING_MIN_NOVELTY=0.50
GROUPING_ASSIGNMENT_OVERLAP_WEIGHT=0.70 # group-level soft affinity 中 Overlap 占70%，Jaccard占30%。
GROUPING_SEMANTIC_OVERLAP_WEIGHT=0.70
GROUPING_MERGE_THRESHOLD=0.50
GROUPING_MIN_COMMON_MASS=2.0
GROUPING_MIN_RELATIVE_MARGIN=0.05
GROUPING_PREFERENCE_PATIENCE=2
GROUPING_WARMUP_EPOCHS=3
GROUPING_FREEZE_EPOCH=0          # 0=训练全程允许继续合并，最终组内微簇数无上限。
GROUPING_STABILITY_PATIENCE=3
GROUPING_FREEZE_ON_STABILITY=0
GROUPING_SEMANTIC_EVIDENCE_ENABLED=1 # Semantic 只裁决模糊候选或明确冲突，不直接绕过 Assignment。
GROUPING_SEMANTIC_CONFIRM_THRESHOLD=0.05
GROUPING_SEMANTIC_MIN_COMMON_MASS=2.0
GROUPING_SEMANTIC_SHADOW_MODE=0      # 1=只记录 Semantic，不参与确认或冲突否决。
ROUTING_ASSIGNMENT_LOSS_WEIGHT=1.0       # known/unknown 路由 + known 条件类别结构。
UNKNOWN_GROUP_ASSIGNMENT_LOSS_WEIGHT=0.5 # unknown logical-group 条件结构，不含路由。
WITHIN_GROUP_MICRO_LOSS_WEIGHT=0.25      # 仅保留已合并组内局部模式；singleton 时为零。
# 只有 SADA 做语义掩盖比例消融。随机增强各跑一次自身默认强度：
# random_mask=0.25, random_replace=0.25, random_swap=0.25。
SADA_MASK_RATIOS=(0.20 0.25 0.30 0.35 0.40 0.45)
CONTROL_METHODS=(none dropout)
RANDOM_BASELINE_METHODS=(random_mask random_replace random_swap)

FAILED_RUNS=()
STATUS_CSV=outputs/results/augmentation_run_status.csv
mkdir -p outputs/results
printf 'dataset,labeled_ratio,known_ratio,seed,view_strategy,ratio_setting,status,exit_code\n' > "${STATUS_CSV}"

run_experiment() {
  local dataset=$1
  local labeled_ratio=$2
  local known_ratio=$3
  local seed=$4
  local view_strategy=$5
  local ratio_setting=${6:-default}
  local -a sada_ratio_args=()
  if [[ "${view_strategy}" == "SADA" ]]; then
    sada_ratio_args=(--noise_ratio "${ratio_setting}")
  fi

  echo "Starting: dataset=${dataset}, seed=${seed}, view=${view_strategy}, ratio=${ratio_setting}"
  torchrun \
        --nnodes=1 \
        --node_rank=0 \
        --nproc_per_node="${NPROC_PER_NODE}" \
        --rdzv_backend=c10d \
        --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
        --max_restarts=0 \
        main.py \
        --internal_dataset "${dataset}" \
        --internal_max_seq_length 100 \
        --external_pretrain_enabled "${EXTERNAL_PRETRAIN_ENABLED}" \
        --external_dataset clinc \
        --external_max_seq_length 30 \
        --known_cls_ratio "${known_ratio}" \
        --labeled_ratio "${labeled_ratio}" \
        --seed "${seed}" \
        --num_pretrain_epochs 100 \
        --internal_pretrain_patience 5 \
        --num_distillate_epochs 30 \
        --sada_mask_cv_folds "${SADA_MASK_CV_FOLDS}" \
        --distillation_patience "${DISTILLATION_PATIENCE}" \
        --num_train_epochs "${STAGE3_EPOCHS}" \
        --pretrain_batch_size 32 \
        --pretrain_grad_accum_steps 2 \
        --train_batch_size 96 \
        --view_strategy "${view_strategy}" \
        --repr_warmup_epochs 6 \
        --repr_warmup_schedule_epochs 6 \
        --lr_repr_warmup 1e-5 \
        --repr_warmup_discovery_weight 1.0 \
        --repr_warmup_sup_weight 0.35 \
        --repr_warmup_ce_weight 0.1 \
        --repr_warmup_temp 0.07 \
        --stage3_backbone_lr 1e-6 \
        --stage3_projection_lr 1e-5 \
        --stage3_warmup_epochs "${STAGE3_WARMUP_EPOCHS}" \
        --known_proto_weight "${KNOWN_PROTO_WEIGHT}" \
        --known_proto_warmup_epochs "${KNOWN_PROTO_WARMUP_EPOCHS}" \
        --assignment_temperature "${ASSIGNMENT_TEMPERATURE}" \
        --student_temp "${STUDENT_TEMPERATURE}" \
        --augmentation_weight "${AUGMENTATION_WEIGHT}" \
        --view_positive_weight "${VIEW_POSITIVE_WEIGHT}" \
        --view_positive_temperature "${VIEW_POSITIVE_TEMPERATURE}" \
        --semantic_multi_positive_weight "${SEMANTIC_MULTI_POSITIVE_WEIGHT}" \
        --centroid_ema "${CENTROID_EMA}" \
        --known_centroid_ema "${KNOWN_CENTROID_EMA}" \
        --known_centroid_labeled_anchor_weight "${KNOWN_CENTROID_LABELED_ANCHOR_WEIGHT}" \
        --init_overcluster_factor "${INIT_OVERCLUSTER_FACTOR}" \
        --init_micro_cluster_count "${INIT_MICRO_CLUSTER_COUNT}" \
        --unknown_k_mode "${UNKNOWN_K_MODE}" \
        --unknown_prototype_count "${UNKNOWN_PROTOTYPE_COUNT}" \
        --prototype_grouping_enabled "${PROTOTYPE_GROUPING_ENABLED}" \
        --grouping_min_novelty "${GROUPING_MIN_NOVELTY}" \
        --grouping_assignment_overlap_weight "${GROUPING_ASSIGNMENT_OVERLAP_WEIGHT}" \
        --grouping_semantic_overlap_weight "${GROUPING_SEMANTIC_OVERLAP_WEIGHT}" \
        --grouping_merge_threshold "${GROUPING_MERGE_THRESHOLD}" \
        --grouping_min_common_mass "${GROUPING_MIN_COMMON_MASS}" \
        --grouping_min_relative_margin "${GROUPING_MIN_RELATIVE_MARGIN}" \
        --grouping_preference_patience "${GROUPING_PREFERENCE_PATIENCE}" \
        --grouping_warmup_epochs "${GROUPING_WARMUP_EPOCHS}" \
        --grouping_freeze_epoch "${GROUPING_FREEZE_EPOCH}" \
        --grouping_stability_patience "${GROUPING_STABILITY_PATIENCE}" \
        --grouping_freeze_on_stability "${GROUPING_FREEZE_ON_STABILITY}" \
        --grouping_semantic_evidence_enabled "${GROUPING_SEMANTIC_EVIDENCE_ENABLED}" \
        --grouping_semantic_confirm_threshold "${GROUPING_SEMANTIC_CONFIRM_THRESHOLD}" \
        --grouping_semantic_min_common_mass "${GROUPING_SEMANTIC_MIN_COMMON_MASS}" \
        --grouping_semantic_shadow_mode "${GROUPING_SEMANTIC_SHADOW_MODE}" \
        --routing_assignment_loss_weight "${ROUTING_ASSIGNMENT_LOSS_WEIGHT}" \
        --unknown_group_assignment_loss_weight "${UNKNOWN_GROUP_ASSIGNMENT_LOSS_WEIGHT}" \
        --within_group_micro_loss_weight "${WITHIN_GROUP_MICRO_LOSS_WEIGHT}" \
        --lr_distill 1e-3 \
        --distillation_rank_margin "${DISTILLATION_RANK_MARGIN}" \
        --bert_model ./model/bert-base-uncased \
        --tokenizer ./model/bert-base-uncased \
        --input_strategy "${INPUT_STRATEGY}" \
        --with_speaker "${WITH_SPEAKER}" \
        "${sada_ratio_args[@]}" \
        --distributed \
        --use_transformer_student "${TRANSFORMER_STUDENT}" \
        --novelty_gate_enabled "${NOVELTY_GATE_ENABLED}" \
        --novelty_anchor_enabled "${NOVELTY_ANCHOR_ENABLED}" \
        --context_fusion_enabled "${CONTEXT_FUSION_ENABLED}" \
        --attribution_target "${ATTRIBUTION_TARGET}" \
        --unknown_reseed_enabled "${UNKNOWN_RESEED_ENABLED}" \
        --capacity_patience 2 \
        --capacity_recovery_confirm_epochs 2 \
        --test_eval_every_epoch 1
}

run_and_record() {
  local dataset=$1
  local labeled_ratio=$2
  local known_ratio=$3
  local seed=$4
  local view_strategy=$5
  local ratio_setting=${6:-default}

  if run_experiment \
      "${dataset}" "${labeled_ratio}" "${known_ratio}" "${seed}" \
      "${view_strategy}" "${ratio_setting}"; then
    printf '%s,%s,%s,%s,%s,%s,success,0\n' \
      "${dataset}" "${labeled_ratio}" "${known_ratio}" "${seed}" \
      "${view_strategy}" "${ratio_setting}" >> "${STATUS_CSV}"
    echo "Done: dataset=${dataset}, seed=${seed}, view=${view_strategy}, ratio=${ratio_setting}"
  else
    local run_status=$?
    FAILED_RUNS+=("${dataset}/seed${seed}/${view_strategy}/r${ratio_setting}:exit${run_status}")
    printf '%s,%s,%s,%s,%s,%s,failed,%s\n' \
      "${dataset}" "${labeled_ratio}" "${known_ratio}" "${seed}" \
      "${view_strategy}" "${ratio_setting}" "${run_status}" >> "${STATUS_CSV}"
    echo "FAILED (continuing): dataset=${dataset}, seed=${seed}, view=${view_strategy}, ratio=${ratio_setting}, exit=${run_status}" >&2
  fi
}

# =========================
# Experiment Grid: 5 fixed baselines + 6 SADA ratios = 11 runs per seed.
# =========================
for d in talkmoves; do
  for l in 0.1; do
    for k in 0.5; do
      for s in 42; do
        # SADA ratio ablation is the primary experiment and always runs first.
        for ratio in "${SADA_MASK_RATIOS[@]}"; do
          run_and_record "${d}" "${l}" "${k}" "${s}" SADA "${ratio}"
        done

        # Clean/dropout controls follow the primary SADA sweep.
        for view in "${CONTROL_METHODS[@]}"; do
          run_and_record "${d}" "${l}" "${k}" "${s}" "${view}" default
        done

        # Random baselines are intentionally the final runs in the matrix.
        for view in "${RANDOM_BASELINE_METHODS[@]}"; do
          run_and_record "${d}" "${l}" "${k}" "${s}" "${view}" default
        done
      done
    done
  done
done

if [[ -f outputs/results/augmentation_comparison.csv ]]; then
  if ! python utils/summarize_augmentation_results.py \
      --input outputs/results/augmentation_comparison.csv \
      --output outputs/results/augmentation_summary.csv; then
    FAILED_RUNS+=("augmentation_summary:exit1")
    echo "FAILED: augmentation summary generation" >&2
  fi
fi

if (( ${#FAILED_RUNS[@]} > 0 )); then
  echo "Completed with ${#FAILED_RUNS[@]} failed run(s): ${FAILED_RUNS[*]}" >&2
  exit 1
fi
