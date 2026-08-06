from argparse import ArgumentParser

from utils.augmentation_policy import (
    DEFAULT_RANDOM_MASK_RATIO,
    DEFAULT_RANDOM_REPLACE_RATIO,
    DEFAULT_RANDOM_SWAP_RATIO,
)


def init_model():
    """构建项目统一命令行参数解析器。"""
    parser = ArgumentParser()

    output_group = parser.add_argument_group("output paths")
    output_group.add_argument("--log_dir", default="outputs/logs", type=str,
                              help="Root directory for experiment logs.")
    output_group.add_argument("--model_dir", default="outputs/models", type=str,
                              help="Root directory for checkpoints from all training stages.")
    output_group.add_argument("--visualization_dir", default="outputs/visualizations", type=str,
                              help="Root directory for attribution and feature visualizations.")
    output_group.add_argument("--results_dir", default="outputs/results", type=str,
                              help="Root directory for metrics and cluster-refinement artifacts.")
    output_group.add_argument("--cache_dir", default="outputs/cache", type=str,
                              help="Root directory for reproducible intermediate caches.")
    output_group.add_argument(
        "--stage3_eval_only",
        default=0,
        type=int,
        choices=[0, 1],
        help=(
            "Load a saved Stage-3 inference bundle and run test evaluation "
            "without executing any training stage."
        ),
    )
    output_group.add_argument(
        "--stage3_eval_model_dir",
        default="",
        type=str,
        help=(
            "Optional Stage-3 inference bundle directory for --stage3_eval_only; "
            "defaults to this experiment's outputs/models/.../stage3_final."
        ),
    )
    parser.add_argument("--internal_data_dir", default='data', type=str,
                        help="The input data dir. Should contain the .csv files (or other data files) for the task.")

    parser.add_argument("--internal_dataset", type=str, required=True,
                        help="Name of dataset.")

    # CONTEXT 模式输入为 [CLS] prev [SEP] curr [SEP] next [SEP]，
    # 64 tokens 可避免三句上下文被过度截断。
    parser.add_argument("--internal_max_seq_length", default=64, type=int,
                        help="Maximum sequence length for the internal dataset.")

    parser.add_argument("--external_data_dir", default='data_external', type=str,
                        help="The root input data dir for the EXTERNAL pre-training task.")

    parser.add_argument("--external_pretrain_enabled", default=0, type=int, choices=[0, 1],
                        help="Whether to use supervised external-intent pre-training: 1=yes, 0=no (default).")

    parser.add_argument("--external_dataset", default='clinc', type=str,
                        help="Name of EXTERNAL dataset for pre-training (e.g., clinc).")

    parser.add_argument("--external_max_seq_length", default=30, type=int,
                        help="Maximum sequence length for the EXTERNAL dataset.")

    parser.add_argument("--bert_model", default="bert-base-uncased", type=str,
                        help="The path or name for the pre-trained bert model.")

    parser.add_argument("--tokenizer", default="bert-base-uncased", type=str,
                        help="The path or name for the tokenizer")
    
    parser.add_argument("--feat_dim", default=256, type=int,
                        help="Contrastive learning projection head output dimension.")
    
    parser.add_argument("--warmup_proportion", default=0.1, type=float,
                        help="Warmup proportion for optimizer.")

    parser.add_argument("--known_cls_ratio", type=float, required=True,
                        help="The ratio of known classes.")

    parser.add_argument('--seed', type=int, default=0,
                        help="Random seed.")

    parser.add_argument("--gpu_ids", default=None, type=str,
                        help="Comma-separated CUDA device IDs, e.g. 0,1,3. "
                             "Overrides CUDA_VISIBLE_DEVICES before CUDA initialization.")

    parser.add_argument("--local_rank", default=0, type=int,
                        help="Local rank for torchrun/DDP.")

    parser.add_argument("--distributed", action="store_true",
                        help="Enable DistributedDataParallel when launched with torchrun.")

    parser.add_argument("--method", type=str, default='SADA',
                        help="The name of method.")

    parser.add_argument("--labeled_ratio", default=0.1, type=float,
                        help="The ratio of labeled samples.")
    
    parser.add_argument("--pretrain_batch_size", default=64, type=int,
                        help="Batch size for pre-training")

    parser.add_argument("--pretrain_grad_accum_steps", default=1, type=int,
                        help="Gradient accumulation steps for pre-training. "
                             "Use this to lower per-GPU micro-batch size while preserving the effective batch size.")

    parser.add_argument("--distillation_batch_size", default=128, type=int,
                        help="Batch size for distillation")

    parser.add_argument("--train_batch_size", default=128, type=int,
                        help="Batch size for training.")
    
    parser.add_argument("--eval_batch_size", default=64, type=int,
                        help="Batch size for evaluation.")

    parser.add_argument("--wait_patient", default=20, type=int,
                        help="Patient steps for Early Stop in pretraining.") 
    parser.add_argument("--internal_pretrain_patience", default=5, type=int,
                        help="Early-stop patience for full-coverage internal Step 1 epochs.")

    parser.add_argument("--num_pretrain_epochs", default=100, type=int,
                        help="The pre-training epochs.")

    parser.add_argument("--num_distillate_epochs", default=30, type=int,
                        help="Maximum epoch candidates evaluated by Step-2 stratified K-fold; final full-data refit uses the selected epoch count.")

    parser.add_argument("--num_train_epochs", default=34, type=int,
                        help="The training epochs.")

    parser.add_argument("--repr_warmup_epochs", default=3, type=int,
                        help="Fixed-objective Step-1.5 calibration epochs; three is the validated TalkMoves setting.")
    parser.add_argument("--repr_warmup_schedule_epochs", default=8, type=int,
                        help="Linear-LR horizon; eight preserves the LR trajectory of the validated first three epochs.")

    parser.add_argument("--lr_pre", default=5e-5, type=float,
                        help="The learning rate for pre-training.")

    parser.add_argument("--lr_distill", default=1e-3, type=float,
                        help="Learning rate for the randomly initialized Stage-2 NoiseRanker.")

    parser.add_argument("--stage3_backbone_lr", default=1e-6, type=float,
                        help="Learning rate for the BERT encoder during Stage 3.")

    parser.add_argument("--stage3_projection_lr", default=1e-5, type=float,
                        help="Learning rate for the projection head during Stage 3.")

    parser.add_argument("--stage3_warmup_epochs", default=2.0, type=float,
                        help="Fixed Stage-3 warmup length in epochs; independent of "
                             "warmup_proportion and num_train_epochs.")

    parser.add_argument("--lr_repr_warmup", default=1e-5, type=float,
                        help="Learning rate for Step-1.5 context/projection/classifier heads.")
    parser.add_argument("--repr_warmup_temp", default=0.07, type=float,
                        help="Contrastive temperature for Step 1.5.")
    parser.add_argument("--repr_warmup_discovery_weight", default=1.0, type=float,
                        help="Weight for all-sample same-instance dropout contrast in Step 1.5.")
    parser.add_argument("--repr_warmup_sup_weight", default=0.35, type=float,
                        help="Weight for known supervised contrastive learning in Step 1.5.")
    parser.add_argument("--repr_warmup_ce_weight", default=0.1, type=float,
                        help="Weight for the known semantic classifier in Step 1.5.")

    parser.add_argument(
        "--view_strategy",
        default="SADA",
        choices=[
            "SADA",
            "random_replace",
            "random_mask",
            "context_dropout",
            "dropout",
            "random_swap",
            "none",
        ],
        help="Dual-view construction strategy for Stage 3.",
    )

    parser.add_argument(
        "--input_strategy",
        default="CONTEXT",
        choices=["CONTEXT", "ORIGINAL"],
        help="Internal sample text construction strategy.",
    )
    parser.add_argument(
        "--context_boundary_policy",
        default="allow_flat",
        choices=["strict", "allow_flat"],
        help="allow_flat preserves legacy flat TSV behavior with a warning; strict refuses CONTEXT training when transcript boundaries are unavailable.",
    )

    parser.add_argument(
        "--with_speaker",
        default=1,
        type=int,
        choices=[0, 1],
        help=(
            "Single speaker-information switch for Steps 1-3: 1 enables "
            "speaker markers and role IDs; 0 removes/ignores both."
        ),
    )

    parser.add_argument("--grad_clip", default=1, type=float,
                        help="Value for gradient clipping.")

    # SADA 独有的语义掩盖比例；随机对照不读取该参数。
    parser.add_argument("--noise_ratio", default=0.35, type=float,
                        help="SADA-only Stage-3 mask budget; Step-2 learns one ratio-independent noise ranking.")
    parser.add_argument(
        "--random_mask_ratio",
        default=DEFAULT_RANDOM_MASK_RATIO,
        type=float,
        help="Fixed whole-word masking ratio for the random-mask baseline.",
    )
    parser.add_argument(
        "--random_replace_ratio",
        default=DEFAULT_RANDOM_REPLACE_RATIO,
        type=float,
        help="Fixed token replacement ratio for the random-replace baseline.",
    )
    parser.add_argument(
        "--random_swap_ratio",
        default=DEFAULT_RANDOM_SWAP_RATIO,
        type=float,
        help="Fixed ordinary-token swap ratio for the random-swap baseline.",
    )

    parser.add_argument(
        "--attribution_target",
        default="true_margin",
        choices=["true_margin", "true_class", "predicted"],
        help="Teacher attribution target. true_margin explains the true-class logit against its strongest rival.",
    )
    parser.add_argument("--sada_mask_cv_folds", default=5, type=int,
                        help="Requested label-stratified K-fold count for production Step-2 epoch selection; capped by the smallest usable label.")
    parser.add_argument("--distillation_patience", default=8, type=int,
                        help="Consecutive non-improving label-macro dev epochs before one production Step-2 CV fold stops.")
    parser.add_argument(
        "--distillation_rank_margin",
        default=0.1,
        type=float,
        help="Required Student score margin for teacher-ordered word pairs.",
    )

    parser.add_argument("--use_transformer_student", default=1, type=int, choices=[0, 1],
                        help="Student architecture ablation: 1=Transformer, 0=MLP.")
    
    parser.add_argument("--student_num_heads", default=4, type=int,
                        help="Number of attention heads in student transformer")
    
    parser.add_argument("--student_num_layers", default=2, type=int,
                        help="Number of transformer layers in student model")
    
    # ============ 过量微质心 + 动态逻辑分组 + 全局几何软分配 ============
    parser.add_argument("--known_proto_weight", type=float, default=0.08,
                        help="known-center 监督锚点权重；应保持低于发现分支，避免无标签表示被已知中心吸收。")
    parser.add_argument("--known_proto_warmup_epochs", type=int, default=0,
                        help="Stage 3 中 known-center 监督权重线性增至目标值所需 epoch。")
    parser.add_argument("--student_temp", type=float, default=0.2,
                        help="labeled-known 仅在 known 中心内做 CE 时的 centroid logits 温度")
    parser.add_argument("--augmentation_weight", type=float, default=0.5,
                        help="clean 教师单向约束增强视图的权重。")
    parser.add_argument("--view_positive_weight", type=float, default=0.25,
                        help="所有真实双视图策略共享：同一样本 clean(x)->aug(x) 的特征级正对权重；none 自动为零。")
    parser.add_argument("--view_positive_temperature", type=float, default=0.2,
                        help="同样本 clean-to-augmentation 正样本 logistic cosine 温度。")
    parser.add_argument("--semantic_multi_positive_weight", type=float, default=0.5,
                        help="所有增强策略共享：clean A-B 语义边与跨端点 aug(A)->B、aug(B)->A 对齐权重；不交换伪标签。")
    parser.add_argument("--semantic_multi_positive_temperature", type=float, default=0.2,
                        help="正样本 logistic cosine alignment 的温度。")
    parser.add_argument("--semantic_pair_refresh_epochs", type=int, default=4,
                        help="重新在干净表示空间挖掘跨样本语义对的轮次间隔。")
    parser.add_argument("--semantic_pair_neighbor_k", type=int, default=10,
                        help="干净跨样本语义对的 reciprocal-kNN 候选数。")
    parser.add_argument("--semantic_pair_neighbor_chunk_size", type=int, default=256,
                        help="干净表示近邻搜索的分块大小。")
    parser.add_argument("--semantic_pair_max_samples", type=int, default=8192,
                        help="每次精确 reciprocal-kNN 的微簇均衡样本上限，避免大数据集二次复杂度失控。")
    parser.add_argument("--semantic_pair_min_novelty", type=float, default=0.5,
                        help="进入跨样本语义图的最低 novelty。")
    parser.add_argument("--semantic_pair_min_feature_similarity", type=float, default=0.5,
                        help="reciprocal pair 的最低干净特征余弦相似度。")
    parser.add_argument("--semantic_pair_min_assignment_similarity", type=float, default=0.3,
                        help="reciprocal pair 的最低 unknown 条件软分配余弦相似度。")
    parser.add_argument("--assignment_temperature", type=float, default=0.2,
                        help="Assignment Builder 每轮生成唯一冻结 q 的温度。")
    parser.add_argument("--routing_assignment_loss_weight", type=float, default=1.0,
                        help="无标签 known/unknown 路由与 known 条件类别 KL 的独立权重。")
    parser.add_argument("--unknown_group_assignment_loss_weight", type=float, default=0.5,
                        help="unknown 分支内部 logical-group 条件 KL 的独立权重。")
    parser.add_argument("--within_group_micro_loss_weight", type=float, default=0.25,
                        help="已合并 logical group 内 micro 条件 KL 的独立权重；singleton 时严格为零。")
    parser.add_argument("--novelty_gate_enabled", type=int, default=1, choices=[0, 1],
                        help="使用 labeled-known 距离分布校准无标签样本的 known/unknown 软质量。")
    parser.add_argument("--novelty_anchor_enabled", type=int, default=1, choices=[0, 1],
                        help="融合首轮固定 novelty evidence，防止动态伪标签自反馈吞噬 unknown 分支。")
    parser.add_argument("--novelty_anchor_weight", type=float, default=0.7,
                        help="固定 novelty anchor 在后续 gate 中的融合权重。")
    parser.add_argument("--novelty_known_quantile", type=float, default=0.95,
                        help="known support radius 的类内距离分位点。")
    parser.add_argument("--novelty_gate_temperature", type=float, default=0.5,
                        help="标准化 known-support residual 转换为新类概率时的温度。")
    parser.add_argument("--novelty_min_robust_scale", type=float, default=0.02,
                        help="known 类距离 IQR/MAD 标准化尺度的数值下限。")
    parser.add_argument("--novelty_gate_margin", type=float, default=0.0,
                        help="新类概率门控相对 known radius 的额外距离 margin。")
    parser.add_argument("--centroid_ema", type=float, default=0.9,
                        help="unknown soft-mean 更新保留旧中心的唯一全局 EMA 系数。")
    parser.add_argument("--known_centroid_ema", type=float, default=0.9,
                        help="known 中心根据 labeled one-hot 与 hidden-known soft q 更新时保留旧中心的 EMA 系数。")
    parser.add_argument("--known_centroid_labeled_anchor_weight", type=float, default=0.5,
                        help="每个 known 中心 M-step 中 class-balanced labeled 均值的固定占比；其余占比给 unlabeled soft q。")
    parser.add_argument("--stage3_labeled_batch_ratio", type=float, default=0.10,
                        help="两流 batch sampler 中 labeled-known 样本比例。")
    parser.add_argument("--stage3_freeze_backbone_epochs", type=int, default=2,
                        help="Stage 3 开始时仅训练当前表示头/context 模块的 epoch 数。")
    parser.add_argument("--capacity_branch_min_anchor_ratio", type=float, default=0.5,
                        help="canonical p 的 unknown hard 与 soft 分支同时判定全局坡缩时，各自相对 p0 的最低比例。")
    parser.add_argument("--capacity_row_severe_anchor_ratio", type=float, default=0.10,
                        help="单簇 hard 或 soft 占用相对自身 p0 的严重耗尽比例。")
    parser.add_argument("--capacity_row_joint_anchor_ratio", type=float, default=0.20,
                        help="单簇 hard 与 soft 同时低于自身 p0 时的普通耗尽比例。")
    parser.add_argument("--capacity_patience", type=int, default=2,
                        help="capacity 异常必须持续的 canonical p 轮数。")
    parser.add_argument("--capacity_recovery_confirm_epochs", type=int, default=2,
                        help="reseed 后需要连续健康多少轮才结束退化周期。")
    parser.add_argument("--capacity_anchor_min_soft_share", type=float, default=1e-4,
                        help="p0 中每个 unknown 行建立锚点所需的最低 soft share。")
    parser.add_argument("--capacity_anchor_min_branch_fraction", type=float, default=1e-4,
                        help="p0 中 unknown 分支建立锚点所需的最低 soft mass。")
    parser.add_argument("--context_fusion_enabled", type=int, default=1, choices=[0, 1],
                        help="使用 current-aware gated context pooling 替代纯 CLS 表示。")
    parser.add_argument("--context_dropout_prob", type=float, default=0.20,
                        help="context_dropout 基线中独立删除前/后上下文的概率。")
    parser.add_argument("--unknown_k_mode", default="estimate", choices=["fixed", "estimate"],
                        help="estimate 从正 residual 临时模式自动确定初始微质心容量；fixed 仅用于显式容量消融。")
    parser.add_argument("--unknown_k_duplicate_similarity", type=float, default=0.97,
                        help="unknown-K active-set 中判断中心冗余的余弦阈值。")
    parser.add_argument("--unknown_k_low_mass_ratio", type=float, default=0.02,
                        help="unknown-K 诊断中的相对低质量阈值；低质量本身不会触发删除。")
    parser.add_argument("--unknown_prototype_count", type=int, default=0,
                        help="fixed 模式的 unknown 微质心数；estimate 模式忽略该值，0 绝不读取真实 unknown K。")
    parser.add_argument("--prototype_grouping_enabled", type=int, default=1, choices=[0, 1],
                        help="将过量 unknown 微质心动态组织为类别组，质心向量仍独立 EMA 更新。")
    parser.add_argument("--grouping_min_novelty", type=float, default=0.5,
                        help="参与 unknown 原型分组图的最低 novelty evidence。")
    parser.add_argument("--grouping_assignment_overlap_weight", type=float, default=0.7,
                        help="group-level soft Assignment affinity 中 overlap coefficient 的权重；其余权重给 weighted Jaccard。")
    parser.add_argument("--grouping_semantic_overlap_weight", type=float, default=0.7,
                        help="group-level Semantic affinity 中 overlap coefficient 的权重。")
    parser.add_argument("--grouping_merge_threshold", type=float, default=0.5,
                        help="logical group reciprocal-best 候选所需的最低 soft Assignment affinity。")
    parser.add_argument("--grouping_min_common_mass", type=float, default=2.0,
                        help="logical group 候选所需的最低软共同有效样本质量。")
    parser.add_argument("--grouping_min_relative_margin", type=float, default=0.1,
                        help="双方最佳 partner 相对第二名所需的最低尺度无关排序差距。")
    parser.add_argument("--grouping_preference_patience", type=int, default=2,
                        help="logical groups 连续互为合格最佳 partner 的轮数。")
    parser.add_argument("--grouping_warmup_epochs", type=int, default=3,
                        help="前若干轮保持每个 unknown 微质心为独立组。")
    parser.add_argument("--grouping_freeze_epoch", type=int, default=0,
                        help="达到该轮后冻结 prototype-to-group 映射；0 表示训练全程允许继续融合。")
    parser.add_argument("--grouping_stability_patience", type=int, default=3,
                        help="分组连续稳定轮数诊断；开启 stability freeze 时也作为冻结耐心。")
    parser.add_argument("--grouping_freeze_on_stability", type=int, default=0, choices=[0, 1],
                        help="是否在分组稳定后提前冻结；默认关闭以允许训练后期继续无上限融合。")
    parser.add_argument("--grouping_semantic_evidence_enabled", type=int, default=1, choices=[0, 1],
                        help="用 clean semantic pair 裁决排序模糊或存在冲突的 group-level Assignment 候选。")
    parser.add_argument("--grouping_semantic_confirm_threshold", type=float, default=0.1,
                        help="Semantic evidence 可确认或否决模糊候选所需的最低 group affinity。")
    parser.add_argument("--grouping_semantic_min_common_mass", type=float, default=2.0,
                        help="Semantic evidence 可参与裁决所需的最低去重跨组 pair 质量。")
    parser.add_argument("--grouping_semantic_shadow_mode", type=int, default=0, choices=[0, 1],
                        help="只记录 Semantic group evidence，不让其参与模糊边确认或冲突否决。")
    parser.add_argument("--unknown_reseed_enabled", type=int, default=1, choices=[0, 1],
                        help="是否允许逐行重播种；prototype grouping 开启时逐行控制自动停用，只保留 unknown 总分支健康控制。")
    parser.add_argument("--unknown_reseed_distortion_cap", type=float, default=0.01,
                        help="reseed 候选允许的 fixed-responsibility 失真相对增幅。")
    parser.add_argument("--assignment_chunk_size", type=int, default=4096,
                        help="全局几何软分配的分块样本数，仅影响内存占用")
    parser.add_argument("--init_overcluster_factor", type=int, default=6,
                        help="init_micro_cluster_count=0 时，相对已知训练类别数的临时 KMeans 倍数消融。")
    parser.add_argument("--init_micro_cluster_count", type=int, default=60,
                        help="临时 KMeans 的显式簇数；0 才启用已知类数×factor，绝不读取测试真实总 K。")
    parser.add_argument("--init_kmeans_n_init", type=int, default=10,
                        help="初始化临时 KMeans 的重复次数。")
    parser.add_argument("--init_kmeans_max_iter", type=int, default=100,
                        help="初始化临时 KMeans 的最大迭代次数。")
    parser.add_argument("--init_known_radius_quantile", type=float, default=0.9,
                        help="由 labeled-known 类内距离估计 known 覆盖半径的分位点。")
    parser.add_argument("--init_refine_steps", type=int, default=3,
                        help="unknown seeds 选出后的 soft-KMeans 初始化迭代次数。")
    parser.add_argument("--init_seed_momentum", type=float, default=0.7,
                        help="初始化 refinement 中保留 residual seed 方向的 EMA 系数。")
    parser.add_argument("--init_duplicate_similarity", type=float, default=0.98,
                        help="触发重复 unknown seed 重播种的余弦相似度。")
    parser.add_argument("--init_min_mass_ratio", type=float, default=0.01,
                        help="触发 dead unknown seed 重播种的相对平均责任质量下限。")
    parser.add_argument("--visualize_refine", type=int, default=0, choices=[0, 1],
                        help="refine epoch 是否输出 UMAP 可视化：1=开 0=关")
    parser.add_argument("--collapse_diag_epochs", type=int, default=12,
                        help="Stage 3 前 N 个 epoch 输出 hidden-known/true-unknown 吸收诊断；0=关闭")
    parser.add_argument("--prototype_diag_epochs", type=int, default=34,
                        help="Stage 3 前 N 个 epoch 输出 hard/soft/assignment-target 原型使用诊断；0=关闭")
    parser.add_argument("--prototype_diag_low_ratio", type=float, default=0.05,
                        help="原型使用诊断中 low prototype 的阈值：低于 mean_mass * ratio 视为低使用")
    parser.add_argument("--feature_geometry_diag", type=int, default=1, choices=[0, 1],
                        help="Stage 3 初始化前输出表示空间源头诊断：1=开 0=关；只观察不参与训练。")
    parser.add_argument("--feature_diag_spaces", type=str, default="proj,cls",
                        help="表示空间诊断范围，逗号分隔：proj=projection head, cls=BERT CLS。")
    parser.add_argument("--feature_diag_max_samples", type=int, default=8000,
                        help="表示空间诊断的分层采样上限；0 或负数表示全量。")
    parser.add_argument("--feature_diag_knn_k", type=int, default=10,
                        help="表示空间 kNN label purity 的邻居数。")
    parser.add_argument("--feature_diag_kmeans_n_init", type=int, default=10,
                        help="表示空间 oracle KMeans 诊断的 n_init。")
    parser.add_argument("--test_eval_every_epoch", type=int, default=1, choices=[0, 1],
                        help="每轮评估 test 仅观察训练曲线；无论开关都不按测试指标挑选 checkpoint。")
    return parser
