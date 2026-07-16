from argparse import ArgumentParser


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
    
    parser.add_argument("--rtr_prob", default=0.25, type=float,
                        help="Probability for random token replacement")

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

    parser.add_argument("--num_pretrain_epochs", default=100, type=int,
                        help="The pre-training epochs.")

    parser.add_argument("--num_distillate_epochs", default=50, type=int,
                        help="The distillation epochs.")

    parser.add_argument("--num_train_epochs", default=34, type=int,
                        help="The training epochs.")

    parser.add_argument("--repr_warmup_enabled", type=int, default=0, choices=[0, 1],
                        help="Enable Stage 1.5 representation warm-up before SADA/Stage 3.")
    parser.add_argument("--repr_warmup_force_rerun", type=int, default=0, choices=[0, 1],
                        help="Delete any cached Stage 1.5 warm-up checkpoint and rerun the stage.")
    parser.add_argument("--repr_warmup_epochs", default=5, type=int,
                        help="Number of Stage 1.5 representation warm-up epochs.")
    parser.add_argument("--repr_warmup_instance_epochs", default=2, type=int,
                        help="Warm-up epochs using instance positives before mutual-kNN.")

    parser.add_argument("--lr_pre", default=5e-5, type=float,
                        help="The learning rate for pre-training.")

    parser.add_argument("--lr_distill", default=1e-3, type=float,
                        help="The learning rate for Stage 2 student (NoiseGenerator) distillation. "
                             "NoiseGenerator is randomly initialized, so it needs a much larger lr than fine-tuning.")

    parser.add_argument("--stage3_backbone_lr", default=1e-6, type=float,
                        help="Learning rate for the BERT encoder during Stage 3.")

    parser.add_argument("--stage3_projection_lr", default=1e-5, type=float,
                        help="Learning rate for the projection head during Stage 3.")

    parser.add_argument("--lr_repr_warmup", default=1e-5, type=float,
                        help="Learning rate for Stage 1.5 representation warm-up.")

    parser.add_argument("--repr_warmup_temp", default=0.07, type=float,
                        help="Contrastive temperature for Stage 1.5 representation warm-up.")
    parser.add_argument("--repr_warmup_discovery_weight", default=1.0, type=float,
                        help="Weight for the instance/mutual-neighbor discovery branch in Stage 1.5.")
    parser.add_argument("--repr_warmup_neighbor_k", default=10, type=int,
                        help="Top-k neighbors used to build mutual-neighbor positives in Stage 1.5.")
    parser.add_argument("--repr_warmup_neighbor_chunk_size", default=512, type=int,
                        help="Chunk size for GPU top-k neighbor search in Stage 1.5.")
    parser.add_argument("--repr_warmup_sup_weight", default=0.35, type=float,
                        help="Weight for labeled-known supervised contrastive loss in Stage 1.5.")
    parser.add_argument("--repr_warmup_ce_weight", default=0.1, type=float,
                        help="Weight for light known-only CE anchoring in Stage 1.5.")

    parser.add_argument(
        "--view_strategy",
        default="SADA",
        choices=["SADA", "rtr", "shuffle", "none"],
        help="Dual-view construction strategy for Stage 3.",
    )

    parser.add_argument(
        "--input_strategy",
        default="CONTEXT",
        choices=["CONTEXT", "ORIGINAL"],
        help="Internal sample text construction strategy.",
    )

    parser.add_argument("--with_speaker", default=1, type=int, choices=[0, 1],
                        help="Whether to include speaker markers: 1=yes, 0=no.")

    parser.add_argument("--grad_clip", default=1, type=float,
                        help="Value for gradient clipping.")

    # 统一控制教师标签、学生噪声建模和 Stage 3 whole-word masking 的强度。
    parser.add_argument("--noise_ratio", "--ratio", "--mask_threshold", dest="noise_ratio", default=0.35, type=float,
                        help="Unified noise ratio used consistently in teacher noise labeling, student noise modeling, "
                             "and Stage 3 whole-word masking.")

    parser.add_argument("--with_pos", default=0, type=int, choices=[0, 1],
                        help="Enable POS tagging filter for IG mask: 1=yes, 0=no.")

    parser.add_argument("--with_abs", default=0, type=int, choices=[0, 1],
                        help="Use absolute IG scores: 1=yes, 0=no.")

    parser.add_argument("--is_continuous", default=0, type=int, choices=[0, 1],
                        help="Use continuous span masking: 1=yes, 0=no.")

    parser.add_argument("--use_transformer_student", default=1, type=int, choices=[0, 1],
                        help="Student architecture ablation: 1=Transformer, 0=MLP.")
    
    parser.add_argument("--student_num_heads", default=4, type=int,
                        help="Number of attention heads in student transformer")
    
    parser.add_argument("--student_num_layers", default=2, type=int,
                        help="Number of transformer layers in student model")
    
    parser.add_argument("--packet_topk_representatives", default=8, type=int,
                        help="Number of representative examples included per unknown-cluster packet.")

    # ================== 簇细化模式（四组对照实验开关）==================
    # none      : w/o Refine          —— 不重组，保持 KMeans 几何簇
    # random    : +Random Refine      —— 随机 keep/merge/split（排除“任何重组都有效”）
    # geometric : +Geometric Refine   —— 簇内方差/簇间相似度的纯几何规则重组
    # llm       : +LLM Refine (ours)  —— LLM 话语功能级语义重组
    # 四组最终簇数均归一到真实未知类数，唯一变量是“成员重组依据”。
    parser.add_argument("--refine_mode", default="none", type=str,
                        choices=["none", "random", "geometric", "llm"],
                        help="Stage-3 unknown-cluster refinement mode: "
                             "none=w/o Refine, random=+Random Refine, "
                             "geometric=+Geometric Refine, llm=+LLM Refine (ours).")

    parser.add_argument("--llm_enabled", action="store_true",
                        help="Enable cluster-level LLM refinement. Use with --llm_mode to choose online API or offline replay.")

    parser.add_argument("--llm_mode", default="offline", type=str,
                        choices=["offline", "online"],
                        help="LLM refinement mode: offline JSON replay or online HTTP API call.")

    parser.add_argument("--llm_decisions", default=None, type=str,
                        help="Optional replay JSON override. By default it is stored under the experiment results directory.")

    parser.add_argument("--llm_url", default=None, type=str,
                        help="HTTP endpoint used for online cluster-level LLM refinement.")

    parser.add_argument("--llm_model", default=None, type=str,
                        help="Model name sent to the online LLM API payload.")

    parser.add_argument("--llm_key", default=None, type=str,
                        help="Bearer token used for online LLM API authentication. Prefer --llm_key_env when possible.")

    parser.add_argument("--llm_key_env", default="LLM_API_KEY", type=str,
                        help="Environment variable name used to resolve the online LLM API bearer token.")

    parser.add_argument("--llm_url_env", default="LLM_API_URL", type=str,
                        help="Environment variable name used to resolve the online LLM API URL.")

    parser.add_argument("--llm_model_env", default="LLM_API_MODEL", type=str,
                        help="Environment variable name used to resolve the online LLM API model name.")

    parser.add_argument("--llm_env_file", default=".env", type=str,
                        help="Path to a .env file used to load online LLM API configuration.")

    parser.add_argument("--llm_timeout", default=240, type=int,
                        help="Timeout in seconds for online LLM API requests.")

    parser.add_argument("--llm_headers", default=None, type=str,
                        help="Optional JSON object string of extra HTTP headers for the online LLM API.")

    parser.add_argument("--llm_fallback", action="store_true",
                        help="If online API refinement fails, fall back to --llm_decisions when available.")

    parser.add_argument("--llm_fail_open", action="store_true",
                        help="If online refinement fails and no replay JSON is available, continue training without LLM decisions.")

    # ============ 单中心 + 全局几何软分配 ============
    parser.add_argument("--known_proto_weight", type=float, default=0.35,
                        help="known-center 监督权重；发现分支按 (1-known_proto_weight) 加权")
    parser.add_argument("--known_proto_warmup_epochs", type=int, default=5,
                        help="Stage 3 中 known-center 监督权重线性增至目标值所需 epoch。")
    parser.add_argument("--student_temp", type=float, default=0.2,
                        help="labeled-known 全中心 CE 的 centroid logits 温度")
    parser.add_argument("--assignment_temperature", type=float, default=0.5,
                        help="全局几何 cost 转为软分配概率时的温度")
    parser.add_argument("--assignment_chunk_size", type=int, default=4096,
                        help="全局几何软分配的分块样本数，仅影响内存占用")
    parser.add_argument("--init_overcluster_factor", type=int, default=3,
                        help="初始化时临时 micro-cluster 数量相对最终类别数的倍数。")
    parser.add_argument("--init_kmeans_n_init", type=int, default=10,
                        help="初始化临时 KMeans 的重复次数。")
    parser.add_argument("--init_kmeans_max_iter", type=int, default=100,
                        help="初始化临时 KMeans 的最大迭代次数。")
    parser.add_argument("--init_known_radius_quantile", type=float, default=0.95,
                        help="由 labeled-known 类内距离估计 known 覆盖半径的分位点。")
    parser.add_argument("--init_refine_steps", type=int, default=3,
                        help="unknown seeds 选出后的 constrained soft-KMeans 迭代次数。")
    parser.add_argument("--init_duplicate_similarity", type=float, default=0.98,
                        help="触发重复 unknown seed 重播种的余弦相似度。")
    parser.add_argument("--init_min_mass_ratio", type=float, default=0.01,
                        help="触发 dead unknown seed 重播种的相对平均责任质量下限。")
    parser.add_argument("--resampling_start_epoch", type=int, default=8,
                        help="可选中心频率重采样开始的 epoch")
    parser.add_argument("--resampling_every", type=int, default=10,
                        help="启用中心频率重采样后，每隔多少个 epoch 刷新采样权重")
    parser.add_argument("--enable_resampling", type=int, default=0, choices=[0, 1],
                        help="是否按中心分配频率重采样：1=开，0=关；只改变采样器，不改变损失。")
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
    return parser
