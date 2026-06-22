from argparse import ArgumentParser


def init_model():
    """构建项目统一命令行参数解析器。"""
    parser = ArgumentParser()
    
    parser.add_argument("--internal_data_dir", default='data', type=str,
                        help="The input data dir. Should contain the .csv files (or other data files) for the task.")

    parser.add_argument("--internal_dataset", default=None, type=str, required=True,
                        help="Name of dataset.")

    # [修复1.6] CONTEXT 模式下输入为 [CLS] prev [SEP] curr [SEP] next [SEP]，
    # 默认 30 会把三句上下文截成残片（每句约 8 token），削弱 +Context 收益。
    # 提高到 64，让上下文不再被截断。
    parser.add_argument("--internal_max_seq_length", default=64, type=int,
                        help="Maximum sequence length for the INTERNAL dataset. "
                             "Raised from 30 to 64 so CONTEXT mode (prev|curr|next) is not truncated into fragments.")

    parser.add_argument("--step2_ckpt", type=str, default=None,
                        help="Path to cache/load Step 2 internal pretrained model.")

    parser.add_argument("--step3_ckpt", type=str, default=None,
                        help="Path to cache/load the distilled student noise model used by Stage 3 dual-view augmentation.")
    
    parser.add_argument("--save_results_path", type=str, default='outputs',
                        help="The path to save results.")

    parser.add_argument("--external_data_dir", default='data_external', type=str,
                        help="The root input data dir for the EXTERNAL pre-training task.")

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

    parser.add_argument("--save_model_path", default='./save_models/final/', type=str,
                        help="Path to save model checkpoints. Set to None if not save.")
    
    parser.add_argument("--known_cls_ratio", default=0.75, type=float, required=True,
                        help="The ratio of known classes.")

    parser.add_argument('--seed', type=int, default=0,
                        help="Random seed.")

    parser.add_argument("--gpu_ids", default=None, type=str,
                        help="Comma-separated CUDA device IDs, e.g. 0,1,3. Overrides CUDA_VISIBLE_DEVICES if set before CUDA initialization.")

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

    parser.add_argument("--lr_pre", default=5e-5, type=float,
                        help="The learning rate for pre-training.")

    parser.add_argument("--lr_distill", default=1e-3, type=float,
                        help="The learning rate for Stage 2 student (NoiseGenerator) distillation. "
                             "NoiseGenerator is randomly initialized, so it needs a much larger lr than fine-tuning.")

    parser.add_argument("--lr", default=1e-5, type=float,
                        help="The learning rate for training.")
        
    parser.add_argument("--temp", default=0.07, type=float,
                        help="Temperature for contrastive and prototype assignment losses.")

    parser.add_argument("--view_strategy", default="SADA", type=str,
                        help="Dual-view construction strategy for Stage 3. Choose from SADA|rtr|shuffle|none.")

    parser.add_argument("--input_strategy", default="CONTEXT", type=str,
                        help="input_strategy")

    parser.add_argument("--with_speaker", default=1, type=int,
                        help="with_speaker (1 for True, 0 for False)")

    parser.add_argument("--report_pretrain", action="store_true",
                        help="Enable reporting performance right after pretrain")
    
    parser.add_argument("--disable_pretrain", action="store_true",
                                    help="Skip Step 1 (Pre-training)")

    parser.add_argument("--grad_clip", default=1, type=float,
                        help="Value for gradient clipping.")

    # [修复1.6] 默认值由 0.75 改为 0.35（对齐论文噪声比例敏感性分析的最优值）。
    # 0.75 会 mask 掉 75% 的词，摧毁 SADA view1 的语义；0.35 是论文报告的最优设置。
    parser.add_argument("--noise_ratio", "--ratio", "--mask_threshold", dest="noise_ratio", default=0.35, type=float,
                        help="Unified noise ratio used consistently in teacher noise labeling, student noise modeling, "
                             "and Stage 3 whole-word masking. Default lowered from 0.75 to 0.35 to match the paper's optimal setting.")

    parser.add_argument("--alpha", default=1.0, type=float,
                        help="Weight for distillation loss.")

    parser.add_argument("--with_pos", action="store_true",
                        help="Enable POS tagging filter for IG mask.")

    parser.add_argument("--with_abs", action="store_true",
                        help="Use absolute value for IG scores.")

    parser.add_argument("--is_continuous", action="store_true", default=False,
                        help="Force continuous masking (span masking).")

    parser.add_argument("--with_mask", action="store_true",
                        help="Enable masking for visualization/inference.")

    parser.add_argument("--use_transformer_student", action="store_true", default=True,
                    help="Use Transformer encoder in student model instead of MLP")
    
    parser.add_argument("--student_num_heads", default=4, type=int,
                        help="Number of attention heads in student transformer")
    
    parser.add_argument("--student_num_layers", default=2, type=int,
                        help="Number of transformer layers in student model")
    
    parser.add_argument("--confidence_gate_threshold", default=0.2, type=float,
                        help="Confidence threshold for gated teacher-to-student mask distillation.")
    
    parser.add_argument("--loss_cl_weight", default=0.5, type=float,
                        help="Weight for the main contrastive loss (loss_cl) in Stage 3. Fixed throughout training.")

    parser.add_argument("--proto_loss_weight", default=0.5, type=float,
                    help="Weight for labeled prototype contrastive loss in Stage 3.")
    
    parser.add_argument("--proto_momentum", default=0.9, type=float,
                        help="Momentum for known and unknown prototype updates.")
    
    parser.add_argument("--use_proto_init_kmeans", action="store_true", 
                        default=True,
                        help="Initialize unknown-cluster refresh and final KMeans with current prototype vectors when available.")

    parser.add_argument("--refine_start_epoch", default=10, type=int,
                        help="Epoch index at which periodic unknown-cluster refresh begins in Stage 3.")

    parser.add_argument("--refine_every", default=10, type=int,
                        help="Refresh unknown clusters and unknown prototypes every N epochs after refinement starts.")

    # [修复2.1] warmup 期（refine_start 之前）每 N 个 epoch 做一次 KMeans-only 刷新，
    # 让 unknown 原型跟随特征空间漂移，避免原型停在预训练旧空间、
    # 在 refine_start 时于已扭曲的特征上重建 unknown 结构。
    parser.add_argument("--warmup_refresh_every", default=2, type=int,
                        help="During warmup (before refine_start), refresh unknown prototypes via KMeans-only "
                             "every N epochs so they track the drifting feature space. Set large to disable.")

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

    parser.add_argument("--llm_decisions", default="outputs/llm_cluster_decisions.json", type=str,
                        help="Path to a JSON file containing replayable keep/merge/split decisions for unknown clusters.")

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

    parser.add_argument("--llm_only_suspicious", action="store_true",
                        help="Dump only suspicious unknown clusters for offline refinement review.")

    parser.add_argument("--llm_var_thresh", default=0.12, type=float,
                        help="Variance threshold used to mark a cluster as suspicious.")

    # ================== 新增：双分支路由与伪标签权重 ==================
    # [修复1.4] compete_bias 由 0.10 改为 0.0：unknown 门槛(0.20)已比 known(0.40)低一半，
    # 再叠加竞争偏置会造成 known 类未标注样本被系统性推入 unknown 簇。改为公平竞争。
    parser.add_argument("--compete_bias", type=float, default=0.0,
                        help="未知类路由竞争时的偏置补偿。已由 0.10 改为 0.0（公平竞争），"
                             "避免与已偏低的 unknown 门槛叠加造成 known→unknown 误流。")
    parser.add_argument("--known_sim_thresh", type=float, default=0.40, help="已知类相似度门控")
    parser.add_argument("--known_conf_thresh", type=float, default=0.15, help="已知类置信度(Gap)门控")
    parser.add_argument("--unknown_sim_thresh", type=float, default=0.20, help="未知类相似度门控")
    parser.add_argument("--unknown_conf_thresh", type=float, default=0.05, help="未知类置信度(跨空间Gap)门控")
    parser.add_argument("--init_known_filter_strength", type=float, default=0.65,
                        help="unknown KMeans 初始化前，按 hidden-known 先验预算移除最像 known 的样本比例。"
                             "仅影响 unknown 原型初始化池，不删除训练样本；0=关闭。")
    parser.add_argument("--init_min_keep_ratio", type=float, default=0.35,
                        help="unknown KMeans 初始化过滤后的最小保留比例，防止过度过滤误伤 tail unknown。")

    parser.add_argument("--pseudo_weight_known", type=float, default=1.0, help="已知类伪标签Loss权重")
    parser.add_argument("--pseudo_weight_unknown", type=float, default=0.8, help="未知类伪标签Loss权重")
    parser.add_argument("--speaker_mask_prob", type=float, default=0.3, help="对 speaker token（[s]/[t]）执行随机遮蔽的概率")
    parser.add_argument("--warmup_ucl_weight", type=float, default=0.05,
                        help="warmup 期对 unlabeled 样本施加同实例双视图 SimCLR 的权重，"
                             "给 unknown 特征提供最小梯度信号，防止其在 warmup 期漂离特征空间。"
                             "设为 0 等价于禁用（恢复旧行为）。建议范围 0.02~0.10。")
    
    # [修复1.1] 以下两个参数已废弃：反塌缩频率惩罚机制与 Talkmoves 的天然不平衡(44:1)
    # 分布对抗，且 refresh 后簇编号重排会造成惩罚错配，是训练震荡的主要来源之一。
    # 防塌缩职能已移交：门控式去污染(修复1.2) + LLM merge/split 语义级矫正。
    # 参数定义保留仅为兼容历史实验脚本传参，sada_manager 中已不再读取。
    parser.add_argument("--balance_penalty", type=float, default=0.3,
                        help="[DEPRECATED] 反塌缩频率惩罚权重。已停用，保留仅为脚本兼容。")
    parser.add_argument("--margin_scale", type=float, default=2,
                        help="[DEPRECATED] 反塌缩惩罚 margin 缩放。已停用，保留仅为脚本兼容。")
     # ============ 参数化原型 + 长尾自适应（新增） ============
    parser.add_argument("--sup_weight", type=float, default=0.35,
                        help="监督损失权重（SimGCD）；cluster/repr 分支按 (1-sup_weight) 加权")
    parser.add_argument("--memax_weight", type=float, default=2.0,
                        help="边际熵正则权重（SimGCD me_max / ProtoGCD entropy_reg），防类别塌缩")
    parser.add_argument("--proto_sep_weight", type=float, default=0.1,
                        help="原型分离损失权重（ProtoGCD prototype_separation_loss），解决子空间不分离")
    parser.add_argument("--student_temp", type=float, default=0.1,
                        help="自蒸馏 student 温度 / 监督 CE logits 缩放温度（SimGCD）")
    parser.add_argument("--warmup_teacher_temp", type=float, default=0.07,
                        help="自蒸馏 teacher 起始温度（SimGCD）")
    parser.add_argument("--teacher_temp", type=float, default=0.04,
                        help="自蒸馏 teacher 终止温度（SimGCD）")
    parser.add_argument("--warmup_teacher_temp_epochs", type=int, default=10,
                        help="teacher 温度退火 epoch 数（SimGCD）；num_train_epochs 较短时建议设为其 1/3 左右")
    parser.add_argument("--temp_memax", type=float, default=0.1,
                        help="proto_sep 与重加权统计的 softmax 温度（SimGCD/ProtoGCD temp_logits）")
    parser.add_argument("--temp_memax_sharp", type=float, default=0.02,
                        help="me_max 专用 sharper 温度；小于 temp_memax，用于感知 unknown 分配不均衡")
    parser.add_argument("--stage1_epochs", type=int, default=8,
                        help="长尾 stage1：仅建立基础结构，均匀 me_max，不补采不加权")
    parser.add_argument("--stage2_epochs", type=int, default=6,
                        help="长尾 stage2：启动操作A补采（若开），仍用均匀 me_max")
    parser.add_argument("--alpha_reweight", type=float, default=0.4,
                        help="操作B 反频率加权指数 (n_max/n_k)^alpha")
    parser.add_argument("--min_count_ratio", type=float, default=0.5,
                        help="少数原型判定：分配占比 < ratio * median 视为少数")
    parser.add_argument("--target_smooth", type=float, default=0.3,
                        help="自适应 me_max 目标分布与均匀分布的平滑混合系数")
    parser.add_argument("--enable_reweighting", type=int, default=1,
                        help="操作B（损失级反频率加权）：1=开 0=关")
    parser.add_argument("--enable_resampling", type=int, default=0,
                        help="操作A（批级补采样）：1=开 0=关（默认关，开销与操作B有重叠）")
    parser.add_argument("--adaptive_memax_target", type=int, default=1,
                        help="自适应 me_max 目标（长尾）：1=开 0=用均匀先验（退回 SimGCD 行为）")
    parser.add_argument("--visualize_refine", type=int, default=0,
                        help="refine epoch 是否输出 UMAP 可视化：1=开 0=关")
    parser.add_argument("--collapse_diag_epochs", type=int, default=12,
                        help="Stage 3 前 N 个 epoch 输出 hidden-known/true-unknown 吸收诊断；0=关闭")
    return parser
