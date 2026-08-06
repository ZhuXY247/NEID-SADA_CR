import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForMaskedLM

from utils.contrastive import SupConLoss
from models.centroid_head import CentroidHead

"""项目核心模型结构定义。"""

class NoiseRanker(nn.Module):
    """Predict a ratio-independent whole-word noise ranking."""

    def __init__(self, hidden_size, device=None, dropout_prob=0.1,
                 use_transformer=True, num_heads=4, num_layers=2,
                 with_speaker=False) -> None:
        """初始化词级噪声生成网络。"""
        super().__init__()
        self.device = device
        self.hidden_size = hidden_size
        self.use_transformer = use_transformer
        self.with_speaker = bool(with_speaker)
        if use_transformer and int(hidden_size) % int(num_heads) != 0:
            raise ValueError("NoiseRanker hidden_size must be divisible by num_heads.")

        # 输入投影层：对教师隐藏状态做自适应变换，初始化为恒等变换。
        # 让学生可以从教师的表示空间中学习对噪声检测任务有利的特征方向，
        # 而不是被动接受固定的教师表示。
        self.input_proj = nn.Linear(hidden_size, hidden_size)
        if self.with_speaker:
            # FiLM changes token features rather than adding one scalar to all
            # word logits (which could never change their within-sample order).
            self.speaker_embedding = nn.Embedding(
                3, hidden_size, padding_idx=0
            )
            self.speaker_film = nn.Linear(hidden_size, hidden_size * 2)

        if use_transformer:
            # 使用 TransformerEncoder 保留序列建模能力。
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=hidden_size,
                nhead=num_heads,
                dim_feedforward=hidden_size * 2,
                dropout=dropout_prob,
                batch_first=True  # 保持 (batch, seq, feat) 维度顺序。
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, 
                                                  num_layers=num_layers,
                                                  enable_nested_tensor=False)
            self.output_proj = nn.Linear(hidden_size, 1)
        else:
            # 用于消融实验的简单 MLP 分支。
            self.net = nn.Sequential(
                nn.Linear(hidden_size, hidden_size // 2),
                nn.ReLU(),
                nn.Linear(hidden_size // 2, 1)
            )
        self.reset_parameters()


    def reset_parameters(self):
        """
        初始化策略：
        - input_proj：恒等初始化，保证训练初期行为与无投影层完全一致，
          随训练进行逐渐学习对噪声检测有利的特征变换。
        - output_proj / MLP：Xavier 初始化。
        """
        # 恒等初始化：weight=I，bias=0，不破坏教师隐藏状态的原始信号
        nn.init.eye_(self.input_proj.weight)
        nn.init.zeros_(self.input_proj.bias)
        if self.with_speaker:
            nn.init.zeros_(self.speaker_film.weight)
            nn.init.zeros_(self.speaker_film.bias)

        if self.use_transformer:
            nn.init.xavier_normal_(self.output_proj.weight)
            nn.init.constant_(self.output_proj.bias, 0.0)
        else:
            for m in self.net:
                if isinstance(m, nn.Linear):
                    nn.init.xavier_normal_(m.weight)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0.0)

    def aggregate_word_scores(self, token_scores, word_spans):
        """Average token logits into one whole-word score table."""
        batch_size = token_scores.size(0)
        max_words = max((len(spans) for spans in word_spans), default=0)
        if max_words == 0:
            max_words = 1

        word_scores = torch.zeros(
            batch_size, max_words, device=token_scores.device
        )
        word_valid_mask = torch.zeros_like(word_scores)
        for batch_idx, spans in enumerate(word_spans):
            for word_idx, span in enumerate(spans):
                if not span:
                    continue
                span_indices = torch.tensor(
                    span, device=token_scores.device, dtype=torch.long
                )
                word_scores[batch_idx, word_idx] = token_scores[
                    batch_idx, span_indices
                ].mean()
                word_valid_mask[batch_idx, word_idx] = 1.0
        return word_scores.unsqueeze(-1), word_valid_mask.unsqueeze(-1)

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        special_tokens_mask=None,
        word_spans=None,
        speaker_ids=None,
    ):
        """Return a ratio-independent whole-word noise ranking."""
        if attention_mask is None:
            raise ValueError("NoiseRanker requires attention_mask.")
        if word_spans is None:
            raise ValueError("NoiseRanker requires word_spans.")

        projected = self.input_proj(hidden_states)
        if self.with_speaker:
            if speaker_ids is None:
                raise ValueError(
                    "WITH_SPEAKER=1 requires speaker_ids in NoiseRanker."
                )
            speaker_ids = speaker_ids.to(
                device=hidden_states.device, dtype=torch.long
            ).reshape(-1)
            if speaker_ids.size(0) != hidden_states.size(0):
                raise ValueError(
                    "speaker_ids batch size must match hidden_states."
                )
            role = self.speaker_embedding(speaker_ids.clamp(0, 2))
            gamma, beta = self.speaker_film(role).chunk(2, dim=-1)
            projected = (
                projected * (1.0 + torch.tanh(gamma).unsqueeze(1))
                + beta.unsqueeze(1)
            )

        if self.use_transformer:
            if special_tokens_mask is not None:
                key_padding_mask = (attention_mask <= 0) | (special_tokens_mask > 0)
            else:
                key_padding_mask = attention_mask <= 0
            # Empty IG rows can contain only structural tokens.  Leave one
            # attended key visible for Transformer mechanics; word_spans stays
            # empty, so the row still contributes no ranking supervision.
            all_keys_masked = key_padding_mask.all(dim=1)
            if all_keys_masked.any():
                key_padding_mask = key_padding_mask.clone()
                rows = torch.nonzero(
                    all_keys_masked, as_tuple=False
                ).squeeze(1)
                fallback = attention_mask[rows].gt(0).long().argmax(dim=1)
                key_padding_mask[rows, fallback] = False
            encoded = self.encoder(projected, src_key_padding_mask=key_padding_mask)
            logits = self.output_proj(encoded)
        else:
            logits = self.net(projected)

        token_logits = logits.squeeze(-1) if logits.dim() == 3 else logits
        return self.aggregate_word_scores(token_logits, word_spans)

    def save_model(self, save_path):
        """保存当前噪声生成器参数。"""
        torch.save(self.state_dict(), save_path)

    def load_model(self, save_path):
        """从文件加载噪声生成器参数。"""
        state_dict = torch.load(save_path, map_location=self.device)
        self.load_state_dict(state_dict, strict=False)

class BertForModel(nn.Module):
    """用于预训练阶段的 BERT 分类模型。"""

    def __init__(self, model_name, num_labels, device=None, loss_weights=None):
        """初始化预训练阶段使用的分类模型。"""
        super(BertForModel, self).__init__()
        self.num_labels = num_labels
        self.model_name = model_name
        self.device = device
        self.loss_weights = loss_weights
        self.backbone = AutoModelForMaskedLM.from_pretrained(self.model_name)
        hidden_size = self.backbone.config.hidden_size
        self.classifier = nn.Linear(hidden_size, self.num_labels)

        self.dropout = nn.Dropout(0.1)
        self.backbone.to(self.device)
        self.classifier.to(self.device)

    def forward(
        self,
        X,
        output_hidden_states=False,
        output_attentions=False,
        mlm_inputs=None,
        mlm_labels=None,
    ):
        """在一次 DDP forward 中计算分类输出及可选 MLM 损失。"""
        if (mlm_inputs is None) != (mlm_labels is None):
            raise ValueError("mlm_inputs and mlm_labels must be provided together.")

        outputs = self.backbone(
            **X,
            output_hidden_states=True,
            output_attentions=output_attentions,
        )
        # 提取最后一层的 [CLS] 表示作为分类输入。
        CLSEmbedding = outputs.hidden_states[-1][:, 0]
        CLSEmbedding = self.dropout(CLSEmbedding)
        logits = self.classifier(CLSEmbedding)
        output_dir = {"logits": logits}
        if output_hidden_states:
            output_dir["hidden_states"] = outputs.hidden_states[-1][:, 0]
        if output_attentions:
            output_dir["attentions"] = outputs.attentions
        if mlm_inputs is not None:
            output_dir["mlm_loss"] = self.backbone(
                **mlm_inputs,
                labels=mlm_labels,
            ).loss
        return output_dir

    def loss_ce(self, logits, Y):
        """计算分类交叉熵损失。"""
        if self.loss_weights is not None:
            loss = nn.CrossEntropyLoss(weight=self.loss_weights)
        else:
            loss = nn.CrossEntropyLoss()
        output = loss(logits, Y)
        return output

    def save_backbone(self, save_path):
        """保存骨干模型参数。"""
        self.backbone.save_pretrained(save_path)
    
    def save_model(self, save_path):
        """保存完整模型参数。"""
        torch.save(self.state_dict(), save_path)

    def load_model(self, save_path):
        """加载完整模型参数。"""
        state_dict = torch.load(save_path, map_location=self.device)
        self.load_state_dict(state_dict, strict=False)


class CurrentContextPooler(nn.Module):
    """Learn current/context residuals while preserving the pretrained CLS path."""

    def __init__(self, hidden_size, use_role_embedding=False):
        super().__init__()
        self.current_adapter = nn.Linear(hidden_size, hidden_size)
        self.context_adapter = nn.Linear(hidden_size, hidden_size)
        self.gate = nn.Linear(hidden_size * 2, hidden_size)
        self.use_role_embedding = bool(use_role_embedding)
        self.role_embedding = nn.Embedding(3, hidden_size)
        nn.init.zeros_(self.current_adapter.weight)
        nn.init.zeros_(self.current_adapter.bias)
        nn.init.zeros_(self.context_adapter.weight)
        nn.init.zeros_(self.context_adapter.bias)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.0)
        nn.init.zeros_(self.role_embedding.weight)

    @staticmethod
    def _masked_mean(sequence, mask, fallback):
        weights = mask.to(sequence.dtype).unsqueeze(-1)
        counts = weights.sum(dim=1).clamp_min(1.0)
        pooled = (sequence * weights).sum(dim=1) / counts
        has_tokens = mask.any(dim=1, keepdim=True)
        return torch.where(has_tokens, pooled, fallback)

    def forward(
        self,
        sequence,
        attention_mask,
        token_type_ids,
        special_tokens_mask=None,
        speaker_ids=None,
    ):
        cls = sequence[:, 0]
        valid = attention_mask.to(dtype=torch.bool)
        if special_tokens_mask is not None:
            valid = valid & ~special_tokens_mask.to(dtype=torch.bool)
        current_mask = valid & token_type_ids.eq(1)
        context_mask = valid & token_type_ids.eq(0)
        no_explicit_current = ~current_mask.any(dim=1)
        if no_explicit_current.any():
            current_mask = current_mask.clone()
            context_mask = context_mask.clone()
            current_mask[no_explicit_current] = valid[no_explicit_current]
            context_mask[no_explicit_current] = False
        current = self._masked_mean(sequence, current_mask, cls)
        context = self._masked_mean(sequence, context_mask, cls)
        gate = torch.sigmoid(self.gate(torch.cat([current, context], dim=1)))
        pooled = (
            cls
            + self.current_adapter(current - cls)
            + gate * self.context_adapter(context - cls)
        )
        if self.use_role_embedding and speaker_ids is not None:
            pooled = pooled + self.role_embedding(
                speaker_ids.long().clamp(0, 2)
            )
        return pooled


class CLBert(nn.Module):
    """用于对比学习阶段的 BERT 编码模型。"""

    def __init__(
        self,
        model_name,
        device,
        feat_dim=128,
        num_labels=2,
        n_known=0,
        classifier_num_labels=None,
        context_fusion_enabled=False,
        with_speaker=False,
        cluster_feature_mode="projection",
        enable_centroids=True,
    ):
        """初始化对比学习阶段的编码模型。"""
        super(CLBert, self).__init__()
        self.model_name = model_name
        self.device = device
        self.backbone = AutoModelForMaskedLM.from_pretrained(self.model_name)
        # CLBert 只使用 base encoder 表示；冻结并跳过不参与 Stage 3 的 MLM 输出头。
        self.backbone.requires_grad_(False)
        self.backbone.base_model.requires_grad_(True)
        hidden_size = self.backbone.config.hidden_size
        self.context_fusion_enabled = bool(context_fusion_enabled)
        self.cluster_feature_mode = str(cluster_feature_mode).lower()
        if self.cluster_feature_mode not in {"projection", "cls"}:
            raise ValueError("cluster_feature_mode must be 'projection' or 'cls'.")
        self.context_pooler = CurrentContextPooler(
            hidden_size,
            use_role_embedding=with_speaker,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_size, feat_dim)
        )
        # ``num_labels`` belongs exclusively to the discovery centroid table.
        # The parametric classifier is a known-class semantic anchor used by
        # representation preparation and attribution; it never assigns
        # discovery clusters.  Keeping both cardinalities explicit prevents a
        # random unknown-class classifier from leaking into SADA attribution.
        self.num_labels = int(num_labels)
        self.n_known = int(n_known)
        if not 0 <= self.n_known <= self.num_labels:
            raise ValueError("n_known must be within the discovery centroid table.")
        self.classifier_num_labels = int(
            self.num_labels
            if classifier_num_labels is None
            else classifier_num_labels
        )
        if self.classifier_num_labels <= 0:
            raise ValueError("classifier_num_labels must be positive.")
        self.classifier = nn.Linear(
            hidden_size, self.classifier_num_labels
        ).to(self.device)
        # Only the discovery model owns cluster capacity.  Step 1.5 disables
        # this component entirely; a random unused centroid table must not be
        # serialized as part of the shared representation teacher.
        self.enable_centroids = bool(enable_centroids)
        centroid_dim = hidden_size if self.cluster_feature_mode == "cls" else feat_dim
        self.centroid_head = (
            CentroidHead(centroid_dim, num_labels, n_known=self.n_known)
            if self.enable_centroids
            else None
        )
        self.backbone.to(self.device)
        self.head.to(device)

    def forward(
        self,
        X,
        output_hidden_states=False,
        output_attentions=False,
        forward_mode="discovery",
    ):
        """Encode once and expose only the outputs owned by the active phase.

        ``representation`` returns geometry only, ``known`` additionally
        returns the known-class semantic logits, and ``discovery`` also reads
        the single centroid table.  This keeps pre-centroid stages from
        touching random discovery state.
        """

        forward_mode = str(forward_mode).lower()
        if forward_mode not in {"representation", "known", "discovery"}:
            raise ValueError(
                "forward_mode must be 'representation', 'known', or 'discovery'."
            )

        X = dict(X)
        special_tokens_mask = X.pop("special_tokens_mask", None)
        speaker_ids = X.pop("speaker_ids", None)

        # 显式构造 position_ids，避免多视图训练共享 backbone 内部 buffer 引用。
        seq_len = X["input_ids"].shape[1]
        position_ids = torch.arange(seq_len, dtype=torch.long, device=X["input_ids"].device).unsqueeze(0)
        X["position_ids"] = position_ids

        outputs = self.backbone.base_model(
            **X,
            output_hidden_states=True,
            output_attentions=output_attentions,
        )
        sequence = outputs.hidden_states[-1]
        cls_embed = sequence[:, 0]
        if self.context_fusion_enabled and "token_type_ids" in X:
            cls_embed = self.context_pooler(
                sequence,
                X["attention_mask"],
                X["token_type_ids"],
                special_tokens_mask=special_tokens_mask,
                speaker_ids=speaker_ids,
            )
        elif self.context_pooler.use_role_embedding and speaker_ids is not None:
            # Role semantics is an independent ablation and must not silently
            # disappear when context fusion is disabled.
            cls_embed = cls_embed + self.context_pooler.role_embedding(
                speaker_ids.long().clamp(0, 2)
            )
        projected_features = F.normalize(self.head(cls_embed), dim=1)
        features = (
            F.normalize(cls_embed, dim=1)
            if self.cluster_feature_mode == "cls"
            else projected_features
        )

        output_dir = {
            "features": features,
            "projected_features": projected_features,
        }

        if output_hidden_states:
            output_dir["hidden_states"] = cls_embed
        if output_attentions:
            output_dir["attentions"] = outputs.attentions

        if forward_mode == "representation":
            return output_dir

        output_dir["logits"] = self.classifier(cls_embed)

        if forward_mode == "known":
            return output_dir

        if self.centroid_head is None:
            raise RuntimeError(
                "This representation model does not own discovery centroids."
            )
        centroid_logits, centroids = self.centroid_head(features)
        output_dir["centroid_logits"] = centroid_logits
        output_dir["centroids"] = centroids
        return output_dir

    def loss_cl(self, embds, label=None, mask=None, temperature=0.07, base_temperature=None):
        """计算对比学习损失。"""
        # base_temperature 默认与 temperature 保持一致，确保缩放系数恒为 1.0；
        # 若显式传入则尊重调用方意图。
        if base_temperature is None:
            base_temperature = temperature
        loss = SupConLoss(temperature=temperature, base_temperature=base_temperature)
        output = loss(embds, labels=label, mask=mask)
        return output

    def save_backbone(self, save_path):
        """保存编码骨干参数。"""
        self.backbone.save_pretrained(save_path)

    def save_model(self, save_path):
        """保存完整对比学习模型参数。"""
        torch.save(self.state_dict(), save_path)

    def load_model(self, save_path):
        """加载完整对比学习模型参数。"""
        state_dict = torch.load(save_path, map_location=self.device)
        self.load_state_dict(state_dict, strict=False)

    @classmethod
    def load_inference_bundle(cls, bundle_dir, device=None):
        """Restore the exact projection and centroid classifier saved by Stage 3."""
        import os

        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        components = torch.load(
            os.path.join(bundle_dir, "stage3_components.pt"),
            map_location=device,
        )
        model = cls(
            os.path.join(bundle_dir, "backbone"),
            device=device,
            feat_dim=int(
                components.get("projection_feat_dim", components["feat_dim"])
            ),
            num_labels=int(components["num_labels"]),
            n_known=int(components.get("n_known", 0)),
            classifier_num_labels=int(
                components.get(
                    "classifier_num_labels", components["num_labels"]
                )
            ),
            context_fusion_enabled=bool(
                components.get("context_fusion_enabled", False)
            ),
            with_speaker=bool(components.get("with_speaker", False)),
            cluster_feature_mode=str(
                components.get("cluster_feature_mode", "projection")
            ),
        )
        model.head.load_state_dict(components["projection_head"], strict=True)
        model.context_pooler.load_state_dict(
            components["context_pooler"], strict=True
        )
        model.classifier.load_state_dict(components["classifier"], strict=True)
        model.centroid_head.set_centroids(components["centroids"])
        if "unknown_group_ids" in components:
            model.centroid_head.set_unknown_group_ids(
                components["unknown_group_ids"]
            )
        return model.to(device)
