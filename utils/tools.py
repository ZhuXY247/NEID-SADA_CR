import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    adjusted_rand_score,
    balanced_accuracy_score,
    f1_score,
    normalized_mutual_info_score,
    recall_score,
)
from scipy.optimize import linear_sum_assignment
from transformers.modeling_outputs import SequenceClassifierOutput

def set_seed(seed: int) -> None:
    """设置项目全量随机种子，覆盖 Python / NumPy / PyTorch / CUDA。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def hungray_aligment(y_true, y_pred):
    """使用匈牙利算法对齐聚类标签。"""
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D))
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1

    ind = np.transpose(np.asarray(linear_sum_assignment(w.max() - w)))
    return ind, w

def clustering_accuracy_score(y_true, y_pred):
    """计算聚类结果的对齐准确率。"""
    ind, w = hungray_aligment(y_true, y_pred)
    acc = sum([w[i, j] for i, j in ind]) / y_pred.size
    return acc

def clustering_score(y_true, y_pred):
    """汇总常用聚类评估指标。"""
    return {'ACC': round(clustering_accuracy_score(y_true, y_pred)*100, 2),
            'ARI': round(adjusted_rand_score(y_true, y_pred)*100, 2),
            'NMI': round(normalized_mutual_info_score(y_true, y_pred)*100, 2)}


def detailed_clustering_score(y_true, y_pred, known_class_ids=None):
    """Report long-tail metrics using one global Hungarian mapping."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    results = clustering_score(y_true, y_pred)
    alignment, _ = hungray_aligment(y_true, y_pred)
    mapping = {int(pred): int(true) for pred, true in alignment}
    mapped = np.asarray([mapping.get(int(pred), -1) for pred in y_pred])
    class_ids, counts = np.unique(y_true, return_counts=True)

    results.update(
        {
            # Evaluate only real intents. Unmatched/extra discovered groups are
            # already false negatives for their source samples; treating the
            # sentinel mapped id as another ground-truth class would penalize
            # long-tail macro F1 a second time.
            "Macro_F1": round(f1_score(y_true, mapped, labels=class_ids, average="macro", zero_division=0) * 100, 2),
            "Balanced_ACC": round(balanced_accuracy_score(y_true, mapped) * 100, 2),
            "Macro_Recall": round(recall_score(y_true, mapped, labels=class_ids, average="macro", zero_division=0) * 100, 2),
        }
    )
    known = set(int(value) for value in (known_class_ids or []))
    for name, mask in (
        ("Known", np.asarray([label in known for label in y_true])),
        ("Novel", np.asarray([label not in known for label in y_true])),
    ):
        if mask.any():
            subset_labels = np.unique(y_true[mask])
            results[f"{name}_ACC"] = round(float((mapped[mask] == y_true[mask]).mean()) * 100, 2)
            results[f"{name}_Macro_Recall"] = round(
                recall_score(
                    y_true[mask],
                    mapped[mask],
                    labels=subset_labels,
                    average="macro",
                    zero_division=0,
                )
                * 100,
                2,
            )

    order = class_ids[np.argsort(counts)]
    groups = np.array_split(order, 3)
    for name, classes in zip(("Tail", "Mid", "Head"), groups):
        mask = np.isin(y_true, classes)
        if mask.any():
            results[f"{name}_Macro_Recall"] = round(
                recall_score(
                    y_true[mask],
                    mapped[mask],
                    labels=classes,
                    average="macro",
                    zero_division=0,
                )
                * 100,
                2,
            )
    per_class = {
        int(label): round(
            float((mapped[y_true == label] == label).mean()) * 100, 2
        )
        for label in class_ids.tolist()
    }
    return results, per_class, mapped


def constrained_clustering_score(
    y_true,
    y_pred,
    known_class_ids,
    known_prediction_ids,
):
    """Evaluate generalized discovery without remapping supervised known rows.

    ``known_prediction_ids`` are the model's singleton known-prototype ids and
    are fixed, in order, to ``known_class_ids``.  Hungarian alignment is then
    applied only between unknown prediction groups and real novel labels.
    This keeps the historical global-Hungarian metrics intact while exposing
    whether unknown groups are stealing known labels (or vice versa).
    """
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    known_class_ids = [int(value) for value in known_class_ids]
    known_prediction_ids = [int(value) for value in known_prediction_ids]
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("y_true and y_pred must be aligned non-empty vectors.")
    if len(known_class_ids) != len(known_prediction_ids):
        raise ValueError(
            "known class ids and known prediction ids must have equal length."
        )
    if len(set(known_class_ids)) != len(known_class_ids):
        raise ValueError("known_class_ids must be unique.")
    if len(set(known_prediction_ids)) != len(known_prediction_ids):
        raise ValueError("known_prediction_ids must be unique.")

    true_class_ids = np.unique(y_true)
    known_true_set = set(known_class_ids)
    novel_class_ids = np.asarray(
        [value for value in true_class_ids.tolist() if int(value) not in known_true_set],
        dtype=np.int64,
    )
    known_prediction_set = set(known_prediction_ids)
    active_unknown_predictions = np.asarray(
        sorted(
            int(value)
            for value in np.unique(y_pred).tolist()
            if int(value) not in known_prediction_set
        ),
        dtype=np.int64,
    )

    fixed_known_mapping = {
        int(prediction): int(label)
        for prediction, label in zip(known_prediction_ids, known_class_ids)
    }
    novel_mapping = {}
    novel_support = np.zeros(
        (active_unknown_predictions.size, novel_class_ids.size), dtype=np.int64
    )
    if active_unknown_predictions.size and novel_class_ids.size:
        prediction_to_row = {
            int(value): index
            for index, value in enumerate(active_unknown_predictions.tolist())
        }
        label_to_column = {
            int(value): index
            for index, value in enumerate(novel_class_ids.tolist())
        }
        novel_mask = np.isin(y_true, novel_class_ids)
        for prediction, label in zip(y_pred[novel_mask], y_true[novel_mask]):
            row = prediction_to_row.get(int(prediction))
            column = label_to_column.get(int(label))
            if row is not None and column is not None:
                novel_support[row, column] += 1
        supported_rows = np.flatnonzero(novel_support.sum(axis=1) > 0)
        if supported_rows.size:
            supported = novel_support[supported_rows]
            row_indices, column_indices = linear_sum_assignment(
                supported.max() - supported
            )
            for local_row, column in zip(row_indices, column_indices):
                row = int(supported_rows[local_row])
                if novel_support[row, column] <= 0:
                    continue
                novel_mapping[int(active_unknown_predictions[row])] = int(
                    novel_class_ids[column]
                )

    constrained_mapping = dict(fixed_known_mapping)
    constrained_mapping.update(novel_mapping)
    constrained_mapped = np.asarray(
        [constrained_mapping.get(int(value), -1) for value in y_pred],
        dtype=np.int64,
    )

    def subset_metrics(mask, prefix, mapped):
        if not bool(mask.any()):
            return {}
        labels = np.unique(y_true[mask])
        macro_recall = recall_score(
            y_true[mask],
            mapped[mask],
            labels=labels,
            average="macro",
            zero_division=0,
        )
        return {
            f"{prefix}_ACC": round(
                float((mapped[mask] == y_true[mask]).mean()) * 100, 2
            ),
            f"{prefix}_Macro_Recall": round(float(macro_recall) * 100, 2),
        }

    known_mask = np.isin(y_true, known_class_ids)
    novel_mask = ~known_mask
    macro_recall = recall_score(
        y_true,
        constrained_mapped,
        labels=true_class_ids,
        average="macro",
        zero_division=0,
    )
    results = {
        "Constrained_ACC": round(
            float((constrained_mapped == y_true).mean()) * 100, 2
        ),
        "Constrained_Macro_F1": round(
            f1_score(
                y_true,
                constrained_mapped,
                labels=true_class_ids,
                average="macro",
                zero_division=0,
            )
            * 100,
            2,
        ),
        "Constrained_Balanced_ACC": round(float(macro_recall) * 100, 2),
        "Constrained_Macro_Recall": round(float(macro_recall) * 100, 2),
    }
    results.update(subset_metrics(known_mask, "Constrained_Known", constrained_mapped))
    results.update(subset_metrics(novel_mask, "Constrained_Novel", constrained_mapped))

    # Many-to-one mapping deliberately does not penalize fragmentation.  It is
    # diagnostic only and is reported next to the one-to-one constrained score.
    many_to_one_mapping = dict(fixed_known_mapping)
    groups_per_novel_class = {int(label): 0 for label in novel_class_ids.tolist()}
    for row, prediction in enumerate(active_unknown_predictions.tolist()):
        if novel_support.shape[1] == 0 or novel_support[row].sum() <= 0:
            continue
        label = int(novel_class_ids[int(novel_support[row].argmax())])
        many_to_one_mapping[int(prediction)] = label
        groups_per_novel_class[label] += 1
    many_to_one_mapped = np.asarray(
        [many_to_one_mapping.get(int(value), -1) for value in y_pred],
        dtype=np.int64,
    )
    many_to_one_metrics = subset_metrics(
        novel_mask, "Novel_ManyToOne", many_to_one_mapped
    )
    results.update(many_to_one_metrics)

    group_counts = np.asarray(list(groups_per_novel_class.values()), dtype=np.float64)
    active_unknown_count = int(active_unknown_predictions.size)
    supported_unknown_count = int((novel_support.sum(axis=1) > 0).sum())
    unmatched_unknown_count = active_unknown_count - len(novel_mapping)
    covered_novel_count = int((novel_support.sum(axis=0) > 0).sum())
    group_novel_purities = []
    unknown_group_details = []
    unknown_branch_total = 0
    known_in_unknown_branch = 0
    for row, prediction in enumerate(active_unknown_predictions.tolist()):
        group_mask = y_pred == int(prediction)
        group_total = int(group_mask.sum())
        group_known = int((group_mask & known_mask).sum())
        group_novel = int(novel_support[row].sum())
        dominant_count = int(novel_support[row].max()) if group_novel else 0
        dominant_column = int(novel_support[row].argmax()) if group_novel else -1
        dominant_label = (
            int(novel_class_ids[dominant_column]) if dominant_column >= 0 else None
        )
        novel_purity = dominant_count / max(group_novel, 1)
        if group_novel:
            group_novel_purities.append(novel_purity)
        unknown_branch_total += group_total
        known_in_unknown_branch += group_known
        unknown_group_details.append(
            {
                "prediction_id": int(prediction),
                "hard_count": group_total,
                "hard_share": round(group_total / y_true.size, 6),
                "known_true_count": group_known,
                "novel_true_count": group_novel,
                "known_contamination": round(
                    group_known / max(group_total, 1), 6
                ),
                "dominant_novel_label": dominant_label,
                "dominant_novel_count": dominant_count,
                "novel_purity": round(novel_purity, 6),
                "novel_label_counts": {
                    int(label): int(novel_support[row, column])
                    for column, label in enumerate(novel_class_ids.tolist())
                    if novel_support[row, column] > 0
                },
                "hungarian_label": novel_mapping.get(int(prediction)),
                "many_to_one_label": many_to_one_mapping.get(int(prediction)),
            }
        )
    results.update(
        {
            "Active_Unknown_Group_Count": active_unknown_count,
            "Unknown_Groups_With_Novel_Support": supported_unknown_count,
            "Novel_Groups_Per_Class_Mean": round(
                float(group_counts.mean()) if group_counts.size else 0.0, 4
            ),
            "Novel_Groups_Per_Class_Max": int(
                group_counts.max() if group_counts.size else 0
            ),
            "Unmatched_Unknown_Group_Fraction": round(
                unmatched_unknown_count / max(active_unknown_count, 1), 6
            ),
            "Novel_Class_Unknown_Group_Coverage": round(
                covered_novel_count / max(novel_class_ids.size, 1), 6
            ),
            "Novel_Fragmentation_Excess_Groups": max(
                supported_unknown_count - covered_novel_count, 0
            ),
            "Unknown_Group_Novel_Purity_Macro": round(
                float(np.mean(group_novel_purities))
                if group_novel_purities
                else 0.0,
                6,
            ),
            "Unknown_Group_Novel_Purity_Weighted": round(
                float(novel_support.max(axis=1).sum())
                / max(float(novel_support.sum()), 1.0)
                if novel_support.shape[1]
                else 0.0,
                6,
            ),
            "Unknown_Branch_Known_Contamination": round(
                known_in_unknown_branch / max(unknown_branch_total, 1), 6
            ),
            "Known_To_Unknown_Rate": round(
                float(
                    np.mean(
                        ~np.isin(y_pred[known_mask], known_prediction_ids)
                    )
                )
                if bool(known_mask.any())
                else 0.0,
                6,
            ),
            "Novel_To_Known_Rate": round(
                float(
                    np.mean(np.isin(y_pred[novel_mask], known_prediction_ids))
                )
                if bool(novel_mask.any())
                else 0.0,
                6,
            ),
        }
    )
    per_class = {
        int(label): round(
            float((constrained_mapped[y_true == label] == label).mean()) * 100, 2
        )
        for label in true_class_ids.tolist()
    }
    diagnostics = {
        "fixed_known_mapping": fixed_known_mapping,
        "novel_hungarian_mapping": novel_mapping,
        "novel_many_to_one_mapping": {
            prediction: label
            for prediction, label in many_to_one_mapping.items()
            if prediction not in fixed_known_mapping
        },
        "groups_per_novel_class": groups_per_novel_class,
        "active_unknown_prediction_ids": active_unknown_predictions.tolist(),
        "unmatched_unknown_prediction_ids": sorted(
            set(active_unknown_predictions.tolist()) - set(novel_mapping)
        ),
        "unknown_group_details": unknown_group_details,
    }
    return results, per_class, constrained_mapped, diagnostics


def open_set_branch_diagnostics(
    y_true,
    y_pred,
    group_probabilities,
    known_class_ids,
    known_prediction_ids,
):
    """Report hard/soft known--unknown behavior without affecting control."""
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    probabilities = np.asarray(group_probabilities, dtype=np.float64)
    known_class_ids = [int(value) for value in known_class_ids]
    known_prediction_ids = [int(value) for value in known_prediction_ids]
    if probabilities.ndim != 2 or probabilities.shape[0] != y_true.size:
        raise ValueError("group_probabilities must align with evaluation rows.")
    if y_pred.shape != y_true.shape:
        raise ValueError("y_true and y_pred must be aligned.")
    if not np.isfinite(probabilities).all() or np.any(probabilities < 0):
        raise ValueError("group probabilities must be finite and non-negative.")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("Every group probability row must sum to one.")
    if any(value < 0 or value >= probabilities.shape[1] for value in known_prediction_ids):
        raise ValueError("A known prediction id is outside the group table.")

    known_true = np.isin(y_true, known_class_ids)
    novel_true = ~known_true
    predicted_known = np.isin(y_pred, known_prediction_ids)
    known_soft_mass = probabilities[:, known_prediction_ids].sum(axis=1)
    unknown_soft_mass = 1.0 - known_soft_mass
    hard_unknown_fraction = float((~predicted_known).mean())
    soft_unknown_fraction = float(unknown_soft_mass.mean())
    return {
        "Hard_Unknown_Fraction": round(hard_unknown_fraction, 6),
        "Soft_Unknown_Fraction": round(soft_unknown_fraction, 6),
        "Hard_Soft_Unknown_Gap": round(
            soft_unknown_fraction - hard_unknown_fraction, 6
        ),
        "Known_To_Known_Rate": round(
            float(predicted_known[known_true].mean()) if bool(known_true.any()) else 0.0,
            6,
        ),
        "Novel_To_Known_Rate": round(
            float(predicted_known[novel_true].mean()) if bool(novel_true.any()) else 0.0,
            6,
        ),
        "Novel_To_Unknown_Rate": round(
            float((~predicted_known[novel_true]).mean())
            if bool(novel_true.any())
            else 0.0,
            6,
        ),
        "Known_Soft_Unknown_Mass": round(
            float(unknown_soft_mass[known_true].mean())
            if bool(known_true.any())
            else 0.0,
            6,
        ),
        "Novel_Soft_Unknown_Mass": round(
            float(unknown_soft_mass[novel_true].mean())
            if bool(novel_true.any())
            else 0.0,
            6,
        ),
    }


def unmerged_centroid_redundancy_diagnostics(
    centroids,
    unknown_group_ids,
    n_known,
    similarity_threshold=0.97,
):
    """Count near-duplicate unknown rows that remain in different groups."""
    centroids = torch.as_tensor(centroids, dtype=torch.float32).detach().cpu()
    group_ids = torch.as_tensor(unknown_group_ids, dtype=torch.long).detach().cpu()
    n_known = int(n_known)
    threshold = float(similarity_threshold)
    if centroids.ndim != 2 or not 0 <= n_known < centroids.size(0):
        raise ValueError("centroids must leave at least one unknown row.")
    if group_ids.shape != (centroids.size(0) - n_known,):
        raise ValueError("unknown_group_ids must align with unknown centroid rows.")
    if not -1.0 <= threshold <= 1.0:
        raise ValueError("similarity_threshold must be in [-1, 1].")
    unknown = F.normalize(centroids[n_known:], dim=1)
    if unknown.size(0) <= 1:
        return {
            "Unmerged_Redundant_Pairs": 0,
            "Unmerged_Redundant_Pair_Fraction": 0.0,
            "Max_Cross_Group_Cosine": 0.0,
            "Redundancy_Cosine_Threshold": threshold,
        }
    cosine = unknown @ unknown.T
    upper = torch.triu(
        torch.ones(unknown.size(0), unknown.size(0), dtype=torch.bool), diagonal=1
    )
    cross_group = group_ids[:, None] != group_ids[None, :]
    candidates = upper & cross_group
    candidate_count = int(candidates.sum().item())
    redundant = candidates & cosine.ge(threshold)
    return {
        "Unmerged_Redundant_Pairs": int(redundant.sum().item()),
        "Unmerged_Redundant_Pair_Fraction": round(
            float(redundant.sum().item()) / max(candidate_count, 1), 6
        ),
        "Max_Cross_Group_Cosine": round(
            float(cosine[candidates].max().item()) if candidate_count else 0.0,
            6,
        ),
        "Redundancy_Cosine_Threshold": threshold,
    }


class TeacherWrapper(nn.Module):
    def __init__(self, cl_bert_model):
        """将项目模型包装为解释器兼容接口。"""
        super().__init__()
        self.model = cl_bert_model
        self._special_tokens_mask = None
        self._speaker_ids = None
        backbone = cl_bert_model.backbone

        prefix = getattr(backbone, "base_model_prefix", "bert")
        self.base_model_prefix = prefix

        if hasattr(backbone, prefix):
            setattr(self, prefix, getattr(backbone, prefix))
        else:
            setattr(self, prefix, backbone)

    @property
    def device(self):
        """返回底层模型所在设备。"""
        return self.model.device

    @property
    def config(self):
        """返回补齐标签映射后的模型配置。"""
        cfg = self.model.backbone.config
        label_count = int(
            getattr(self.model, "classifier_num_labels", self.model.num_labels)
        )
        cfg.id2label = {i: f"LABEL_{i}" for i in range(label_count)}
        cfg.label2id = {v: k for k, v in cfg.id2label.items()}
        return cfg

    def set_auxiliary_inputs(self, special_tokens_mask, speaker_ids=None):
        """Bind the exact non-token inputs for one IG example.

        Captum expands one example into multiple integration-step rows.  The
        wrapper repeats these fixed inputs to the active IG batch so attribution
        uses the same context pooling and optional speaker role as the teacher
        forward that selected the rival class.
        """
        special_tokens_mask = torch.as_tensor(
            special_tokens_mask, device=self.device, dtype=torch.long
        )
        if special_tokens_mask.ndim == 1:
            special_tokens_mask = special_tokens_mask.unsqueeze(0)
        if special_tokens_mask.ndim != 2 or special_tokens_mask.size(0) != 1:
            raise ValueError(
                "TeacherWrapper special_tokens_mask must describe one example."
            )
        self._special_tokens_mask = special_tokens_mask

        if speaker_ids is None:
            self._speaker_ids = None
        else:
            speaker_ids = torch.as_tensor(
                speaker_ids, device=self.device, dtype=torch.long
            ).reshape(-1)
            if speaker_ids.numel() != 1:
                raise ValueError(
                    "TeacherWrapper speaker_ids must describe one example."
                )
            self._speaker_ids = speaker_ids

    @staticmethod
    def _expand_auxiliary(value, batch_size):
        if value is None:
            return None
        if value.size(0) == batch_size:
            return value
        if value.size(0) != 1:
            raise ValueError(
                "TeacherWrapper auxiliary input cannot match the IG batch."
            )
        return value.expand(batch_size, *value.shape[1:])

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None, **kwargs):
        """将解释器输入转换为项目模型输出。"""
        # 1. 构造 CLBert 需要的参数字典 X
        X = {
            "input_ids": input_ids,
            "attention_mask": attention_mask
        }
        if token_type_ids is not None:
            X["token_type_ids"] = token_type_ids
        if position_ids is not None:
            X["position_ids"] = position_ids
        batch_size = int(input_ids.size(0))
        special_tokens_mask = self._expand_auxiliary(
            self._special_tokens_mask, batch_size
        )
        speaker_ids = self._expand_auxiliary(self._speaker_ids, batch_size)
        if special_tokens_mask is not None:
            X["special_tokens_mask"] = special_tokens_mask
        if speaker_ids is not None:
            X["speaker_ids"] = speaker_ids
        outputs = self.model(
            X,
            output_attentions=kwargs.get('output_attentions', False),
            forward_mode="known",
        )
        return SequenceClassifierOutput(
            loss=None,
            logits=outputs['logits'],
            hidden_states=outputs.get('hidden_states'),
            attentions=outputs.get('attentions'),
        )

    def get_input_embeddings(self):
        """获取底层模型的输入嵌入层。"""
        return self.model.backbone.get_input_embeddings()

def mask_tokens(inputs, tokenizer,
    special_tokens_mask=None, mlm_probability=0.15):
        """
        为掩码语言模型任务构造输入与标签：80% 使用 MASK，10% 使用随机词，10% 保持原词。
        注意：函数内部会对 inputs 做 inplace 修改，调用前请确保传入 clone 后的副本。
        """
        inputs = inputs.clone()   # 防止调用方原 tensor 被 inplace 污染
        labels = inputs.clone()
        # 按设定概率为每个序列采样需要参与 MLM 的词元。
        probability_matrix = torch.full(labels.shape, mlm_probability)
        if special_tokens_mask is None:
            special_tokens_mask = [
                tokenizer.get_special_tokens_mask(val, already_has_special_tokens=True) for val in labels.tolist()
            ]
            special_tokens_mask = torch.tensor(special_tokens_mask, dtype=torch.bool)
        else:
            special_tokens_mask = special_tokens_mask.bool()

        probability_matrix.masked_fill_(special_tokens_mask, value=0.0)
        probability_matrix[torch.where(inputs==0)] = 0.0

        masked_indices = torch.bernoulli(probability_matrix).bool()
        labels[~masked_indices] = -100  # 仅在被遮蔽位置上计算 MLM 损失。

        indices_replaced = torch.bernoulli(torch.full(labels.shape, 0.8)).bool() & masked_indices
        inputs[indices_replaced] = tokenizer.convert_tokens_to_ids(tokenizer.mask_token)

        indices_random = torch.bernoulli(torch.full(labels.shape, 0.5)).bool() & masked_indices & ~indices_replaced
        random_words = torch.randint(len(tokenizer), labels.shape, dtype=torch.long)
        inputs[indices_random] = random_words[indices_random]
        
        return inputs, labels
