"""Step 2: distill teacher word-importance order into one shared Student."""

import os

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from tqdm.auto import tqdm
from torch.optim import AdamW
from transformers import AutoTokenizer, get_scheduler

from models import NoiseRanker
from utils.augmentation import select_ranked_word_mask
from utils.parallel import (
    barrier,
    get_rank,
    get_world_size,
    is_distributed,
    is_main_process,
    rank0_broadcast_object,
    tqdm_kwargs,
    unwrap_parallel_model,
    wrap_model,
)
from utils.build_ml import (
    aggregate_token_attributions_by_spans,
    build_batch_whole_word_token_spans,
    build_speaker_marker_token_mask,
    build_whole_word_token_spans,
    seed_everything,
    validate_attribution_token_alignment,
)
from utils.output_paths import OutputPaths
from utils.tools import TeacherWrapper, set_seed
from utils.sequence_classification import TripletSequenceClassificationExplainer, SequenceClassificationExplainer

class NoiseManager:
    """Own teacher-score caching and Student ranking distillation."""

    MASK_RATIOS = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45)
    CHECKPOINT_SCHEMA = "step2-stratified-kfold-early-stop-final-refit-v6"

    def __init__(self, args, data, teacher_model):
        """Initialize the view student around the shared Step-1.5 teacher."""
        set_seed(args.seed)
        self.args = args
        if getattr(args, "distributed", False):
            self.device = args.device
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.num_labels = data.num_labels
        self.n_known_cls = data.n_known_cls

        if teacher_model is None:
            raise ValueError("Stage 2 requires the shared Step-1.5 teacher.")
        self.teacher_model = teacher_model
        teacher = unwrap_parallel_model(self.teacher_model)
        if getattr(teacher, "centroid_head", None) is not None:
            raise ValueError(
                "Stage 2 accepts only the centroid-free Step-1.5 teacher."
            )
        if int(teacher.classifier.out_features) != int(self.n_known_cls):
            raise ValueError(
                "Stage-2 attribution teacher must contain exactly the known "
                f"classes: expected={self.n_known_cls}, "
                f"actual={teacher.classifier.out_features}."
            )
        hidden_size = teacher.backbone.config.hidden_size
        self.hidden_size = int(hidden_size)
        self.with_speaker = bool(int(getattr(args, "with_speaker", 0)))
        # Dropout regularizes the ranker; the ratio is not part of this model.
        self.student_model = self._new_student_model()
        self.train_dataloader = data.train_distillation_dataloader
        self.optimizer = None
        self.scheduler = None
        self.scheduler_configuration = None
        self._reset_optimizer_scheduler(int(args.num_distillate_epochs))
        self.tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
        self.output_paths = OutputPaths(args)
        self.viz_count = 0
        self.training_summary = None

    def _new_student_model(self):
        model = NoiseRanker(
            hidden_size=self.hidden_size,
            device=self.device,
            dropout_prob=0.1,
            use_transformer=self.args.use_transformer_student,
            num_heads=self.args.student_num_heads,
            num_layers=self.args.student_num_layers,
            with_speaker=self.with_speaker,
        ).to(self.device)
        return wrap_model(
            model,
            self.device,
            distributed=getattr(self.args, "distributed", False),
            find_unused_parameters=False,
        )

    @staticmethod
    def _scheduler_step_plan(loader_steps, training_epochs):
        """Use one fixed warm-up epoch, independent of the maximum horizon."""
        loader_steps = max(1, int(loader_steps))
        training_epochs = max(1, int(training_epochs))
        total_steps = loader_steps * training_epochs
        return total_steps, min(loader_steps, total_steps)

    def _reset_optimizer_scheduler(self, training_epochs):
        distill_lr = float(getattr(self.args, "lr_distill", 1e-3))
        self.optimizer = AdamW(self.student_model.parameters(), lr=distill_lr)
        num_training_steps, num_warmup_steps = self._scheduler_step_plan(
            len(self.train_dataloader), training_epochs
        )
        self.scheduler = get_scheduler(
            "constant_with_warmup",
            optimizer=self.optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
        )
        self.scheduler_configuration = {
            "name": "constant_with_warmup",
            "training_epochs": int(training_epochs),
            "total_steps": int(num_training_steps),
            "warmup_steps": int(num_warmup_steps),
        }

    def _reinitialize_student(self, training_epochs):
        self.optimizer = None
        self.scheduler = None
        unwrap_parallel_model(self.student_model).to("cpu")
        del self.student_model
        seed_everything(int(self.args.seed))
        self.student_model = self._new_student_model()
        self._reset_optimizer_scheduler(training_epochs)

    def cache_teacher_scores(self, data):
        """Cache ratio-independent teacher word importance for all labels.

        只对已知类的有标注样本生成掩码：教师分类头仅覆盖已知类，
        对未知类样本的归因信号无意义，不应纳入蒸馏训练。

        Teacher stores raw ``mean(abs(token IG))`` word importance and never
        decides the mask budget.  All SADA ratios reuse this expensive cache.
        """
        cache_path = self.output_paths.teacher_score_cache_path()

        if os.path.exists(cache_path):
            # All ranks load the shared on-disk artifact.  The user's cache
            # policy deliberately permits reuse after manual inspection.
            barrier()
            cached = torch.load(cache_path, map_location="cpu")
            self._validate_teacher_ranking_cache(cached)
            return cached

        rank = get_rank()
        world_size = get_world_size()
        cached_masks = {}
        # 只遍历有标注的已知类样本（train_labeled_full_dataloader），
        # 而非含未标注样本的 train_distillation_full_dataloader。
        dataloader = data.train_labeled_full_dataloader
        self.teacher_model.eval()
        progress_every = max(1, len(dataloader) // 10)
        if is_main_process():
            print(
                "[Stage 2 mask cache] starting distributed IG: "
                f"batches={len(dataloader)} world_size={world_size} "
                f"cache={cache_path}"
            )
        for batch_number, batch in enumerate(
            tqdm(dataloader, **tqdm_kwargs(desc=f"Caching Masks rank={rank}"))
        ):
            # The full loader is deterministic on every rank.  Sharding by
            # stable dataset index gives disjoint work without introducing a
            # second distributed sampler or changing cache keys.
            indices = batch[5].long()
            local_rows = torch.remainder(indices, world_size).eq(rank)
            if local_rows.any():
                local_indices = indices[local_rows]
                local_input_ids = batch[0][local_rows]
                batch_data = {
                    "input_ids": local_input_ids,
                    "attention_mask": batch[1][local_rows],
                    "token_type_ids": batch[2][local_rows],
                    "labels": batch[3][local_rows],
                    "special_tokens_mask": batch[4][local_rows],
                }
                if bool(int(getattr(self.args, "with_speaker", 0))):
                    if len(batch) <= 6:
                        raise RuntimeError(
                            "WITH_SPEAKER=1 requires speaker IDs in the "
                            "Step-2 attribution dataloader."
                        )
                    batch_data["speaker_ids"] = batch[6][local_rows]
                masks = self.generate_teacher_scores(
                    batch=batch_data,
                )
                if len(masks) != local_indices.numel():
                    raise RuntimeError(
                        "Teacher attribution returned a different number of masks than inputs."
                    )
                for item_index, dataset_index in enumerate(local_indices.tolist()):
                    cached_masks[int(dataset_index)] = masks[item_index]

            if is_main_process() and (
                batch_number == 0
                or (batch_number + 1) % progress_every == 0
                or batch_number + 1 == len(dataloader)
            ):
                print(
                    "[Stage 2 mask cache] "
                    f"scanned_batches={batch_number + 1}/{len(dataloader)} "
                    f"rank0_masks={len(cached_masks)} world_size={world_size}"
                )

        # Each rank writes a disjoint CPU shard.  Rank 0 merges on disk so no
        # large Python mask dictionary is sent through NCCL.
        shard_paths = [f"{cache_path}.rank{item}.part" for item in range(world_size)]
        torch.save(cached_masks, shard_paths[rank])
        if is_main_process():
            print("[Stage 2 mask cache] rank 0 shard saved; waiting for other ranks...")
        barrier()

        merge_error = None
        if is_main_process():
            try:
                expected_indices = set(
                    int(index)
                    for index in dataloader.dataset.tensors[5].detach().cpu().tolist()
                )
                merged_masks = {}
                for shard_path in shard_paths:
                    shard = torch.load(shard_path, map_location="cpu")
                    overlap = set(merged_masks).intersection(shard)
                    if overlap:
                        raise RuntimeError(
                            f"Teacher-mask shards overlap at indices {sorted(overlap)[:10]}."
                        )
                    merged_masks.update(shard)
                actual_indices = set(merged_masks)
                if actual_indices != expected_indices:
                    missing = sorted(expected_indices - actual_indices)[:10]
                    extra = sorted(actual_indices - expected_indices)[:10]
                    raise RuntimeError(
                        "Teacher-mask shard coverage mismatch: "
                        f"missing={missing}, extra={extra}."
                    )
                temporary_path = cache_path + ".tmp"
                torch.save(merged_masks, temporary_path)
                os.replace(temporary_path, cache_path)
                for shard_path in shard_paths:
                    os.remove(shard_path)
                print(
                    "[Stage 2 mask cache] merged "
                    f"{len(merged_masks)} masks from {world_size} ranks -> {cache_path}"
                )
            except Exception as exc:
                merge_error = f"{type(exc).__name__}: {exc}"

        merge_error = rank0_broadcast_object(merge_error)
        if merge_error is not None:
            raise RuntimeError(f"Failed to merge teacher-mask shards: {merge_error}")
        cached = torch.load(cache_path, map_location="cpu")
        self._validate_teacher_ranking_cache(cached)
        return cached

    @staticmethod
    def _validate_teacher_ranking_cache(cached_targets):
        """Reject obsolete probability/binary caches explicitly."""
        for target in cached_targets.values():
            if "word_importances" not in target:
                raise RuntimeError(
                    "Obsolete Stage-2 teacher cache: expected raw "
                    "word_importances. Rebuild the cache."
                )
            importances = torch.as_tensor(target["word_importances"])
            spans = target.get("word_spans", [])
            order = torch.as_tensor(target.get("word_noise_order", []))
            if importances.numel() != len(spans):
                raise RuntimeError(
                    "Teacher importance count does not match word spans."
                )
            if order.numel() != importances.numel() or (
                order.numel()
                and not torch.equal(
                    torch.sort(order.long()).values,
                    torch.arange(order.numel(), dtype=torch.long),
                )
            ):
                raise RuntimeError("Invalid teacher word-noise order.")
            if importances.numel() and (
                not torch.isfinite(importances).all()
                or (importances < 0).any()
            ):
                raise RuntimeError("Invalid teacher word importance table.")

    @torch.no_grad()
    def cache_stage3_token_masks(self, data, args):
        """Precompute Stage-3 masks with the frozen Step-1.5 teacher space.

        This removes the train/inference distribution drift that occurred when
        the mask student consumed hidden states from the changing Stage-3
        encoder. The compact bool table is indexed by the semi dataset index.
        """
        cache_path = self.output_paths.stage3_sada_token_mask_path()
        if os.path.exists(cache_path):
            barrier()
            return torch.load(cache_path, map_location="cpu")

        if is_main_process():
            teacher = unwrap_parallel_model(self.teacher_model)
            student = unwrap_parallel_model(self.student_model)
            teacher.eval()
            student.eval()
            num_samples = len(data.train_semi_dataset)
            seq_len = int(data.train_semi_dataset.tensors[0].size(1))
            token_masks = torch.zeros(num_samples, seq_len, dtype=torch.bool)
            for raw_batch in tqdm(
                data.train_semi_dataloader,
                **tqdm_kwargs(desc="Caching Stage-3 SADA masks"),
            ):
                input_ids = raw_batch[0].to(self.device)
                attention_mask = raw_batch[1].to(self.device)
                token_type_ids = raw_batch[2].to(self.device)
                special_tokens_mask = raw_batch[4].to(self.device)
                indices = raw_batch[5].long()
                speaker_ids = None
                if self.with_speaker:
                    if len(raw_batch) <= 6:
                        raise RuntimeError(
                            "WITH_SPEAKER=1 requires speaker IDs while "
                            "building Stage-3 SADA masks."
                        )
                    speaker_ids = raw_batch[6].to(self.device)
                spans = build_batch_whole_word_token_spans(
                    input_ids.cpu(),
                    special_tokens_mask.cpu(),
                    self.tokenizer,
                    exclude_speaker_markers=self.with_speaker,
                )
                max_words = max((len(sample) for sample in spans), default=1)
                word_segments = torch.zeros(
                    len(spans), max_words, dtype=torch.long, device=self.device
                )
                for batch_idx, sample_spans in enumerate(spans):
                    for word_idx, span in enumerate(sample_spans):
                        if str(args.input_strategy).upper() == "ORIGINAL":
                            word_segments[batch_idx, word_idx] = 1
                        else:
                            word_segments[batch_idx, word_idx] = token_type_ids[
                                batch_idx, span[0]
                            ]

                hidden = teacher.backbone(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                    output_hidden_states=True,
                ).hidden_states[-1]
                student_inputs = {
                    "attention_mask": attention_mask,
                    "special_tokens_mask": special_tokens_mask,
                    "word_spans": spans,
                }
                if self.with_speaker:
                    student_inputs["speaker_ids"] = speaker_ids
                word_scores, word_valid = student(hidden, **student_inputs)
                selected = select_ranked_word_mask(
                    word_scores.squeeze(-1),
                    word_valid.squeeze(-1),
                    float(args.noise_ratio),
                    word_segment_ids=word_segments,
                )
                for batch_idx, sample_spans in enumerate(spans):
                    dataset_index = int(indices[batch_idx])
                    for word_idx, span in enumerate(sample_spans):
                        if word_idx < selected.size(1) and selected[batch_idx, word_idx] > 0.5:
                            token_masks[dataset_index, span] = True
            torch.save(token_masks, cache_path)
        barrier()
        return torch.load(cache_path, map_location="cpu")

    def generate_teacher_scores(self, batch):
        """Generate raw word importance from exact-input true-margin IG.

        Step 2 owns only the within-sample ranking; Step 3 is the sole owner
        of the mask budget.
        """
        self.teacher_model.eval()
        attention_mask = batch["attention_mask"].to(self.device)
        input_ids = batch["input_ids"].to(self.device)
        token_type_ids = batch["token_type_ids"].to(self.device)
        labels = batch["labels"].to(self.device)
        special_tokens_mask = batch["special_tokens_mask"].to(self.device)
        with_speaker = bool(int(getattr(self.args, "with_speaker", 0)))
        speaker_ids = batch.get("speaker_ids")
        if with_speaker:
            if speaker_ids is None:
                raise RuntimeError(
                    "WITH_SPEAKER=1 requires speaker IDs for teacher attribution."
                )
            speaker_ids = speaker_ids.to(self.device)

        attribution_target = str(
            getattr(self.args, "attribution_target", "true_margin")
        )
        target_indices = labels.clone()
        rival_indices = torch.full_like(labels, -1)
        teacher_logits = None
        if attribution_target in {"true_margin", "true_class"}:
            with torch.no_grad():
                # Teacher attribution is embarrassingly parallel across
                # samples.  Bypass DDP here so uneven final shards cannot
                # enter a different number of buffer-broadcast collectives.
                teacher_inputs = {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "token_type_ids": token_type_ids,
                    "special_tokens_mask": special_tokens_mask,
                }
                if with_speaker:
                    teacher_inputs["speaker_ids"] = speaker_ids
                outputs = unwrap_parallel_model(self.teacher_model)(
                    teacher_inputs, forward_mode="known"
                )
                teacher_logits = outputs["logits"]
                if attribution_target == "true_margin" and teacher_logits.size(1) > 1:
                    rivals = teacher_logits.clone()
                    rivals.scatter_(1, labels.unsqueeze(1), -float("inf"))
                    rival_indices = rivals.argmax(dim=1)

        if self.args.input_strategy == "CONTEXT":
            triplet_explainer = TripletSequenceClassificationExplainer(
                model=TeacherWrapper(unwrap_parallel_model(self.teacher_model)),
                tokenizer=self.tokenizer
            )
            sequence_explainer = None
        else:
            triplet_explainer = None
            sequence_explainer = SequenceClassificationExplainer(
                model=TeacherWrapper(unwrap_parallel_model(self.teacher_model)),
                tokenizer=self.tokenizer
            )
        batch_size = input_ids.size(0)
        teacher_masks = []
        for i in range(batch_size):
            with torch.enable_grad():
                curr_input_ids = input_ids[i]
                active_explainer = (
                    triplet_explainer
                    if triplet_explainer is not None
                    else sequence_explainer
                )
                if active_explainer is None:
                    raise ValueError("Teacher explainer is not initialized.")
                active_length = int(attention_mask[i].sum().item())
                active_input_ids = curr_input_ids[:active_length]
                active_special_mask = special_tokens_mask[i, :active_length]
                protected_tokens_mask = torch.zeros_like(active_special_mask)
                if with_speaker:
                    protected_tokens_mask = torch.tensor(
                        build_speaker_marker_token_mask(
                            active_input_ids.detach().cpu(),
                            active_special_mask.detach().cpu(),
                            self.tokenizer,
                        ),
                        device=self.device,
                        dtype=torch.long,
                    )
                active_explainer.model.set_auxiliary_inputs(
                    special_tokens_mask=active_special_mask,
                    speaker_ids=(speaker_ids[i] if with_speaker else None),
                )
                word_attributions = np.array(
                    active_explainer.explain_tokenized(
                        input_ids=active_input_ids,
                        attention_mask=attention_mask[i, :active_length],
                        token_type_ids=token_type_ids[i, :active_length],
                        special_tokens_mask=active_special_mask,
                        protected_tokens_mask=protected_tokens_mask,
                        index=(
                            int(target_indices[i].item())
                            if attribution_target != "predicted"
                            else None
                        ),
                        contrast_index=(
                            int(rival_indices[i].item())
                            if attribution_target == "true_margin"
                            else None
                        ),
                    )
                )
                validate_attribution_token_alignment(
                    curr_input_ids,
                    active_explainer.input_ids,
                    attention_mask[i],
                )

                word_spans = build_whole_word_token_spans(
                    active_input_ids.detach().cpu(),
                    active_special_mask.detach().cpu(),
                    self.tokenizer,
                    exclude_speaker_markers=with_speaker,
                )
                self.visualize_teacher_attribution(triplet_explainer, sequence_explainer)
                if word_attributions.ndim < 2 or len(word_attributions) == 0:
                    teacher_masks.append({
                        'word_spans': [],
                        'word_importances': torch.zeros(0, dtype=torch.float32),
                        'word_noise_order': torch.zeros(0, dtype=torch.long),
                        'true_label': int(labels[i].item()),
                        'rival_label': int(rival_indices[i].item()),
                        'teacher_margin': None,
                        'speaker_id': int(speaker_ids[i].item()) if with_speaker else 0,
                    })
                    continue
                if len(word_attributions) != active_length:
                    raise RuntimeError(
                        "IG token attribution count does not match active input "
                        f"length: attributions={len(word_attributions)} "
                        f"tokens={active_length}."
                    )
                token_attributions = [
                    float(np.asarray(attribution[1], dtype=np.float64).mean())
                    for attribution in word_attributions
                ]
                word_importances = torch.tensor(
                    aggregate_token_attributions_by_spans(
                        token_attributions,
                        word_spans,
                    ),
                    dtype=torch.float32,
                )
                word_noise_order = torch.argsort(
                    word_importances, descending=False, stable=True
                )
                teacher_margin = None
                rival_label = int(rival_indices[i].item())
                if teacher_logits is not None and rival_label >= 0:
                    teacher_margin = float((
                        teacher_logits[i, int(labels[i].item())]
                        - teacher_logits[i, rival_label]
                    ).item())

                teacher_masks.append({
                    'word_spans': word_spans,
                    'word_importances': word_importances,
                    'word_noise_order': word_noise_order,
                    'true_label': int(labels[i].item()),
                    'rival_label': rival_label,
                    'teacher_margin': teacher_margin,
                    'speaker_id': int(speaker_ids[i].item()) if with_speaker else 0,
                })

        return teacher_masks

    def visualize_teacher_attribution(self, triplet_explainer, sequence_explainer):
        """保存教师解释器生成的 HTML 可视化结果。"""
        if not is_main_process() or self.viz_count >= 10:
            return

        save_path = self.output_paths.attribution_viz_file(self.viz_count)
        try:
            active_explainer = triplet_explainer if triplet_explainer is not None else sequence_explainer
            if active_explainer is None:
                raise ValueError("No explainer available for visualization.")
            active_explainer.visualize(html_filepath=save_path)
        except Exception as e:
            print(f"Visualization failed for sample {self.viz_count}: {e}")

        self.viz_count += 1

    @staticmethod
    def build_padded_word_targets(teacher_targets, device):
        """Pad raw teacher word importance and its validity table."""
        max_words = max((len(target['word_spans']) for target in teacher_targets), default=0)
        if max_words == 0:
            max_words = 1

        word_labels = torch.zeros(len(teacher_targets), max_words, 1, device=device)
        word_valid_mask = torch.zeros(len(teacher_targets), max_words, 1, device=device)
        for batch_idx, target in enumerate(teacher_targets):
            importances = target['word_importances']
            if importances.numel() == 0:
                continue
            importances = importances.to(device)
            word_labels[batch_idx, :importances.size(0), 0] = importances
            word_valid_mask[batch_idx, :importances.size(0), 0] = 1.0
        return word_labels, word_valid_mask

    @staticmethod
    def samplewise_pairwise_rank_loss(
        student_logits,
        teacher_importances,
        valid_mask,
        margin=0.1,
    ):
        """Directly supervise the teacher's complete word ordering.

        Lower teacher importance means safer to perturb and therefore requires
        a higher Student score.  Every sentence contributes one mean loss,
        independent of its number of words or ordered pairs.  Equal-importance
        teacher ties impose no arbitrary order.
        """
        logits = student_logits.squeeze(-1)
        targets = teacher_importances.squeeze(-1)
        valid = valid_mask.squeeze(-1) > 0
        loss_sum = logits.sum() * 0.0
        sample_count = 0
        for sample_logits, sample_targets, sample_valid in zip(
            logits, targets, valid
        ):
            if not sample_valid.any():
                continue
            prediction = sample_logits[sample_valid]
            importance = sample_targets[sample_valid]
            if prediction.numel() <= 1:
                continue
            # i is safer than j exactly when importance_i < importance_j.
            ordered_pairs = importance.unsqueeze(1) < importance.unsqueeze(0)
            if not ordered_pairs.any():
                continue
            score_differences = (
                prediction.unsqueeze(1) - prediction.unsqueeze(0)
            )
            pair_losses = F.softplus(
                float(margin) - score_differences[ordered_pairs]
            )
            loss_sum = loss_sum + pair_losses.mean()
            sample_count += 1
        return loss_sum, sample_count

    @staticmethod
    def pairwise_order_statistics(prediction, importance):
        """Return correct/total teacher-ordered word pairs for diagnostics."""
        ordered = importance.unsqueeze(1) < importance.unsqueeze(0)
        total = int(ordered.sum().item())
        if total == 0:
            return 0, 0
        differences = prediction.unsqueeze(1) - prediction.unsqueeze(0)
        correct = int((differences[ordered] > 0).sum().item())
        return correct, total

    @staticmethod
    def _build_mask_dev_indices(data, ratio, seed):
        """Build the legacy label holdout used only by the isolated AB tool.

        With fewer than two labels, fall back to a deterministic sample split
        so the training set never becomes empty.
        """
        if float(ratio) <= 0:
            return set()
        dataset = data.train_labeled_full_dataloader.dataset
        labels = dataset.tensors[3].cpu()
        dataset_indices = dataset.tensors[5].cpu()
        generator = torch.Generator().manual_seed(int(seed) + 7919)
        unique_labels = torch.unique(labels, sorted=True)
        if unique_labels.numel() >= 2:
            held_out_count = min(
                int(unique_labels.numel()) - 1,
                max(1, int(round(unique_labels.numel() * float(ratio)))),
            )
            order = torch.randperm(unique_labels.numel(), generator=generator)
            held_out_labels = unique_labels[order[:held_out_count]]
            selected = torch.zeros_like(labels, dtype=torch.bool)
            for label in held_out_labels:
                selected |= labels.eq(label)
            return set(int(index) for index in dataset_indices[selected].tolist())

        if dataset_indices.numel() <= 1:
            return set()
        count = min(
            int(dataset_indices.numel()) - 1,
            max(1, int(round(dataset_indices.numel() * float(ratio)))),
        )
        order = torch.randperm(dataset_indices.numel(), generator=generator)[:count]
        return set(int(index) for index in dataset_indices[order].tolist())

    @staticmethod
    def _build_stratified_calibration_folds(
        data,
        fold_count,
        seed,
        eligible_indices=None,
    ):
        """Build deterministic label-stratified folds over usable IG rows."""
        fold_count = int(fold_count)
        if fold_count < 2:
            raise ValueError("Step-2 sada_mask_cv_folds must be at least 2.")
        dataset = data.train_labeled_full_dataloader.dataset
        labels = dataset.tensors[3].detach().cpu().long()
        dataset_indices = dataset.tensors[5].detach().cpu().long()
        if dataset_indices.unique().numel() != dataset_indices.numel():
            raise RuntimeError("Step-2 labeled dataset indices must be unique.")
        eligible = (
            set(int(index) for index in dataset_indices.tolist())
            if eligible_indices is None
            else set(int(index) for index in eligible_indices)
        )
        indices_by_label = {}
        for label in torch.unique(labels, sorted=True).tolist():
            label_indices = dataset_indices[labels.eq(int(label))]
            label_indices = torch.tensor(
                [
                    int(index)
                    for index in label_indices.tolist()
                    if int(index) in eligible
                ],
                dtype=torch.long,
            )
            if label_indices.numel() < 2:
                raise RuntimeError(
                    "Step-2 stratified K-fold needs at least two usable "
                    f"IG targets for known label {int(label)}."
                )
            indices_by_label[int(label)] = label_indices

        effective_fold_count = min(
            fold_count,
            min(int(indices.numel()) for indices in indices_by_label.values()),
        )
        generator = torch.Generator().manual_seed(int(seed) + 7919)
        folds = [dict() for _ in range(effective_fold_count)]
        for label, label_indices in indices_by_label.items():
            order = torch.randperm(label_indices.numel(), generator=generator)
            shuffled = label_indices[order]
            for fold_index, chunk in enumerate(
                torch.tensor_split(shuffled, effective_fold_count)
            ):
                folds[fold_index][label] = set(
                    int(index) for index in chunk.tolist()
                )
        return folds

    def _evaluate_label_macro_dev(self, data, cached_targets, dev_by_label):
        """Evaluate each known label separately and macro-average rank loss."""
        per_label = {}
        for label, indices in dev_by_label.items():
            metrics = self._evaluate_mask_student(data, cached_targets, indices)
            if metrics is None or metrics["sample_count"] <= 0:
                raise RuntimeError(
                    f"Step-2 calibration label {label} has no evaluable IG rows."
                )
            per_label[str(label)] = metrics
        return {
            "pairwise_rank_loss": float(
                sum(
                    metrics["pairwise_rank_loss"]
                    for metrics in per_label.values()
                )
                / len(per_label)
            ),
            "pairwise_accuracy": float(
                sum(
                    metrics["pairwise_accuracy"]
                    for metrics in per_label.values()
                )
                / len(per_label)
            ),
            "sample_count": int(
                sum(metrics["sample_count"] for metrics in per_label.values())
            ),
            "per_label": per_label,
        }

    @torch.no_grad()
    def _evaluate_mask_student(self, data, cached_masks, dev_indices):
        """Evaluate the ratio-independent ranking on selected labeled rows.

        Pairwise ranking loss is the only checkpoint criterion.  Each SADA
        ratio is reported separately; ratios are never averaged for selection.
        """
        if not dev_indices:
            return None
        self.teacher_model.eval()
        self.student_model.eval()
        stats = torch.zeros(
            6 + len(self.MASK_RATIOS),
            device=self.device,
            dtype=torch.float64,
        )
        # rank loss sum/sample count, Spearman sum/diagnostic count,
        # correct/total ordered pairs, then one overlap sum per ratio.
        for raw_batch in data.train_labeled_full_dataloader:
            all_indices = raw_batch[5].long()
            selected_rows = torch.tensor(
                [
                    int(index) in dev_indices
                    and int(index) % get_world_size() == get_rank()
                    for index in all_indices.tolist()
                ],
                dtype=torch.bool,
            )
            if not selected_rows.any():
                continue
            indices = all_indices[selected_rows]
            input_ids = raw_batch[0][selected_rows].to(self.device)
            attention_mask = raw_batch[1][selected_rows].to(self.device)
            token_type_ids = raw_batch[2][selected_rows].to(self.device)
            special_tokens_mask = raw_batch[4][selected_rows].to(self.device)
            speaker_ids = None
            if self.with_speaker:
                if len(raw_batch) <= 6:
                    raise RuntimeError(
                        "WITH_SPEAKER=1 requires speaker IDs in Step-2 eval."
                    )
                speaker_ids = raw_batch[6][selected_rows].to(self.device)
            targets = [cached_masks[int(index)] for index in indices.tolist()]
            spans = [target["word_spans"] for target in targets]
            teacher_importances, valid = self.build_padded_word_targets(
                targets, self.device
            )
            max_words = max((len(sample) for sample in spans), default=1)
            word_segments = torch.zeros(
                len(spans), max_words, dtype=torch.long, device=self.device
            )
            for batch_idx, sample_spans in enumerate(spans):
                for word_idx, span in enumerate(sample_spans):
                    word_segments[batch_idx, word_idx] = (
                        1
                        if str(self.args.input_strategy).upper() == "ORIGINAL"
                        else token_type_ids[batch_idx, span[0]]
                    )
            hidden = unwrap_parallel_model(self.teacher_model).backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                output_hidden_states=True,
            ).hidden_states[-1]
            student_inputs = {
                "attention_mask": attention_mask,
                "special_tokens_mask": special_tokens_mask,
                "word_spans": spans,
            }
            if self.with_speaker:
                student_inputs["speaker_ids"] = speaker_ids
            student_scores, student_valid = unwrap_parallel_model(
                self.student_model
            )(hidden, **student_inputs)
            keep_words = valid * student_valid
            if keep_words.sum() == 0:
                continue
            student_scores = torch.nan_to_num(
                student_scores, nan=0.0, posinf=20.0, neginf=-20.0
            )
            loss_sum, sample_count = self.samplewise_pairwise_rank_loss(
                student_scores,
                teacher_importances,
                keep_words,
                margin=float(
                    getattr(self.args, "distillation_rank_margin", 0.1)
                ),
            )
            stats[0] += loss_sum.double()
            stats[1] += float(sample_count)

            for sample_index in range(indices.size(0)):
                sample_valid = keep_words[sample_index, :, 0].bool()
                count = int(sample_valid.sum())
                if count <= 1:
                    continue
                stats[3] += 1.0
                prediction = student_scores[sample_index, :, 0][sample_valid]
                importance = teacher_importances[
                    sample_index, :, 0
                ][sample_valid]
                target_noise_score = -importance
                correct_pairs, total_pairs = self.pairwise_order_statistics(
                    prediction, importance
                )
                stats[4] += float(correct_pairs)
                stats[5] += float(total_pairs)
                prediction_rank = torch.argsort(
                    torch.argsort(prediction, stable=True), stable=True
                ).to(torch.float64)
                target_rank = torch.argsort(
                    torch.argsort(target_noise_score, stable=True), stable=True
                ).to(torch.float64)
                prediction_rank -= prediction_rank.mean()
                target_rank -= target_rank.mean()
                spearman = (
                    (prediction_rank * target_rank).sum()
                    / (
                        prediction_rank.square().sum().sqrt()
                        * target_rank.square().sum().sqrt()
                    ).clamp_min(1e-12)
                )
                stats[2] += spearman

                compact_segments = word_segments[sample_index, sample_valid].unsqueeze(0)
                compact_valid = torch.ones(
                    1, count, dtype=torch.bool, device=self.device
                )
                for offset, ratio in enumerate(self.MASK_RATIOS, start=6):
                    predicted = select_ranked_word_mask(
                        prediction.unsqueeze(0),
                        compact_valid,
                        ratio,
                        word_segment_ids=compact_segments,
                    ).bool()
                    expected = select_ranked_word_mask(
                        target_noise_score.unsqueeze(0),
                        compact_valid,
                        ratio,
                        word_segment_ids=compact_segments,
                    ).bool()
                    denominator = expected.sum().clamp_min(1)
                    stats[offset] += (predicted & expected).sum() / denominator
        if is_distributed():
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        sample_count = stats[1].clamp_min(1.0)
        diagnostic_count = stats[3].clamp_min(1.0)
        metrics = {
            "pairwise_rank_loss": float((stats[0] / sample_count).item()),
            "loss": float((stats[0] / sample_count).item()),
            "spearman": float((stats[2] / diagnostic_count).item()),
            "pairwise_accuracy": float(
                (stats[4] / stats[5].clamp_min(1.0)).item()
            ),
            "sample_count": int(stats[1].item()),
            "diagnostic_sample_count": int(stats[3].item()),
            "ordered_pair_count": int(stats[5].item()),
            "selection_metric": "pairwise_rank_loss",
        }
        for offset, ratio in enumerate(self.MASK_RATIOS, start=6):
            metrics[f"overlap_at_{int(round(ratio * 100))}"] = float(
                (stats[offset] / diagnostic_count).item()
            )
        return metrics

    @torch.no_grad()
    def _evaluate_semantic_preservation(
        self,
        data,
        cached_targets,
        selected_indices,
        ratio,
    ):
        """Audit whether the active-r Student mask preserves teacher semantics."""
        if not selected_indices:
            return None
        teacher = unwrap_parallel_model(self.teacher_model)
        student = unwrap_parallel_model(self.student_model)
        teacher.eval()
        student.eval()
        # sample count, clean correct, masked correct, margin-drop sum,
        # changed-token count.
        stats = torch.zeros(5, device=self.device, dtype=torch.float64)
        mask_token_id = getattr(self.tokenizer, "mask_token_id", None)
        if mask_token_id is None:
            raise RuntimeError("Semantic mask audit requires a [MASK] token.")
        for raw_batch in data.train_labeled_full_dataloader:
            all_indices = raw_batch[5].long()
            selected = torch.tensor(
                [
                    int(index) in selected_indices
                    and int(index) % get_world_size() == get_rank()
                    for index in all_indices.tolist()
                ],
                dtype=torch.bool,
            )
            if not selected.any():
                continue
            indices = all_indices[selected]
            input_ids = raw_batch[0][selected].to(self.device)
            attention_mask = raw_batch[1][selected].to(self.device)
            token_type_ids = raw_batch[2][selected].to(self.device)
            labels = raw_batch[3][selected].to(self.device)
            special_tokens_mask = raw_batch[4][selected].to(self.device)
            speaker_ids = None
            if self.with_speaker:
                speaker_ids = raw_batch[6][selected].to(self.device)
            targets = [cached_targets[int(index)] for index in indices.tolist()]
            spans = [target["word_spans"] for target in targets]
            max_words = max((len(sample) for sample in spans), default=1)
            word_segments = torch.zeros(
                len(spans), max_words, dtype=torch.long, device=self.device
            )
            for row, sample_spans in enumerate(spans):
                for column, span in enumerate(sample_spans):
                    word_segments[row, column] = (
                        1
                        if str(self.args.input_strategy).upper() == "ORIGINAL"
                        else token_type_ids[row, span[0]]
                    )
            hidden = teacher.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                output_hidden_states=True,
            ).hidden_states[-1]
            student_inputs = {
                "attention_mask": attention_mask,
                "special_tokens_mask": special_tokens_mask,
                "word_spans": spans,
            }
            if self.with_speaker:
                student_inputs["speaker_ids"] = speaker_ids
            word_scores, word_valid = student(hidden, **student_inputs)
            selected_words = select_ranked_word_mask(
                word_scores.squeeze(-1),
                word_valid.squeeze(-1),
                float(ratio),
                word_segment_ids=word_segments,
            ).bool()
            token_mask = torch.zeros_like(input_ids, dtype=torch.bool)
            for row, sample_spans in enumerate(spans):
                for column, span in enumerate(sample_spans):
                    if column < selected_words.size(1) and selected_words[
                        row, column
                    ]:
                        token_mask[row, span] = True
            token_mask &= attention_mask.bool()
            token_mask &= ~special_tokens_mask.bool()
            masked_ids = input_ids.masked_fill(token_mask, int(mask_token_id))
            common = {
                "attention_mask": attention_mask,
                "token_type_ids": token_type_ids,
                "special_tokens_mask": special_tokens_mask,
            }
            if self.with_speaker:
                common["speaker_ids"] = speaker_ids
            clean_logits = teacher(
                {"input_ids": input_ids, **common}, forward_mode="known"
            )["logits"]
            masked_logits = teacher(
                {"input_ids": masked_ids, **common}, forward_mode="known"
            )["logits"]
            rivals = clean_logits.clone()
            rivals.scatter_(1, labels.unsqueeze(1), -float("inf"))
            rival_indices = rivals.argmax(dim=1)
            clean_margin = clean_logits.gather(
                1, labels.unsqueeze(1)
            ).squeeze(1) - clean_logits.gather(
                1, rival_indices.unsqueeze(1)
            ).squeeze(1)
            masked_margin = masked_logits.gather(
                1, labels.unsqueeze(1)
            ).squeeze(1) - masked_logits.gather(
                1, rival_indices.unsqueeze(1)
            ).squeeze(1)
            stats[0] += float(labels.numel())
            stats[1] += clean_logits.argmax(dim=1).eq(labels).sum()
            stats[2] += masked_logits.argmax(dim=1).eq(labels).sum()
            stats[3] += (clean_margin - masked_margin).double().sum()
            stats[4] += token_mask.sum()
        if is_distributed():
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        count = stats[0].clamp_min(1.0)
        return {
            "noise_ratio": float(ratio),
            "sample_count": int(stats[0].item()),
            "clean_true_label_accuracy": float((stats[1] / count).item()),
            "masked_true_label_accuracy": float((stats[2] / count).item()),
            "mean_true_margin_drop": float((stats[3] / count).item()),
            "changed_token_count": int(stats[4].item()),
        }

    def validate_student_model(self, data, args):
        """Audit the production Student without calling training rows dev."""
        cached_masks = self.cache_teacher_scores(data)
        all_indices = set(int(index) for index in cached_masks)
        metrics = self._evaluate_mask_student(
            data, dict(cached_masks), all_indices
        )
        semantic_metrics = self._evaluate_semantic_preservation(
            data,
            dict(cached_masks),
            all_indices,
            float(args.noise_ratio),
        )
        if metrics is not None:
            metrics["active_ratio_semantic_preservation"] = semantic_metrics
        if is_main_process():
            if self.training_summary is not None:
                print(
                    "[Stage 2 training summary] "
                    "cv_selected_epoch="
                    f"{self.training_summary.get('cross_validation_selected_epoch')} "
                    "mean_fold_best_loss="
                    f"{self.training_summary.get('mean_fold_best_loss')} "
                    "final_refit_epochs="
                    f"{self.training_summary.get('final_refit_epochs')}"
                )
            print(f"[Stage 2 preflight] final_refit_in_sample={metrics}")
        return metrics


    @staticmethod
    def _batch_dict(raw_batch):
        if isinstance(raw_batch, dict):
            return dict(raw_batch)
        batch = {
            "input_ids": raw_batch[0],
            "attention_mask": raw_batch[1],
            "token_type_ids": raw_batch[2],
            "labels": raw_batch[3],
            "special_tokens_mask": raw_batch[4],
            "indices": raw_batch[5],
        }
        if len(raw_batch) > 6:
            batch["speaker_ids"] = raw_batch[6]
        return batch

    def _train_ranking_epoch(
        self,
        data,
        cached_targets,
        excluded_indices,
        epoch,
        phase,
    ):
        data.set_epoch(epoch)
        self.teacher_model.eval()
        self.student_model.train()
        local_stats = torch.zeros(2, device=self.device, dtype=torch.float64)
        covered_indices = set()
        sampler = getattr(self.train_dataloader, "sampler", None)
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        progress = tqdm(
            self.train_dataloader,
            **tqdm_kwargs(desc=f"{phase} epoch {epoch + 1}"),
        )
        for raw_batch in progress:
            batch = self._batch_dict(raw_batch)
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            token_type_ids = batch["token_type_ids"].to(self.device)
            special_tokens_mask = batch["special_tokens_mask"].to(self.device)
            speaker_ids = None
            if self.with_speaker:
                if "speaker_ids" not in batch:
                    raise RuntimeError(
                        "WITH_SPEAKER=1 requires speaker IDs in Step-2 train."
                    )
                speaker_ids = batch["speaker_ids"].to(self.device)
            indices = [int(index) for index in batch["indices"].tolist()]
            targets = []
            for index in indices:
                if index not in cached_targets:
                    raise RuntimeError(
                        f"Teacher IG cache misses dataset index {index}."
                    )
                targets.append(cached_targets[index])
                if (
                    index not in excluded_indices
                    and torch.unique(
                        torch.as_tensor(
                            cached_targets[index]["word_importances"]
                        )
                    ).numel()
                    >= 2
                ):
                    covered_indices.add(index)
            spans = [target["word_spans"] for target in targets]
            teacher_importances, teacher_valid = self.build_padded_word_targets(
                targets, self.device
            )
            with torch.no_grad():
                teacher_hidden = unwrap_parallel_model(
                    self.teacher_model
                ).backbone(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                    output_hidden_states=True,
                ).hidden_states[-1].detach()
            student_inputs = {
                "attention_mask": attention_mask,
                "special_tokens_mask": special_tokens_mask,
                "word_spans": spans,
            }
            if self.with_speaker:
                student_inputs["speaker_ids"] = speaker_ids
            student_logits, student_valid = self.student_model(
                teacher_hidden, **student_inputs
            )
            valid = teacher_valid * student_valid
            train_rows = torch.tensor(
                [index not in excluded_indices for index in indices],
                device=self.device,
                dtype=valid.dtype,
            ).view(-1, 1, 1)
            valid = valid * train_rows

            invalid = torch.tensor(
                float(
                    not torch.isfinite(student_logits).all().item()
                    or not torch.isfinite(teacher_importances).all().item()
                ),
                device=self.device,
            )
            if is_distributed():
                dist.all_reduce(invalid, op=dist.ReduceOp.MAX)
            if invalid.item() > 0:
                raise FloatingPointError(
                    "Non-finite value in Step-2 pairwise ranking."
                )

            loss_sum, sample_count = self.samplewise_pairwise_rank_loss(
                student_logits,
                teacher_importances,
                valid,
                margin=float(
                    getattr(self.args, "distillation_rank_margin", 0.1)
                ),
            )
            global_count = torch.tensor(
                float(sample_count), device=self.device, dtype=torch.float64
            )
            if is_distributed():
                dist.all_reduce(global_count, op=dist.ReduceOp.SUM)
            self.optimizer.zero_grad(set_to_none=True)
            if global_count.item() <= 0:
                (student_logits.sum() * 0.0).backward()
                continue
            scale = float(get_world_size() if is_distributed() else 1)
            loss = loss_sum * scale / global_count
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.student_model.parameters(), float(self.args.grad_clip)
            )
            self.optimizer.step()
            self.scheduler.step()
            local_stats[0] += loss_sum.detach().double()
            local_stats[1] += float(sample_count)
            progress.set_postfix(
                pairwise_rank_loss=float(
                    local_stats[0].item()
                    / local_stats[1].clamp_min(1.0).item()
                )
            )
        if is_distributed():
            dist.all_reduce(local_stats, op=dist.ReduceOp.SUM)
        if local_stats[1].item() <= 0:
            raise RuntimeError(
                f"No usable IG ranking samples were seen in {phase}."
            )
        coverage_size = max(int(index) for index in cached_targets) + 1
        coverage = torch.zeros(
            coverage_size, device=self.device, dtype=torch.float32
        )
        if covered_indices:
            coverage[
                torch.tensor(
                    sorted(covered_indices),
                    device=self.device,
                    dtype=torch.long,
                )
            ] = 1.0
        if is_distributed():
            dist.all_reduce(coverage, op=dist.ReduceOp.MAX)
        return {
            "pairwise_rank_loss": float(
                (local_stats[0] / local_stats[1]).item()
            ),
            "usable_sample_count": int(local_stats[1].item()),
            "unique_supervised_target_count": int(coverage.sum().item()),
        }

    def train_noise_ranker(self, args, data):
        """Select epochs by stratified K-fold, then refit on all IG rows."""
        cached_targets = dict(self.cache_teacher_scores(data))
        if not cached_targets:
            raise ValueError("Cached teacher IG targets are not available.")
        all_indices = set(int(index) for index in cached_targets)
        supervised_indices = {
            index
            for index, target in cached_targets.items()
            if torch.unique(torch.as_tensor(target["word_importances"])).numel()
            >= 2
        }
        requested_fold_count = int(args.sada_mask_cv_folds)
        folds = self._build_stratified_calibration_folds(
            data,
            requested_fold_count,
            int(args.seed),
            eligible_indices=supervised_indices,
        )
        effective_fold_count = len(folds)
        max_epochs = max(1, int(args.num_distillate_epochs))
        patience = max(1, int(args.distillation_patience))
        min_delta = 1e-6
        fold_histories = []
        if is_main_process():
            print(
                "Step-2 stratified K-fold epoch selection: "
                f"requested_folds={requested_fold_count} "
                f"effective_folds={effective_fold_count} "
                f"max_epochs={max_epochs} patience={patience}."
            )
        for fold_index, dev_by_label in enumerate(folds):
            dev_indices = set().union(*dev_by_label.values())
            expected_train_count = len(supervised_indices - dev_indices)
            if expected_train_count <= 0:
                raise RuntimeError(
                    "Step-2 K-fold calibration retained no training IG rows."
                )
            barrier()
            self._reinitialize_student(max_epochs)
            history = []
            best_epoch = 0
            best_loss = float("inf")
            wait = 0
            stop_reason = "max_epochs"
            for epoch in range(max_epochs):
                train_metrics = self._train_ranking_epoch(
                    data,
                    cached_targets,
                    dev_indices,
                    epoch,
                    phase=(
                        "Step-2 CV "
                        f"fold {fold_index + 1}/{effective_fold_count}"
                    ),
                )
                if (
                    train_metrics["unique_supervised_target_count"]
                    != expected_train_count
                ):
                    raise RuntimeError(
                        "Step-2 CV fold did not cover every usable train IG "
                        "target."
                    )
                dev_metrics = self._evaluate_label_macro_dev(
                    data, cached_targets, dev_by_label
                )
                dev_loss = float(dev_metrics["pairwise_rank_loss"])
                if not np.isfinite(dev_loss):
                    raise FloatingPointError(
                        "Non-finite Step-2 cross-validation dev loss."
                    )
                improved = dev_loss < best_loss - min_delta
                if improved:
                    best_epoch = epoch + 1
                    best_loss = dev_loss
                    wait = 0
                else:
                    wait += 1
                history.append(
                    {
                        "epoch": epoch + 1,
                        "train": train_metrics,
                        "dev": dev_metrics,
                        "improved": bool(improved),
                        "wait": int(wait),
                    }
                )
                if is_main_process():
                    print(
                        f"CV fold {fold_index + 1}/{effective_fold_count} "
                        f"epoch {epoch + 1}: "
                        f"train_loss="
                        f"{train_metrics['pairwise_rank_loss']:.6f} "
                        f"label_macro_dev_loss={dev_loss:.6f} "
                        f"macro_pair_acc="
                        f"{dev_metrics['pairwise_accuracy']:.6f} "
                        f"wait={wait}/{patience}"
                    )
                if wait >= patience:
                    stop_reason = "patience"
                    break
            if best_epoch <= 0 or not np.isfinite(best_loss):
                raise RuntimeError(
                    f"Step-2 CV fold {fold_index + 1} produced no finite "
                    "checkpoint criterion."
                )
            if is_main_process():
                print(
                    f"CV fold {fold_index + 1}/{effective_fold_count} "
                    f"stopped: best_epoch={best_epoch} "
                    f"best_label_macro_dev_loss={best_loss:.6f} "
                    f"stopped_epoch={len(history)} reason={stop_reason}."
                )
            fold_histories.append(
                {
                    "fold": fold_index + 1,
                    "train_supervised_target_count": expected_train_count,
                    "dev_supervised_target_count": len(dev_indices),
                    "dev_target_count_by_label": {
                        str(label): len(indices)
                        for label, indices in dev_by_label.items()
                    },
                    "best_epoch": int(best_epoch),
                    "best_loss": float(best_loss),
                    "stopped_epoch": len(history),
                    "stop_reason": stop_reason,
                    "history": history,
                }
            )

        fold_best_epochs = [fold["best_epoch"] for fold in fold_histories]
        mean_best_epoch = float(np.mean(fold_best_epochs))
        selected_epoch = min(
            max_epochs,
            max(1, int(np.floor(mean_best_epoch + 0.5))),
        )
        selected_loss = float(
            np.mean([fold["best_loss"] for fold in fold_histories])
        )
        if selected_epoch <= 0 or not np.isfinite(selected_loss):
            raise RuntimeError(
                "Step-2 cross-validation produced no finite epoch selection."
            )
        if is_main_process():
            print(
                "Step-2 cross-validation selected final-refit epochs: "
                f"epoch={selected_epoch} "
                f"rounded_mean_fold_best_epoch={mean_best_epoch:.3f} "
                f"fold_best_epochs={fold_best_epochs} "
                f"mean_best_label_macro_dev_loss={selected_loss:.6f}."
            )

        barrier()
        self._reinitialize_student(selected_epoch)
        final_scheduler_configuration = dict(self.scheduler_configuration)
        final_refit_history = []
        for epoch in range(selected_epoch):
            metrics = self._train_ranking_epoch(
                data,
                cached_targets,
                set(),
                epoch,
                phase="Step-2 final full-data refit",
            )
            if (
                metrics["unique_supervised_target_count"]
                != len(supervised_indices)
            ):
                raise RuntimeError(
                    "Step-2 final refit did not cover every usable labeled "
                    "IG target."
                )
            if not np.isfinite(float(metrics["pairwise_rank_loss"])):
                raise FloatingPointError(
                    "Non-finite Step-2 final-refit pairwise rank loss."
                )
            final_refit_history.append({"epoch": epoch + 1, **metrics})
            if is_main_process():
                print(
                    f"Final-refit epoch {epoch + 1}/{selected_epoch}: "
                    f"pairwise_rank_loss="
                    f"{metrics['pairwise_rank_loss']:.6f}"
                )
        final_refit_diagnostics = self._evaluate_mask_student(
            data, cached_targets, all_indices
        )
        self.training_summary = {
            "schema": self.CHECKPOINT_SCHEMA,
            "calibration_strategy": "label_stratified_kfold_epoch_selection",
            "selection_metric": (
                "rounded_mean_fold_best_epoch_from_"
                "label_macro_dev_pairwise_rank_loss"
            ),
            "requested_fold_count": requested_fold_count,
            "effective_fold_count": effective_fold_count,
            "cross_validation_max_epochs": max_epochs,
            "cross_validation_patience": patience,
            "fold_best_epochs": fold_best_epochs,
            "mean_fold_best_epoch": mean_best_epoch,
            "cross_validation_selected_epoch": int(selected_epoch),
            "mean_fold_best_loss": float(selected_loss),
            "fold_histories": fold_histories,
            "ig_target_count": len(all_indices),
            "final_refit_target_count": len(all_indices),
            "final_refit_supervised_target_count": len(supervised_indices),
            "final_refit_epochs": int(selected_epoch),
            "final_refit_history": final_refit_history,
            "final_refit_scheduler": final_scheduler_configuration,
            "final_refit_diagnostics": final_refit_diagnostics,
            "calibration_weights_reused": False,
            "ratios_averaged_for_selection": False,
            "with_speaker": int(self.with_speaker),
        }
        return self.training_summary

    def checkpoint_payload(self):
        if self.training_summary is None:
            raise RuntimeError("Step-2 training summary is unavailable.")
        return {
            "schema": self.CHECKPOINT_SCHEMA,
            "model_state": {
                name: tensor.detach().cpu()
                for name, tensor in unwrap_parallel_model(
                    self.student_model
                ).state_dict().items()
            },
            "training_summary": self.training_summary,
        }
