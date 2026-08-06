"""Isolated validation for full-data Step-2 pairwise refitting.

The production Step-2 checkpoint and Stage-3 mask cache are deliberately not
written here.  This module has one lifecycle: calibrate architecture/epoch on
held-out known labels, discard those weights, then refit the winner on every
available labeled IG target for the selected number of epochs.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from typing import Dict, Iterable, Sequence, Set

import torch
import torch.distributed as dist
from torch.optim import AdamW
from tqdm.auto import tqdm
from transformers import get_scheduler

from managers.noise_manager import NoiseManager
from models import NoiseRanker
from utils.augmentation import select_ranked_word_mask
from utils.build_ml import seed_everything
from utils.output_paths import OutputPaths
from utils.parallel import (
    barrier,
    get_rank,
    get_world_size,
    is_distributed,
    is_main_process,
    tqdm_kwargs,
    unwrap_parallel_model,
    wrap_model,
)


VALIDATION_SCHEMA = "stage2-isolated-pairwise-refit-ab-v3-speaker"
MASK_RATIOS = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45)


def choose_candidate(candidates: Dict[str, dict]) -> str:
    """Choose only by held-out pairwise ranking loss."""
    if not candidates:
        raise ValueError("At least one Stage-2 candidate is required.")
    return min(
        candidates,
        key=lambda name: (
            float(candidates[name]["best_metrics"]["pairwise_rank_loss"]),
            name,
        ),
    )


def _slug(value) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(value)).strip("-_") or "default"


@dataclass(frozen=True)
class Stage2ValidationPaths:
    """All writable artifacts owned by the isolated validation experiment."""

    root_dir: str
    run_dir: str
    summary_path: str
    control_checkpoint_path: str
    checkpoint_path: str
    fingerprint: str

    @classmethod
    def from_args(cls, args, architectures: Sequence[str]):
        production = OutputPaths(args)
        payload = {
            "schema": VALIDATION_SCHEMA,
            "teacher_score_fingerprint": production.teacher_score_fingerprint(),
            "dataset": args.internal_dataset,
            "known_cls_ratio": args.known_cls_ratio,
            "labeled_ratio": args.labeled_ratio,
            "seed": args.seed,
            "architectures": list(architectures),
            "student_num_heads": args.student_num_heads,
            "student_num_layers": args.student_num_layers,
            "num_distillate_epochs": args.num_distillate_epochs,
            "lr_distill": args.lr_distill,
            "distillation_patience": args.distillation_patience,
            "distillation_rank_margin": args.distillation_rank_margin,
            "sada_mask_dev_ratio": args.sada_mask_dev_ratio,
            "distillation_batch_size": args.distillation_batch_size,
        }
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=True)
        fingerprint = hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:10]
        root_dir = os.path.abspath(args.stage2_validation_dir)
        name = (
            f"{_slug(args.internal_dataset)}_l{_slug(args.labeled_ratio)}_"
            f"k{_slug(args.known_cls_ratio)}_s{int(args.seed)}_{fingerprint}"
        )
        run_dir = os.path.join(root_dir, name)
        return cls(
            root_dir=root_dir,
            run_dir=run_dir,
            summary_path=os.path.join(run_dir, "candidate_summary.json"),
            control_checkpoint_path=os.path.join(
                run_dir, f"control_pairwise_calibration_only_{fingerprint}.pt"
            ),
            checkpoint_path=os.path.join(
                run_dir, f"candidate_pairwise_full_refit_{fingerprint}.pt"
            ),
            fingerprint=fingerprint,
        )

    def prepare(self):
        os.makedirs(self.run_dir, exist_ok=True)


class Stage2ValidationExperiment:
    """Own calibration, architecture comparison, and full-data refit."""

    def __init__(self, args, data, score_provider: NoiseManager, architectures):
        self.args = args
        self.paths_schema = VALIDATION_SCHEMA
        self.data = data
        self.score_provider = score_provider
        self.teacher_model = score_provider.teacher_model
        self.device = score_provider.device
        self.hidden_size = int(
            unwrap_parallel_model(self.teacher_model).backbone.config.hidden_size
        )
        self.architectures = tuple(architectures)
        self.paths = Stage2ValidationPaths.from_args(args, self.architectures)
        self.cached_targets = dict(score_provider.cache_teacher_scores(data))
        self.empty_target_indices = {
            int(index)
            for index, target in self.cached_targets.items()
            if not target["word_spans"]
            or torch.unique(
                torch.as_tensor(target["word_importances"])
            ).numel() < 2
        }
        self.dev_indices = NoiseManager._build_mask_dev_indices(
            data,
            float(args.sada_mask_dev_ratio),
            int(args.seed),
        )
        all_indices = set(int(index) for index in self.cached_targets)
        if not self.dev_indices:
            raise ValueError("Isolated Step-2 validation requires a non-empty dev split.")
        if not self.dev_indices < all_indices:
            raise ValueError(
                "The held-out label split must leave at least one calibration-train sample."
            )
        missing = self.dev_indices - all_indices
        if missing:
            raise RuntimeError(f"Teacher IG cache misses dev indices: {sorted(missing)[:10]}")
        self.all_indices = all_indices

    def _new_student(self, architecture: str):
        if architecture != "transformer":
            raise ValueError(f"Unknown Student architecture: {architecture}")
        seed_everything(int(self.args.seed))
        model = NoiseRanker(
            hidden_size=self.hidden_size,
            device=self.device,
            dropout_prob=0.1,
            use_transformer=True,
            num_heads=int(self.args.student_num_heads),
            num_layers=int(self.args.student_num_layers),
            with_speaker=bool(int(getattr(self.args, "with_speaker", 0))),
        ).to(self.device)
        return wrap_model(
            model,
            self.device,
            distributed=bool(getattr(self.args, "distributed", False)),
        )

    @staticmethod
    def _release_model(model):
        if model is None:
            return
        unwrap_parallel_model(model).to("cpu")
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @staticmethod
    def _batch_dict(raw_batch):
        if isinstance(raw_batch, dict):
            return raw_batch
        return {
            "input_ids": raw_batch[0],
            "attention_mask": raw_batch[1],
            "token_type_ids": raw_batch[2],
            "labels": raw_batch[3],
            "special_tokens_mask": raw_batch[4],
            "indices": raw_batch[5],
            **({"speaker_ids": raw_batch[6]} if len(raw_batch) > 6 else {}),
        }

    def _targets_for(self, indices: Iterable[int]):
        targets = []
        for index in indices:
            index = int(index)
            if index not in self.cached_targets:
                raise RuntimeError(f"Teacher IG cache misses dataset index {index}.")
            targets.append(self.cached_targets[index])
        return targets

    @torch.no_grad()
    def _teacher_hidden(self, batch):
        teacher = unwrap_parallel_model(self.teacher_model)
        output = teacher.backbone(
            input_ids=batch["input_ids"].to(self.device),
            attention_mask=batch["attention_mask"].to(self.device),
            token_type_ids=batch["token_type_ids"].to(self.device),
            output_hidden_states=True,
        )
        return output.hidden_states[-1].detach()

    def _forward_batch(self, model, batch, targets):
        attention_mask = batch["attention_mask"].to(self.device)
        special_tokens_mask = batch["special_tokens_mask"].to(self.device)
        spans = [target["word_spans"] for target in targets]
        teacher_importances, teacher_valid = NoiseManager.build_padded_word_targets(
            targets, self.device
        )
        hidden = self._teacher_hidden(batch)
        # A no-word target has no Student supervision.  Its CONTEXT input can
        # consist solely of [CLS]/[SEP], which would make every Transformer
        # key masked and produce NaN attention.  Unmask one attended token for
        # numerical mechanics only; teacher_valid remains zero, so this row
        # contributes no loss and no ranking diagnostic.
        empty_rows = [row for row, sample_spans in enumerate(spans) if not sample_spans]
        if empty_rows:
            special_tokens_mask = special_tokens_mask.clone()
            for row in empty_rows:
                attended = torch.nonzero(
                    attention_mask[row] > 0, as_tuple=False
                ).squeeze(1)
                if attended.numel() == 0:
                    raise RuntimeError(
                        "No-word IG target also has no attended input token."
                    )
                special_tokens_mask[row, attended[0]] = 0
        student_inputs = {
            "attention_mask": attention_mask,
            "special_tokens_mask": special_tokens_mask,
            "word_spans": spans,
        }
        if bool(int(getattr(self.args, "with_speaker", 0))):
            if "speaker_ids" not in batch:
                raise RuntimeError(
                    "WITH_SPEAKER=1 requires speaker IDs in isolated Step 2."
                )
            student_inputs["speaker_ids"] = batch["speaker_ids"].to(self.device)
        student_logits, student_valid = model(hidden, **student_inputs)
        return (
            student_logits,
            teacher_importances,
            teacher_valid * student_valid,
            spans,
        )

    def _synchronize_finite(self, *tensors):
        local_invalid = float(
            any(not torch.isfinite(tensor).all().item() for tensor in tensors)
        )
        flag = torch.tensor(local_invalid, device=self.device, dtype=torch.float32)
        if is_distributed():
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        if flag.item() > 0:
            raise FloatingPointError(
                "Non-finite value in isolated Step-2 training; candidate rejected."
            )

    def _train_epoch(self, model, optimizer, scheduler, excluded_indices, epoch):
        self.data.set_epoch(epoch)
        self.teacher_model.eval()
        model.train()
        local_stats = torch.zeros(2, device=self.device, dtype=torch.float64)
        loader = self.data.train_distillation_dataloader
        for raw_batch in tqdm(
            loader,
            **tqdm_kwargs(desc=f"Pairwise train epoch {epoch + 1}"),
        ):
            batch = self._batch_dict(raw_batch)
            indices = [int(index) for index in batch["indices"].tolist()]
            targets = self._targets_for(indices)
            logits, teacher_importances, valid, _ = self._forward_batch(
                model, batch, targets
            )
            train_rows = torch.tensor(
                [index not in excluded_indices for index in indices],
                device=self.device,
                dtype=valid.dtype,
            ).view(-1, 1, 1)
            valid = valid * train_rows
            self._synchronize_finite(logits, teacher_importances, valid)
            loss_sum, sample_count = NoiseManager.samplewise_pairwise_rank_loss(
                logits,
                teacher_importances,
                valid,
                margin=float(self.args.distillation_rank_margin),
            )
            global_count = torch.tensor(
                float(sample_count), device=self.device, dtype=torch.float64
            )
            if is_distributed():
                dist.all_reduce(global_count, op=dist.ReduceOp.SUM)
            optimizer.zero_grad(set_to_none=True)
            if global_count.item() <= 0:
                (logits.sum() * 0.0).backward()
                continue
            scale = float(get_world_size() if is_distributed() else 1)
            loss = loss_sum * scale / global_count
            self._synchronize_finite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(self.args.grad_clip))
            optimizer.step()
            scheduler.step()
            local_stats[0] += loss_sum.detach().double()
            local_stats[1] += float(sample_count)
        if is_distributed():
            dist.all_reduce(local_stats, op=dist.ReduceOp.SUM)
        if local_stats[1].item() <= 0:
            raise RuntimeError("No usable IG ranking samples were seen during training.")
        return {
            "pairwise_rank_loss": float(
                (local_stats[0] / local_stats[1]).item()
            ),
            "usable_sample_count": int(local_stats[1].item()),
        }

    @staticmethod
    def _rank_correlation(prediction, target):
        prediction_rank = torch.argsort(
            torch.argsort(prediction, stable=True), stable=True
        ).to(torch.float64)
        target_rank = torch.argsort(
            torch.argsort(target, stable=True), stable=True
        ).to(torch.float64)
        prediction_rank -= prediction_rank.mean()
        target_rank -= target_rank.mean()
        return (
            (prediction_rank * target_rank).sum()
            / (
                prediction_rank.square().sum().sqrt()
                * target_rank.square().sum().sqrt()
            ).clamp_min(1e-12)
        )

    def _word_segments(self, token_type_ids, spans):
        max_words = max((len(sample) for sample in spans), default=1)
        segments = torch.zeros(
            len(spans), max_words, device=self.device, dtype=torch.long
        )
        for row, sample_spans in enumerate(spans):
            for column, span in enumerate(sample_spans):
                segments[row, column] = (
                    1
                    if str(self.args.input_strategy).upper() == "ORIGINAL"
                    else token_type_ids[row, span[0]]
                )
        return segments

    @torch.no_grad()
    def evaluate(self, model, selected_indices: Set[int]):
        """Evaluate one frozen Student on a stable, index-sharded table."""
        if not selected_indices:
            raise ValueError("Evaluation requires at least one selected sample.")
        self.teacher_model.eval()
        model.eval()
        # Rank loss/count, Spearman, correct/total pairs, six overlaps,
        # diagnostic count, invalid flag.
        stats = torch.zeros(13, device=self.device, dtype=torch.float64)
        raw_model = unwrap_parallel_model(model)
        for raw_batch in self.data.train_labeled_full_dataloader:
            batch = self._batch_dict(raw_batch)
            all_indices = [int(index) for index in batch["indices"].tolist()]
            selected = torch.tensor(
                [
                    index in selected_indices
                    and index % get_world_size() == get_rank()
                    for index in all_indices
                ],
                dtype=torch.bool,
            )
            if not selected.any():
                continue
            filtered = {
                key: value[selected] if torch.is_tensor(value) else value
                for key, value in batch.items()
            }
            indices = [index for index, keep in zip(all_indices, selected.tolist()) if keep]
            targets = self._targets_for(indices)
            logits, teacher_importances, valid, spans = self._forward_batch(
                raw_model, filtered, targets
            )
            if not (
                torch.isfinite(logits).all()
                and torch.isfinite(teacher_importances).all()
                and torch.isfinite(valid).all()
            ):
                stats[12] = 1.0
                continue
            rank_sum, rank_count = NoiseManager.samplewise_pairwise_rank_loss(
                logits,
                teacher_importances,
                valid,
                margin=float(self.args.distillation_rank_margin),
            )
            stats[0] += rank_sum.double()
            stats[1] += float(rank_count)
            token_type_ids = filtered["token_type_ids"].to(self.device)
            segments = self._word_segments(token_type_ids, spans)
            for row in range(len(indices)):
                sample_valid = valid[row, :, 0].bool()
                word_count = int(sample_valid.sum())
                if word_count <= 1:
                    continue
                prediction = logits[row, :, 0][sample_valid]
                importance = teacher_importances[row, :, 0][sample_valid]
                target_noise_score = -importance
                stats[2] += self._rank_correlation(
                    prediction, target_noise_score
                )
                correct, total = NoiseManager.pairwise_order_statistics(
                    prediction, importance
                )
                stats[3] += float(correct)
                stats[4] += float(total)
                stats[11] += 1.0
                compact_segments = segments[row, sample_valid].unsqueeze(0)
                compact_valid = torch.ones(
                    1, word_count, device=self.device, dtype=torch.bool
                )
                for offset, ratio in enumerate(MASK_RATIOS, start=5):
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
                    stats[offset] += (
                        (predicted & expected).sum() / expected.sum().clamp_min(1)
                    )
        if is_distributed():
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        if stats[12].item() > 0:
            raise FloatingPointError("Non-finite Student output during evaluation.")
        if stats[1].item() <= 0:
            raise RuntimeError("No usable held-out IG samples were evaluated.")
        diagnostic_count = stats[11].clamp_min(1.0)
        result = {
            "pairwise_rank_loss": float((stats[0] / stats[1]).item()),
            "spearman": float((stats[2] / diagnostic_count).item()),
            "pairwise_accuracy": float(
                (stats[3] / stats[4].clamp_min(1.0)).item()
            ),
            "sample_count": int(stats[1].item()),
            "diagnostic_sample_count": int(stats[11].item()),
            "ordered_pair_count": int(stats[4].item()),
        }
        for offset, ratio in enumerate(MASK_RATIOS, start=5):
            result[f"overlap_at_{int(round(ratio * 100))}"] = float(
                (stats[offset] / diagnostic_count).item()
            )
        return result

    def _optimizer_and_scheduler(self, model, epochs):
        optimizer = AdamW(model.parameters(), lr=float(self.args.lr_distill))
        steps = max(1, len(self.data.train_distillation_dataloader) * int(epochs))
        scheduler = get_scheduler(
            "linear",
            optimizer=optimizer,
            num_warmup_steps=int(float(self.args.warmup_proportion) * steps),
            num_training_steps=steps,
        )
        return optimizer, scheduler

    def calibrate(self, architecture: str):
        """Select one epoch count on complete held-out known labels."""
        model = self._new_student(architecture)
        optimizer, scheduler = self._optimizer_and_scheduler(
            model, int(self.args.num_distillate_epochs)
        )
        # Match the production lifecycle: model initialization consumes its
        # own deterministic stream, then training/data-order randomness is
        # reset independently.
        seed_everything(int(self.args.seed))
        best_metrics = None
        best_epoch = None
        best_state = None
        wait = 0
        history = []
        for epoch in range(int(self.args.num_distillate_epochs)):
            train_metrics = self._train_epoch(
                model, optimizer, scheduler, self.dev_indices, epoch
            )
            metrics = self.evaluate(model, self.dev_indices)
            history.append(
                {
                    "epoch": epoch + 1,
                    "train_pairwise_rank_loss": train_metrics[
                        "pairwise_rank_loss"
                    ],
                    "train_usable_sample_count": train_metrics[
                        "usable_sample_count"
                    ],
                    **metrics,
                }
            )
            if is_main_process():
                print(
                    f"[Stage2 validation] architecture={architecture} "
                    f"epoch={epoch + 1} "
                    f"train_pairwise={train_metrics['pairwise_rank_loss']:.6f} "
                    f"dev_pairwise={metrics['pairwise_rank_loss']:.6f} "
                    f"spearman={metrics['spearman']:.6f}"
                )
            if (
                best_metrics is None
                or metrics["pairwise_rank_loss"]
                < best_metrics["pairwise_rank_loss"] - 1e-6
            ):
                best_metrics = metrics
                best_epoch = epoch + 1
                best_state = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in unwrap_parallel_model(model).state_dict().items()
                }
                wait = 0
            else:
                wait += 1
            if wait >= int(self.args.distillation_patience):
                break
        if best_state is None:
            raise RuntimeError("Listwise calibration did not produce a valid checkpoint.")
        if is_main_process():
            temporary = self.paths.control_checkpoint_path + ".tmp"
            torch.save(
                {
                    "schema": VALIDATION_SCHEMA,
                    "role": "calibration_only_ab_control",
                    "model_state": best_state,
                    "architecture": architecture,
                    "best_epoch": int(best_epoch),
                    "best_metrics": best_metrics,
                },
                temporary,
            )
            os.replace(temporary, self.paths.control_checkpoint_path)
        barrier()
        del best_state
        self._release_model(model)
        return {
            "architecture": architecture,
            "best_epoch": int(best_epoch),
            "best_metrics": best_metrics,
            "epochs_ran": len(history),
            "history": history,
            "calibration_weights_used_for_candidate": False,
            "retained_only_as_ab_control": True,
            "control_checkpoint": self.paths.control_checkpoint_path,
        }

    def refit(self, architecture: str, epochs: int):
        """Reinitialize and fit every labeled IG target for exactly ``epochs``."""
        model = self._new_student(architecture)
        # Keep the learning-rate trajectory identical to calibration.  Only
        # the data coverage changes; the selected epoch count remains
        # interpretable after reinitialization.
        optimizer, scheduler = self._optimizer_and_scheduler(
            model, int(self.args.num_distillate_epochs)
        )
        seed_everything(int(self.args.seed))
        train_history = []
        for epoch in range(int(epochs)):
            train_history.append(
                self._train_epoch(model, optimizer, scheduler, set(), epoch)
            )
        diagnostics = self.evaluate(model, self.all_indices)
        return model, train_history, diagnostics

    def _load_formal_baseline(self):
        checkpoint = OutputPaths(self.args).student_checkpoint_path()
        if not os.path.exists(checkpoint):
            self._release_provider_student()
            return None
        state = torch.load(checkpoint, map_location="cpu")
        checkpoint_format = "raw_state_dict"
        if isinstance(state, dict) and "model_state" in state:
            state = state["model_state"]
            checkpoint_format = "production_bundle"
        baseline = self.score_provider.student_model
        unwrap_parallel_model(baseline).load_state_dict(state, strict=True)
        metrics = self.evaluate(baseline, self.dev_indices)
        self._release_provider_student()
        return {
            "checkpoint": os.path.abspath(checkpoint),
            "checkpoint_format": checkpoint_format,
            "architecture": "transformer",
            "metrics": metrics,
            "read_only": True,
        }

    def _release_provider_student(self):
        """Release the unused production-shaped Student and its optimizer refs."""
        self._release_model(self.score_provider.student_model)
        self.score_provider.student_model = None
        self.score_provider.optimizer = None
        self.score_provider.scheduler = None

    def _acceptance(self, candidate, baseline):
        if baseline is None:
            return None
        candidate_metrics = candidate["best_metrics"]
        baseline_metrics = baseline["metrics"]
        # Calibration retrains the existing, validated objective.  Small
        # deterministic/DDP numerical drift is tolerated; this is a
        # regression gate, not a second model-selection score.
        return bool(
            candidate_metrics["pairwise_rank_loss"]
            <= baseline_metrics["pairwise_rank_loss"] + 1e-4
            and candidate_metrics["spearman"]
            >= baseline_metrics["spearman"] - 5e-3
            and all(
                candidate_metrics[f"overlap_at_{int(round(ratio * 100))}"]
                >= baseline_metrics[f"overlap_at_{int(round(ratio * 100))}"]
                - 5e-3
                for ratio in MASK_RATIOS
            )
        )

    def _calibration_gate(self, candidate):
        """Validate calibration invariants without comparing old randomness."""
        metrics = candidate["best_metrics"]
        numeric = [
            metrics["pairwise_rank_loss"],
            metrics["pairwise_accuracy"],
            metrics["spearman"],
            *(
                metrics[f"overlap_at_{int(round(ratio * 100))}"]
                for ratio in MASK_RATIOS
            ),
        ]
        expected_dev = len(self.dev_indices - self.empty_target_indices)
        expected_train = len(
            (self.all_indices - self.dev_indices) - self.empty_target_indices
        )
        history_has_full_coverage = all(
            int(epoch["train_usable_sample_count"]) >= expected_train
            for epoch in candidate["history"]
        )
        return bool(
            numeric
            and all(math.isfinite(float(value)) for value in numeric)
            and int(metrics["sample_count"]) == expected_dev
            and history_has_full_coverage
        )

    def run(self):
        """Run the isolated comparison and write only isolated artifacts."""
        if is_main_process():
            self.paths.prepare()
        barrier()
        baseline = self._load_formal_baseline()
        candidates = {}
        for architecture in self.architectures:
            candidates[architecture] = self.calibrate(architecture)
        winner = choose_candidate(candidates)
        formal_reproduced = self._acceptance(candidates[winner], baseline)
        calibration_gate = self._calibration_gate(candidates[winner])
        ab_control = (
            {
                "role": "formal_production_student",
                "checkpoint": baseline["checkpoint"],
                "checkpoint_format": baseline["checkpoint_format"],
            }
            if baseline is not None
            else {
                "role": "isolated_calibration_only_student",
                "checkpoint": self.paths.control_checkpoint_path,
                "checkpoint_format": "validation_bundle",
            }
        )
        refit_model, refit_history, refit_diagnostics = self.refit(
            winner, candidates[winner]["best_epoch"]
        )
        checkpoint_payload = {
            "schema": VALIDATION_SCHEMA,
            "model_state": {
                name: tensor.detach().cpu()
                for name, tensor in unwrap_parallel_model(refit_model).state_dict().items()
            },
            "architecture": winner,
            "calibration_best_epoch": candidates[winner]["best_epoch"],
            "calibration_metrics": candidates[winner]["best_metrics"],
            "refit_sample_count": len(self.all_indices),
            "refit_supervised_target_count": len(
                self.all_indices - self.empty_target_indices
            ),
            "empty_ig_target_indices": sorted(self.empty_target_indices),
            "refit_epochs": candidates[winner]["best_epoch"],
            "refit_train_history": refit_history,
            "refit_train_diagnostics": refit_diagnostics,
            "calibration_gate_passed": calibration_gate,
            "accepted_against_formal_baseline": formal_reproduced,
        }
        summary = {
            "schema": VALIDATION_SCHEMA,
            "fingerprint": self.paths.fingerprint,
            "isolation": {
                "writes_formal_student": False,
                "writes_stage3_masks": False,
                "runs_stage3": False,
                "reuses_step1_step1_5": True,
                "reuses_teacher_ig_cache": True,
            },
            "selection": {
                "metric": "heldout_pairwise_rank_loss",
                "winner": winner,
                "selected_epoch_count": candidates[winner]["best_epoch"],
                "calibration_weights_reused": False,
                "calibration_checkpoint_role": "isolated_ab_control_only",
            },
            "data_lifecycle": {
                "ig_target_count": len(self.all_indices),
                "calibration_train_count": len(self.all_indices - self.dev_indices),
                "heldout_count": len(self.dev_indices),
                "refit_count": len(self.all_indices),
                "empty_ig_target_count": len(self.empty_target_indices),
                "empty_ig_target_indices": sorted(self.empty_target_indices),
                "refit_supervised_target_count": len(
                    self.all_indices - self.empty_target_indices
                ),
            },
            "formal_baseline": baseline,
            "ab_control": ab_control,
            "candidates": candidates,
            "calibration_gate_passed": calibration_gate,
            "accepted_against_formal_baseline": formal_reproduced,
            "formal_baseline_comparison_available": baseline is not None,
            "formal_reproduction_diagnostic_rule": (
                "pairwise rank loss within 1e-4 and Spearman/every separate "
                "overlap@20..45 within 0.005 of the formal Student"
            ),
            "calibration_gate_rule": (
                "all ranking metrics finite and every non-empty calibration/dev "
                "IG target covered; historical checkpoint metrics are diagnostic only"
            ),
            "refit": {
                "architecture": winner,
                "epochs": candidates[winner]["best_epoch"],
                "train_pairwise_history": refit_history,
                "all_known_train_diagnostics_not_used_for_selection": refit_diagnostics,
                "checkpoint": self.paths.checkpoint_path,
            },
        }
        if is_main_process():
            temporary_checkpoint = self.paths.checkpoint_path + ".tmp"
            torch.save(checkpoint_payload, temporary_checkpoint)
            os.replace(temporary_checkpoint, self.paths.checkpoint_path)
            temporary_summary = self.paths.summary_path + ".tmp"
            with open(temporary_summary, "w", encoding="utf-8") as handle:
                json.dump(summary, handle, indent=2, ensure_ascii=False)
            os.replace(temporary_summary, self.paths.summary_path)
            print(f"[Stage2 validation] summary={self.paths.summary_path}")
            print(f"[Stage2 validation] candidate_checkpoint={self.paths.checkpoint_path}")
            print(
                "[Stage2 validation] production integration remains disabled; "
                f"calibration_gate={calibration_gate} "
                f"formal_reproduced={formal_reproduced}"
            )
        barrier()
        self._release_model(refit_model)
        return summary


def parse_architectures(value: str):
    architectures = tuple(
        item.strip().lower() for item in str(value).split(",") if item.strip()
    )
    if not architectures:
        raise ValueError("--stage2_candidate_architectures cannot be empty.")
    if architectures != ("transformer",):
        raise ValueError(
            "The pairwise-refit A/B fixes the architecture to transformer."
        )
    return architectures
