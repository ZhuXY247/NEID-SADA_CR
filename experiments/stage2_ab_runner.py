"""End-to-end isolated A/B for the formal and full-data-refit Students."""

from __future__ import annotations

import gc
import json
import os
from types import SimpleNamespace

import torch
import torch.nn as nn

from managers.sada_manager import SADAModelManager
from utils.parallel import (
    barrier,
    is_main_process,
    unwrap_parallel_model,
)


AB_SCHEMA = "stage2-pairwise-full-refit-stage3-ab-v3-speaker"


class _SingleMaskPath:
    """Expose only the one path required by the existing mask builder."""

    def __init__(self, path):
        self.path = path

    def stage3_sada_token_mask_path(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        return self.path


class _EmptySafeStudent(nn.Module):
    """Prevent all-masked attention for rows that contain no ordinary word."""

    def __init__(self, student):
        super().__init__()
        self.student = student

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        special_tokens_mask=None,
        word_spans=None,
        speaker_ids=None,
    ):
        safe_special = special_tokens_mask
        if special_tokens_mask is not None:
            key_padding = (attention_mask <= 0) | (special_tokens_mask > 0)
            all_masked = key_padding.all(dim=1)
            if all_masked.any():
                safe_special = special_tokens_mask.clone()
                for row in torch.nonzero(all_masked, as_tuple=False).squeeze(1):
                    attended = torch.nonzero(
                        attention_mask[row] > 0, as_tuple=False
                    ).squeeze(1)
                    if attended.numel() == 0:
                        raise RuntimeError(
                            "All-masked Student row also has no attended token."
                        )
                    safe_special[row, attended[0]] = 0
        return self.student(
            hidden_states,
            attention_mask=attention_mask,
            special_tokens_mask=safe_special,
            word_spans=word_spans,
            speaker_ids=speaker_ids,
        )


class Stage2EndToEndAB:
    """Run two fixed Step-3 arms whose sole difference is the Student."""

    ARM_BASELINE = "production_lifecycle_control_student"
    ARM_REFIT = "pairwise_full_data_refit_student"

    def __init__(self, args, data, teacher_model, score_provider, experiment):
        self.args = args
        self.data = data
        self.teacher_model = teacher_model
        self.score_provider = score_provider
        self.experiment = experiment
        ratio = str(float(args.noise_ratio)).replace(".", "p")
        self.root_dir = os.path.join(
            experiment.paths.run_dir,
            "stage3_ab",
            f"ep{int(args.num_train_epochs)}_r{ratio}",
        )
        self.summary_path = os.path.join(self.root_dir, "stage3_ab_summary.json")

    def _mask_path(self, arm):
        ratio = str(float(self.args.noise_ratio)).replace(".", "p")
        return os.path.join(self.root_dir, "masks", f"{arm}_r{ratio}.pt")

    def _load_student(self, arm):
        model = self.experiment._new_student("transformer")
        if arm == self.ARM_BASELINE:
            control = self.control_spec
            checkpoint = control["checkpoint"]
            bundle = torch.load(checkpoint, map_location="cpu")
            if control["checkpoint_format"] == "raw_state_dict":
                state = bundle
            elif control["checkpoint_format"] == "production_bundle":
                state = bundle["model_state"]
            elif control["checkpoint_format"] == "validation_bundle":
                if bundle.get("schema") != self.experiment.paths_schema:
                    raise RuntimeError(
                        "Control checkpoint schema does not match the active experiment."
                    )
                state = bundle["model_state"]
            else:
                raise ValueError(
                    f"Unknown control checkpoint format: {control['checkpoint_format']}"
                )
        elif arm == self.ARM_REFIT:
            checkpoint = self.experiment.paths.checkpoint_path
            bundle = torch.load(checkpoint, map_location="cpu")
            if bundle.get("schema") != self.experiment.paths_schema:
                raise RuntimeError(
                    "Candidate checkpoint schema does not match the active experiment."
                )
            state = bundle["model_state"]
        else:
            raise ValueError(f"Unknown Stage-3 A/B arm: {arm}")
        unwrap_parallel_model(model).load_state_dict(state, strict=True)
        return model, os.path.abspath(checkpoint)

    def _build_masks(self, arm):
        model, checkpoint = self._load_student(arm)
        previous_model = self.score_provider.student_model
        previous_paths = self.score_provider.output_paths
        try:
            self.score_provider.student_model = _EmptySafeStudent(
                unwrap_parallel_model(model)
            )
            self.score_provider.output_paths = _SingleMaskPath(self._mask_path(arm))
            masks = self.score_provider.cache_stage3_token_masks(
                self.data, self.args
            )
        finally:
            self.score_provider.student_model = previous_model
            self.score_provider.output_paths = previous_paths
            self.experiment._release_model(model)
        masks = masks.bool().cpu()
        expected_shape = tuple(self.data.train_semi_dataset.tensors[0].shape)
        if tuple(masks.shape) != expected_shape:
            raise RuntimeError(
                f"Isolated mask shape mismatch: expected={expected_shape}, "
                f"actual={tuple(masks.shape)}"
            )
        attention = self.data.train_semi_dataset.tensors[1].bool().cpu()
        special = self.data.train_semi_dataset.tensors[4].bool().cpu()
        eligible = attention & ~special
        if (masks & ~eligible).any():
            raise RuntimeError("Isolated SADA masks include padding or special tokens.")
        return masks, {
            "student_checkpoint": checkpoint,
            "mask_path": os.path.abspath(self._mask_path(arm)),
            "sample_count": int(masks.size(0)),
            "masked_token_count": int(masks.sum()),
            "eligible_token_count": int(eligible.sum()),
            "no_ordinary_token_sample_count": int(
                eligible.sum(dim=1).eq(0).sum()
            ),
            "realized_token_mask_rate": float(
                masks.sum().double() / eligible.sum().clamp_min(1).double()
            ),
        }

    @staticmethod
    def _compare_masks(baseline, refit):
        changed = baseline ^ refit
        union = baseline | refit
        intersection = baseline & refit
        return {
            "identical": bool(torch.equal(baseline, refit)),
            "changed_token_count": int(changed.sum()),
            "changed_sample_count": int(changed.any(dim=1).sum()),
            "sample_count": int(changed.size(0)),
            "jaccard": float(
                intersection.sum().double() / union.sum().clamp_min(1).double()
            ),
        }

    def _arm_args(self, arm):
        arm_args = SimpleNamespace(**vars(self.args))
        arm_root = os.path.join(self.root_dir, arm)
        arm_args.log_dir = os.path.join(arm_root, "logs")
        arm_args.model_dir = os.path.join(arm_root, "models")
        arm_args.visualization_dir = os.path.join(arm_root, "visualizations")
        arm_args.results_dir = os.path.join(arm_root, "results")
        arm_args.cache_dir = os.path.join(arm_root, "cache")
        arm_args.test_eval_every_epoch = 0
        arm_args.view_strategy = "SADA"
        return arm_args

    def _run_stage3_arm(self, arm, masks):
        arm_args = self._arm_args(arm)
        manager = SADAModelManager(
            arm_args,
            self.data,
            self.teacher_model,
            sada_token_masks=masks,
        )
        # The Step-1.5 tensors have already been copied.  Keeping this
        # reference inside the manager would unnecessarily pin a second model.
        manager.pretrained_model = None
        manager.train(arm_args, self.data)
        manager.stage3_run_summary["checkpoint_selection_metric"] = (
            "final_or_health_rollback"
        )
        results = manager.evaluation(
            arm_args, self.data, save_results=False, plot_cm=False
        )
        payload = {
            "arm": arm,
            "results": results,
            "stage3_run_summary": dict(manager.stage3_run_summary),
            "realized_token_change_rate": float(
                sum(manager.augmentation_rate_history)
                / max(1, len(manager.augmentation_rate_history))
            ),
            "test_evaluations_during_training": 0,
            "final_test_evaluations": 1,
        }
        unwrap_parallel_model(manager.model).to("cpu")
        manager.optimizer = None
        manager.scheduler = None
        del manager
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        barrier()
        return payload

    @staticmethod
    def _metric_deltas(baseline, refit):
        deltas = {}
        for key, value in baseline.items():
            if key in refit and isinstance(value, (int, float)):
                deltas[key] = float(refit[key]) - float(value)
        return deltas

    def _write_summary(self, payload):
        if is_main_process():
            os.makedirs(self.root_dir, exist_ok=True)
            temporary = self.summary_path + ".tmp"
            with open(temporary, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, ensure_ascii=False)
            os.replace(temporary, self.summary_path)
            print(f"[Stage2 A/B] summary={self.summary_path}")
        barrier()

    def run(self, stage2_summary):
        """Build both masks and run fixed-policy Step 3 when calibration passes."""
        self.control_spec = dict(stage2_summary["ab_control"])
        payload = {
            "schema": AB_SCHEMA,
            "seed": int(self.args.seed),
            "noise_ratio": float(self.args.noise_ratio),
            "experiment": {
                "dataset": str(self.args.internal_dataset),
                "labeled_ratio": float(self.args.labeled_ratio),
                "known_cls_ratio": float(self.args.known_cls_ratio),
                "input_strategy": str(self.args.input_strategy),
                "with_speaker": int(self.args.with_speaker),
                "num_train_epochs": int(self.args.num_train_epochs),
            },
            "stage2_summary": os.path.abspath(self.experiment.paths.summary_path),
            "protocol": {
                "single_changed_component": "Step-2 Student checkpoint",
                "objective": "sample_balanced_pairwise_ranking",
                "architecture": "transformer",
                "candidate_lifecycle": "calibrate_epoch_then_reinitialize_full_refit",
                "test_eval_every_epoch": 0,
                "checkpoint_selection": "final_or_health_rollback",
                "control_role": self.control_spec["role"],
            },
            "calibration_gate_passed": bool(
                stage2_summary["calibration_gate_passed"]
            ),
        }
        if not payload["calibration_gate_passed"]:
            payload.update(
                status="skipped",
                reason="pairwise_calibration_invariant_failed",
            )
            self._write_summary(payload)
            return payload

        baseline_masks, baseline_mask_stats = self._build_masks(self.ARM_BASELINE)
        refit_masks, refit_mask_stats = self._build_masks(self.ARM_REFIT)
        comparison = self._compare_masks(baseline_masks, refit_masks)
        payload["masks"] = {
            self.ARM_BASELINE: baseline_mask_stats,
            self.ARM_REFIT: refit_mask_stats,
            "comparison": comparison,
        }
        if comparison["identical"]:
            payload.update(
                status="skipped",
                reason="full_refit_produced_identical_stage3_masks",
            )
            self._write_summary(payload)
            return payload

        # Move the shared initialization out of GPU memory.  Each arm copies
        # exactly the same CPU state into its own fresh Step-3 model.
        unwrap_parallel_model(self.teacher_model).to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        arms = {
            self.ARM_BASELINE: self._run_stage3_arm(
                self.ARM_BASELINE, baseline_masks
            ),
            self.ARM_REFIT: self._run_stage3_arm(self.ARM_REFIT, refit_masks),
        }
        deltas = self._metric_deltas(
            arms[self.ARM_BASELINE]["results"],
            arms[self.ARM_REFIT]["results"],
        )
        payload.update(
            status="completed",
            arms=arms,
            candidate_minus_baseline=deltas,
            eligible_for_multi_seed_summary=True,
        )
        self._write_summary(payload)
        return payload
