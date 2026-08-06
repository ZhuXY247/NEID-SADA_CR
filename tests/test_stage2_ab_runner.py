import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import TensorDataset

from experiments.stage2_ab_runner import Stage2EndToEndAB
from utils.summarize_stage2_ab import EXPECTED_SCHEMA, summarize


class Stage2EndToEndABTest(unittest.TestCase):
    def test_mask_comparison_requires_an_actual_view_change(self):
        baseline = torch.tensor([[1, 0, 1], [0, 1, 0]], dtype=torch.bool)
        refit = torch.tensor([[1, 1, 0], [0, 1, 0]], dtype=torch.bool)

        comparison = Stage2EndToEndAB._compare_masks(baseline, refit)

        self.assertFalse(comparison["identical"])
        self.assertEqual(comparison["changed_token_count"], 2)
        self.assertEqual(comparison["changed_sample_count"], 1)

    def test_each_stage3_arm_disables_test_checkpoint_selection(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            runner = object.__new__(Stage2EndToEndAB)
            runner.args = SimpleNamespace(
                log_dir="formal/logs",
                model_dir="formal/models",
                visualization_dir="formal/visualizations",
                results_dir="formal/results",
                cache_dir="formal/cache",
                test_eval_every_epoch=1,
                view_strategy="SADA",
            )
            runner.root_dir = directory

            arm_args = runner._arm_args("production_lifecycle_control_student")

            self.assertEqual(arm_args.test_eval_every_epoch, 0)
            self.assertEqual(arm_args.view_strategy, "SADA")
            self.assertTrue(Path(arm_args.model_dir).is_relative_to(directory))
            self.assertNotEqual(arm_args.model_dir, runner.args.model_dir)

    def test_end_to_end_runner_keeps_both_arms_isolated(self):
        class TinyExperiment:
            paths_schema = "tiny-pairwise-schema"

            def __init__(self, root):
                self.paths = SimpleNamespace(
                    run_dir=str(root),
                    summary_path=str(root / "candidate_summary.json"),
                    control_checkpoint_path=str(root / "control.pt"),
                    checkpoint_path=str(root / "candidate.pt"),
                )

            @staticmethod
            def _new_student(_architecture):
                return nn.Linear(1, 1, bias=False)

            @staticmethod
            def _release_model(_model):
                return None

        class TinyProvider:
            def __init__(self):
                self.student_model = None
                self.output_paths = SimpleNamespace()

            def cache_stage3_token_masks(self, data, _args):
                path = self.output_paths.stage3_sada_token_mask_path()
                weight = float(self.student_model.student.weight.detach().item())
                masks = torch.zeros(2, 4, dtype=torch.bool)
                masks[:, 1 if weight < 1.5 else 2] = True
                torch.save(masks, path)
                return masks

        class TinyStage3Manager:
            def __init__(self, args, _data, teacher, sada_token_masks):
                self.args = args
                self.pretrained_model = teacher
                self.sada_token_masks = sada_token_masks
                self.model = nn.Linear(1, 1)
                self.optimizer = object()
                self.scheduler = object()
                self.augmentation_rate_history = [0.2]
                self.stage3_run_summary = {}

            def train(self, _args, _data):
                self.stage3_run_summary = {
                    "termination_reason": "completed",
                    "selected_epoch": 2,
                }

            def evaluation(self, _args, _data, save_results, plot_cm):
                if save_results or plot_cm:
                    raise AssertionError("isolated A/B must not write formal results")
                candidate = bool(self.sada_token_masks[:, 2].any())
                return {
                    "ACC": 51.0 if candidate else 50.0,
                    "Novel_ACC": 41.0 if candidate else 40.0,
                }

        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            root = Path(directory)
            experiment = TinyExperiment(root)
            torch.save(
                {
                    "schema": experiment.paths_schema,
                    "model_state": {"weight": torch.tensor([[1.0]])},
                },
                experiment.paths.control_checkpoint_path,
            )
            torch.save(
                {
                    "schema": experiment.paths_schema,
                    "model_state": {"weight": torch.tensor([[2.0]])},
                },
                experiment.paths.checkpoint_path,
            )
            data = SimpleNamespace(
                train_semi_dataset=TensorDataset(
                    torch.ones(2, 4, dtype=torch.long),
                    torch.ones(2, 4, dtype=torch.long),
                    torch.zeros(2, 4, dtype=torch.long),
                    torch.zeros(2, dtype=torch.long),
                    torch.tensor([[1, 0, 0, 1], [1, 0, 0, 1]]),
                )
            )
            args = SimpleNamespace(
                seed=42,
                noise_ratio=0.35,
                num_train_epochs=2,
                internal_dataset="talkmoves",
                labeled_ratio=0.1,
                known_cls_ratio=0.5,
                input_strategy="CONTEXT",
                with_speaker=0,
                log_dir="formal/logs",
                model_dir="formal/models",
                visualization_dir="formal/visualizations",
                results_dir="formal/results",
                cache_dir="formal/cache",
                test_eval_every_epoch=1,
                view_strategy="SADA",
            )
            runner = Stage2EndToEndAB(
                args,
                data,
                nn.Linear(1, 1),
                TinyProvider(),
                experiment,
            )
            with patch(
                "experiments.stage2_ab_runner.SADAModelManager",
                TinyStage3Manager,
            ):
                summary = runner.run(
                    {
                        "calibration_gate_passed": True,
                        "ab_control": {
                            "role": "isolated_calibration_only_student",
                            "checkpoint": experiment.paths.control_checkpoint_path,
                            "checkpoint_format": "validation_bundle",
                        },
                    }
                )

            self.assertEqual(summary["status"], "completed")
            self.assertEqual(summary["candidate_minus_baseline"]["ACC"], 1.0)
            self.assertFalse(summary["masks"]["comparison"]["identical"])
            self.assertTrue(Path(runner.summary_path).is_file())

    @staticmethod
    def _write_record(root, seed, baseline_acc, candidate_acc, baseline_novel, candidate_novel):
        path = (
            Path(root)
            / f"run_s{seed}"
            / "stage3_ab"
            / "ep16_r0p35"
            / "stage3_ab_summary.json"
        )
        path.parent.mkdir(parents=True)
        record = {
            "schema": EXPECTED_SCHEMA,
            "status": "completed",
            "seed": seed,
            "noise_ratio": 0.35,
            "experiment": {
                "dataset": "talkmoves",
                "labeled_ratio": 0.1,
                "known_cls_ratio": 0.5,
                "input_strategy": "CONTEXT",
                "with_speaker": 0,
                "num_train_epochs": 16,
            },
            "masks": {"comparison": {"changed_sample_count": 10}},
            "arms": {
                "production_lifecycle_control_student": {
                    "results": {
                        "ACC": baseline_acc,
                        "Novel_ACC": baseline_novel,
                    }
                },
                "pairwise_full_data_refit_student": {
                    "results": {
                        "ACC": candidate_acc,
                        "Novel_ACC": candidate_novel,
                    }
                },
            },
        }
        path.write_text(json.dumps(record), encoding="utf-8")

    def test_multi_seed_gate_uses_paired_novel_and_overall_accuracy(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            for seed in (42, 43, 44):
                self._write_record(directory, seed, 55.0, 55.5, 40.0, 41.0)

            result = summarize(directory, minimum_seeds=3)

            self.assertTrue(result["promotion_gate_passed"])
            self.assertEqual(result["seed_count"], 3)
            self.assertAlmostEqual(
                result["mean_candidate_minus_baseline"]["Novel_ACC"], 1.0
            )

    def test_multi_seed_gate_rejects_overall_accuracy_regression(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            for seed in (42, 43, 44):
                self._write_record(directory, seed, 55.0, 54.9, 40.0, 41.0)

            result = summarize(directory, minimum_seeds=3)

            self.assertFalse(result["promotion_gate_passed"])
            self.assertFalse(result["promotion_gate"]["mean_acc_non_degraded"])


if __name__ == "__main__":
    unittest.main()
