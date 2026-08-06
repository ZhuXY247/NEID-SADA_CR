import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from experiments.stage2_validation import (
    Stage2ValidationExperiment,
    Stage2ValidationPaths,
    choose_candidate,
    parse_architectures,
)


class Stage2ValidationIsolationTest(unittest.TestCase):
    def test_candidate_selection_has_one_primary_metric(self):
        candidates = {
            "transformer": {
                "best_metrics": {
                    "pairwise_rank_loss": 0.30,
                    "spearman": 0.10,
                }
            },
        }
        self.assertEqual(choose_candidate(candidates), "transformer")


def _path_args(tmp_path, noise_ratio):
    return SimpleNamespace(
        internal_dataset="talkmoves",
        internal_max_seq_length=100,
        known_cls_ratio=0.5,
        labeled_ratio=0.1,
        seed=42,
        bert_model="./model/bert-base-uncased",
        tokenizer="./model/bert-base-uncased",
        feat_dim=256,
        input_strategy="CONTEXT",
        with_speaker=0,
        context_fusion_enabled=1,
        external_pretrain_enabled=0,
        external_dataset="clinc",
        external_max_seq_length=30,
        num_pretrain_epochs=100,
        lr_pre=5e-5,
        pretrain_batch_size=32,
        pretrain_grad_accum_steps=2,
        warmup_proportion=0.1,
        wait_patient=20,
        internal_pretrain_patience=5,
        repr_warmup_epochs=3,
        repr_warmup_schedule_epochs=8,
        lr_repr_warmup=1e-5,
        repr_warmup_temp=0.07,
        repr_warmup_discovery_weight=1.0,
        repr_warmup_sup_weight=0.35,
        repr_warmup_ce_weight=0.1,
        train_batch_size=96,
        grad_clip=1.0,
        attribution_target="true_margin",
        view_strategy="SADA",
        noise_ratio=noise_ratio,
        use_transformer_student=1,
        student_num_heads=4,
        student_num_layers=2,
        num_distillate_epochs=100,
        lr_distill=1e-3,
        distillation_patience=8,
        distillation_rank_margin=0.1,
        sada_mask_dev_ratio=0.1,
        distillation_batch_size=128,
        model_dir=str(tmp_path / "formal_models"),
        stage2_validation_dir=str(tmp_path / "isolated"),
    )


class Stage2ValidationPathTest(unittest.TestCase):
    def test_candidate_paths_are_isolated_and_ratio_independent(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            tmp_path = Path(directory)
            first = Stage2ValidationPaths.from_args(
                _path_args(tmp_path, 0.20), ("transformer",)
            )
            second = Stage2ValidationPaths.from_args(
                _path_args(tmp_path, 0.45), ("transformer",)
            )

            self.assertEqual(first.fingerprint, second.fingerprint)
            self.assertTrue(Path(first.run_dir).is_relative_to(tmp_path / "isolated"))
            self.assertFalse(
                Path(first.checkpoint_path).is_relative_to(tmp_path / "formal_models")
            )

    def test_isolated_launcher_never_calls_the_production_entry(self):
        root = Path(__file__).resolve().parents[1]
        launcher = (root / "NEID_stage2_validate.sh").read_text(encoding="utf-8")
        entry = (root / "stage2_validate.py").read_text(encoding="utf-8")
        ab_runner = (root / "experiments" / "stage2_ab_runner.py").read_text(
            encoding="utf-8"
        )

        self.assertIn("stage2_validate.py", launcher)
        self.assertNotIn("main.py", launcher)
        self.assertNotIn("_run_stage3_training_eval", entry)
        self.assertNotIn("cache_stage3_token_masks", entry)
        self.assertIn("Stage2EndToEndAB", entry)
        self.assertIn("test_eval_every_epoch = 0", ab_runner)

    def test_architecture_parser_rejects_implicit_experiment_growth(self):
        self.assertEqual(
            parse_architectures("transformer"), ("transformer",)
        )
        with self.assertRaisesRegex(ValueError, "fixes the architecture"):
            parse_architectures("transformer,mlp")

    def test_calibration_then_refit_runs_on_all_cached_ig_rows(self):
        class TinyBackbone(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(hidden_size=4)
                self.embedding = nn.Embedding(32, 4)

            def forward(self, input_ids, **_kwargs):
                hidden = self.embedding(input_ids)
                return SimpleNamespace(hidden_states=(hidden,))

        class TinyTeacher(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = TinyBackbone()

        class TinyData:
            def __init__(self):
                tensors = TensorDataset(
                    torch.tensor(
                        [
                            [1, 5, 6, 2],
                            [1, 7, 8, 2],
                            [1, 9, 10, 2],
                            [1, 11, 12, 2],
                        ]
                    ),
                    torch.ones(4, 4, dtype=torch.long),
                    torch.tensor([[0, 1, 1, 0]] * 4),
                    torch.tensor([0, 0, 1, 1]),
                    torch.tensor(
                        [
                            [1, 1, 1, 1],
                            [1, 0, 0, 1],
                            [1, 0, 0, 1],
                            [1, 0, 0, 1],
                        ]
                    ),
                    torch.arange(4),
                )
                self.train_labeled_full_dataloader = DataLoader(tensors, batch_size=4)
                self.train_distillation_dataloader = DataLoader(
                    tensors, batch_size=2, shuffle=False
                )

            def set_epoch(self, _epoch):
                return None

        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            args = _path_args(Path(directory), 0.20)
            args.device = torch.device("cpu")
            args.distributed = False
            args.sada_mask_dev_ratio = 0.5
            args.num_distillate_epochs = 1
            args.distillation_patience = 1
            args.student_num_heads = 2
            args.student_num_layers = 1
            args.stage2_validation_dir = str(Path(directory) / "isolated")
            cached = {
                index: {
                    "word_spans": [[1], [2]],
                    "word_importances": torch.tensor([1 / 3, 2 / 3]),
                }
                for index in range(4)
            }
            cached[0] = {
                "word_spans": [],
                "word_importances": torch.zeros(0),
            }
            provider = SimpleNamespace(
                teacher_model=TinyTeacher(),
                student_model=None,
                optimizer=None,
                scheduler=None,
                device=torch.device("cpu"),
                cache_teacher_scores=lambda _data: cached,
            )
            data = TinyData()
            experiment = Stage2ValidationExperiment(
                args, data, provider, ("transformer",)
            )
            summary = experiment.run()

            calibration = summary["candidates"]["transformer"]
            self.assertEqual(calibration["best_epoch"], 1)
            self.assertFalse(
                calibration["calibration_weights_used_for_candidate"]
            )
            self.assertTrue(calibration["retained_only_as_ab_control"])
            self.assertTrue(Path(calibration["control_checkpoint"]).is_file())
            self.assertEqual(summary["refit"]["epochs"], 1)
            self.assertEqual(
                summary["refit"][
                    "all_known_train_diagnostics_not_used_for_selection"
                ]["sample_count"],
                len(cached) - 1,
            )
            self.assertTrue(summary["calibration_gate_passed"])
            self.assertEqual(summary["data_lifecycle"]["empty_ig_target_count"], 1)
            self.assertTrue(Path(experiment.paths.summary_path).is_file())
            bundle = torch.load(experiment.paths.checkpoint_path, map_location="cpu")
            self.assertEqual(bundle["refit_sample_count"], len(cached))
            self.assertEqual(bundle["refit_supervised_target_count"], len(cached) - 1)
            self.assertEqual(bundle["architecture"], "transformer")


if __name__ == "__main__":
    unittest.main()
