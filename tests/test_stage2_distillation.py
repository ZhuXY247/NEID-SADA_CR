import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from managers.noise_manager import NoiseManager
from models.architectures import NoiseRanker
from utils.sequence_classification import SequenceClassificationExplainer
from utils.tools import TeacherWrapper
from utils.build_ml import (
    aggregate_token_attributions_by_spans,
    build_whole_word_token_spans,
    get_whole_word_attributions,
    validate_attribution_token_alignment,
)


class Stage2DistillationTest(unittest.TestCase):
    def test_teacher_visualization_is_a_bound_instance_method(self):
        manager = object.__new__(NoiseManager)
        manager.viz_count = 10
        # The early return avoids filesystem output; this call specifically
        # guards against accidentally decorating the self-taking method static.
        self.assertIsNone(manager.visualize_teacher_attribution(None, None))

    def test_teacher_wrapper_repeats_special_mask_and_speaker_for_ig_steps(self):
        class TinyBackbone(torch.nn.Module):
            base_model_prefix = "base_model"

            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(hidden_size=4)
                self.base_model = torch.nn.Identity()

        class TinyTeacher(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.device = torch.device("cpu")
                self.num_labels = 2
                self.classifier_num_labels = 2
                self.backbone = TinyBackbone()
                self.last_inputs = None

            def forward(self, inputs, **_kwargs):
                self.last_inputs = inputs
                return {"logits": torch.zeros(inputs["input_ids"].size(0), 2)}

        teacher = TinyTeacher()
        wrapper = TeacherWrapper(teacher)
        wrapper.set_auxiliary_inputs(
            special_tokens_mask=torch.tensor([1, 0, 1]),
            speaker_ids=torch.tensor(2),
        )
        wrapper(
            input_ids=torch.ones(4, 3, dtype=torch.long),
            attention_mask=torch.ones(4, 3, dtype=torch.long),
            token_type_ids=torch.zeros(4, 3, dtype=torch.long),
        )

        self.assertEqual(tuple(teacher.last_inputs["special_tokens_mask"].shape), (4, 3))
        self.assertEqual(teacher.last_inputs["speaker_ids"].tolist(), [2, 2, 2, 2])

    def test_all_special_tokens_are_removed_before_word_budget(self):
        attributions = np.array(
            [
                ["[CLS]", np.float32(0.0)],
                ["previous", np.float32(0.1)],
                ["[SEP]", np.float32(10.0)],
                ["current", np.float32(0.2)],
                ["[SEP]", np.float32(10.0)],
                ["next", np.float32(0.3)],
                ["[SEP]", np.float32(10.0)],
            ],
            dtype=object,
        )

        words = get_whole_word_attributions(
            attributions,
            special_token_positions={0, 2, 4, 6},
        )

        self.assertEqual(words[:, 0].tolist(), ["previous", "current", "next"])
        self.assertEqual(words[:, 2].tolist(), [[1], [3], [5]])

    def test_token_alignment_accepts_padding_but_rejects_retokenization(self):
        validate_attribution_token_alignment(
            torch.tensor([101, 10, 102, 0, 0]),
            torch.tensor([[101, 10, 102]]),
            torch.tensor([1, 1, 1, 0, 0]),
        )
        with self.assertRaisesRegex(ValueError, "first_mismatch=1"):
            validate_attribution_token_alignment(
                torch.tensor([101, 10, 102]),
                torch.tensor([[101, 11, 102]]),
            )

    def test_tokenized_ig_reference_masks_only_ordinary_tokens(self):
        input_ids = torch.tensor([[101, 10, 102, 11, 102]])
        special = torch.tensor([[1, 0, 1, 0, 1]])
        reference = SequenceClassificationExplainer.build_mask_reference(
            input_ids, special, mask_token_id=103
        )
        self.assertTrue(
            torch.equal(reference, torch.tensor([[101, 103, 102, 103, 102]]))
        )

    def test_speaker_marker_can_be_protected_without_becoming_special(self):
        input_ids = torch.tensor([[101, 91, 56, 93, 10, 102]])
        special = torch.tensor([[1, 0, 0, 0, 0, 1]], dtype=torch.bool)
        protected = torch.tensor([[0, 1, 1, 1, 0, 0]], dtype=torch.bool)
        reference = SequenceClassificationExplainer.build_mask_reference(
            input_ids, special | protected, mask_token_id=103
        )
        self.assertTrue(
            torch.equal(
                reference,
                torch.tensor([[101, 91, 56, 93, 103, 102]]),
            )
        )

    def test_canonical_word_spans_exclude_speaker_marker(self):
        tokenizer = SimpleNamespace(
            convert_ids_to_tokens=lambda _ids: [
                "[CLS]", "[", "t", "]", "learn", "##ing", "[SEP]"
            ]
        )
        spans = build_whole_word_token_spans(
            [101, 91, 56, 93, 10, 11, 102],
            [1, 0, 0, 0, 0, 0, 1],
            tokenizer,
            exclude_speaker_markers=True,
        )
        self.assertEqual(spans, [[4, 5]])

    def test_speaker_conditioned_ranker_requires_role_ids(self):
        ranker = NoiseRanker(
            hidden_size=4,
            use_transformer=False,
            with_speaker=True,
        )
        hidden = torch.randn(2, 3, 4)
        with self.assertRaisesRegex(ValueError, "requires speaker_ids"):
            ranker(
                hidden,
                attention_mask=torch.ones(2, 3),
                special_tokens_mask=torch.zeros(2, 3),
                word_spans=[[[0]], [[0]]],
            )
        scores, valid = ranker(
            hidden,
            attention_mask=torch.ones(2, 3),
            special_tokens_mask=torch.zeros(2, 3),
            word_spans=[[[0]], [[0]]],
            speaker_ids=torch.tensor([1, 2]),
        )
        self.assertEqual(tuple(scores.shape), (2, 1, 1))
        self.assertTrue(valid.bool().all())

    def test_word_importance_uses_mean_absolute_token_ig(self):
        importance = aggregate_token_attributions_by_spans(
            [0.8, -0.8, 0.1], [[0, 1], [2]]
        )
        self.assertTrue(np.allclose(importance, np.array([0.8, 0.1])))

    def test_pairwise_rank_loss_rewards_teacher_order(self):
        # Lower importance must receive a higher Student perturbation score.
        importances = torch.tensor([[[0.1], [0.3], [0.8]]])
        valid = torch.ones_like(importances)
        good, good_count = NoiseManager.samplewise_pairwise_rank_loss(
            torch.tensor([[[2.0], [1.0], [0.0]]]),
            importances,
            valid,
        )
        bad, bad_count = NoiseManager.samplewise_pairwise_rank_loss(
            torch.tensor([[[0.0], [1.0], [2.0]]]),
            importances,
            valid,
        )
        self.assertEqual(good_count, 1)
        self.assertEqual(bad_count, 1)
        self.assertLess(float(good), float(bad))

    def test_pairwise_loss_is_sample_balanced_and_skips_empty_rows(self):
        logits = torch.tensor(
            [[[0.2], [0.3]], [[0.8], [0.9]]], requires_grad=True
        )
        importances = torch.tensor([[[0.5], [0.5]], [[0.2], [0.8]]])
        valid = torch.tensor([[[0.0], [0.0]], [[1.0], [1.0]]])
        loss, count = NoiseManager.samplewise_pairwise_rank_loss(
            logits, importances, valid
        )
        self.assertEqual(count, 1)
        loss.backward()
        self.assertTrue(torch.equal(logits.grad[0], torch.zeros_like(logits.grad[0])))
        self.assertGreater(float(logits.grad[1].abs().sum()), 0.0)

    def test_dev_split_holds_out_complete_labels(self):
        labels = torch.tensor([0, 0, 1, 1, 2, 2])
        indices = torch.arange(labels.numel())
        dataset = TensorDataset(
            torch.zeros(6, 1, dtype=torch.long),
            torch.ones(6, 1, dtype=torch.long),
            torch.zeros(6, 1, dtype=torch.long),
            labels,
            torch.zeros(6, 1, dtype=torch.long),
            indices,
        )
        data = SimpleNamespace(
            train_labeled_full_dataloader=DataLoader(dataset, batch_size=2)
        )
        held_out = NoiseManager._build_mask_dev_indices(data, 0.2, seed=7)
        held_out_labels = {int(labels[index]) for index in held_out}
        self.assertEqual(len(held_out_labels), 1)
        for label in held_out_labels:
            expected = set(torch.nonzero(labels == label).squeeze(1).tolist())
            self.assertEqual(held_out, expected)

    def test_stratified_kfold_covers_each_usable_row_once(self):
        labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])
        indices = torch.arange(labels.numel())
        dataset = TensorDataset(
            torch.zeros(12, 1, dtype=torch.long),
            torch.ones(12, 1, dtype=torch.long),
            torch.zeros(12, 1, dtype=torch.long),
            labels,
            torch.zeros(12, 1, dtype=torch.long),
            indices,
        )
        data = SimpleNamespace(
            train_labeled_full_dataloader=DataLoader(dataset, batch_size=2)
        )
        folds = NoiseManager._build_stratified_calibration_folds(
            data, fold_count=3, seed=7
        )
        self.assertEqual(len(folds), 3)
        for label in (0, 1, 2):
            label_indices = set(indices[labels.eq(label)].tolist())
            fold_parts = [fold[label] for fold in folds]
            self.assertTrue(all(fold_parts))
            self.assertEqual(set().union(*fold_parts), label_indices)
            self.assertEqual(sum(len(part) for part in fold_parts), 4)

    def test_stratified_kfold_caps_at_smallest_label(self):
        labels = torch.tensor([0, 0, 1, 1, 1])
        indices = torch.arange(labels.numel())
        dataset = TensorDataset(
            torch.zeros(5, 1, dtype=torch.long),
            torch.ones(5, 1, dtype=torch.long),
            torch.zeros(5, 1, dtype=torch.long),
            labels,
            torch.zeros(5, 1, dtype=torch.long),
            indices,
        )
        data = SimpleNamespace(
            train_labeled_full_dataloader=DataLoader(dataset, batch_size=2)
        )
        folds = NoiseManager._build_stratified_calibration_folds(
            data, fold_count=5, seed=7
        )
        self.assertEqual(len(folds), 2)

    def test_calibration_dev_loss_uses_equal_label_weight(self):
        manager = object.__new__(NoiseManager)
        metrics_by_indices = {
            frozenset({10}): {
                "pairwise_rank_loss": 0.8,
                "pairwise_accuracy": 0.2,
                "sample_count": 1,
            },
            frozenset({20, 21}): {
                "pairwise_rank_loss": 0.4,
                "pairwise_accuracy": 0.6,
                "sample_count": 2,
            },
        }
        manager._evaluate_mask_student = (
            lambda _data, _targets, selected: metrics_by_indices[
                frozenset(selected)
            ]
        )
        metrics = manager._evaluate_label_macro_dev(
            None, {}, {0: {10}, 1: {20, 21}}
        )
        self.assertAlmostEqual(metrics["pairwise_rank_loss"], 0.6)
        self.assertAlmostEqual(metrics["pairwise_accuracy"], 0.4)
        self.assertEqual(metrics["sample_count"], 3)

    def test_step2_scheduler_has_one_epoch_warmup(self):
        total, warmup = NoiseManager._scheduler_step_plan(
            loader_steps=9, training_epochs=4
        )
        self.assertEqual(total, 36)
        self.assertEqual(warmup, 9)
        long_total, long_warmup = NoiseManager._scheduler_step_plan(
            loader_steps=9, training_epochs=100
        )
        self.assertEqual(long_total, 900)
        self.assertEqual(long_warmup, 9)


if __name__ == "__main__":
    unittest.main()
