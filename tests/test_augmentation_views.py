import unittest
from types import SimpleNamespace

import torch

from managers.sada_manager import SADAModelManager
from utils.augmentation import (
    AugmentationViewGenerator,
    select_ranked_word_mask,
)


class _DummyTokenizer:
    all_special_ids = [0, 1, 2]
    pad_token_id = 0

    def __len__(self):
        return 20

    def get_special_tokens_mask(self, values, already_has_special_tokens=True):
        return [int(int(value) in self.all_special_ids) for value in values]


class AugmentationViewTest(unittest.TestCase):
    def setUp(self):
        self.generator = AugmentationViewGenerator(_DummyTokenizer(), seed=17)
        self.ids = torch.tensor([[1, 3, 4, 5, 6, 2, 0]])

    def test_random_replace_respects_zero_and_full_ratio(self):
        unchanged = self.generator.random_token_replace(self.ids, 0.0)
        replaced = self.generator.random_token_replace(self.ids, 1.0)

        self.assertTrue(torch.equal(unchanged, self.ids))
        self.assertTrue(torch.equal(replaced[:, [0, 5, 6]], self.ids[:, [0, 5, 6]]))
        self.assertTrue(torch.all(replaced[:, 1:5] != self.ids[:, 1:5]))

    def test_random_swap_changes_the_requested_subset_only(self):
        swapped = self.generator.random_token_swap(self.ids, 0.5)
        changed = swapped.ne(self.ids)

        self.assertEqual(int(changed.sum()), 2)
        self.assertTrue(torch.equal(swapped[:, [0, 5, 6]], self.ids[:, [0, 5, 6]]))
        self.assertEqual(
            sorted(swapped[0, 1:5].tolist()),
            sorted(self.ids[0, 1:5].tolist()),
        )

    def test_random_swap_zero_ratio_is_identity(self):
        self.assertTrue(
            torch.equal(
                self.generator.random_token_swap(self.ids, 0.0),
                self.ids,
            )
        )

    def test_sada_gate_obeys_the_requested_total_ratio(self):
        probs = torch.arange(12, dtype=torch.float).unsqueeze(0)
        valid = torch.ones_like(probs)
        # Two-word current utterance is protected; ten context words carry the
        # remaining global budget.
        segments = torch.tensor([[1, 1] + [0] * 10])
        low = select_ranked_word_mask(
            probs,
            valid,
            ratio=0.25,
            word_segment_ids=segments,
        )
        high = select_ranked_word_mask(
            probs,
            valid,
            ratio=0.45,
            word_segment_ids=segments,
        )
        self.assertEqual(int(low.sum().item()), 3)
        self.assertEqual(int(high.sum().item()), 6)
        self.assertEqual(int(high[:, :2].sum().item()), 0)

    def test_sada_ratio_masks_are_nested_and_preserve_one_current_word(self):
        scores = torch.tensor([[0.3, 0.9, 0.8, 0.1, 0.7, 0.6, 0.2, 0.5]])
        valid = torch.ones_like(scores)
        segments = torch.tensor([[1, 1, 1, 0, 0, 0, 0, 0]])
        previous = torch.zeros_like(scores, dtype=torch.bool)
        counts = []
        for ratio in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45):
            selected = select_ranked_word_mask(
                scores,
                valid,
                ratio=ratio,
                word_segment_ids=segments,
            ).bool()
            self.assertTrue(torch.all(previous <= selected))
            self.assertLessEqual(int(selected[:, :3].sum()), 2)
            self.assertFalse(bool(selected[0, 0]))  # least-noisy current anchor
            previous = selected
            counts.append(int(selected.sum()))
        self.assertEqual(counts, sorted(counts))
        self.assertGreater(counts[-1], counts[0])

    def test_positive_ratio_masks_at_least_one_eligible_word(self):
        selected = select_ranked_word_mask(
            torch.tensor([[0.1, 0.2]]),
            torch.ones(1, 2),
            ratio=1e-6,
            word_segment_ids=torch.tensor([[1, 1]]),
        )
        self.assertEqual(int(selected.sum()), 1)

    def test_six_ratios_have_distinct_aggregate_budgets(self):
        word_counts = list(range(4, 20))
        width = max(word_counts)
        scores = torch.arange(width, dtype=torch.float).repeat(len(word_counts), 1)
        valid = torch.zeros_like(scores)
        segments = torch.zeros_like(scores, dtype=torch.long)
        for row, count in enumerate(word_counts):
            valid[row, :count] = 1
            segments[row, : min(2, count)] = 1

        totals = []
        previous = torch.zeros_like(valid, dtype=torch.bool)
        for ratio in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45):
            selected = select_ranked_word_mask(
                scores,
                valid,
                ratio,
                word_segment_ids=segments,
            ).bool()
            self.assertTrue(torch.all(previous <= selected))
            totals.append(int(selected.sum()))
            previous = selected
        self.assertEqual(len(set(totals)), 6)

    def test_ratio_controlled_methods_share_a_clean_anchor(self):
        manager = SADAModelManager.__new__(SADAModelManager)
        manager.with_speaker = True
        call_count = {"value": 0}

        def augmented_view(args, batch):
            call_count["value"] += 1
            return {
                "input_ids": torch.zeros_like(batch[0]),
                "attention_mask": batch[1].clone(),
                "token_type_ids": batch[2].clone(),
                "special_tokens_mask": batch[4].clone(),
                "speaker_ids": batch[6].clone(),
            }

        manager.build_input_view = augmented_view
        batch = (
            self.ids,
            torch.ones_like(self.ids),
            torch.zeros_like(self.ids),
            torch.zeros(1, dtype=torch.long),
            torch.zeros_like(self.ids),
            torch.zeros(1, dtype=torch.long),
            torch.zeros(1, dtype=torch.long),
        )

        for strategy in ("SADA", "random_mask", "random_replace", "random_swap"):
            call_count["value"] = 0
            view_one, view_two = manager.build_dual_views(
                SimpleNamespace(view_strategy=strategy), batch
            )
            self.assertEqual(call_count["value"], 1)
            self.assertTrue(torch.equal(view_one["input_ids"], torch.zeros_like(self.ids)))
            self.assertTrue(torch.equal(view_two["input_ids"], self.ids))

    def test_none_reuses_one_clean_forward_but_dropout_encodes_two_views(self):
        class DummyModel:
            def __init__(self):
                self.batch_sizes = []

            def __call__(self, view):
                size = int(view["input_ids"].size(0))
                self.batch_sizes.append(size)
                values = torch.arange(size, dtype=torch.float).unsqueeze(1)
                return {
                    "features": values,
                    "centroid_logits": torch.cat([values, values + 1], dim=1),
                    "centroids": torch.zeros(2, 1),
                }

        view = {
            "input_ids": self.ids,
            "attention_mask": torch.ones_like(self.ids),
        }
        manager = SADAModelManager.__new__(SADAModelManager)
        manager.model = DummyModel()
        manager.args = SimpleNamespace(view_strategy="none")
        logits_one, logits_two = manager._forward_training_views(view, view)
        self.assertEqual(manager.model.batch_sizes, [1])
        self.assertEqual(logits_one.data_ptr(), logits_two.data_ptr())

        manager.model = DummyModel()
        manager.args = SimpleNamespace(view_strategy="dropout")
        logits_one, logits_two = manager._forward_training_views(
            view, view
        )
        self.assertEqual(manager.model.batch_sizes, [2])
        self.assertFalse(torch.equal(logits_one, logits_two))


if __name__ == "__main__":
    unittest.main()
