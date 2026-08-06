import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from models.architectures import CLBert


class _DummyEncoder(torch.nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.embedding = torch.nn.Embedding(32, hidden_size)

    def forward(self, input_ids, **kwargs):
        sequence = self.embedding(input_ids)
        return SimpleNamespace(hidden_states=[sequence], attentions=None)


class _DummyMaskedLM(torch.nn.Module):
    base_model_prefix = "base_model"

    def __init__(self, hidden_size=6):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.base_model = _DummyEncoder(hidden_size)


class CLBertPhaseBoundaryTest(unittest.TestCase):
    def test_known_classifier_and_discovery_centroids_have_separate_cardinality(self):
        with patch(
            "models.architectures.AutoModelForMaskedLM.from_pretrained",
            side_effect=lambda *_: _DummyMaskedLM(),
        ):
            model = CLBert(
                "dummy",
                device=torch.device("cpu"),
                feat_dim=4,
                num_labels=7,
                classifier_num_labels=3,
            )
            representation_model = CLBert(
                "dummy",
                device=torch.device("cpu"),
                feat_dim=4,
                num_labels=3,
                classifier_num_labels=3,
                enable_centroids=False,
            )
            speaker_model = CLBert(
                "dummy",
                device=torch.device("cpu"),
                feat_dim=4,
                num_labels=3,
                classifier_num_labels=3,
                with_speaker=True,
                enable_centroids=False,
            )

        batch = {
            "input_ids": torch.tensor([[1, 2, 3], [4, 5, 6]]),
            "attention_mask": torch.ones(2, 3, dtype=torch.long),
            "token_type_ids": torch.zeros(2, 3, dtype=torch.long),
            "special_tokens_mask": torch.zeros(2, 3, dtype=torch.long),
        }
        representation = model(batch, forward_mode="representation")
        known = model(batch, forward_mode="known")
        discovery = model(batch, forward_mode="discovery")

        self.assertNotIn("logits", representation)
        self.assertNotIn("centroid_logits", representation)
        self.assertEqual(tuple(known["logits"].shape), (2, 3))
        self.assertNotIn("centroid_logits", known)
        self.assertEqual(tuple(discovery["logits"].shape), (2, 3))
        self.assertEqual(tuple(discovery["centroid_logits"].shape), (2, 7))
        self.assertIsNone(representation_model.centroid_head)
        self.assertFalse(representation_model.context_pooler.use_role_embedding)
        self.assertTrue(speaker_model.context_pooler.use_role_embedding)
        self.assertEqual(
            tuple(
                representation_model(batch, forward_mode="known")["logits"].shape
            ),
            (2, 3),
        )
        with self.assertRaisesRegex(RuntimeError, "does not own discovery"):
            representation_model(batch, forward_mode="discovery")


if __name__ == "__main__":
    unittest.main()
