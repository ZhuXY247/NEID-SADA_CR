import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from managers.representation_warmup_manager import RepresentationWarmupManager


class RepresentationWarmupTest(unittest.TestCase):
    @staticmethod
    def _dummy_model():
        class DummyWarmupModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = torch.nn.Module()
                self.backbone.base_model = torch.nn.Linear(3, 3)
                self.context_pooler = torch.nn.Linear(3, 3)
                self.head = torch.nn.Linear(3, 2)
                self.classifier = torch.nn.Linear(3, 4)

        model = DummyWarmupModel()
        model.backbone.base_model.requires_grad_(False)
        return model

    def test_optimizer_only_updates_calibration_heads(self):
        manager = RepresentationWarmupManager.__new__(
            RepresentationWarmupManager
        )
        manager.model = self._dummy_model()
        manager.num_train_optimization_steps = 80

        optimizer, _ = manager.get_optimizer(
            SimpleNamespace(lr_repr_warmup=1e-5, warmup_proportion=0.1)
        )
        optimized = {
            id(parameter)
            for group in optimizer.param_groups
            for parameter in group["params"]
        }
        expected = {
            id(parameter)
            for name, parameter in manager.model.named_parameters()
            if not name.startswith("backbone.")
        }

        self.assertEqual(optimized, expected)
        self.assertTrue(
            optimized.isdisjoint(
                id(parameter)
                for parameter in manager.model.backbone.parameters()
            )
        )
        self.assertEqual(
            {group["initial_lr"] for group in optimizer.param_groups},
            {1e-5},
        )

    def test_instance_objective_reuses_validated_all_sample_supcon_path(self):
        source = Path(
            "managers/representation_warmup_manager.py"
        ).read_text(encoding="utf-8")
        self.assertIn("loss_instance = raw.loss_cl(", source)
        self.assertIn("label=torch.arange(", source)
        self.assertNotIn("features[unlabeled_mask]", source)
        self.assertNotIn("neighbor_alignment", source)

    def test_checkpoint_selection_uses_exact_best_known_dev_score(self):
        source = Path(
            "managers/representation_warmup_manager.py"
        ).read_text(encoding="utf-8")
        self.assertIn("selection_score > selected_score", source)
        self.assertNotIn("selection_tolerance", source)


if __name__ == "__main__":
    unittest.main()
