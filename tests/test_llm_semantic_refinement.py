import unittest

import torch

from utils.cluster_refinement import LLMSemanticRefiner


class LLMSemanticRefinementTest(unittest.TestCase):
    def test_hard_selection_is_balanced_per_unknown_cluster(self):
        assignments = torch.tensor(
            [
                [0.45, 0.05, 0.30, 0.20],
                [0.10, 0.10, 0.55, 0.25],
                [0.40, 0.10, 0.20, 0.30],
                [0.05, 0.05, 0.20, 0.70],
            ]
        )
        selected = LLMSemanticRefiner.select_hard_unknown_samples(
            assignments,
            torch.arange(10, 14),
            n_known=2,
            samples_per_cluster=1,
        )
        homes = sorted(item["home_cluster_id"] for item in selected)
        self.assertEqual(homes, [2, 3])
        self.assertEqual(len({item["dataset_index"] for item in selected}), 2)

    def test_zero_semantic_weights_reduce_to_geometric_cost(self):
        features = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        centroids = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
        semantic = torch.tensor([[0.0, 1.0], [0.0, -1.0]])
        actual = LLMSemanticRefiner.hybrid_assignment_costs(
            features,
            centroids,
            semantic,
            cohesion_weight=0.0,
            neighbour_weight=0.0,
        )
        expected = (2.0 - 2.0 * features @ centroids.T).clamp_min(0.0)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
