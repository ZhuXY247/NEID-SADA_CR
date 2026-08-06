import unittest

import torch
import torch.nn.functional as F

from utils.centroid_refinement import (
    build_anchored_known_responsibilities,
    fixed_responsibility_distortion,
    known_soft_mean_m_step,
    reseed_unknown_rows,
    unknown_distance_diagnostics,
    unknown_occupancy_stats,
    unknown_soft_mean_m_step,
)


class KnownSoftMeanMStepTest(unittest.TestCase):
    def test_fixed_anchor_is_invariant_to_pseudo_sample_count(self):
        def build(pseudo_count):
            assignments = torch.zeros(pseudo_count + 2, 3)
            labels = torch.full((pseudo_count + 2,), -1, dtype=torch.long)
            labels[0] = 0
            labels[1] = 1
            assignments[0, 0] = 1.0
            assignments[1, 1] = 1.0
            assignments[2:, 0] = 1.0
            confidence = torch.ones(pseudo_count + 2)
            return build_anchored_known_responsibilities(
                assignments,
                labels,
                confidence,
                n_known=2,
                labeled_anchor_weight=0.5,
            )

        small, small_stats = build(1)
        large, large_stats = build(1000)
        self.assertAlmostEqual(
            float(small[0, 0] / small[:, 0].sum()), 0.5, places=6
        )
        self.assertAlmostEqual(
            float(large[0, 0] / large[:, 0].sum()), 0.5, places=6
        )
        self.assertEqual(small_stats["effective_labeled_fraction"], [0.5, 1.0])
        self.assertEqual(large_stats["effective_labeled_fraction"], [0.5, 1.0])
        self.assertEqual(small_stats["pseudo_missing_rows"], [1])
        self.assertEqual(large_stats["pseudo_missing_rows"], [1])
        self.assertTrue(torch.equal(small[:, 2], torch.zeros_like(small[:, 2])))
        self.assertTrue(torch.equal(large[:, 2], torch.zeros_like(large[:, 2])))

    def test_anchor_target_controls_known_m_step_direction(self):
        pseudo_count = 100
        features = torch.zeros(pseudo_count + 2, 2)
        features[0] = torch.tensor([1.0, 0.0])
        features[1] = torch.tensor([-1.0, 0.0])
        features[2:] = torch.tensor([0.0, 1.0])
        assignments = torch.zeros(pseudo_count + 2, 3)
        assignments[0, 0] = 1.0
        assignments[1, 1] = 1.0
        assignments[2:, 0] = 1.0
        labels = torch.full((pseudo_count + 2,), -1, dtype=torch.long)
        labels[0] = 0
        labels[1] = 1
        responsibilities, stats = build_anchored_known_responsibilities(
            assignments,
            labels,
            torch.ones(pseudo_count + 2),
            n_known=2,
            labeled_anchor_weight=0.5,
        )
        centroids = F.normalize(
            torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, -1.0]]), dim=1
        )
        updated, m_step_stats = known_soft_mean_m_step(
            features,
            responsibilities,
            centroids,
            n_known=2,
            centroid_ema=0.0,
        )

        expected = F.normalize(torch.tensor([1.0, 1.0]), dim=0)
        self.assertEqual(stats["raw_labeled_mass"], [1.0, 1.0])
        self.assertEqual(stats["raw_pseudo_mass"], [100.0, 0.0])
        self.assertTrue(m_step_stats["valid"])
        self.assertTrue(torch.allclose(updated[0], expected, atol=1e-6))
        self.assertTrue(torch.allclose(updated[1], centroids[1], atol=1e-6))
        self.assertTrue(torch.equal(updated[2], centroids[2]))
        self.assertLessEqual(
            m_step_stats["distortion_after"],
            m_step_stats["distortion_before"] + 1e-6,
        )

    def test_anchor_requires_labeled_evidence_for_every_known_class(self):
        with self.assertRaisesRegex(ValueError, "missing rows=\\[1\\]"):
            build_anchored_known_responsibilities(
                torch.tensor([[1.0, 0.0], [1.0, 0.0]]),
                torch.tensor([0, -1]),
                torch.ones(2),
                n_known=2,
                labeled_anchor_weight=0.5,
            )

    def test_anchor_weight_must_be_strictly_positive(self):
        with self.assertRaisesRegex(ValueError, "must be in \\(0, 1\\]"):
            build_anchored_known_responsibilities(
                torch.eye(2),
                torch.tensor([0, 1]),
                torch.ones(2),
                n_known=2,
                labeled_anchor_weight=0.0,
            )

    def test_hidden_known_responsibility_moves_known_row_with_point_one_step(self):
        features = F.normalize(
            torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]), dim=1
        )
        responsibilities = torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [0.8, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ]
        )
        centroids = F.normalize(
            torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, -1.0]]), dim=1
        )

        updated, stats = known_soft_mean_m_step(
            features,
            responsibilities,
            centroids,
            n_known=2,
            centroid_ema=0.9,
        )

        hidden_known_mean = F.normalize(
            torch.tensor([1.0, 0.8]), dim=0
        )
        expected = F.normalize(
            0.9 * centroids[0] + 0.1 * hidden_known_mean, dim=0
        )
        self.assertTrue(stats["valid"])
        self.assertAlmostEqual(stats["centroid_ema"], 0.9)
        self.assertTrue(torch.allclose(updated[0], expected, atol=1e-6))
        self.assertTrue(torch.equal(updated[1], centroids[1]))
        self.assertTrue(torch.equal(updated[2], centroids[2]))


class UnknownSoftMeanMStepTest(unittest.TestCase):
    def test_updates_every_positive_mass_unknown_row_with_one_ema(self):
        features = F.normalize(
            torch.tensor(
                [[1.0, 0.0], [0.0, 1.0], [0.1, 0.95], [-1.0, 0.0]]
            ),
            dim=1,
        )
        responsibilities = torch.tensor(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        )
        centroids = F.normalize(
            torch.tensor([[1.0, 0.0], [0.4, 0.9], [-0.8, 0.6]]), dim=1
        )

        updated, stats = unknown_soft_mean_m_step(
            features, responsibilities, centroids, n_known=1, centroid_ema=0.8
        )

        self.assertTrue(stats["valid"])
        self.assertEqual(stats["updated_rows"], [0, 1])
        self.assertEqual(stats["zero_mass_rows"], [])
        self.assertTrue(torch.equal(updated[0], centroids[0]))
        self.assertFalse(torch.equal(updated[1], centroids[1]))
        self.assertFalse(torch.equal(updated[2], centroids[2]))
        self.assertLessEqual(
            stats["distortion_after"], stats["distortion_before"] + 1e-6
        )

    def test_distance_never_freezes_or_backtracks_a_valid_update(self):
        features = F.normalize(torch.tensor([[1.0, 0.0], [0.995, 0.1]]), dim=1)
        responsibilities = torch.eye(2)
        centroids = F.normalize(torch.tensor([[0.0, 1.0], [-1.0, 0.0]]), dim=1)

        updated, stats = unknown_soft_mean_m_step(
            features, responsibilities, centroids, n_known=0, centroid_ema=0.0
        )

        self.assertTrue(stats["valid"])
        self.assertEqual(stats["updated_rows"], [0, 1])
        self.assertLess(
            stats["min_nn_distance_after"], stats["min_nn_distance_before"]
        )
        self.assertTrue(torch.allclose(updated, features))
        forbidden = {
            "accepted_alphas",
            "backtracking_per_row",
            "partial_rows",
            "frozen_rows",
            "violating_pairs",
        }
        self.assertTrue(forbidden.isdisjoint(stats))

    def test_zero_mass_row_is_reported_without_a_partial_policy(self):
        features = F.normalize(torch.tensor([[1.0, 0.0], [0.0, 1.0]]), dim=1)
        responsibilities = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        centroids = F.normalize(torch.tensor([[0.5, 0.5], [-1.0, 0.0]]), dim=1)

        updated, stats = unknown_soft_mean_m_step(
            features, responsibilities, centroids, n_known=0, centroid_ema=0.8
        )

        self.assertEqual(stats["zero_mass_rows"], [1])
        self.assertTrue(torch.equal(updated[1], centroids[1]))

    def test_fixed_q_distortion_is_never_committed_when_invalid(self):
        features = torch.tensor([[1.0, 0.0]])
        responsibilities = torch.tensor([[1.0]])
        centroids = torch.tensor([[1.0, 0.0]])
        updated, stats = unknown_soft_mean_m_step(
            features,
            responsibilities,
            centroids,
            n_known=0,
            numerical_tolerance=0.0,
        )
        self.assertTrue(stats["valid"])
        self.assertAlmostEqual(stats["centroid_ema"], 0.9)
        self.assertEqual(
            float(fixed_responsibility_distortion(features, responsibilities, updated)),
            0.0,
        )


class UnknownRecoveryTest(unittest.TestCase):
    def test_reseed_uses_exact_controller_rows_and_keeps_known_fixed(self):
        features = F.normalize(
            torch.tensor([[1.0, 0.0], [0.95, 0.05], [-1.0, 0.0], [0.0, 1.0]]),
            dim=1,
        )
        responsibilities = torch.zeros(4, 3)
        responsibilities[:2, 0] = 1.0
        centroids = F.normalize(
            torch.tensor([[1.0, 0.0], [-1.0, 0.0], [-1.0, 0.0]]), dim=1
        )

        reseeded, stats = reseed_unknown_rows(
            features, responsibilities, centroids, n_known=1, unknown_rows=[0]
        )

        self.assertEqual([item["unknown_row"] for item in stats["reseeded"]], [0])
        self.assertTrue(torch.equal(reseeded[0], centroids[0]))
        self.assertLess(float(reseeded[1] @ reseeded[2]), 0.98)

    def test_reseed_has_no_distance_floor_rejection(self):
        features = F.normalize(torch.tensor([[-1.0, 0.0], [-0.99, 0.01]]), dim=1)
        responsibilities = torch.tensor([[0.0, 1.0], [0.0, 1.0]])
        centroids = F.normalize(torch.tensor([[1.0, 0.0], [-1.0, 0.0]]), dim=1)

        _, stats = reseed_unknown_rows(
            features,
            responsibilities,
            centroids,
            n_known=0,
            unknown_rows=[0],
            max_relative_distortion=10.0,
        )

        reasons = {item["reason"] for item in stats["reseed_rejected"]}
        self.assertNotIn("separation_floor", reasons)


class UnknownCentroidDiagnosticTest(unittest.TestCase):
    def test_distance_diagnostics_are_read_only(self):
        centroids = F.normalize(
            torch.tensor([[1.0, 0.0], [0.98, 0.2], [-1.0, 0.0]]), dim=1
        )
        diagnostics = unknown_distance_diagnostics(centroids)
        self.assertLess(diagnostics["min_nn_distance"], 0.5)
        self.assertGreater(diagnostics["max_nn_cosine"], 0.75)
        self.assertEqual(
            set(diagnostics), {"min_nn_distance", "max_nn_cosine"}
        )

    def test_unknown_occupancy_statistics_match_observed_distribution(self):
        stats = unknown_occupancy_stats([804, 1375, 5634, 342, 334])
        self.assertAlmostEqual(sum(stats["conditional_shares"]), 1.0)
        self.assertAlmostEqual(stats["effective_k"], 2.8486, places=3)
        self.assertAlmostEqual(stats["top1_share"], 0.6637, places=3)

    def test_unknown_occupancy_reports_hard_zero_rows(self):
        stats = unknown_occupancy_stats([3.0, 0.0, 1.0, 0.0])
        self.assertEqual(stats["hard_zero"], [1, 3])
        self.assertEqual(stats["hard_zero_count"], 2)


if __name__ == "__main__":
    unittest.main()
