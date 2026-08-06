import types
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from data_modules.data_manager import DatasetProcessor
from managers.sada_manager import SADAModelManager, stage3_scheduler_steps
from models.architectures import CurrentContextPooler
from models.centroid_head import CentroidHead
from pipeline.runner import (
    _hydrate_eval_args_from_training_config,
    _run_stage3_eval_only,
)
from utils.augmentation import select_ranked_word_mask
from utils.assignment_statistics import (
    known_conditional_confidence,
    unknown_conditional_confidence,
)
from utils.samplers import TwoStreamBatchSampler
from utils.semantic_pairs import (
    build_reciprocal_semantic_pairs,
)
from utils.tools import (
    constrained_clustering_score,
    detailed_clustering_score,
    open_set_branch_diagnostics,
    unmerged_centroid_redundancy_diagnostics,
)
from utils.unknown_k import estimate_active_unknown_set
from utils.prototype_grouping import (
    PrototypeGroupingState,
    aggregate_group_probabilities,
    assignment_affinity_components,
    group_assignment_affinity_components,
    reciprocal_best_group_candidates,
    semantic_pair_micro_affinity,
    semantic_pair_group_affinity,
    weighted_representing_instance_affinity,
)
from utils.unknown_cluster_health import (
    UnknownClusterHealthController,
    UnknownCapacitySnapshot,
    unknown_semantic_score,
)


class Stage3StabilityTest(unittest.TestCase):
    def test_stage3_warmup_is_independent_of_global_ratio_and_train_horizon(self):
        args = types.SimpleNamespace(
            num_train_epochs=16,
            stage3_warmup_epochs=2.0,
            warmup_proportion=0.1,
        )
        total_16, warmup_16 = stage3_scheduler_steps(args, steps_per_epoch=445)
        args.num_train_epochs = 50
        args.warmup_proportion = 0.99
        total_50, warmup_50 = stage3_scheduler_steps(args, steps_per_epoch=445)

        self.assertEqual(total_16, 7120)
        self.assertEqual(total_50, 22250)
        self.assertEqual(warmup_16, 890)
        self.assertEqual(warmup_50, 890)

    def test_eval_only_restores_training_identity_but_keeps_runtime_paths(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            run_dir = Path(directory) / "model" / "experiment"
            bundle_dir = run_dir / "stage3_final"
            (bundle_dir / "backbone").mkdir(parents=True)
            (bundle_dir / "stage3_components.pt").touch()
            (bundle_dir / "inference_config.json").write_text(
                "{}", encoding="utf-8"
            )
            (bundle_dir / "tokenizer_config.json").write_text(
                "{}", encoding="utf-8"
            )
            (run_dir / "run_config.json").write_text(
                '{"training_config":{"noise_ratio":0.25,'
                '"semantic_pair_neighbor_k":50}}',
                encoding="utf-8",
            )
            args = types.SimpleNamespace(
                stage3_eval_only=1,
                stage3_eval_model_dir=str(bundle_dir),
                log_dir="runtime/logs",
                model_dir="runtime/models",
                visualization_dir="runtime/visualizations",
                results_dir="runtime/results",
                cache_dir="runtime/cache",
                gpu_ids="0",
                local_rank=0,
                distributed=False,
                noise_ratio=0.35,
                semantic_pair_neighbor_k=10,
            )
            resolved, run_config_path = (
                _hydrate_eval_args_from_training_config(args)
            )
            self.assertEqual(resolved, str(bundle_dir.resolve()))
            self.assertEqual(run_config_path, str(run_dir / "run_config.json"))
            self.assertEqual(args.noise_ratio, 0.25)
            self.assertEqual(args.semantic_pair_neighbor_k, 50)
            self.assertEqual(args.model_dir, "runtime/models")
            self.assertEqual(args.stage3_eval_only, 1)

    def test_eval_only_runner_never_constructs_or_trains_manager(self):
        events = []

        class EvalOnlyManager:
            def __init__(self, *_args, **_kwargs):
                raise AssertionError("eval-only must bypass training construction")

            @classmethod
            def from_inference_bundle(cls, args, data, bundle_dir):
                instance = object.__new__(cls)
                instance.source = (args, data, bundle_dir)
                events.append("loaded")
                return instance

            def train(self, *_args, **_kwargs):
                raise AssertionError("eval-only must never call train")

            def evaluation(self, _args, _data, save_results):
                self.assert_source = self.source
                events.append(("evaluated", save_results))
                return {"ACC": 12.5}

        with patch("pipeline.runner.barrier"):
            results = _run_stage3_eval_only(
                object(), object(), EvalOnlyManager, "/tmp/stage3_final"
            )
        self.assertEqual(results, {"ACC": 12.5})
        self.assertEqual(events, ["loaded", ("evaluated", True)])

    def test_group_probability_sum_preserves_known_singletons_and_gradients(self):
        probabilities = torch.tensor(
            [[0.2, 0.1, 0.3, 0.15, 0.25]], requires_grad=True
        )
        grouped = aggregate_group_probabilities(
            probabilities, torch.tensor([0, 0, 1]), n_known=2
        )
        expected = torch.tensor([[0.2, 0.1, 0.45, 0.25]])
        self.assertTrue(torch.allclose(grouped, expected, atol=1e-7))
        self.assertTrue(torch.allclose(grouped.sum(dim=1), torch.ones(1)))
        grouped[:, 2].sum().backward()
        self.assertTrue(
            torch.allclose(
                probabilities.grad,
                torch.tensor([[0.0, 0.0, 1.0, 1.0, 0.0]]),
            )
        )

    def test_grouping_uses_common_novel_samples_and_ignores_hidden_known(self):
        novel_assignments = torch.tensor(
            [
                [0.02, 0.48, 0.48, 0.02],
                [0.02, 0.45, 0.50, 0.03],
            ]
        )
        base = group_assignment_affinity_components(
            novel_assignments,
            novelty=torch.tensor([0.9, 0.8]),
            reliability=torch.ones(2),
            n_known=1,
            group_ids=torch.arange(3),
            min_novelty=0.5,
        )
        with_hidden_known = group_assignment_affinity_components(
            torch.cat(
                [novel_assignments, torch.tensor([[0.95, 0.02, 0.02, 0.01]])]
            ),
            novelty=torch.tensor([0.9, 0.8, 0.1]),
            reliability=torch.ones(3),
            n_known=1,
            group_ids=torch.arange(3),
            min_novelty=0.5,
        )
        self.assertGreater(float(base.affinity[0, 1]), 0.9)
        self.assertTrue(
            torch.allclose(base.affinity, with_hidden_known.affinity)
        )
        self.assertTrue(torch.allclose(base.common, with_hidden_known.common))

    def test_grouping_never_invents_support_from_zero_unknown_mass(self):
        affinity, common, support = weighted_representing_instance_affinity(
            torch.tensor([[1.0, 0.0, 0.0]]),
            novelty=torch.ones(1),
            reliability=torch.ones(1),
            n_known=1,
            topk=2,
            min_novelty=0.0,
        )
        self.assertTrue(torch.equal(support, torch.zeros_like(support)))
        self.assertTrue(torch.equal(common, torch.zeros_like(common)))
        self.assertTrue(torch.equal(affinity, torch.zeros_like(affinity)))

    def test_overlap_affinity_preserves_tail_containment_evidence(self):
        tail = torch.tensor([[0.0, 0.5, 0.5]]).repeat(10, 1)
        head = torch.tensor([[0.0, 1.0, 0.0]]).repeat(90, 1)
        assignments = torch.cat([tail, head], dim=0)
        components = group_assignment_affinity_components(
            assignments,
            novelty=torch.ones(100),
            reliability=torch.ones(100),
            n_known=1,
            group_ids=torch.arange(2),
            min_novelty=0.5,
            overlap_weight=0.7,
        )
        self.assertEqual(float(components.common[0, 1]), 5.0)
        self.assertEqual(float(components.support[1]), 5.0)
        self.assertAlmostEqual(float(components.overlap[0, 1]), 1.0)
        self.assertLess(float(components.weighted_jaccard[0, 1]), 0.1)
        self.assertGreater(float(components.affinity[0, 1]), 0.7)

    def test_assignment_components_expose_overlap_and_jaccard_separately(self):
        tail = torch.tensor([[0.0, 0.5, 0.5]]).repeat(10, 1)
        head = torch.tensor([[0.0, 1.0, 0.0]]).repeat(90, 1)
        components = group_assignment_affinity_components(
            torch.cat([tail, head], dim=0),
            novelty=torch.ones(100),
            reliability=torch.ones(100),
            n_known=1,
            group_ids=torch.arange(2),
            min_novelty=0.5,
            overlap_weight=0.7,
        )
        self.assertAlmostEqual(float(components.overlap[0, 1]), 1.0)
        self.assertAlmostEqual(
            float(components.weighted_jaccard[0, 1]), 5.0 / 95.0
        )
        self.assertGreater(float(components.affinity[0, 1]), 0.7)

    def test_low_jaccard_containment_can_merge_without_a_hard_floor(self):
        tail = torch.tensor([[0.0, 0.5, 0.5]]).repeat(10, 1)
        head = torch.tensor([[0.0, 1.0, 0.0]]).repeat(90, 1)
        state = PrototypeGroupingState(num_unknown=2)
        update = state.step(
            torch.cat([tail, head], dim=0),
            novelty=torch.ones(100),
            reliability=torch.ones(100),
            n_known=1,
            epoch=0,
            enabled=True,
            min_novelty=0.5,
            assignment_overlap_weight=0.7,
            merge_threshold=0.5,
            min_common_mass=1.0,
            min_relative_margin=0.1,
            preference_patience=1,
            warmup_epochs=0,
            semantic_enabled=False,
        )
        self.assertEqual(update.group_count, 1)
        self.assertEqual(update.assignment_accepted_group_pairs, (((0,), (1,)),))

    def test_assignment_margin_defers_an_ambiguous_chain(self):
        left = torch.tensor([[0.01, 0.49, 0.49, 0.01]]).repeat(2, 1)
        right = torch.tensor([[0.01, 0.01, 0.49, 0.49]]).repeat(2, 1)
        state = PrototypeGroupingState(num_unknown=3)
        update = state.step(
            torch.cat([left, right], dim=0),
            novelty=torch.ones(4),
            reliability=torch.ones(4),
            n_known=1,
            epoch=0,
            enabled=True,
            min_novelty=0.5,
            assignment_overlap_weight=0.3,
            merge_threshold=0.5,
            min_common_mass=1.0,
            min_relative_margin=0.1,
            preference_patience=1,
            warmup_epochs=0,
            semantic_enabled=False,
        )
        self.assertEqual(update.assignment_candidate_edges, 1)
        self.assertEqual(update.assignment_proposed_edges, 0)
        self.assertEqual(update.assignment_accepted_edges, 0)
        self.assertEqual(update.group_count, 3)
        self.assertEqual(update.assignment_decisions[0]["decision"], "defer")

    def test_group_affinity_dilutes_one_spurious_micro_bridge(self):
        bridge = torch.tensor([[0.0, 0.5, 0.0, 0.5, 0.0]]).repeat(10, 1)
        left_support = torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0]]).repeat(90, 1)
        right_support = torch.tensor([[0.0, 0.0, 0.0, 0.0, 1.0]]).repeat(90, 1)
        components = group_assignment_affinity_components(
            torch.cat([bridge, left_support, right_support]),
            novelty=torch.ones(190),
            reliability=torch.ones(190),
            n_known=1,
            group_ids=torch.tensor([0, 0, 1, 1]),
            min_novelty=0.5,
            overlap_weight=0.7,
        )
        self.assertLess(float(components.affinity[0, 1]), 0.1)

    def test_reciprocal_ranking_reports_a_small_runner_up_margin(self):
        candidates = reciprocal_best_group_candidates(
            affinity=torch.tensor(
                [
                    [0.0, 0.56, 0.55],
                    [0.56, 0.0, 0.20],
                    [0.55, 0.20, 0.0],
                ]
            ),
            common=torch.ones(3, 3) - torch.eye(3),
            merge_threshold=0.5,
            min_common_mass=0.5,
        )
        self.assertEqual(len(candidates), 1)
        self.assertLess(candidates[0].left_margin, 0.02)
        self.assertGreater(candidates[0].right_margin, 0.6)

    def test_new_group_requires_a_fresh_reciprocal_preference_streak(self):
        state = PrototypeGroupingState(num_unknown=3)
        common_kwargs = dict(
            enabled=True,
            min_novelty=0.5,
            assignment_overlap_weight=0.7,
            merge_threshold=0.5,
            min_common_mass=0.1,
            min_relative_margin=0.1,
            preference_patience=2,
            warmup_epochs=0,
            semantic_enabled=False,
        )
        first_assignments = torch.tensor([[0.0, 0.5, 0.5, 0.0]]).repeat(4, 1)
        waiting = state.step(
            first_assignments, torch.ones(4), torch.ones(4), 1, 0,
            **common_kwargs,
        )
        self.assertEqual(waiting.group_count, 3)
        first = state.step(
            first_assignments, torch.ones(4), torch.ones(4), 1, 1,
            **common_kwargs,
        )
        self.assertEqual(first.group_count, 2)

        next_assignments = torch.tensor([[0.0, 0.25, 0.25, 0.5]]).repeat(4, 1)
        blocked = state.step(
            next_assignments, torch.ones(4), torch.ones(4), 1, 2,
            **common_kwargs,
        )
        self.assertEqual(blocked.group_count, 2)
        self.assertEqual(blocked.assignment_accepted_edges, 0)
        released = state.step(
            next_assignments, torch.ones(4), torch.ones(4), 1, 3,
            **common_kwargs,
        )
        self.assertEqual(released.group_count, 1)
        self.assertEqual(released.assignment_accepted_edges, 1)
        self.assertEqual(released.accepted_group_max_degree, 1)

    def test_grouping_merges_logically_without_moving_centroids(self):
        state = PrototypeGroupingState(num_unknown=3)
        assignments = torch.tensor(
            [[0.01, 0.45, 0.45, 0.09], [0.01, 0.48, 0.46, 0.05]]
        )
        kwargs = dict(
            enabled=True,
            min_novelty=0.5,
            merge_threshold=0.5,
            min_common_mass=0.5,
            min_relative_margin=0.1,
            preference_patience=1,
            warmup_epochs=0,
            freeze_epoch=0,
            stability_patience=3,
            semantic_enabled=False,
        )
        update = state.step(
            assignments,
            novelty=torch.ones(2),
            reliability=torch.ones(2),
            n_known=1,
            epoch=0,
            **kwargs,
        )
        self.assertEqual(update.group_count, 2)
        self.assertEqual(update.group_ids.tolist(), [0, 0, 1])

        # Later evidence may attach the third micro-prototype. There is no
        # limit on group size, and a later noisy epoch cannot split it again.
        second = state.step(
            torch.tensor(
                [[0.01, 0.04, 0.48, 0.47], [0.01, 0.03, 0.49, 0.47]]
            ),
            novelty=torch.ones(2),
            reliability=torch.ones(2),
            n_known=1,
            epoch=1,
            **kwargs,
        )
        self.assertEqual(second.group_count, 1)
        no_edges_kwargs = dict(kwargs)
        third = state.step(
            torch.tensor(
                [[0.01, 0.99, 0.0, 0.0], [0.01, 0.0, 0.0, 0.99]]
            ),
            novelty=torch.ones(2),
            reliability=torch.ones(2),
            n_known=1,
            epoch=2,
            **no_edges_kwargs,
        )
        self.assertEqual(third.group_count, 1)

        head = CentroidHead(feat_dim=2, num_classes=4, n_known=1)
        centroids_before = head.get_centroids().detach().clone()
        head.set_unknown_group_ids(update.group_ids)
        self.assertTrue(torch.allclose(head.get_centroids(), centroids_before))
        restored = CentroidHead(feat_dim=2, num_classes=4, n_known=1)
        restored.load_state_dict(head.state_dict(), strict=True)
        self.assertEqual(restored.get_unknown_group_ids().tolist(), [0, 0, 1])

    def test_centroid_head_resizes_dynamic_unknown_capacity(self):
        head = CentroidHead(feat_dim=3, num_classes=6, n_known=2)
        known_before = head.get_centroids()[:2].detach().clone()
        head.resize_unknown_capacity(7)
        self.assertEqual(tuple(head.centroids.shape), (9, 3))
        self.assertEqual(head.num_classes, 9)
        self.assertEqual(head.get_unknown_group_ids().tolist(), list(range(7)))
        self.assertTrue(
            torch.allclose(head.get_centroids()[:2], known_before, atol=1e-6)
        )
        logits, _ = head(torch.randn(4, 3))
        self.assertEqual(tuple(logits.shape), (4, 9))

    def test_semantic_micro_affinity_deduplicates_reciprocal_rows(self):
        assignments = torch.tensor(
            [
                [0.01, 0.98, 0.005, 0.005],
                [0.01, 0.005, 0.98, 0.005],
                [0.01, 0.98, 0.005, 0.005],
                [0.01, 0.98, 0.005, 0.005],
            ]
        )
        affinity, common, support, unique_pairs, cross_pairs = (
            semantic_pair_micro_affinity(
                partner_indices=torch.tensor([1, 0, 3, 2]),
                pair_weights=torch.tensor([2.0, 0.8, 1.0, 1.0]),
                assignments=assignments,
                n_known=1,
                overlap_weight=0.7,
            )
        )
        self.assertEqual(unique_pairs, 2)
        self.assertEqual(cross_pairs, 1)
        self.assertEqual(float(common[0, 1]), 1.0)
        self.assertEqual(support.tolist(), [3.0, 1.0, 0.0])
        self.assertAlmostEqual(float(affinity[0, 1]), 0.8, places=6)

    @staticmethod
    def _semantic_grouping_kwargs(**overrides):
        values = dict(
            enabled=True,
            min_novelty=0.5,
            merge_threshold=0.5,
            min_common_mass=0.1,
            min_relative_margin=0.1,
            preference_patience=2,
            warmup_epochs=0,
            freeze_epoch=0,
            stability_patience=3,
            semantic_enabled=True,
            semantic_confirm_threshold=0.1,
            semantic_min_common_mass=0.5,
        )
        values.update(overrides)
        return values

    def test_semantic_confirmation_allows_an_ambiguous_stable_pair(self):
        state = PrototypeGroupingState(num_unknown=3)
        assignments = torch.tensor(
            [
                [0.0, 0.6, 0.4, 0.0],
                [0.0, 0.4, 0.6, 0.0],
                [0.0, 0.6, 0.0, 0.4],
                [0.0, 0.4, 0.0, 0.6],
            ]
        )
        partners = torch.tensor([1, 0, -1, -1])
        weights = torch.ones(4)
        kwargs = self._semantic_grouping_kwargs()
        first = state.step(
            assignments,
            novelty=torch.ones(4),
            reliability=torch.ones(4),
            n_known=1,
            epoch=0,
            semantic_partner_indices=partners,
            semantic_pair_weights=weights,
            semantic_refreshed=True,
            **kwargs,
        )
        self.assertEqual(first.group_count, 3)
        self.assertEqual(first.semantic_proposed_edges, 1)

        cached = state.step(
            assignments,
            novelty=torch.ones(4),
            reliability=torch.ones(4),
            n_known=1,
            epoch=1,
            semantic_refreshed=False,
            **kwargs,
        )
        self.assertEqual(cached.group_count, 2)
        self.assertEqual(cached.semantic_accepted_edges, 1)

    def test_semantic_conflict_defers_an_ambiguous_assignment_pair(self):
        state = PrototypeGroupingState(num_unknown=3)
        assignments = torch.tensor(
            [
                [0.0, 0.6, 0.4, 0.0],
                [0.0, 0.4, 0.6, 0.0],
                [0.0, 0.6, 0.0, 0.4],
                [0.0, 0.4, 0.0, 0.6],
            ]
        )
        update = state.step(
            assignments,
            novelty=torch.ones(4),
            reliability=torch.ones(4),
            n_known=1,
            epoch=0,
            semantic_partner_indices=torch.tensor([3, -1, -1, 0]),
            semantic_pair_weights=torch.ones(4),
            semantic_refreshed=True,
            **self._semantic_grouping_kwargs(
                preference_patience=1,
            ),
        )
        self.assertEqual(update.group_count, 3)
        self.assertEqual(update.assignment_proposed_edges, 0)
        self.assertEqual(update.assignment_decisions[0]["semantic_state"], "conflict")

    def test_semantic_shadow_reports_but_does_not_merge(self):
        state = PrototypeGroupingState(num_unknown=3)
        assignments = torch.tensor(
            [
                [0.0, 0.6, 0.4, 0.0],
                [0.0, 0.4, 0.6, 0.0],
                [0.0, 0.6, 0.0, 0.4],
                [0.0, 0.4, 0.0, 0.6],
            ]
        )
        update = state.step(
            assignments,
            novelty=torch.ones(4),
            reliability=torch.ones(4),
            n_known=1,
            epoch=0,
            semantic_partner_indices=torch.tensor([1, 0, -1, -1]),
            semantic_pair_weights=torch.ones(4),
            semantic_refreshed=True,
            **self._semantic_grouping_kwargs(
                preference_patience=1,
                semantic_shadow_mode=True,
            ),
        )
        self.assertEqual(update.group_count, 3)
        self.assertEqual(update.semantic_candidate_edges, 1)
        self.assertEqual(update.semantic_proposed_edges, 0)
        self.assertEqual(update.semantic_accepted_edges, 0)
        self.assertEqual(update.semantic_proposed_micro_pairs, ())
        self.assertEqual(update.semantic_accepted_micro_pairs, ())

    def test_semantic_evidence_cannot_bypass_assignment_candidacy(self):
        state = PrototypeGroupingState(num_unknown=2)
        assignments = torch.tensor(
            [[0.01, 0.98, 0.01], [0.01, 0.01, 0.98]]
        )
        update = state.step(
            assignments,
            novelty=torch.ones(2),
            reliability=torch.ones(2),
            n_known=1,
            epoch=0,
            semantic_partner_indices=torch.tensor([1, 0]),
            semantic_pair_weights=torch.ones(2),
            semantic_refreshed=True,
            **self._semantic_grouping_kwargs(
                semantic_min_common_mass=0.5,
            ),
        )
        self.assertEqual(update.group_count, 2)
        self.assertEqual(update.semantic_candidate_edges, 1)
        self.assertEqual(update.assignment_candidate_edges, 0)
        self.assertEqual(update.assignment_accepted_edges, 0)

    def test_group_loss_allows_probability_to_move_within_one_group(self):
        class GroupedFixedModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.logits = torch.nn.Parameter(
                    torch.tensor([0.05, 0.05, 0.10, 0.80]).log()
                )
                self.centroid_head = CentroidHead(
                    feat_dim=2, num_classes=4, n_known=2
                )
                self.centroid_head.set_unknown_group_ids(torch.tensor([0, 0]))

            def forward(self, view):
                batch_size = view["input_ids"].size(0)
                return {
                    "centroid_logits": self.logits.unsqueeze(0).expand(
                        batch_size, -1
                    ),
                    "features": torch.zeros(batch_size, 2),
                }

        manager = SADAModelManager.__new__(SADAModelManager)
        manager.model = GroupedFixedModel()
        manager.args = types.SimpleNamespace(
            view_strategy="none",
            routing_assignment_loss_weight=1.0,
            unknown_group_assignment_loss_weight=1.0,
            within_group_micro_loss_weight=0.0,
        )
        manager.n_known_cls = 2
        view = {"input_ids": torch.ones(1, 1, dtype=torch.long)}
        q = torch.tensor([[0.05, 0.05, 0.80, 0.10]])
        loss, metrics, _ = manager._compute_stage3_batch_loss(
            view,
            view,
            torch.tensor([-1]),
            torch.tensor([False]),
            q,
            torch.ones(1),
            known_proto_weight=0.0,
            student_temp=1.0,
            augmentation_weight=0.0,
        )
        self.assertLess(float(loss), 1e-7)
        self.assertGreater(float(metrics["assignment_kl_loss"]), 1.0)
        self.assertLess(
            float(metrics["unknown_group_assignment_kl_loss"]), 1e-7
        )
        self.assertGreater(float(metrics["within_group_micro_kl_loss"]), 1.0)

    def test_semantic_multi_positive_loss_pulls_four_views_without_q_transfer(self):
        aligned = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
        aligned_loss = SADAModelManager._weighted_semantic_multi_positive_loss(
            aligned,
            aligned,
            aligned,
            aligned,
            torch.ones(2),
            temperature=0.1,
        )
        perturbed = torch.tensor(
            [[0.0, 1.0], [-1.0, 0.0]], requires_grad=True
        )
        perturbed_loss = SADAModelManager._weighted_semantic_multi_positive_loss(
            aligned,
            aligned,
            aligned,
            perturbed,
            torch.ones(2),
            temperature=0.1,
        )
        self.assertLess(float(aligned_loss), float(perturbed_loss))
        perturbed_loss.backward()
        self.assertGreater(float(perturbed.grad.abs().sum()), 0.0)

    def test_same_sample_view_positive_uses_clean_only_as_teacher(self):
        clean = torch.tensor(
            [[1.0, 0.0], [0.0, 1.0]], requires_grad=True
        )
        augmented = torch.tensor(
            [[0.0, 1.0], [1.0, 0.0]], requires_grad=True
        )
        loss = SADAModelManager._weighted_same_sample_view_positive_loss(
            clean,
            augmented,
            torch.ones(2),
            temperature=0.2,
        )
        loss.backward()

        self.assertIsNone(clean.grad)
        self.assertGreater(float(augmented.grad.abs().sum()), 0.0)

    def test_same_sample_aligned_view_has_lower_positive_loss(self):
        clean = torch.tensor([[1.0, 0.0]])
        aligned = SADAModelManager._weighted_same_sample_view_positive_loss(
            clean, clean, torch.ones(1), temperature=0.2
        )
        orthogonal = SADAModelManager._weighted_same_sample_view_positive_loss(
            clean,
            torch.tensor([[0.0, 1.0]]),
            torch.ones(1),
            temperature=0.2,
        )

        self.assertLess(float(aligned), float(orthogonal))

    def test_semantic_augmented_views_are_students_not_clean_teachers(self):
        clean = torch.tensor(
            [[1.0, 0.0], [0.0, 1.0]], requires_grad=True
        )
        augmented = torch.tensor(
            [[0.0, 1.0], [1.0, 0.0]], requires_grad=True
        )
        loss = SADAModelManager._weighted_semantic_multi_positive_loss(
            clean,
            augmented,
            clean,
            augmented,
            torch.ones(2),
            temperature=0.2,
        )
        loss.backward()
        self.assertLess(float(clean.grad.abs().sum()), 1e-7)
        self.assertGreater(float(augmented.grad.abs().sum()), 0.0)

    def test_semantic_partner_uses_one_combined_model_forward(self):
        class CountingModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = 0
                self.logits = torch.nn.Parameter(torch.tensor([0.1, 0.2, 0.3]))
                self.feature = torch.nn.Parameter(torch.tensor([1.0, 0.0]))

            def forward(self, view):
                self.calls += 1
                rows = int(view["input_ids"].size(0))
                return {
                    "centroid_logits": self.logits.unsqueeze(0).expand(rows, -1),
                    "features": self.feature.unsqueeze(0).expand(rows, -1),
                }

        manager = SADAModelManager.__new__(SADAModelManager)
        manager.model = CountingModel()
        manager.tokenizer = types.SimpleNamespace(pad_token_id=0)
        manager.args = types.SimpleNamespace(
            view_strategy="dropout",
            routing_assignment_loss_weight=1.0,
            unknown_group_assignment_loss_weight=1.0,
            within_group_micro_loss_weight=1.0,
        )
        manager.n_known_cls = 1
        primary = {"input_ids": torch.ones(2, 2, dtype=torch.long)}
        partner = {"input_ids": torch.ones(1, 3, dtype=torch.long)}
        loss, _, logits = manager._compute_stage3_batch_loss(
            primary,
            primary,
            torch.tensor([-1, -1]),
            torch.tensor([False, False]),
            torch.tensor([[0.1, 0.6, 0.3], [0.1, 0.3, 0.6]]),
            torch.ones(2),
            known_proto_weight=0.0,
            student_temp=1.0,
            augmentation_weight=0.0,
            positive_view_one=partner,
            positive_view_two=partner,
            positive_anchor_positions=torch.tensor([0]),
            positive_pair_weights=torch.ones(1),
            semantic_multi_positive_weight=0.5,
        )
        self.assertEqual(manager.model.calls, 1)
        self.assertEqual(tuple(logits.shape), (2, 3))
        self.assertTrue(torch.isfinite(loss))

    def test_semantic_pairs_are_clean_reciprocal_and_can_cross_microclusters(self):
        table = build_reciprocal_semantic_pairs(
            features=torch.tensor(
                [[1.0, 0.0], [0.99, 0.10], [-1.0, 0.0]]
            ),
            assignments=torch.tensor(
                [[0.01, 0.80, 0.19], [0.01, 0.19, 0.80], [0.01, 0.90, 0.09]]
            ),
            labels=torch.full((3,), -1),
            novelty=torch.ones(3),
            reliability=torch.ones(3),
            n_known=1,
            neighbor_k=1,
            min_feature_similarity=0.5,
            min_assignment_similarity=0.3,
            compute_device="cpu",
        )
        self.assertEqual(table.partner_indices[:2].tolist(), [1, 0])
        self.assertEqual(table.valid_pairs, 2)
        self.assertEqual(table.cross_micro_pairs, 2)
        self.assertGreater(table.mean_weight, 0.0)

    def test_two_stream_visits_unlabeled_exactly_once(self):
        labels = torch.tensor([-1] * 10 + [0, 0, 1, 1])
        sampler = TwoStreamBatchSampler(
            labels, batch_size=4, labeled_batch_size=1, seed=7
        )
        batches = list(sampler)
        unlabeled = [
            index
            for batch in batches
            for index in batch
            if labels[index] < 0
        ]
        self.assertEqual(sorted(unlabeled), list(range(10)))
        self.assertTrue(all(sum(labels[index] >= 0 for index in batch) == 1 for batch in batches))

    def test_two_stream_ddp_has_equal_steps_and_full_coverage(self):
        labels = torch.tensor([-1] * 10 + [0, 0, 1, 1])
        samplers = [
            TwoStreamBatchSampler(
                labels,
                batch_size=4,
                labeled_batch_size=1,
                seed=7,
                rank=rank,
                world_size=3,
            )
            for rank in range(3)
        ]
        batches = [list(sampler) for sampler in samplers]
        self.assertEqual([len(value) for value in batches], [2, 2, 2])
        visited = {
            index
            for rank_batches in batches
            for batch in rank_batches
            for index in batch
            if labels[index] < 0
        }
        self.assertEqual(visited, set(range(10)))

    def test_short_current_words_are_protected(self):
        probs = torch.tensor([[0.99, 0.90, 0.80, 0.70]])
        valid = torch.ones_like(probs)
        # One current word followed by three context words.
        segments = torch.tensor([[1, 0, 0, 0]])
        selected = select_ranked_word_mask(
            probs,
            valid,
            ratio=0.5,
            word_segment_ids=segments,
        )
        self.assertEqual(float(selected[0, 0]), 0.0)
        self.assertGreater(float(selected[:, 1:].sum()), 0.0)

    def test_context_pooler_preserves_cls_at_initialization(self):
        pooler = CurrentContextPooler(hidden_size=4)
        sequence = torch.randn(2, 6, 4)
        attention = torch.ones(2, 6, dtype=torch.long)
        token_types = torch.tensor([[0, 0, 1, 1, 0, 0]] * 2)
        special = torch.tensor([[1, 0, 0, 1, 0, 1]] * 2)
        actual = pooler(sequence, attention, token_types, special)
        self.assertTrue(torch.allclose(actual, sequence[:, 0], atol=1e-7))

    def test_novelty_gate_allocates_far_sample_to_unknown_branch(self):
        manager = SADAModelManager.__new__(SADAModelManager)
        args = types.SimpleNamespace(
            novelty_gate_enabled=1,
            novelty_known_quantile=0.95,
            novelty_gate_temperature=0.05,
            novelty_gate_margin=0.0,
        )
        costs = torch.tensor(
            [
                [0.05, 1.0, 1.0, 1.0],
                [1.0, 0.05, 1.0, 1.0],
                [0.04, 1.0, 0.9, 1.0],
                [1.0, 1.1, 0.05, 0.2],
            ]
        )
        labels = torch.tensor([0, 1, -1, -1])
        q, novelty = manager._novelty_gated_assignments(
            args, costs, labels, n_known=2, temperature=0.1
        )
        self.assertTrue(torch.allclose(q.sum(dim=1), torch.ones(4), atol=1e-6))
        self.assertGreater(float(novelty[3]), float(novelty[2]))
        self.assertGreater(float(q[3, 2:].sum()), 0.9)

    def test_cost_temperature_matches_cosine_logit_temperature(self):
        cosine_logits = torch.tensor([[0.8, 0.2, -0.4]])
        costs = 2.0 - 2.0 * cosine_logits
        temperature = 0.2
        actual = SADAModelManager._soft_assignments_from_costs(
            costs, temperature
        )
        expected = torch.softmax(cosine_logits / temperature, dim=1)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-7))

        manager = SADAModelManager.__new__(SADAModelManager)
        features = torch.tensor([[1.0, 0.0]])
        centroids = torch.tensor([[1.0, 0.0], [0.8, 0.6], [-1.0, 0.0]])
        geometric = manager._compute_geometric_soft_assignments(
            types.SimpleNamespace(assignment_chunk_size=2),
            features,
            centroids,
            temperature=temperature,
        )
        geometric_expected = torch.softmax(
            (features @ centroids.T) / temperature, dim=1
        )
        self.assertTrue(
            torch.allclose(geometric, geometric_expected, atol=1e-7)
        )

    def test_unknown_reliability_rejects_ambiguous_unknown_branch(self):
        assignments = torch.tensor([[0.45, 0.05, 0.25, 0.25]])
        confidence = unknown_conditional_confidence(
            assignments, n_known=2
        )
        self.assertAlmostEqual(float(confidence[0]), 0.0, places=6)

    def test_unknown_reliability_does_not_square_novelty_mass(self):
        assignments = torch.tensor(
            [[0.45, 0.45, 0.099, 0.001], [0.05, 0.05, 0.891, 0.009]]
        )
        confidence = unknown_conditional_confidence(assignments, n_known=2)
        self.assertTrue(torch.allclose(confidence[0], confidence[1], atol=1e-6))
        self.assertGreater(float(confidence[0]), 0.9)

    def test_known_reliability_prefers_clear_hidden_known_assignment(self):
        assignments = torch.tensor(
            [[0.09, 0.81, 0.07, 0.03], [0.45, 0.45, 0.05, 0.05]]
        )
        confidence = known_conditional_confidence(assignments, n_known=2)
        self.assertGreater(float(confidence[0]), 0.5)
        self.assertAlmostEqual(float(confidence[1]), 0.0, places=6)

    def test_stage3_loss_uses_the_builder_reliability_weights(self):
        class FixedModel:
            def __call__(self, view):
                batch_size = view["input_ids"].size(0)
                probabilities = torch.tensor([0.7, 0.1, 0.1, 0.1])
                logits = probabilities.log().repeat(batch_size, 1)
                return {
                    "features": torch.zeros(batch_size, 2),
                    "centroid_logits": logits,
                    "centroids": torch.zeros(4, 2),
                }

        manager = SADAModelManager.__new__(SADAModelManager)
        manager.model = FixedModel()
        manager.args = types.SimpleNamespace(
            view_strategy="none",
            routing_assignment_loss_weight=1.0,
            unknown_group_assignment_loss_weight=1.0,
            within_group_micro_loss_weight=1.0,
        )
        manager.n_known_cls = 2
        view = {"input_ids": torch.zeros(2, 1, dtype=torch.long)}
        targets = torch.full((2,), -1, dtype=torch.long)
        labeled = torch.zeros(2, dtype=torch.bool)
        q = torch.tensor(
            [[0.7, 0.1, 0.1, 0.1], [0.1, 0.1, 0.1, 0.7]]
        )

        trusted_match, _, _ = manager._compute_stage3_batch_loss(
            view,
            view,
            targets,
            labeled,
            q,
            torch.tensor([1.0, 0.0]),
            known_proto_weight=0.0,
            student_temp=1.0,
            augmentation_weight=0.0,
        )
        trusted_conflict, _, _ = manager._compute_stage3_batch_loss(
            view,
            view,
            targets,
            labeled,
            q,
            torch.tensor([0.0, 1.0]),
            known_proto_weight=0.0,
            student_temp=1.0,
            augmentation_weight=0.0,
        )
        self.assertLess(float(trusted_match), 1e-6)
        self.assertGreater(float(trusted_conflict), 0.5)

    @staticmethod
    def _paired_logit_manager(clean_logits, augmented_logits, strategy="SADA"):
        class PairedLogitModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.clean_logits = torch.nn.Parameter(clean_logits.clone())
                self.augmented_logits = torch.nn.Parameter(augmented_logits.clone())

            def forward(self, view):
                is_clean = (view["input_ids"][:, :1] == 2).to(
                    self.clean_logits.dtype
                )
                logits = (
                    is_clean * self.clean_logits.unsqueeze(0)
                    + (1.0 - is_clean) * self.augmented_logits.unsqueeze(0)
                )
                return {
                    "centroid_logits": logits,
                    "features": torch.zeros(
                        logits.size(0), 2, device=logits.device
                    ),
                }

        manager = SADAModelManager.__new__(SADAModelManager)
        manager.model = PairedLogitModel()
        manager.args = types.SimpleNamespace(
            view_strategy=strategy,
            routing_assignment_loss_weight=1.0,
            unknown_group_assignment_loss_weight=1.0,
            within_group_micro_loss_weight=1.0,
        )
        manager.n_known_cls = 2
        return manager

    @staticmethod
    def _single_token_views():
        return (
            {"input_ids": torch.ones(1, 1, dtype=torch.long)},
            {"input_ids": torch.full((1, 1), 2, dtype=torch.long)},
        )

    def test_known_structure_uses_clean_only_and_distills_clean_to_mask(self):
        clean_logits = torch.tensor([2.0, 0.0, -1.0, -2.0])
        augmented_logits = torch.tensor([0.0, 2.0, -1.0, -2.0])
        manager = self._paired_logit_manager(clean_logits, augmented_logits)
        augmented_view, clean_view = self._single_token_views()
        augmentation_weight = 0.4

        loss, metrics, returned_logits = manager._compute_stage3_batch_loss(
            augmented_view,
            clean_view,
            torch.tensor([0]),
            torch.tensor([True]),
            torch.full((1, 4), 0.25),
            torch.ones(1),
            known_proto_weight=1.0,
            student_temp=1.0,
            augmentation_weight=augmentation_weight,
        )
        clean_log_prob = F.log_softmax(clean_logits, dim=0)
        augmented_log_prob = F.log_softmax(augmented_logits, dim=0)
        expected_consistency = torch.sum(
            clean_log_prob.exp() * (clean_log_prob - augmented_log_prob)
        )
        expected = F.cross_entropy(clean_logits[:2].unsqueeze(0), torch.tensor([0]))
        expected = expected + augmentation_weight * expected_consistency
        self.assertTrue(torch.allclose(loss, expected, atol=1e-7))
        self.assertTrue(
            torch.allclose(metrics["augmentation_consistency_loss"], expected_consistency)
        )
        self.assertTrue(torch.allclose(returned_logits[0], clean_logits))

        loss.backward()
        clean_reference = clean_logits.clone().requires_grad_()
        F.cross_entropy(
            clean_reference[:2].unsqueeze(0), torch.tensor([0])
        ).backward()
        self.assertTrue(
            torch.allclose(
                manager.model.clean_logits.grad, clean_reference.grad, atol=1e-7
            )
        )
        self.assertGreater(
            float(manager.model.augmented_logits.grad.abs().sum()), 0.0
        )

    def test_unlabeled_q_uses_clean_only_and_distills_clean_to_mask(self):
        clean_logits = torch.tensor([1.0, 0.0, -1.0, -2.0])
        augmented_logits = torch.tensor([-1.0, 0.0, 1.0, 2.0])
        manager = self._paired_logit_manager(clean_logits, augmented_logits)
        augmented_view, clean_view = self._single_token_views()
        q = torch.tensor([[0.1, 0.2, 0.3, 0.4]])
        augmentation_weight = 0.3

        loss, metrics, _ = manager._compute_stage3_batch_loss(
            augmented_view,
            clean_view,
            torch.tensor([-1]),
            torch.tensor([False]),
            q,
            torch.ones(1),
            known_proto_weight=0.0,
            student_temp=1.0,
            augmentation_weight=augmentation_weight,
        )
        clean_log_prob = F.log_softmax(clean_logits, dim=0)
        augmented_log_prob = F.log_softmax(augmented_logits, dim=0)
        expected_q_kl = torch.sum(q[0] * (torch.log(q[0]) - clean_log_prob))
        expected_consistency = torch.sum(
            clean_log_prob.exp() * (clean_log_prob - augmented_log_prob)
        )
        expected = expected_q_kl + augmentation_weight * expected_consistency
        self.assertTrue(torch.allclose(loss, expected, atol=1e-7))
        self.assertTrue(
            torch.allclose(metrics["assignment_kl_loss"], expected_q_kl)
        )

        loss.backward()
        clean_reference = clean_logits.clone().requires_grad_()
        reference_log_prob = F.log_softmax(clean_reference, dim=0)
        torch.sum(q[0] * (torch.log(q[0]) - reference_log_prob)).backward()
        self.assertTrue(
            torch.allclose(
                manager.model.clean_logits.grad, clean_reference.grad, atol=1e-7
            )
        )
        self.assertGreater(
            float(manager.model.augmented_logits.grad.abs().sum()), 0.0
        )

    def test_none_strategy_performs_one_clean_forward(self):
        class CountingModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = 0
                self.logits = torch.nn.Parameter(torch.zeros(4))

            def forward(self, view):
                self.calls += 1
                batch_size = view["input_ids"].size(0)
                return {
                    "centroid_logits": self.logits.unsqueeze(0).expand(
                        batch_size, -1
                    ),
                    "features": torch.zeros(batch_size, 2),
                }

        manager = SADAModelManager.__new__(SADAModelManager)
        manager.model = CountingModel()
        manager.args = types.SimpleNamespace(
            view_strategy="none",
            routing_assignment_loss_weight=1.0,
            unknown_group_assignment_loss_weight=1.0,
            within_group_micro_loss_weight=1.0,
        )
        manager.n_known_cls = 2
        view = {"input_ids": torch.ones(1, 1, dtype=torch.long)}
        _, metrics, _ = manager._compute_stage3_batch_loss(
            view,
            view,
            torch.tensor([-1]),
            torch.tensor([False]),
            torch.full((1, 4), 0.25),
            torch.ones(1),
            known_proto_weight=0.0,
            student_temp=1.0,
            augmentation_weight=1.0,
        )
        self.assertEqual(manager.model.calls, 1)
        self.assertLess(float(metrics["augmentation_consistency_loss"]), 1e-7)

    def test_novelty_anchor_limits_dynamic_gate_absorption(self):
        manager = SADAModelManager.__new__(SADAModelManager)
        args = types.SimpleNamespace(
            novelty_gate_enabled=1,
            novelty_known_quantile=0.95,
            novelty_gate_temperature=0.5,
            novelty_gate_margin=0.0,
            novelty_min_robust_scale=0.02,
            novelty_anchor_enabled=1,
            novelty_anchor_weight=0.75,
        )
        costs = torch.tensor(
            [
                [0.05, 1.00, 1.00],
                [0.06, 1.00, 1.00],
                [0.05, 1.00, 0.20],
            ]
        )
        labels = torch.tensor([0, 0, -1])
        _, dynamic = manager._novelty_gated_assignments(
            args,
            costs,
            labels,
            n_known=1,
            temperature=0.2,
            novelty_anchor=torch.tensor([0.0, 0.0, 0.8]),
        )
        self.assertGreaterEqual(float(dynamic[2]), 0.60)

    @staticmethod
    def _capacity_snapshot(probabilities):
        return UnknownCapacitySnapshot(torch.tensor(probabilities), n_known=1)

    @classmethod
    def _balanced_capacity(cls):
        return cls._capacity_snapshot(
            [[0.02, 0.96, 0.02]] * 50 + [[0.02, 0.02, 0.96]] * 50
        )

    @classmethod
    def _row_depleted_capacity(cls):
        return cls._capacity_snapshot([[0.0, 0.995, 0.005]] * 100)

    def test_capacity_uses_hard_and_soft_from_the_same_p(self):
        anchor = self._balanced_capacity()
        controller = UnknownClusterHealthController(anchor, capacity_patience=1)
        status = controller.assess(self._row_depleted_capacity())
        self.assertEqual(status["bad_rows"], [1])
        self.assertEqual(status["hard_unknown_stats"]["hard_zero"], [1])
        self.assertGreater(status["soft_unknown_stats"]["min_share"], 0.0)

    def test_single_row_recovery_happens_once_and_is_confirmed_next_epochs(self):
        anchor = self._balanced_capacity()
        controller = UnknownClusterHealthController(
            anchor, capacity_patience=2, recovery_confirm_epochs=2
        )
        self.assertEqual(controller.step(self._row_depleted_capacity()).action, "wait")
        recovery = controller.step(self._row_depleted_capacity())
        self.assertEqual(recovery.action, "recover")
        self.assertEqual(recovery.rows, (1,))
        self.assertEqual(controller.step(anchor).reason, "recovery_confirmation")
        confirmed = controller.step(anchor)
        self.assertEqual(confirmed.action, "healthy")
        self.assertTrue(confirmed.update_last_healthy)

    def test_grouping_health_reports_but_does_not_reseed_low_micro_row(self):
        anchor = self._balanced_capacity()
        controller = UnknownClusterHealthController(
            anchor,
            capacity_patience=1,
            row_control_enabled=False,
        )
        decision = controller.step(self._row_depleted_capacity())
        self.assertEqual(decision.action, "healthy")
        self.assertEqual(decision.status["bad_rows"], [1])
        self.assertFalse(decision.status["row_control_enabled"])

    def test_hard_only_branch_drop_warns_but_does_not_stop(self):
        anchor = self._balanced_capacity()
        hard_only_drop = self._capacity_snapshot(
            [[0.51, 0.25, 0.24]] * 60
            + [[0.10, 0.45, 0.45]] * 40
        )
        controller = UnknownClusterHealthController(
            anchor,
            branch_min_anchor_ratio=0.5,
            capacity_patience=2,
            row_control_enabled=False,
        )
        for _ in range(3):
            decision = controller.step(hard_only_drop)
            self.assertEqual(decision.action, "healthy")
            self.assertEqual(decision.reason, "capacity_branch_warning")
            self.assertTrue(decision.update_last_healthy)
            self.assertTrue(
                decision.status["hard_branch_below_threshold"]
            )
            self.assertFalse(
                decision.status["soft_branch_below_threshold"]
            )
            self.assertFalse(decision.status["global_bad"])

    def test_joint_branch_drop_still_stops_after_patience(self):
        anchor = self._balanced_capacity()
        joint_drop = self._capacity_snapshot(
            [[0.99, 0.005, 0.005]] * 100
        )
        controller = UnknownClusterHealthController(
            anchor,
            branch_min_anchor_ratio=0.5,
            capacity_patience=2,
            row_control_enabled=False,
        )
        first = controller.step(joint_drop)
        self.assertEqual(first.reason, "capacity_warning")
        stopped = controller.step(joint_drop)
        self.assertEqual(stopped.action, "stop")
        self.assertEqual(stopped.reason, "global_capacity_collapse")

    def test_capacity_grace_does_not_consume_patience(self):
        anchor = self._balanced_capacity()
        joint_drop = self._capacity_snapshot(
            [[0.99, 0.005, 0.005]] * 100
        )
        controller = UnknownClusterHealthController(
            anchor,
            branch_min_anchor_ratio=0.5,
            capacity_patience=2,
            row_control_enabled=False,
        )
        for _ in range(3):
            grace = controller.step(joint_drop, enforce=False)
            self.assertEqual(grace.reason, "capacity_grace_warning")
            self.assertEqual(controller.global_bad_streak, 0)
        self.assertEqual(controller.step(joint_drop).action, "wait")
        self.assertEqual(controller.step(joint_drop).action, "stop")

    def test_recovery_failure_stops_without_a_second_reseed(self):
        anchor = self._balanced_capacity()
        controller = UnknownClusterHealthController(
            anchor, capacity_patience=1, recovery_confirm_epochs=2
        )
        self.assertEqual(controller.step(self._row_depleted_capacity()).action, "recover")
        failed = controller.step(self._row_depleted_capacity())
        self.assertEqual(failed.action, "stop")
        self.assertEqual(failed.reason, "recovery_failed")

    def test_semantic_score_is_unknown_mass_weighted_and_never_controls(self):
        snapshot = self._capacity_snapshot(
            [[0.99, 0.005, 0.005], [0.01, 0.985, 0.005]]
        )
        self.assertGreater(unknown_semantic_score(snapshot), 0.9)
        self.assertNotIn("semantic_score", snapshot.summary())

    def test_invalid_anchor_reports_hard_zero_row(self):
        issues = self._row_depleted_capacity().anchor_issues()
        self.assertIn("hard_zero_unknown_row", issues)

    def test_branch_kl_survives_zero_pseudo_label_confidence(self):
        logits = torch.tensor([[2.0, 1.0, 0.0, -1.0]], requires_grad=True)
        log_prob = torch.log_softmax(logits, dim=1)
        target = torch.tensor([[0.25, 0.25, 0.25, 0.25]])
        parts = SADAModelManager._hierarchical_assignment_kl(
            log_prob,
            target,
            n_known=2,
            unknown_group_ids=torch.tensor([0, 1]),
        )
        reconstructed = (
            parts["branch"]
            + parts["known_conditional"]
            + parts["unknown_group_conditional"]
            + parts["within_group_micro"]
        )
        self.assertTrue(
            torch.allclose(reconstructed, parts["full"], atol=1e-7)
        )
        self.assertGreater(float(parts["branch"].item()), 0.0)
        self.assertAlmostEqual(
            float(parts["within_group_micro"].item()), 0.0, places=7
        )
        parts["branch"].mean().backward()
        self.assertGreater(float(logits.grad.abs().sum().item()), 0.0)

    def test_singleton_unknown_groups_have_zero_within_group_micro_kl(self):
        logits = torch.tensor(
            [[2.0, -2.0, 2.0, -2.0]], requires_grad=True
        )
        log_prob = torch.log_softmax(logits, dim=1)
        target = torch.full((1, 4), 0.25)
        parts = SADAModelManager._hierarchical_assignment_kl(
            log_prob,
            target,
            n_known=2,
            unknown_group_ids=torch.tensor([0, 1]),
        )
        self.assertAlmostEqual(float(parts["branch"].item()), 0.0, places=6)
        self.assertGreater(float(parts["known_conditional"].item()), 0.0)
        self.assertGreater(float(parts["unknown_group_conditional"].item()), 0.0)
        self.assertAlmostEqual(
            float(parts["within_group_micro"].item()), 0.0, places=7
        )
        parts["full"].mean().backward()
        self.assertGreater(float(logits.grad.abs().sum().item()), 0.0)

    def test_within_group_redistribution_only_changes_micro_component(self):
        target = torch.tensor([[0.20, 0.20, 0.45, 0.05, 0.10]])
        aligned = target.clone()
        redistributed = torch.tensor([[0.20, 0.20, 0.05, 0.45, 0.10]])
        group_ids = torch.tensor([0, 0, 1])

        aligned_parts = SADAModelManager._hierarchical_assignment_kl(
            torch.log(aligned), target, n_known=2, unknown_group_ids=group_ids
        )
        moved_parts = SADAModelManager._hierarchical_assignment_kl(
            torch.log(redistributed),
            target,
            n_known=2,
            unknown_group_ids=group_ids,
        )
        for key in ("branch", "known_conditional", "unknown_group_conditional"):
            self.assertTrue(
                torch.allclose(aligned_parts[key], moved_parts[key], atol=1e-7),
                key,
            )
        self.assertAlmostEqual(
            float(aligned_parts["within_group_micro"].item()), 0.0, places=7
        )
        self.assertGreater(float(moved_parts["within_group_micro"].item()), 0.0)
        moved_reconstructed = sum(
            moved_parts[key]
            for key in (
                "branch",
                "known_conditional",
                "unknown_group_conditional",
                "within_group_micro",
            )
        )
        self.assertTrue(
            torch.allclose(moved_reconstructed, moved_parts["full"], atol=1e-7)
        )

    def test_unknown_group_redistribution_does_not_create_micro_loss(self):
        target = torch.tensor([[0.20, 0.20, 0.30, 0.20, 0.10]])
        prediction = torch.tensor([[0.20, 0.20, 0.15, 0.10, 0.35]])
        parts = SADAModelManager._hierarchical_assignment_kl(
            torch.log(prediction),
            target,
            n_known=2,
            unknown_group_ids=torch.tensor([0, 0, 1]),
        )
        self.assertAlmostEqual(float(parts["branch"].item()), 0.0, places=7)
        self.assertGreater(float(parts["unknown_group_conditional"].item()), 0.0)
        self.assertAlmostEqual(
            float(parts["within_group_micro"].item()), 0.0, places=7
        )
        reconstructed = sum(
            parts[key]
            for key in (
                "branch",
                "known_conditional",
                "unknown_group_conditional",
                "within_group_micro",
            )
        )
        self.assertTrue(torch.allclose(reconstructed, parts["full"], atol=1e-7))

    def test_unknown_k_keeps_small_nonredundant_tail(self):
        centroids = torch.tensor(
            [[1.0, 0.0], [-1.0, 0.0], [-0.99, 0.02], [0.0, 1.0]]
        )
        masses = torch.tensor([100.0, 50.0, 1.0, 1.0])
        decision = estimate_active_unknown_set(
            centroids,
            masses,
            n_known=1,
            duplicate_similarity=0.97,
            low_mass_ratio=0.10,
        )
        self.assertEqual(decision.estimated_unknown_k, 2)
        self.assertIn(2, decision.active_unknown_rows)

    def test_detailed_metrics_use_global_mapping(self):
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([2, 2, 0, 0, 1, 1])
        scores, per_class, mapped = detailed_clustering_score(
            y_true, y_pred, known_class_ids=[0]
        )
        self.assertEqual(scores["ACC"], 100.0)
        self.assertEqual(scores["Known_ACC"], 100.0)
        self.assertTrue(np.array_equal(mapped, y_true))
        self.assertEqual(per_class[2], 100.0)

    def test_constrained_metrics_never_swap_known_and_novel(self):
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([1, 1, 0, 0])
        legacy, _, _ = detailed_clustering_score(
            y_true, y_pred, known_class_ids=[0]
        )
        constrained, per_class, mapped, diagnostics = (
            constrained_clustering_score(
                y_true,
                y_pred,
                known_class_ids=[0],
                known_prediction_ids=[0],
            )
        )
        self.assertEqual(legacy["ACC"], 100.0)
        self.assertEqual(constrained["Constrained_ACC"], 0.0)
        self.assertEqual(constrained["Constrained_Known_ACC"], 0.0)
        self.assertEqual(constrained["Constrained_Novel_ACC"], 0.0)
        self.assertEqual(per_class, {0: 0.0, 1: 0.0})
        self.assertTrue(np.array_equal(mapped, np.array([-1, -1, 0, 0])))
        self.assertEqual(diagnostics["fixed_known_mapping"], {0: 0})
        self.assertEqual(diagnostics["novel_hungarian_mapping"], {})

    def test_many_to_one_exposes_novel_fragmentation(self):
        scores, _, _, diagnostics = constrained_clustering_score(
            np.array([0, 0, 1, 1, 1, 1]),
            np.array([0, 0, 1, 1, 2, 2]),
            known_class_ids=[0],
            known_prediction_ids=[0],
        )
        self.assertEqual(scores["Constrained_Novel_ACC"], 50.0)
        self.assertEqual(scores["Novel_ManyToOne_ACC"], 100.0)
        self.assertEqual(scores["Active_Unknown_Group_Count"], 2)
        self.assertEqual(scores["Novel_Groups_Per_Class_Mean"], 2.0)
        self.assertEqual(scores["Novel_Groups_Per_Class_Max"], 2)
        self.assertEqual(scores["Unmatched_Unknown_Group_Fraction"], 0.5)
        self.assertEqual(scores["Novel_Class_Unknown_Group_Coverage"], 1.0)
        self.assertEqual(scores["Novel_Fragmentation_Excess_Groups"], 1)
        self.assertEqual(scores["Unknown_Group_Novel_Purity_Macro"], 1.0)
        self.assertEqual(scores["Unknown_Branch_Known_Contamination"], 0.0)
        self.assertEqual(diagnostics["groups_per_novel_class"], {1: 2})
        self.assertEqual(len(diagnostics["unknown_group_details"]), 2)

    def test_open_set_branch_reports_hard_soft_gap(self):
        diagnostics = open_set_branch_diagnostics(
            y_true=np.array([0, 1]),
            y_pred=np.array([0, 1]),
            group_probabilities=np.array([[0.8, 0.2], [0.45, 0.55]]),
            known_class_ids=[0],
            known_prediction_ids=[0],
        )
        self.assertEqual(diagnostics["Hard_Unknown_Fraction"], 0.5)
        self.assertEqual(diagnostics["Soft_Unknown_Fraction"], 0.375)
        self.assertEqual(diagnostics["Hard_Soft_Unknown_Gap"], -0.125)
        self.assertEqual(diagnostics["Known_To_Known_Rate"], 1.0)
        self.assertEqual(diagnostics["Novel_To_Unknown_Rate"], 1.0)
        self.assertEqual(diagnostics["Known_Soft_Unknown_Mass"], 0.2)
        self.assertEqual(diagnostics["Novel_Soft_Unknown_Mass"], 0.55)

    def test_redundancy_diagnostic_counts_only_cross_group_pairs(self):
        diagnostics = unmerged_centroid_redundancy_diagnostics(
            centroids=torch.tensor(
                [[-1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.999, 0.01]]
            ),
            unknown_group_ids=torch.tensor([0, 0, 1]),
            n_known=1,
            similarity_threshold=0.97,
        )
        self.assertEqual(diagnostics["Unmerged_Redundant_Pairs"], 1)
        self.assertEqual(diagnostics["Unmerged_Redundant_Pair_Fraction"], 0.5)
        self.assertGreater(diagnostics["Max_Cross_Group_Cosine"], 0.99)

    def test_macro_f1_does_not_count_unmatched_cluster_ids_as_true_classes(self):
        scores, _, _ = detailed_clustering_score(
            np.array([0, 0, 1, 1]),
            np.array([0, 1, 2, 3]),
            known_class_ids=[0],
        )
        self.assertEqual(scores["Macro_F1"], 66.67)

    def test_label_zero_is_context_not_target_and_boundary_is_respected(self):
        lines = [
            ["speaker", "text", "label"],
            ["t", "target one", "1"],
            ["s", "context only", "0"],
            ["t", "target two", "2"],
            [],
            ["t", "new dialogue", "1"],
        ]
        examples = DatasetProcessor()._create_examples(lines, "train")
        self.assertEqual([example.label for example in examples], ["1", "2", "1"])
        self.assertEqual(examples[0].text_next, "context only")
        self.assertEqual(examples[1].text_pre, "context only")
        self.assertIsNone(examples[1].text_next)
        self.assertIsNone(examples[2].text_pre)


if __name__ == "__main__":
    unittest.main()
