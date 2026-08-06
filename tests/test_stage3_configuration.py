import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from config.arguments import init_model
from utils.augmentation_policy import effective_augmentation_ratio
from utils.initialization_capacity import initial_micro_cluster_count
from utils.output_paths import OutputPaths


class Stage3ConfigurationTest(unittest.TestCase):
    def test_temporary_overcluster_count_is_decoupled_from_formal_capacity(self):
        legacy = initial_micro_cluster_count(
            num_samples=76400,
            reference_class_count=10,
            n_unknown_prototypes=5,
            overcluster_factor=6,
        )
        overcomplete = initial_micro_cluster_count(
            num_samples=76400,
            reference_class_count=10,
            n_unknown_prototypes=23,
            overcluster_factor=6,
        )
        self.assertEqual(legacy, 60)
        self.assertEqual(overcomplete, 60)
        manager = (
            Path(__file__).resolve().parents[1]
            / "managers"
            / "sada_manager.py"
        ).read_text(encoding="utf-8")
        init_source = manager.split(
            "def _anchored_residual_init", 1
        )[1].split("def _init_centroids", 1)[0]
        self.assertIn("configured_micro_count", init_source)
        self.assertIn("reference_class_count=n_known", init_source)
        self.assertNotIn(
            "reference_class_count=self.num_true_labels", init_source
        )
        self.assertIn("positive_residual_candidates", init_source)
        self.assertIn("estimate_active_unknown_set", init_source)
        self.assertNotIn("torch.topk(\n                residual_scores", init_source)
        self.assertIn("negative-residual seeds", init_source)
        self.assertIn("never used as fallback", init_source)

    def test_augmentation_matrix_is_complete_and_has_no_step15_switch(self):
        script = (Path(__file__).resolve().parents[1] / "NEID.sh").read_text(
            encoding="utf-8"
        )
        runner = (
            Path(__file__).resolve().parents[1] / "pipeline" / "runner.py"
        ).read_text(encoding="utf-8")
        self.assertIn(
            "SADA_MASK_RATIOS=(0.20 0.25 0.30 0.35 0.40 0.45)",
            script,
        )
        self.assertIn(
            "CONTROL_METHODS=(none dropout)",
            script,
        )
        self.assertIn(
            "RANDOM_BASELINE_METHODS=(random_mask random_replace random_swap)",
            script,
        )
        sada_loop = 'for ratio in "${SADA_MASK_RATIOS[@]}"; do'
        control_loop = 'for view in "${CONTROL_METHODS[@]}"; do'
        random_loop = 'for view in "${RANDOM_BASELINE_METHODS[@]}"; do'
        self.assertLess(script.index(sada_loop), script.index(control_loop))
        self.assertLess(script.index(control_loop), script.index(random_loop))
        self.assertIn('sada_ratio_args=(--noise_ratio "${ratio_setting}")', script)
        self.assertNotIn("AUGMENTATION_METHODS", script)
        self.assertNotIn("REPRESENTATION_WARMUP_ENABLED", script)
        self.assertIn("manager_d.train_noise_ranker(args, data)", runner)
        self.assertNotIn("Mask_BERT_with_ratio", runner)
        self.assertLess(
            runner.index('if args.view_strategy != "SADA":'),
            runner.index("manager_d = NoiseManager"),
        )

    def test_ranker_cannot_receive_or_apply_a_mask_ratio(self):
        root = Path(__file__).resolve().parents[1]
        architectures = (root / "models" / "architectures.py").read_text(
            encoding="utf-8"
        )
        ranker_source = architectures.split("class NoiseRanker", 1)[1].split(
            "class BertForModel", 1
        )[0]
        noise_manager = (root / "managers" / "noise_manager.py").read_text(
            encoding="utf-8"
        )

        self.assertNotIn("noise_ratio", ranker_source)
        self.assertNotIn("select_ranked_word_mask", ranker_source)
        self.assertIn("word_scores, word_valid = student(", noise_manager)
        self.assertIn("selected = select_ranked_word_mask(", noise_manager)

    def test_main_pipeline_owns_kfold_selection_and_final_refit(self):
        root = Path(__file__).resolve().parents[1]
        runner = (root / "pipeline" / "runner.py").read_text(encoding="utf-8")
        manager = (root / "managers" / "noise_manager.py").read_text(
            encoding="utf-8"
        )

        self.assertIn("manager_d.train_noise_ranker(args, data)", runner)
        self.assertIn("torch.save(manager_d.checkpoint_payload()", runner)
        self.assertNotIn("experiments.stage2_validation", runner)
        self.assertIn("_build_stratified_calibration_folds", manager)
        self.assertIn("for fold_index, dev_by_label in enumerate(folds):", manager)
        self.assertIn("self._reinitialize_student(max_epochs)", manager)
        self.assertIn("self._reinitialize_student(selected_epoch)", manager)
        self.assertIn(
            '"label_macro_dev_pairwise_rank_loss"', manager
        )
        self.assertIn("if wait >= patience:", manager)
        self.assertIn("mean_best_epoch + 0.5", manager)
        self.assertIn('"constant_with_warmup"', manager)
        self.assertIn('phase="Step-2 final full-data refit"', manager)
        self.assertIn('"calibration_weights_reused": False', manager)
        self.assertNotIn("full_data_wait", manager)
        self.assertIn('"ratios_averaged_for_selection": False', manager)

    def test_step3_has_one_assignment_and_one_capacity_policy(self):
        args = init_model().parse_args(
            [
                "--internal_dataset",
                "talkmoves",
                "--known_cls_ratio",
                "0.5",
            ]
        )
        self.assertEqual(args.unknown_reseed_enabled, 1)
        self.assertEqual(args.stage3_warmup_epochs, 2.0)
        self.assertEqual(args.assignment_temperature, 0.2)
        self.assertEqual(args.init_overcluster_factor, 6)
        self.assertEqual(args.init_micro_cluster_count, 60)
        self.assertEqual(args.capacity_patience, 2)
        self.assertEqual(args.capacity_recovery_confirm_epochs, 2)
        self.assertEqual(args.novelty_anchor_enabled, 1)
        self.assertEqual(args.test_eval_every_epoch, 1)
        self.assertEqual(args.repr_warmup_epochs, 3)
        self.assertEqual(args.repr_warmup_schedule_epochs, 8)
        self.assertEqual(args.internal_pretrain_patience, 5)
        self.assertFalse(hasattr(args, "repr_warmup_selection_tolerance"))
        self.assertEqual(args.repr_warmup_ce_weight, 0.1)
        self.assertFalse(hasattr(args, "repr_warmup_neighbor_weight"))
        self.assertFalse(hasattr(args, "repr_warmup_backbone_lr"))
        self.assertEqual(args.augmentation_weight, 0.5)
        self.assertEqual(args.view_positive_weight, 0.25)
        self.assertEqual(args.view_positive_temperature, 0.2)
        self.assertEqual(args.semantic_multi_positive_weight, 0.5)
        self.assertEqual(args.semantic_multi_positive_temperature, 0.2)
        self.assertEqual(args.semantic_pair_refresh_epochs, 4)
        self.assertEqual(args.semantic_pair_neighbor_k, 10)
        self.assertEqual(args.semantic_pair_max_samples, 8192)
        self.assertFalse(hasattr(args, "sada_multi_positive_weight"))
        self.assertFalse(hasattr(args, "sada_contrastive_temperature"))
        self.assertFalse(hasattr(args, "sada_pair_refresh_epochs"))
        self.assertEqual(args.known_centroid_ema, 0.9)
        self.assertEqual(args.known_centroid_labeled_anchor_weight, 0.5)
        self.assertEqual(args.centroid_ema, 0.9)
        self.assertEqual(args.unknown_k_mode, "estimate")
        self.assertEqual(args.unknown_prototype_count, 0)
        self.assertEqual(args.stage3_eval_only, 0)
        self.assertEqual(args.stage3_eval_model_dir, "")
        self.assertEqual(args.prototype_grouping_enabled, 1)
        self.assertEqual(args.grouping_assignment_overlap_weight, 0.7)
        self.assertEqual(args.grouping_semantic_overlap_weight, 0.7)
        self.assertEqual(args.grouping_merge_threshold, 0.5)
        self.assertEqual(args.grouping_min_common_mass, 2.0)
        self.assertEqual(args.grouping_min_relative_margin, 0.1)
        self.assertEqual(args.grouping_preference_patience, 2)
        self.assertEqual(args.grouping_warmup_epochs, 3)
        self.assertEqual(args.grouping_freeze_epoch, 0)
        self.assertEqual(args.grouping_freeze_on_stability, 0)
        self.assertEqual(args.grouping_semantic_evidence_enabled, 1)
        self.assertEqual(args.grouping_semantic_confirm_threshold, 0.1)
        self.assertEqual(args.grouping_semantic_min_common_mass, 2.0)
        self.assertEqual(args.grouping_semantic_shadow_mode, 0)
        self.assertEqual(args.routing_assignment_loss_weight, 1.0)
        self.assertEqual(args.unknown_group_assignment_loss_weight, 0.5)
        self.assertEqual(args.within_group_micro_loss_weight, 0.25)
        self.assertEqual(args.distillation_rank_margin, 0.1)
        self.assertFalse(hasattr(args, "grouping_overlap_weight"))
        self.assertEqual(
            OutputPaths(args).implementation_schema(),
            "stage3-dynamic-positive-residual-capacity-v26",
        )
        self.assertEqual(
            OutputPaths(args).evaluation_schema(),
            "stage3-evaluation-v1-known-fixed-novel-hungarian",
        )
        training_fingerprint = OutputPaths(args).config_fingerprint()
        with patch.object(OutputPaths, "_EVALUATION_SCHEMA", "test-only-schema"):
            self.assertEqual(
                OutputPaths(args).config_fingerprint(),
                training_fingerprint,
            )
        eval_only_args = deepcopy(args)
        eval_only_args.stage3_eval_only = 1
        eval_only_args.stage3_eval_model_dir = "/tmp/saved-stage3"
        self.assertEqual(
            OutputPaths(eval_only_args).config_fingerprint(),
            training_fingerprint,
        )
        self.assertFalse(hasattr(args, "instance_consistency_weight"))
        self.assertFalse(hasattr(args, "sada_mask_ranking_weight"))
        self.assertFalse(hasattr(args, "with_abs"))
        self.assertFalse(hasattr(args, "with_pos"))
        self.assertFalse(hasattr(args, "is_continuous"))
        self.assertFalse(hasattr(args, "sada_short_text_protection"))
        self.assertFalse(hasattr(args, "repr_warmup_enabled"))
        self.assertFalse(hasattr(args, "repr_warmup_neighbor_enabled"))
        self.assertFalse(hasattr(args, "stage3_bootstrap_epochs"))
        self.assertFalse(hasattr(args, "rtr_prob"))
        self.assertEqual(args.random_mask_ratio, 0.25)
        self.assertEqual(args.random_replace_ratio, 0.25)
        self.assertEqual(args.random_swap_ratio, 0.25)
        self.assertFalse(hasattr(args, "stage3_cluster_feature_mode"))
        self.assertFalse(hasattr(args, "stage2_force_rerun"))
        self.assertFalse(hasattr(args, "experiment_tag"))
        self.assertFalse(hasattr(args, "results_csv"))
        self.assertFalse(hasattr(args, "proto_target_power"))
        for removed in (
            "centroid_update_temperature",
            "prototype_attraction_weight",
            "assignment_confidence_threshold",
            "centroid_update_min_confidence",
            "unknown_transport_strength",
            "uu_separation_enabled",
            "uu_separation_margin",
            "unknown_occupancy_reweight_enabled",
            "enable_resampling",
            "sacr_enabled",
            "dcs_enabled",
            "hard_canonicalization_enabled",
            "refine_mode",
            "llm_enabled",
            "grouping_topk",
            "grouping_min_relative_assignment",
            "grouping_assignment_overlap_floor",
            "grouping_assignment_jaccard_floor",
            "grouping_affinity_momentum",
            "grouping_edge_patience",
            "grouping_assignment_cooldown_epochs",
            "grouping_semantic_weight",
            "grouping_semantic_noisy_or",
            "grouping_semantic_assignment_floor",
            "grouping_semantic_edge_patience",
            "assignment_kl_weight",
            "micro_assignment_loss_weight",
            "group_assignment_loss_weight",
        ):
            self.assertFalse(hasattr(args, removed), removed)

    def test_per_epoch_test_is_diagnostic_not_checkpoint_selection(self):
        root = Path(__file__).resolve().parents[1]
        manager = (root / "managers" / "sada_manager.py").read_text(
            encoding="utf-8"
        )
        script = (root / "NEID.sh").read_text(encoding="utf-8")
        self.assertIn("[Per-epoch test eval @ epoch", manager)
        self.assertIn("--test_eval_every_epoch 1", script)
        self.assertIn(
            '"checkpoint_selection_metric": "last_healthy_completed_epoch"',
            manager,
        )
        self.assertNotIn("_maybe_capture_best_eval_state", manager)
        self.assertIn("_weighted_semantic_multi_positive_loss", manager)
        self.assertNotIn("positive_assignment_targets", manager)
        self.assertNotIn("partner_group_targets", manager)
        self.assertNotIn("--sada_multi_positive_weight", script)
        self.assertIn("WITH_SPEAKER=0", script)
        self.assertIn("--view_positive_weight", script)
        self.assertIn("--semantic_multi_positive_weight", script)
        self.assertIn("--repr_warmup_epochs 10", script)
        self.assertIn("--repr_warmup_schedule_epochs 10", script)
        self.assertIn("--internal_pretrain_patience 5", script)
        self.assertNotIn("--repr_warmup_selection_tolerance", script)
        self.assertNotIn("--repr_warmup_neighbor_", script)
        pair_start = manager.index(
            'getattr(args, "semantic_multi_positive_weight", 0.0)'
        )
        pair_stop = manager.index(
            'm_step_stats["semantic_pairs"]', pair_start
        )
        self.assertNotIn("view_strategy", manager[pair_start:pair_stop])
        self.assertLess(
            manager.index("pair_table = build_reciprocal_semantic_pairs("),
            manager.index("grouping_update = self.prototype_grouping_state.step("),
        )
        self.assertIn("semantic_refreshed=bool(pair_stats[\"refreshed\"])", manager)

    def test_each_strategy_owns_its_effective_ratio(self):
        args = init_model().parse_args(
            ["--internal_dataset", "talkmoves", "--known_cls_ratio", "0.5"]
        )
        expected = {
            "none": 0.0,
            "dropout": 0.0,
            "random_mask": 0.25,
            "random_replace": 0.25,
            "random_swap": 0.25,
            "SADA": 0.35,
        }
        for strategy, ratio in expected.items():
            args.view_strategy = strategy
            self.assertEqual(effective_augmentation_ratio(args), ratio)

    def test_experiment_name_no_longer_contains_step15_matrix_tags(self):
        args = init_model().parse_args(
            [
                "--internal_dataset",
                "talkmoves",
                "--known_cls_ratio",
                "0.5",
                "--seed",
                "42",
                "--labeled_ratio",
                "0.1",
                "--input_strategy",
                "CONTEXT",
                "--with_speaker",
                "0",
                "--noise_ratio",
                "0.35",
                "--external_pretrain_enabled",
                "0",
            ]
        )

        self.assertEqual(
            OutputPaths(args).experiment_name,
            "talkmoves_l0.1_k0.5_iCONTEXT_w0_s42_vSADA_r0.35_ext0",
        )

    def test_downstream_artifacts_are_scoped_to_the_step15_teacher(self):
        args = init_model().parse_args(
            [
                "--internal_dataset",
                "talkmoves",
                "--known_cls_ratio",
                "0.5",
            ]
        )
        paths = OutputPaths(args)
        self.assertFalse(hasattr(paths, "mask_cache_path"))

        self.assertIn(
            "stage1_5_shared_representation_",
            paths.representation_warmup_checkpoint_path(),
        )
        self.assertTrue(
            "stage2_noise_student_from_step1_5_"
            in paths.student_checkpoint_path()
        )
        self.assertEqual(
            Path(paths.student_checkpoint_path()).parent.name,
            "_shared",
        )
        self.assertTrue(
            "stage3_sada_masks_from_step1_5_"
            in paths.stage3_sada_token_mask_path()
        )

        changed = deepcopy(args)
        changed.repr_warmup_epochs += 1
        changed_paths = OutputPaths(changed)
        self.assertNotEqual(
            paths.representation_warmup_checkpoint_path(),
            changed_paths.representation_warmup_checkpoint_path(),
        )
        self.assertNotEqual(
            paths.student_checkpoint_path(),
            changed_paths.student_checkpoint_path(),
        )

        changed_schedule = deepcopy(args)
        changed_schedule.repr_warmup_schedule_epochs += 1
        self.assertNotEqual(
            paths.representation_warmup_checkpoint_path(),
            OutputPaths(changed_schedule).representation_warmup_checkpoint_path(),
        )

        different_ratio = deepcopy(args)
        different_ratio.noise_ratio = 0.2
        different_ratio_paths = OutputPaths(different_ratio)
        self.assertEqual(
            paths.stage2_fingerprint(),
            different_ratio_paths.stage2_fingerprint(),
        )
        self.assertEqual(
            paths.student_checkpoint_path(),
            different_ratio_paths.student_checkpoint_path(),
        )
        self.assertEqual(
            paths.teacher_score_cache_path(),
            different_ratio_paths.teacher_score_cache_path(),
        )
        self.assertNotEqual(
            paths.stage3_mask_fingerprint(),
            different_ratio_paths.stage3_mask_fingerprint(),
        )
        self.assertNotEqual(
            paths.stage3_sada_token_mask_path(),
            different_ratio_paths.stage3_sada_token_mask_path(),
        )

        changed_fold_count = deepcopy(args)
        changed_fold_count.sada_mask_cv_folds = 3
        self.assertNotEqual(
            paths.student_checkpoint_path(),
            OutputPaths(changed_fold_count).student_checkpoint_path(),
        )

        changed_patience = deepcopy(args)
        changed_patience.distillation_patience = 4
        self.assertNotEqual(
            paths.student_checkpoint_path(),
            OutputPaths(changed_patience).student_checkpoint_path(),
        )

        changed_ranking = deepcopy(args)
        changed_ranking.attribution_target = "true_class"
        changed_ranking_paths = OutputPaths(changed_ranking)
        self.assertNotEqual(
            paths.stage2_fingerprint(),
            changed_ranking_paths.stage2_fingerprint(),
        )
        self.assertNotEqual(
            paths.stage3_mask_fingerprint(),
            changed_ranking_paths.stage3_mask_fingerprint(),
        )

        changed_optimizer = deepcopy(args)
        changed_optimizer.lr_repr_warmup *= 2
        self.assertNotEqual(
            paths.representation_warmup_checkpoint_path(),
            OutputPaths(changed_optimizer).representation_warmup_checkpoint_path(),
        )

        changed_geometry = deepcopy(args)
        changed_geometry.repr_warmup_temp *= 2
        self.assertNotEqual(
            paths.representation_warmup_checkpoint_path(),
            OutputPaths(changed_geometry).representation_warmup_checkpoint_path(),
        )

        changed_selection = deepcopy(args)
        changed_selection.internal_pretrain_patience += 1
        self.assertNotEqual(
            paths.internal_pretrain_checkpoint_path(),
            OutputPaths(changed_selection).internal_pretrain_checkpoint_path(),
        )

        changed_graph_filter = deepcopy(args)
        changed_graph_filter.stage3_labeled_batch_ratio += 0.05
        self.assertNotEqual(
            paths.representation_warmup_checkpoint_path(),
            OutputPaths(changed_graph_filter).representation_warmup_checkpoint_path(),
        )

        changed_distillation = deepcopy(args)
        changed_distillation.lr_distill *= 2
        changed_distillation_paths = OutputPaths(changed_distillation)
        self.assertEqual(
            paths.teacher_score_cache_path(),
            changed_distillation_paths.teacher_score_cache_path(),
        )
        self.assertNotEqual(
            paths.student_checkpoint_path(),
            changed_distillation_paths.student_checkpoint_path(),
        )
        changed_rank_margin = deepcopy(args)
        changed_rank_margin.distillation_rank_margin += 0.1
        self.assertNotEqual(
            paths.student_checkpoint_path(),
            OutputPaths(changed_rank_margin).student_checkpoint_path(),
        )

        changed_semantic_grouping = deepcopy(args)
        changed_semantic_grouping.grouping_semantic_confirm_threshold = 0.2
        changed_semantic_grouping_paths = OutputPaths(
            changed_semantic_grouping
        )
        self.assertEqual(
            paths.representation_warmup_checkpoint_path(),
            changed_semantic_grouping_paths.representation_warmup_checkpoint_path(),
        )
        self.assertEqual(
            paths.student_checkpoint_path(),
            changed_semantic_grouping_paths.student_checkpoint_path(),
        )
        self.assertEqual(
            paths.stage3_sada_token_mask_path(),
            changed_semantic_grouping_paths.stage3_sada_token_mask_path(),
        )
        self.assertNotEqual(
            paths.config_fingerprint(),
            changed_semantic_grouping_paths.config_fingerprint(),
        )

        changed_known_anchor = deepcopy(args)
        changed_known_anchor.known_centroid_labeled_anchor_weight = 0.7
        changed_known_anchor_paths = OutputPaths(changed_known_anchor)
        self.assertEqual(
            paths.representation_warmup_checkpoint_path(),
            changed_known_anchor_paths.representation_warmup_checkpoint_path(),
        )
        self.assertEqual(
            paths.student_checkpoint_path(),
            changed_known_anchor_paths.student_checkpoint_path(),
        )
        self.assertEqual(
            paths.stage3_sada_token_mask_path(),
            changed_known_anchor_paths.stage3_sada_token_mask_path(),
        )
        self.assertNotEqual(
            paths.config_fingerprint(),
            changed_known_anchor_paths.config_fingerprint(),
        )

        augmentation = deepcopy(args)
        augmentation.view_strategy = "random_mask"
        augmentation.random_mask_ratio = 0.2
        augmentation_paths = OutputPaths(augmentation)
        self.assertEqual(
            paths.internal_pretrain_checkpoint_path(),
            augmentation_paths.internal_pretrain_checkpoint_path(),
        )
        self.assertEqual(
            paths.representation_warmup_checkpoint_path(),
            augmentation_paths.representation_warmup_checkpoint_path(),
        )
        self.assertNotEqual(paths.model_dir(), augmentation_paths.model_dir())
        self.assertEqual(
            paths.stage2_fingerprint(),
            augmentation_paths.stage2_fingerprint(),
        )
        self.assertNotEqual(
            paths.config_fingerprint(),
            augmentation_paths.config_fingerprint(),
        )
        self.assertEqual(
            paths.comparison_fingerprint(),
            augmentation_paths.comparison_fingerprint(),
        )
        self.assertTrue(
            paths.augmentation_results_csv_path().endswith(
                "augmentation_comparison.csv"
            )
        )


if __name__ == "__main__":
    unittest.main()
