import os
import tempfile
import unittest

import pandas as pd

from utils.summarize_augmentation_results import summarize_augmentation_results


class AugmentationSummaryTest(unittest.TestCase):
    def test_summary_aggregates_seeds_and_computes_none_delta(self):
        common = {
            "dataset": "talkmoves",
            "known_cls_ratio": 0.5,
            "labeled_ratio": 0.1,
            "input_strategy": "CONTEXT",
            "with_speaker": 0,
            "external_pretrain_enabled": 0,
            "cluster_feature_mode": "projection",
            "comparison_fingerprint": "stage3-contract-a",
        }
        rows = []
        for seed, none_acc, sada_acc in ((41, 50.0, 55.0), (42, 52.0, 57.0)):
            rows.append(
                dict(
                    common,
                    seed=seed,
                    view_strategy="none",
                    augmentation_family="clean_control",
                    augmentation_ratio=0.0,
                    ACC=none_acc,
                    Macro_F1=40.0,
                )
            )
            rows.append(
                dict(
                    common,
                    seed=seed,
                    view_strategy="SADA",
                    augmentation_family="semantic_mask",
                    augmentation_ratio=0.35,
                    ACC=sada_acc,
                    Macro_F1=45.0,
                )
            )

        with tempfile.TemporaryDirectory() as directory:
            input_path = os.path.join(directory, "comparison.csv")
            output_path = os.path.join(directory, "summary.csv")
            pd.DataFrame(rows).to_csv(input_path, index=False)
            summary = summarize_augmentation_results(input_path, output_path)

            sada = summary.loc[summary["view_strategy"].eq("SADA")].iloc[0]
            self.assertEqual(int(sada["run_count"]), 2)
            self.assertAlmostEqual(float(sada["ACC_mean"]), 56.0)
            self.assertAlmostEqual(float(sada["ACC_std"]), 1.0)
            self.assertAlmostEqual(float(sada["ACC_delta_vs_none"]), 5.0)
            self.assertTrue(os.path.exists(output_path))

    def test_legacy_configs_are_isolated_instead_of_mixed(self):
        rows = [
            {
                "dataset": "talkmoves",
                "known_cls_ratio": 0.5,
                "labeled_ratio": 0.1,
                "input_strategy": "CONTEXT",
                "with_speaker": 0,
                "external_pretrain_enabled": 0,
                "cluster_feature_mode": "projection",
                "config_fingerprint": fingerprint,
                "seed": 42,
                "view_strategy": strategy,
                "augmentation_family": family,
                "augmentation_ratio": ratio,
                "ACC": acc,
            }
            for fingerprint, strategy, family, ratio, acc in (
                ("old-none", "none", "clean_control", 0.0, 50.0),
                ("old-sada", "SADA", "semantic_mask", 0.35, 60.0),
            )
        ]
        with tempfile.TemporaryDirectory() as directory:
            input_path = os.path.join(directory, "comparison.csv")
            output_path = os.path.join(directory, "summary.csv")
            pd.DataFrame(rows).to_csv(input_path, index=False)
            summary = summarize_augmentation_results(input_path, output_path)
            sada = summary.loc[summary["view_strategy"].eq("SADA")].iloc[0]
            self.assertTrue(pd.isna(sada["ACC_delta_vs_none"]))


if __name__ == "__main__":
    unittest.main()
