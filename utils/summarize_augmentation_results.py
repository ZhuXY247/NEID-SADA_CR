"""Aggregate the SADA augmentation matrix into a comparison-ready CSV."""

import argparse
import os

import pandas as pd


METRICS = (
    "ACC",
    "ARI",
    "NMI",
    "Macro_F1",
    "Balanced_ACC",
    "Macro_Recall",
    "Known_ACC",
    "Known_Macro_Recall",
    "Novel_ACC",
    "Novel_Macro_Recall",
    "Tail_Macro_Recall",
    "Mid_Macro_Recall",
    "Head_Macro_Recall",
    "realized_token_change_rate",
)

GROUP_FIELDS = (
    "dataset",
    "known_cls_ratio",
    "labeled_ratio",
    "input_strategy",
    "with_speaker",
    "external_pretrain_enabled",
    "cluster_feature_mode",
    "comparison_fingerprint",
    "view_strategy",
    "augmentation_family",
    "augmentation_ratio",
)

CONTROL_KEY_FIELDS = GROUP_FIELDS[:-3]


def summarize_augmentation_results(input_path, output_path):
    """Write mean/std/count rows and deltas from the clean control."""
    table = pd.read_csv(input_path)
    if "comparison_fingerprint" not in table.columns:
        if "config_fingerprint" not in table.columns:
            raise ValueError(
                "Legacy rows need config_fingerprint so they can remain isolated."
            )
        table["comparison_fingerprint"] = (
            "legacy-" + table["config_fingerprint"].astype(str)
        )
    legacy = table["comparison_fingerprint"].isna()
    if legacy.any():
        if "config_fingerprint" not in table.columns:
            raise ValueError(
                "Legacy rows need config_fingerprint so they can remain isolated."
            )
        table.loc[legacy, "comparison_fingerprint"] = (
            "legacy-" + table.loc[legacy, "config_fingerprint"].astype(str)
        )
    missing = [field for field in GROUP_FIELDS if field not in table.columns]
    if missing:
        raise ValueError(
            f"Augmentation comparison is missing grouping fields: {missing}"
        )
    metrics = [metric for metric in METRICS if metric in table.columns]
    if not metrics:
        raise ValueError("Augmentation comparison contains no recognized metrics.")

    grouped = table.groupby(list(GROUP_FIELDS), dropna=False, sort=False)
    mean = grouped[metrics].mean().add_suffix("_mean")
    std = grouped[metrics].std(ddof=0).fillna(0.0).add_suffix("_std")
    count = grouped.size().rename("run_count")
    summary = pd.concat([count, mean, std], axis=1).reset_index()

    controls = summary.loc[summary["view_strategy"].eq("none")].copy()
    if not controls.empty:
        baseline_columns = [f"{metric}_mean" for metric in metrics]
        controls = controls[
            list(CONTROL_KEY_FIELDS) + baseline_columns
        ].rename(
            columns={
                column: f"none_{column}"
                for column in baseline_columns
            }
        )
        summary = summary.merge(
            controls,
            on=list(CONTROL_KEY_FIELDS),
            how="left",
            validate="many_to_one",
        )
        for metric in metrics:
            mean_column = f"{metric}_mean"
            baseline_column = f"none_{mean_column}"
            summary[f"{metric}_delta_vs_none"] = (
                summary[mean_column] - summary[baseline_column]
            )

    method_order = {
        "none": 0,
        "dropout": 1,
        "SADA": 2,
        "random_mask": 3,
        "random_replace": 4,
        "random_swap": 5,
    }
    summary["_method_order"] = (
        summary["view_strategy"].map(method_order).fillna(99)
    )
    summary = summary.sort_values(
        list(CONTROL_KEY_FIELDS) + ["_method_order", "augmentation_ratio"],
        kind="stable",
    ).drop(columns=["_method_order"])

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    temporary_path = output_path + ".tmp"
    summary.to_csv(temporary_path, index=False)
    os.replace(temporary_path, output_path)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="outputs/results/augmentation_comparison.csv",
    )
    parser.add_argument(
        "--output",
        default="outputs/results/augmentation_summary.csv",
    )
    args = parser.parse_args()
    summary = summarize_augmentation_results(args.input, args.output)
    print(f"[augmentation_summary] rows={len(summary)} output={args.output}")


if __name__ == "__main__":
    main()
