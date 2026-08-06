"""Aggregate paired isolated Step-3 A/B results across fixed seeds."""

import argparse
import csv
import glob
import json
import os


METRICS = ("ACC", "ARI", "NMI", "Known_ACC", "Novel_ACC")
EXPECTED_SCHEMA = "stage2-pairwise-full-refit-stage3-ab-v3-speaker"


def _experiment_key(record):
    experiment = record["experiment"]
    return (
        experiment["dataset"],
        float(experiment["labeled_ratio"]),
        float(experiment["known_cls_ratio"]),
        experiment["input_strategy"],
        int(experiment["with_speaker"]),
        int(experiment["num_train_epochs"]),
        float(record["noise_ratio"]),
    )


def summarize(input_root, minimum_seeds, status_file=None):
    paths = glob.glob(
        os.path.join(
            input_root, "**", "stage3_ab", "**", "stage3_ab_summary.json"
        ),
        recursive=True,
    )
    records = []
    run_statuses = []
    ignored_schema_count = 0
    for path in paths:
        with open(path, "r", encoding="utf-8") as handle:
            record = json.load(handle)
        if record.get("schema") != EXPECTED_SCHEMA:
            ignored_schema_count += 1
            continue
        run_statuses.append(
            {
                "seed": int(record["seed"]),
                "status": record.get("status", "unknown"),
                "reason": record.get("reason"),
                "source_path": os.path.abspath(path),
            }
        )
        if record.get("status") == "completed":
            record["source_path"] = os.path.abspath(path)
            records.append(record)
    launch_status = []
    if status_file and os.path.exists(status_file):
        with open(status_file, "r", encoding="utf-8", newline="") as handle:
            launch_status = list(csv.DictReader(handle))
    if not records:
        return {
            "status": "incomplete",
            "reason": "no_completed_stage3_ab_runs",
            "run_statuses": run_statuses,
            "launch_status": launch_status,
            "ignored_old_schema_summary_count": ignored_schema_count,
            "promotion_gate_passed": False,
        }

    keys = {_experiment_key(record) for record in records}
    if len(keys) != 1:
        raise ValueError(
            "Stage-2 A/B summaries contain multiple experiment configurations."
        )
    by_seed = {}
    for record in records:
        seed = int(record["seed"])
        if seed in by_seed:
            raise ValueError(f"Duplicate completed Stage-2 A/B result for seed {seed}.")
        by_seed[seed] = record

    paired = []
    for seed in sorted(by_seed):
        record = by_seed[seed]
        baseline = record["arms"][
            "production_lifecycle_control_student"
        ]["results"]
        candidate = record["arms"][
            "pairwise_full_data_refit_student"
        ]["results"]
        deltas = {
            metric: float(candidate[metric]) - float(baseline[metric])
            for metric in METRICS
            if metric in baseline and metric in candidate
        }
        paired.append(
            {
                "seed": seed,
                "baseline": {key: baseline[key] for key in deltas},
                "candidate": {key: candidate[key] for key in deltas},
                "candidate_minus_baseline": deltas,
                "changed_sample_count": record["masks"]["comparison"][
                    "changed_sample_count"
                ],
                "source_path": record["source_path"],
            }
        )

    common_metrics = set(METRICS)
    for item in paired:
        common_metrics &= set(item["candidate_minus_baseline"])
    mean_delta = {
        metric: sum(
            item["candidate_minus_baseline"][metric] for item in paired
        )
        / len(paired)
        for metric in METRICS
        if metric in common_metrics
    }
    enough_seeds = len(paired) >= int(minimum_seeds)
    has_required_metrics = {"ACC", "Novel_ACC"}.issubset(mean_delta)
    promotion_gate = bool(
        enough_seeds
        and has_required_metrics
        and mean_delta["Novel_ACC"] > 0.0
        and mean_delta["ACC"] >= 0.0
        and all(item["changed_sample_count"] > 0 for item in paired)
    )
    return {
        "status": "complete" if enough_seeds else "incomplete",
        "experiment": dict(zip(
            (
                "dataset",
                "labeled_ratio",
                "known_cls_ratio",
                "input_strategy",
                "with_speaker",
                "num_train_epochs",
                "noise_ratio",
            ),
            next(iter(keys)),
        )),
        "seed_count": len(paired),
        "required_seed_count": int(minimum_seeds),
        "run_statuses": run_statuses,
        "launch_status": launch_status,
        "ignored_old_schema_summary_count": ignored_schema_count,
        "paired_results": paired,
        "mean_candidate_minus_baseline": mean_delta,
        "promotion_gate": {
            "enough_seeds": enough_seeds,
            "required_metrics_present": has_required_metrics,
            "mean_novel_acc_strictly_improved": bool(
                has_required_metrics and mean_delta["Novel_ACC"] > 0.0
            ),
            "mean_acc_non_degraded": bool(
                has_required_metrics and mean_delta["ACC"] >= 0.0
            ),
            "masks_changed_in_every_seed": all(
                item["changed_sample_count"] > 0 for item in paired
            ),
        },
        "promotion_gate_passed": promotion_gate,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", default="outputs/stage2_validation")
    parser.add_argument(
        "--output",
        default="outputs/stage2_validation/stage3_ab_multi_seed_summary.json",
    )
    parser.add_argument("--minimum-seeds", type=int, default=3)
    parser.add_argument("--status-file", default=None)
    args = parser.parse_args()
    if args.minimum_seeds <= 0:
        parser.error("--minimum-seeds must be positive.")
    summary = summarize(args.input_root, args.minimum_seeds, args.status_file)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    temporary = args.output + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    os.replace(temporary, args.output)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
