#!/usr/bin/env python3
"""Aggregate Q2 retrieval seeds and full-MARS records by benchmark dataset."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


RETRIEVAL_METRICS = (
    "ndcg_at_5",
    "ndcg_at_10",
    "ndcg_at_20",
    "top_1_regret",
    "top_5_avg_regret",
)
MARS_METRICS = (
    "hit_at_k",
    "top1_accuracy",
    "overlap_at_k",
    "jaccard_at_k",
    "ndcg_at_k",
    "mrr",
    "predicted_top1_oracle_rank",
    "predicted_top1_vus_pr",
    "oracle_top1_vus_pr",
    "top1_vus_pr_regret",
    "num_actor_critic_rounds",
)


def aggregate(values: list[float]) -> dict[str, float | list[float]]:
    return {
        "values": values,
        "mean": statistics.mean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("matrix_root", type=Path)
    parser.add_argument("full_mars_root", type=Path)
    parser.add_argument("benchmark", type=Path)
    args = parser.parse_args()

    screen = json.loads((args.matrix_root / "screen_1452_summary.json").read_text())
    retrieval: dict[str, dict] = {}
    for condition, group in screen["groups"].items():
        seed_summaries = [
            json.loads((Path(seed["run_dir"]) / "screen_1452.json").read_text())
            for seed in group["seeds"]
        ]
        datasets = seed_summaries[0]["summary"]["by_dataset"]
        retrieval[condition] = {}
        for dataset, first in datasets.items():
            retrieval[condition][dataset] = {
                "num_queries": first["num_queries"],
                **{
                    metric: aggregate(
                        [
                            float(summary["summary"]["by_dataset"][dataset][metric])
                            for summary in seed_summaries
                        ]
                    )
                    for metric in RETRIEVAL_METRICS
                },
            }

    benchmark = read_jsonl(args.benchmark)
    dataset_for_index = {
        index: row["meta_features"]["dataset_name"]
        for index, row in enumerate(benchmark)
    }
    mars: dict[str, dict] = {}
    for condition in ("baseline", "length_512"):
        records = read_jsonl(
            args.full_mars_root / condition / "records_merged.jsonl"
        )
        grouped: dict[str, list[dict]] = {}
        for record in records:
            grouped.setdefault(dataset_for_index[record["query_index"]], []).append(
                record
            )
        mars[condition] = {
            dataset: {
                "num_queries": len(items),
                **{
                    metric: statistics.mean(float(item[metric]) for item in items)
                    for metric in MARS_METRICS
                },
            }
            for dataset, items in sorted(grouped.items())
        }

    deltas = {
        dataset: {
            metric: mars["length_512"][dataset][metric]
            - mars["baseline"][dataset][metric]
            for metric in MARS_METRICS
        }
        for dataset in mars["baseline"]
    }
    payload = {
        "schema_version": 1,
        "protocol": {
            "split_seed": 42,
            "model_seeds": [42, 43, 44],
            "retrieval_queries": 1452,
            "memory_records": 3453,
            "full_mars_seed": 42,
        },
        "retrieval_by_condition_and_dataset": retrieval,
        "full_mars_by_condition_and_dataset": mars,
        "full_mars_delta_length_512_minus_baseline": deltas,
    }
    output = args.full_mars_root / "dataset_breakdown.json"
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    compact = {
        "retrieval": [
            {
                "condition": condition,
                "dataset": dataset,
                "n": metrics["num_queries"],
                "ndcg5": metrics["ndcg_at_5"],
                "regret1": metrics["top_1_regret"],
            }
            for condition, datasets in retrieval.items()
            for dataset, metrics in datasets.items()
        ],
        "mars": [
            {
                "condition": condition,
                "dataset": dataset,
                "n": metrics["num_queries"],
                "vus_pr": metrics["predicted_top1_vus_pr"],
                "regret": metrics["top1_vus_pr_regret"],
                "ndcg5": metrics["ndcg_at_k"],
                "top1_accuracy": metrics["top1_accuracy"],
                "rounds": metrics["num_actor_critic_rounds"],
            }
            for condition, datasets in mars.items()
            for dataset, metrics in datasets.items()
        ],
    }
    (args.full_mars_root / "dataset_breakdown_compact.json").write_text(
        json.dumps(compact, separators=(",", ":"), ensure_ascii=False) + "\n"
    )
    print(output)


if __name__ == "__main__":
    main()
