#!/usr/bin/env python3
"""Merge interrupted/resumed full-MARS shards and write the final Q2 report."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import statistics
from pathlib import Path


METRIC_FIELDS = (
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


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def mean_metrics(records: list[dict]) -> dict[str, float]:
    result = {}
    for field in METRIC_FIELDS:
        values = [
            float(record[field])
            for record in records
            if isinstance(record.get(field), (int, float))
        ]
        result[field] = float(statistics.mean(values)) if values else 0.0
    return result


def iso(path: Path, key: str) -> dt.datetime | None:
    value = json.loads(path.read_text()).get(key)
    return dt.datetime.fromisoformat(value) if value else None


def merge(
    condition_dir: Path,
    record_paths: list[Path],
    manifest_paths: list[Path],
) -> dict:
    records = [record for path in record_paths for record in read_jsonl(path)]
    records.sort(key=lambda record: record["query_index"])
    indices = [record["query_index"] for record in records]
    if indices != list(range(1452)):
        raise AssertionError(
            f"{condition_dir.name}: expected indices 0..1451, got "
            f"{len(indices)} records with range {indices[:1]}..{indices[-1:]}"
        )

    starts = [value for path in manifest_paths if (value := iso(path, "started_at"))]
    finishes = [
        value for path in manifest_paths if (value := iso(path, "finished_at"))
    ]
    payload = {
        "schema_version": 1,
        "num_records": len(records),
        "metrics": mean_metrics(records),
        "timing": {
            "wall_seconds_including_interruption": (
                max(finishes) - min(starts)
            ).total_seconds(),
            "started_at": min(starts).isoformat(),
            "finished_at": max(finishes).isoformat(),
        },
        "record_sources": [str(path) for path in record_paths],
        "manifest_sources": [str(path) for path in manifest_paths],
    }
    (condition_dir / "records_merged.jsonl").write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    )
    (condition_dir / "summary_merged.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output_root", type=Path)
    parser.add_argument("matrix_root", type=Path)
    args = parser.parse_args()

    baseline_dir = args.output_root / "baseline"
    winner_dir = args.output_root / "length_512"
    baseline = merge(
        baseline_dir,
        [
            baseline_dir / "shard0/records.jsonl",
            baseline_dir / "shard1/records.jsonl",
        ],
        [
            baseline_dir / "shard0/launch_manifest.json",
            baseline_dir / "shard1/launch_manifest.json",
        ],
    )
    winner = merge(
        winner_dir,
        [
            winner_dir / "shard0/records.jsonl",
            winner_dir / "shard1/records.observed.jsonl",
            winner_dir / "shard1_resume/records.jsonl",
        ],
        [
            winner_dir / "shard0/launch_manifest.json",
            winner_dir / "shard1/launch_manifest.json",
            winner_dir / "shard1_resume/launch_manifest.json",
        ],
    )

    retrieval = json.loads(
        (args.matrix_root / "screen_1452_summary.json").read_text()
    )
    comparison = {
        "schema_version": 1,
        "retrieval_winner": retrieval["winner"],
        "selection": {
            "baseline": baseline,
            "length_512": winner,
            "delta_length_512_minus_baseline": {
                field: winner["metrics"][field] - baseline["metrics"][field]
                for field in METRIC_FIELDS
            },
        },
    }
    (args.output_root / "comparison.json").write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False) + "\n"
    )

    lines = [
        "# Q2 multi-seed sensitivity and downstream selection",
        "",
        "All training runs use fixed `split_seed=42`; model seeds are 42/43/44.",
        "",
        "## Retrieval screening (1452 queries against 3453 memories)",
        "",
        "| Configuration | NDCG@5 mean ± std | Paired delta vs baseline |",
        "|---|---:|---:|",
    ]
    for name, group in retrieval["groups"].items():
        metric = group["aggregate"]["ndcg_at_5"]
        delta = retrieval["paired_ndcg_at_5_delta_vs_baseline"][name]
        lines.append(
            f"| {name} | {metric['mean']:.4f} ± {metric['std']:.4f} "
            f"| {delta['mean']:+.4f} ± {delta['std']:.4f} |"
        )
    lines.extend(
        [
            "",
            "The retrieval winner is `length_512` "
            f"({retrieval['groups']['length_512']['aggregate']['ndcg_at_5']['mean']:.4f} "
            "vs "
            f"{retrieval['groups']['baseline']['aggregate']['ndcg_at_5']['mean']:.4f}).",
            "",
            "## Full real-vLLM MARS selection (1452 records each)",
            "",
            "| Configuration | Top-1 VUS-PR | Regret | NDCG@5 | Top-1 accuracy | Mean rounds |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for name, payload in (("baseline", baseline), ("length_512", winner)):
        metric = payload["metrics"]
        lines.append(
            f"| {name} | {metric['predicted_top1_vus_pr']:.4f} "
            f"| {metric['top1_vus_pr_regret']:.4f} "
            f"| {metric['ndcg_at_k']:.4f} | {metric['top1_accuracy']:.4f} "
            f"| {metric['num_actor_critic_rounds']:.4f} |"
        )
    delta = comparison["selection"]["delta_length_512_minus_baseline"]
    lines.extend(
        [
            "",
            "Although length 512 improves Stage-1 retrieval NDCG@5, it does not "
            "improve final MARS selection under this representative-seed test: "
            f"Top-1 VUS-PR delta {delta['predicted_top1_vus_pr']:+.4f}, "
            f"regret delta {delta['top1_vus_pr_regret']:+.4f}.",
            "",
            "All full-selection runs used real vLLM 0.17.0, Qwen3.5-9B Actor, "
            "ChatTS-8B Reviewer, and explicit FlashAttention 2.",
        ]
    )
    (args.output_root / "REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
