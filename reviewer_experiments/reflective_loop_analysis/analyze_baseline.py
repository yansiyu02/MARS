#!/usr/bin/env python3
"""Compute reflective-loop statistics from the stopped baseline MARS run."""

from __future__ import annotations
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import PROJECT_ROOT, asset_path

import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean


RUN_ROOT = Path(
    str(PROJECT_ROOT / 'runs/greedy_full_v1')
)
FULL_BASELINE = Path(
    str(asset_path('AgenticSelection/outputs/ablation_lambda_0_fixed_critic'))
)
BENCHMARK = Path(str(asset_path('data/lm_evaluation_data.jsonl')))
OUTPUT_DIR = Path(__file__).resolve().parent


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def ids(items: list[dict]) -> list[str]:
    return [
        item["candidate_id"]
        for item in items
        if isinstance(item, dict) and isinstance(item.get("candidate_id"), str)
    ]


def ndcg_at_5(predicted: list[str], ranks: dict[str, int]) -> float:
    def relevance(candidate_id: str) -> float:
        rank = ranks.get(candidate_id)
        return 0.0 if rank is None else 1.0 / math.log2(rank + 1.0)

    dcg = sum(
        relevance(candidate_id) / math.log2(index + 2.0)
        for index, candidate_id in enumerate(predicted[:5])
    )
    ideal = sorted((relevance(candidate_id) for candidate_id in ranks), reverse=True)[:5]
    idcg = sum(value / math.log2(index + 2.0) for index, value in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def top1_metrics(
    predicted: list[str], ranks: dict[str, int], vus_pr: dict[str, float]
) -> tuple[float, float, float]:
    if not predicted:
        return 0.0, 0.0, 0.0
    top1 = predicted[0]
    oracle_top1 = min(ranks, key=ranks.get)
    score = float(vus_pr.get(top1, 0.0))
    oracle_score = float(vus_pr.get(oracle_top1, 0.0))
    return float(top1 == oracle_top1), score, max(0.0, oracle_score - score)


def average(rows: list[dict], key: str) -> float:
    return mean(float(row[key]) for row in rows) if rows else 0.0


def metric_summary(rows: list[dict], prefix: str) -> dict[str, float]:
    return {
        "ndcg_at_5": average(rows, f"{prefix}_ndcg_at_5"),
        "top1_accuracy": average(rows, f"{prefix}_top1_accuracy"),
        "top1_vus_pr": average(rows, f"{prefix}_top1_vus_pr"),
        "top1_vus_pr_regret": average(rows, f"{prefix}_top1_vus_pr_regret"),
    }


def gains(rows: list[dict]) -> dict[str, float]:
    if not rows:
        return {
            "ndcg_at_5": 0.0,
            "top1_accuracy": 0.0,
            "top1_vus_pr": 0.0,
            "top1_vus_pr_regret_reduction": 0.0,
        }
    return {
        "ndcg_at_5": mean(row["final_ndcg_at_5"] - row["initial_ndcg_at_5"] for row in rows),
        "top1_accuracy": mean(
            row["final_top1_accuracy"] - row["initial_top1_accuracy"] for row in rows
        ),
        "top1_vus_pr": mean(
            row["final_top1_vus_pr"] - row["initial_top1_vus_pr"] for row in rows
        ),
        "top1_vus_pr_regret_reduction": mean(
            row["initial_top1_vus_pr_regret"] - row["final_top1_vus_pr_regret"]
            for row in rows
        ),
    }


def main() -> None:
    benchmark_rows = read_jsonl(BENCHMARK)
    benchmark_by_id = {item["sample_id"]: item for item in benchmark_rows}
    full_records = read_jsonl(FULL_BASELINE / "records.jsonl")
    full_round_distribution = Counter(
        int(record["num_actor_critic_rounds"]) for record in full_records
    )
    full_final_source_distribution = Counter(
        str(record.get("final_source", "")) for record in full_records
    )
    full_final_decision_distribution = Counter(
        str(record.get("critic_decision", "")) for record in full_records
    )

    joined: list[tuple[str, dict, dict]] = []
    shard_counts = {}
    for shard in sorted(path for path in RUN_ROOT.glob("repeat1_shard*") if path.is_dir()):
        records = {
            item["dataset_id"]: item
            for item in read_jsonl(shard / "records.observed.jsonl")
        }
        rounds = {
            item["dataset_id"]: item
            for item in read_jsonl(shard / "rounds.observed.jsonl")
        }
        common = sorted(records.keys() & rounds.keys())
        shard_counts[shard.name] = {
            "records": len(records),
            "round_logs": len(rounds),
            "matched": len(common),
        }
        joined.extend((shard.name, records[key], rounds[key]) for key in common)

    rows = []
    all_decisions: Counter[str] = Counter()
    first_decisions: Counter[str] = Counter()
    for shard, record, round_log in joined:
        benchmark = benchmark_by_id.get(record["dataset_id"])
        if benchmark is None:
            benchmark = benchmark_rows[int(record["query_index"])]
        expected_oracle = benchmark["candidates_sorted_by_rank"][:5]
        if expected_oracle != record["oracle_top_k"]:
            raise ValueError(
                f"Benchmark mismatch at query_index={record['query_index']}: "
                f"{record['dataset_id']}"
            )
        ranks = benchmark["candidate_ranks"]
        vus_pr = benchmark["candidate_vus_pr"]
        rounds = round_log.get("rounds", [])
        if not rounds:
            continue

        initial = ids(rounds[0].get("actor_top_k", []))
        final = list(record.get("predicted_top_k", []))
        decisions = [str(item.get("critic_decision", "")) for item in rounds]
        all_decisions.update(decision for decision in decisions if decision)
        first_decisions.update([decisions[0]])

        initial_acc, initial_vus, initial_regret = top1_metrics(initial, ranks, vus_pr)
        final_acc, final_vus, final_regret = top1_metrics(final, ranks, vus_pr)
        rows.append(
            {
                "shard": shard,
                "dataset_id": record["dataset_id"],
                "query_index": record.get("query_index"),
                "first_reviewer_decision": decisions[0],
                "num_actor_critic_rounds": len(rounds),
                "accepted_at_round_1": decisions[0] == "stop",
                "revision_requested": decisions[0] != "stop",
                "ranking_changed": initial != final,
                "initial_top_k": json.dumps(initial, ensure_ascii=False),
                "final_top_k": json.dumps(final, ensure_ascii=False),
                "initial_ndcg_at_5": ndcg_at_5(initial, ranks),
                "final_ndcg_at_5": ndcg_at_5(final, ranks),
                "initial_top1_accuracy": initial_acc,
                "final_top1_accuracy": final_acc,
                "initial_top1_vus_pr": initial_vus,
                "final_top1_vus_pr": final_vus,
                "initial_top1_vus_pr_regret": initial_regret,
                "final_top1_vus_pr_regret": final_regret,
            }
        )

    revised = [row for row in rows if row["revision_requested"]]
    changed = [row for row in rows if row["ranking_changed"]]
    total = len(rows)
    top1_improved = [
        row
        for row in rows
        if row["final_top1_vus_pr"] > row["initial_top1_vus_pr"] + 1e-12
    ]
    top1_worsened = [
        row
        for row in rows
        if row["final_top1_vus_pr"] < row["initial_top1_vus_pr"] - 1e-12
    ]
    top1_unchanged = [
        row
        for row in rows
        if abs(row["final_top1_vus_pr"] - row["initial_top1_vus_pr"]) <= 1e-12
    ]
    full_total = len(full_records)
    full_accept_count = full_round_distribution[1]
    summary = {
        "full_archived_baseline": {
            "path": str(FULL_BASELINE),
            "completed_cases": full_total,
            "round1_acceptance_count": full_accept_count,
            "round1_acceptance_rate": full_accept_count / full_total,
            "revision_loop_count": full_total - full_accept_count,
            "revision_loop_rate": 1.0 - full_accept_count / full_total,
            "mean_actor_critic_rounds": mean(
                int(record["num_actor_critic_rounds"]) for record in full_records
            ),
            "round_distribution": dict(sorted(full_round_distribution.items())),
            "final_source_distribution": dict(full_final_source_distribution),
            "final_reviewer_ranking_rate": (
                full_final_source_distribution["critic"] / full_total
            ),
            "final_reviewer_decision_distribution": dict(
                full_final_decision_distribution
            ),
            "final_performance": {
                "ndcg_at_5": mean(float(record["ndcg_at_k"]) for record in full_records),
                "top1_accuracy": mean(
                    float(record["top1_accuracy"]) for record in full_records
                ),
                "top1_vus_pr": mean(
                    float(record["predicted_top1_vus_pr"]) for record in full_records
                ),
                "top1_vus_pr_regret": mean(
                    float(record["top1_vus_pr_regret"]) for record in full_records
                ),
            },
            "initial_to_final_gain_available": False,
            "limitation": (
                "The 1452-row archive stores final records and round counts, but not "
                "the first-round ranking trajectory, so paired gain is not recoverable."
            ),
        },
        "scope": {
            "run": str(RUN_ROOT),
            "benchmark": str(BENCHMARK),
            "completed_matched_cases": total,
            "planned_cases": 1452,
            "coverage_rate": total / 1452,
            "shard_counts": shard_counts,
            "warning": (
                "The run was cancelled by the user. These are descriptive statistics "
                "for completed cases, not a complete or randomly sampled 1452-case result."
            ),
        },
        "loop": {
            "round1_acceptance_count": sum(row["accepted_at_round_1"] for row in rows),
            "round1_acceptance_rate": mean(row["accepted_at_round_1"] for row in rows),
            "round1_revision_request_count": len(revised),
            "round1_revision_request_rate": len(revised) / total,
            "final_ranking_changed_count": len(changed),
            "final_ranking_changed_rate": len(changed) / total,
            "mean_actor_critic_rounds": mean(
                row["num_actor_critic_rounds"] for row in rows
            ),
            "round_distribution": dict(
                sorted(Counter(row["num_actor_critic_rounds"] for row in rows).items())
            ),
            "first_reviewer_decision_distribution": dict(first_decisions),
            "all_reviewer_decision_distribution": dict(all_decisions),
        },
        "performance": {
            "all_completed_cases": {
                "initial": metric_summary(rows, "initial"),
                "final": metric_summary(rows, "final"),
                "mean_final_minus_initial": gains(rows),
            },
            "revision_requested_cases": {
                "count": len(revised),
                "initial": metric_summary(revised, "initial"),
                "final": metric_summary(revised, "final"),
                "mean_final_minus_initial": gains(revised),
            },
            "ranking_changed_cases": {
                "count": len(changed),
                "initial": metric_summary(changed, "initial"),
                "final": metric_summary(changed, "final"),
                "mean_final_minus_initial": gains(changed),
            },
            "top1_vus_pr_outcomes": {
                "improved_count": len(top1_improved),
                "unchanged_count": len(top1_unchanged),
                "worsened_count": len(top1_worsened),
                "top1_changed_count": len(top1_improved) + len(top1_worsened),
                "mean_gain_when_top1_changed": gains(
                    top1_improved + top1_worsened
                )["top1_vus_pr"],
            },
        },
        "definitions": {
            "acceptance_rate": "Fraction whose first reviewer decision is stop.",
            "revision_rate": "Fraction whose first reviewer decision is not stop.",
            "ranking_changed_rate": "Fraction whose final ordered top-5 differs from the first actor top-5.",
            "average_rounds": "Mean number of actor-reviewer rounds per completed case.",
            "performance_gain": (
                "Mean per-case final minus initial metric; regret reduction is initial "
                "regret minus final regret. NDCG@5 matches the archived evaluator."
            ),
        },
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "baseline_loop_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (OUTPUT_DIR / "baseline_loop_cases.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
