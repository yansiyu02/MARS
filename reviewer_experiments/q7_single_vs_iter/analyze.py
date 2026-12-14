#!/usr/bin/env python3
"""Analyze paired actor-only, temporal-summary, one-pass, and full MARS."""
from __future__ import annotations

import argparse
import collections
import json
import statistics
from pathlib import Path
from typing import Any

GROUPS = ("KDD21", "N-MSL", "N-SMP", "SMD")
ALIASES = {"NASA-MSL-new": "N-MSL", "NASA-SMAP-new": "N-SMP"}
STAGES = ("actor_only", "temporal_summary_once", "one_pass_review", "full_mars")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def ids(ranking: Any) -> list[str]:
    if not isinstance(ranking, list):
        return []
    result = []
    for item in ranking:
        value = item.get("candidate_id") if isinstance(item, dict) else item
        if isinstance(value, str):
            result.append(value)
    return result


def mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def group_name(row: dict[str, Any]) -> str:
    raw = str(
        row.get("dataset_name")
        or row.get("dataset")
        or row.get("benchmark")
        or ""
    )
    return ALIASES.get(raw, raw)


def candidate_scores(row: dict[str, Any]) -> dict[str, float]:
    candidates = row.get("candidates") or row.get("candidate_performances") or []
    result: dict[str, float] = {}
    for candidate in candidates:
        candidate_id = str(candidate.get("candidate_id") or candidate.get("id"))
        metrics = candidate.get("metrics") or candidate
        value = metrics.get("vus_pr")
        if value is None:
            value = metrics.get("VUS-PR")
        if value is not None:
            result[candidate_id] = float(value)
    return result


def read_runs(directories: list[Path]) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    records: dict[str, dict[str, Any]] = {}
    traces: dict[str, dict[str, Any]] = {}
    generations: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    executions: list[dict[str, Any]] = []
    for directory in directories:
        execution = json.loads((directory / "execution.json").read_text())
        executions.append(execution)
        for row in load_jsonl(directory / "records.jsonl"):
            dataset_id = str(row["dataset_id"])
            if dataset_id in records:
                raise ValueError(f"duplicate record: {dataset_id}")
            records[dataset_id] = row
        for row in load_jsonl(directory / "rounds.observed.jsonl"):
            dataset_id = str(row["dataset_id"])
            if dataset_id in traces:
                raise ValueError(f"duplicate trace: {dataset_id}")
            traces[dataset_id] = row
        generations.extend(load_jsonl(directory / "actor_generations.jsonl"))
        summary_path = directory / "temporal_summaries.jsonl"
        if summary_path.exists():
            summaries.extend(load_jsonl(summary_path))
    return records, traces, generations, summaries, executions


def stage_summary(rows: list[dict[str, Any]], stage: str) -> dict[str, Any]:
    by_group: dict[str, list[float]] = collections.defaultdict(list)
    regrets: dict[str, list[float]] = collections.defaultdict(list)
    for row in rows:
        ranking = row[stage]
        if not ranking or ranking[0] not in row["gold"]:
            continue
        score = row["gold"][ranking[0]]
        group = row["group"]
        by_group[group].append(score)
        regrets[group].append(max(row["gold"].values()) - score)
    groups = {
        group: {
            "n": len(by_group[group]),
            "mean_top1_vus_pr": mean(by_group[group]),
            "mean_regret": mean(regrets[group]),
        }
        for group in GROUPS
    }
    complete = all(groups[group]["n"] == 16 for group in GROUPS)
    return {
        "n": sum(len(values) for values in by_group.values()),
        "complete_16_per_group": complete,
        "groups": groups,
        "macro_top1_vus_pr": (
            mean([groups[group]["mean_top1_vus_pr"] for group in GROUPS])
            if complete
            else None
        ),
        "macro_regret": (
            mean([groups[group]["mean_regret"] for group in GROUPS])
            if complete
            else None
        ),
        "weighted_top1_vus_pr": mean(
            [value for values in by_group.values() for value in values]
        ),
    }


def transition(
    rows: list[dict[str, Any]], before: str, after: str
) -> dict[str, Any]:
    changed = improved = declined = neutral = 0
    deltas: list[float] = []
    for row in rows:
        left, right = row[before], row[after]
        if not left or not right:
            continue
        if left[0] not in row["gold"] or right[0] not in row["gold"]:
            continue
        delta = row["gold"][right[0]] - row["gold"][left[0]]
        deltas.append(delta)
        if left[0] != right[0]:
            changed += 1
            if delta > 1e-12:
                improved += 1
            elif delta < -1e-12:
                declined += 1
            else:
                neutral += 1
    return {
        "comparable": len(deltas),
        "top1_changed": changed,
        "improved_changes": improved,
        "declined_changes": declined,
        "neutral_changes": neutral,
        "improvement_rate_all": improved / len(deltas) if deltas else None,
        "decline_rate_all": declined / len(deltas) if deltas else None,
        "mean_delta_vus_pr": mean(deltas),
    }


def diagnostics(
    generations: list[dict[str, Any]], summaries: list[dict[str, Any]]
) -> dict[str, Any]:
    return {
        "actor_calls": len(generations),
        "actor_targets": len({row["dataset_id"] for row in generations}),
        "actor_parse_errors": sum(bool(row.get("parse_error")) for row in generations),
        "actor_direct_json_valid_rate": mean(
            [float(bool(row.get("direct_json_valid"))) for row in generations]
        ),
        "actor_recoverable_json_rate": mean(
            [float(bool(row.get("recoverable_json"))) for row in generations]
        ),
        "actor_unknown_candidate_calls": sum(
            int(row.get("unknown_candidate_count", 0) > 0) for row in generations
        ),
        "actor_total_batch_seconds": sum(
            float(row.get("batch_seconds", 0.0)) for row in generations
        ),
        "reviewer_summary_calls": len(summaries),
        "reviewer_summary_parse_errors": sum(
            bool(row.get("parse_error")) for row in summaries
        ),
        "summary_prompts_with_candidate_id": sum(
            bool(row.get("prompt_contains_candidate_id")) for row in summaries
        ),
        "summary_prompts_with_case_id": sum(
            bool(row.get("prompt_contains_case_id")) for row in summaries
        ),
        "reviewer_summary_total_batch_seconds": sum(
            float(row.get("batch_seconds", 0.0)) for row in summaries
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--mars", type=Path, action="append", required=True)
    parser.add_argument("--temporal", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    selected = {
        str(row["dataset_id"]): row for row in manifest["selected"]
    }
    benchmark = {
        str(row["dataset_id"]): row for row in load_jsonl(args.benchmark)
    }
    mars_records, mars_traces, mars_generations, _, mars_executions = read_runs(
        args.mars
    )
    (
        temporal_records,
        temporal_traces,
        temporal_generations,
        temporal_summaries,
        temporal_executions,
    ) = read_runs(args.temporal)

    rows: list[dict[str, Any]] = []
    for dataset_id, selected_row in selected.items():
        if (
            dataset_id not in mars_records
            or dataset_id not in mars_traces
            or dataset_id not in temporal_records
            or dataset_id not in temporal_traces
        ):
            continue
        mars_rounds = mars_traces[dataset_id]["rounds"]
        if not mars_rounds:
            continue
        initial = ids(mars_rounds[0].get("actor_top_k"))
        accepted = ids(mars_rounds[0].get("critic_accepted_top_k"))
        rows.append(
            {
                "dataset_id": dataset_id,
                "group": selected_row["group"],
                "gold": candidate_scores(benchmark[dataset_id]),
                "actor_only": initial[:5],
                "temporal_summary_once": ids(
                    temporal_records[dataset_id].get("top_k")
                )[:5],
                "one_pass_review": (accepted or initial)[:5],
                "full_mars": ids(mars_records[dataset_id].get("top_k"))[:5],
                "mars_round_count": len(mars_rounds),
                "case_hash_manifest": selected_row["cases_sha256"],
                "case_hash_mars": mars_traces[dataset_id][
                    "frozen_cases_sha256"
                ],
                "case_hash_temporal": temporal_traces[dataset_id][
                    "frozen_cases_sha256"
                ],
            }
        )

    report = {
        "schema": "mars-single-vs-iter-report-v1",
        "targets": len(rows),
        "expected_targets": 64,
        "unique_targets": len({row["dataset_id"] for row in rows}),
        "group_counts": dict(collections.Counter(row["group"] for row in rows)),
        "stage_metrics": {
            stage: stage_summary(rows, stage) for stage in STAGES
        },
        "paired_vs_actor_only": {
            stage: transition(rows, "actor_only", stage)
            for stage in STAGES[1:]
        },
        "diagnostics": {
            "mars": diagnostics(mars_generations, []),
            "temporal_summary_once": diagnostics(
                temporal_generations, temporal_summaries
            ),
        },
        "audit": {
            "all_case_hashes_match": all(
                row["case_hash_manifest"]
                == row["case_hash_mars"]
                == row["case_hash_temporal"]
                for row in rows
            ),
            "mars_round_count_max": max(
                (row["mars_round_count"] for row in rows), default=0
            ),
            "mars_runs_completed": all(
                run.get("status") == "completed" for run in mars_executions
            ),
            "temporal_runs_completed": all(
                run.get("status") == "completed"
                for run in temporal_executions
            ),
            "all_runs_non_thinking": all(
                run.get("thinking") is False
                for run in mars_executions + temporal_executions
            ),
            "all_runs_gpu_5_6": all(
                run.get("cuda_visible_devices") == "5,6"
                for run in mars_executions + temporal_executions
            ),
            "temporal_actor_exactly_once_per_target": (
                len(temporal_generations) == len(rows)
                and all(
                    int(row.get("round", 0)) == 1
                    for row in temporal_generations
                )
            ),
            "temporal_reviewer_exactly_once_per_target": (
                len(temporal_summaries) == len(rows)
            ),
            "summary_prompt_information_isolated": all(
                not row.get("prompt_contains_candidate_id")
                and not row.get("prompt_contains_case_id")
                for row in temporal_summaries
            ),
        },
        "limitations": [
            "This is a fixed 64-target, single-seed paired comparison.",
            "It cannot estimate multi-seed stability.",
            "Actor-only, one-pass review, and full MARS share one deterministic trajectory.",
        ],
        "per_target": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    print(json.dumps({key: report[key] for key in ("targets", "stage_metrics", "audit")}, indent=2))


if __name__ == "__main__":
    main()
