#!/usr/bin/env python3
"""Analyze paired Q7 thinking runs and historical non-thinking references."""
from __future__ import annotations

import argparse
import collections
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any

ALIASES = {"NASA-MSL-new": "N-MSL", "NASA-SMAP-new": "N-SMP"}
GROUPS = ("KDD21", "N-MSL", "N-SMP", "SMD")


def safe_id(value: object) -> str:
    return re.sub(r"[^0-9A-Za-z_.-]+", "_", str(value))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def ids(ranking: Any) -> list[str]:
    if not isinstance(ranking, list):
        return []
    result = []
    for item in ranking:
        candidate = item.get("candidate_id") if isinstance(item, dict) else item
        if isinstance(candidate, str):
            result.append(candidate)
    return result


def mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def ranking_score(ranking: list[str], gold: dict[str, float]) -> float | None:
    return gold.get(ranking[0]) if ranking else None


def summarize_stage(
    rows: list[dict[str, Any]],
    stage: str,
) -> dict[str, Any]:
    by_group: dict[str, list[float]] = collections.defaultdict(list)
    regrets: dict[str, list[float]] = collections.defaultdict(list)
    for row in rows:
        ranking = row[stage]
        score = ranking_score(ranking, row["gold"])
        if score is None:
            continue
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


def transition(rows: list[dict[str, Any]], before: str, after: str) -> dict[str, Any]:
    changed = improved = declined = unchanged = 0
    deltas = []
    for row in rows:
        before_score = ranking_score(row[before], row["gold"])
        after_score = ranking_score(row[after], row["gold"])
        if before_score is None or after_score is None:
            continue
        delta = after_score - before_score
        deltas.append(delta)
        if row[before][:1] != row[after][:1]:
            changed += 1
            if delta > 1e-12:
                improved += 1
            elif delta < -1e-12:
                declined += 1
            else:
                unchanged += 1
    return {
        "comparable": len(deltas),
        "top1_changed": changed,
        "improved_changes": improved,
        "wrong_or_harmful_changes": declined,
        "neutral_changes": unchanged,
        "wrong_revision_rate_among_changes": declined / changed if changed else None,
        "wrong_revision_rate_all_targets": declined / len(deltas) if deltas else None,
        "mean_delta_vus_pr": mean(deltas),
    }


def final_complete_json(raw: str) -> dict[str, Any] | None:
    """Return the last complete JSON object containing top_k in a mixed response."""
    decoder = json.JSONDecoder()
    recovered = []
    for match in re.finditer(r"\{", raw):
        try:
            value, _ = decoder.raw_decode(raw, match.start())
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and isinstance(value.get("top_k"), list):
            recovered.append(value)
    return recovered[-1] if recovered else None


def summarize_generations(
    rows: list[dict[str, Any]],
    valid_candidates: dict[str, set[str]],
) -> dict[str, Any]:
    if not rows:
        return {"calls": 0}
    preamble_chars = []
    calls_without_action_key = 0
    final_json_calls = 0
    calls_with_candidate_hallucination = 0
    for row in rows:
        raw = str(row.get("raw_text", ""))
        positions = [
            position
            for marker in ('"action"', '"top_k"')
            if (position := raw.find(marker)) >= 0
        ]
        if positions:
            preamble_chars.append(float(min(positions)))
        else:
            preamble_chars.append(float(len(raw)))
            calls_without_action_key += 1
        final_json = final_complete_json(raw)
        if final_json is not None:
            final_json_calls += 1
            raw_ids = ids(final_json["top_k"])
            valid = valid_candidates.get(str(row.get("dataset_id")), set())
            calls_with_candidate_hallucination += int(
                any(candidate not in valid for candidate in raw_ids)
            )
    return {
        "calls": len(rows),
        "targets": len({row["dataset_id"] for row in rows}),
        "direct_json_valid_rate": mean(
            [float(bool(row.get("direct_json_valid"))) for row in rows]
        ),
        "recoverable_json_rate": mean(
            [float(bool(row.get("recoverable_json"))) for row in rows]
        ),
        "candidate_hallucination_evaluable_calls": final_json_calls,
        "calls_with_candidate_hallucination": calls_with_candidate_hallucination,
        "candidate_hallucination_rate": (
            calls_with_candidate_hallucination / final_json_calls
            if final_json_calls
            else None
        ),
        "mean_raw_chars": mean([float(row.get("raw_chars", 0)) for row in rows]),
        "mean_chars_before_action_or_top_k_key": mean(preamble_chars),
        "calls_without_action_or_top_k_key": calls_without_action_key,
        "mean_reasoning_chars": mean(
            [
                float(row.get("reasoning_chars", row.get("thinking_chars", 0)))
                for row in rows
            ]
        ),
        "think_marker_or_reasoning_rate": mean(
            [
                float(
                    bool(row.get("think_tag_present"))
                    or int(row.get("reasoning_chars", 0)) > 0
                )
                for row in rows
            ]
        ),
        "finish_reason_counts": dict(
            collections.Counter(str(row.get("finish_reason")) for row in rows)
        ),
        "mean_output_tokens_when_recorded": mean(
            [
                float(row["output_token_count"])
                for row in rows
                if isinstance(row.get("output_token_count"), int)
            ]
        ),
        "max_output_tokens_when_recorded": max(
            (
                int(row["output_token_count"])
                for row in rows
                if isinstance(row.get("output_token_count"), int)
            ),
            default=None,
        ),
        "transport_errors": sum(bool(row.get("transport_error")) for row in rows),
        "parse_errors_after_repair": sum(bool(row.get("parse_error")) for row in rows),
    }


def load_condition(
    name: str,
    directories: list[Path],
    selected: dict[str, dict[str, Any]],
    gold: dict[str, dict[str, float]],
    frozen_cases: dict[str, list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    traces: dict[str, dict[str, Any]] = {}
    generations: list[dict[str, Any]] = []
    for directory in directories:
        for row in load_jsonl(directory / "records.jsonl"):
            if row["dataset_id"] in records:
                raise ValueError(f"{name}: duplicate record {row['dataset_id']}")
            records[row["dataset_id"]] = row
        for row in load_jsonl(directory / "rounds.observed.jsonl"):
            traces[row["dataset_id"]] = row
        generations.extend(load_jsonl(directory / "actor_generations.jsonl"))
    generations = [
        row for row in generations if row.get("dataset_id") in selected
    ]

    analyzed = []
    context = {
        "targets": 0,
        "initial_top1_in_any_case_top1": 0,
        "initial_top1_in_any_case_top5": 0,
        "initial_top5_supported_items": 0,
        "initial_top5_total_items": 0,
        "nonempty_initial_rationales": 0,
        "initial_rationales": 0,
    }
    for dataset_id, info in selected.items():
        if dataset_id not in records or dataset_id not in traces:
            continue
        trace = traces[dataset_id]
        rounds = trace["rounds"]
        if not rounds:
            continue
        initial = ids(rounds[0].get("actor_top_k"))
        accepted = ids(rounds[0].get("critic_accepted_top_k"))
        review = accepted[:5] if accepted else initial[:5]
        final = ids(records[dataset_id].get("predicted_top_k"))
        analyzed.append(
            {
                "dataset_id": dataset_id,
                "group": info["group"],
                "gold": gold[dataset_id],
                "initial_actor": initial[:5],
                "first_review": review,
                "final": final[:5],
            }
        )
        cases = frozen_cases[dataset_id]
        case_top1 = {case["top_candidates"][0] for case in cases if case["top_candidates"]}
        case_top5 = {
            candidate
            for case in cases
            for candidate in case["top_candidates"][:5]
        }
        context["targets"] += 1
        context["initial_top1_in_any_case_top1"] += int(
            bool(initial) and initial[0] in case_top1
        )
        context["initial_top1_in_any_case_top5"] += int(
            bool(initial) and initial[0] in case_top5
        )
        context["initial_top5_supported_items"] += sum(
            candidate in case_top5 for candidate in initial[:5]
        )
        context["initial_top5_total_items"] += len(initial[:5])
        for item in rounds[0].get("actor_top_k", []):
            if isinstance(item, dict):
                context["initial_rationales"] += 1
                context["nonempty_initial_rationales"] += int(
                    bool(str(item.get("rationale", "")).strip())
                )
    context_summary = {
        **context,
        "initial_top1_case_top1_support_rate": (
            context["initial_top1_in_any_case_top1"] / context["targets"]
            if context["targets"]
            else None
        ),
        "initial_top1_case_top5_support_rate": (
            context["initial_top1_in_any_case_top5"] / context["targets"]
            if context["targets"]
            else None
        ),
        "initial_top5_item_support_rate": (
            context["initial_top5_supported_items"]
            / context["initial_top5_total_items"]
            if context["initial_top5_total_items"]
            else None
        ),
        "nonempty_rationale_rate": (
            context["nonempty_initial_rationales"] / context["initial_rationales"]
            if context["initial_rationales"]
            else None
        ),
    }
    report = {
        "targets": len(analyzed),
        "stages": {
            stage: summarize_stage(analyzed, stage)
            for stage in ("initial_actor", "first_review", "final")
        },
        "initial_to_first_review": transition(
            analyzed, "initial_actor", "first_review"
        ),
        "initial_to_final": transition(analyzed, "initial_actor", "final"),
        "format_and_reasoning": summarize_generations(
            generations,
            {
                dataset_id: set(scores)
                for dataset_id, scores in gold.items()
                if dataset_id in selected
            },
        ),
        "context_utilization": context_summary,
    }
    return analyzed, report


def load_historical(
    path: Path,
    selected: dict[str, dict[str, Any]],
    gold: dict[str, dict[str, float]],
) -> list[dict[str, Any]]:
    records = {row["dataset_id"]: row for row in load_jsonl(path)}
    result = []
    for dataset_id, info in selected.items():
        if dataset_id not in records:
            continue
        ranking = ids(records[dataset_id].get("predicted_top_k"))
        result.append(
            {
                "dataset_id": dataset_id,
                "group": info["group"],
                "gold": gold[dataset_id],
                "final": ranking[:5],
            }
        )
    return result


def agreement(
    left: list[dict[str, Any]], right: list[dict[str, Any]], stage: str = "final"
) -> dict[str, Any]:
    left_index = {row["dataset_id"]: row for row in left}
    right_index = {row["dataset_id"]: row for row in right}
    keys = sorted(set(left_index) & set(right_index))
    return {
        "paired_targets": len(keys),
        "top1_agreement": (
            mean(
                [
                    float(left_index[key][stage][:1] == right_index[key][stage][:1])
                    for key in keys
                ]
            )
            if keys
            else None
        ),
        "full_top5_agreement": (
            mean(
                [
                    float(left_index[key][stage] == right_index[key][stage])
                    for key in keys
                ]
            )
            if keys
            else None
        ),
        "mean_top5_jaccard": (
            mean(
                [
                    len(
                        set(left_index[key][stage])
                        & set(right_index[key][stage])
                    )
                    / max(
                        1,
                        len(
                            set(left_index[key][stage])
                            | set(right_index[key][stage])
                        ),
                    )
                    for key in keys
                ]
            )
            if keys
            else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--condition", action="append", nargs="+", default=[])
    parser.add_argument("--historical", action="append", nargs=2, default=[])
    parser.add_argument(
        "--restrict-targets-from-records",
        type=Path,
        help="Restrict analysis to dataset IDs present in this records.jsonl file.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    selected = {item["dataset_id"]: item for item in manifest["selected"]}
    if args.restrict_targets_from_records is not None:
        restricted_ids = {
            row["dataset_id"]
            for row in load_jsonl(args.restrict_targets_from_records)
        }
        selected = {
            dataset_id: item
            for dataset_id, item in selected.items()
            if dataset_id in restricted_ids
        }
        if set(selected) != restricted_ids:
            raise ValueError("Restriction records contain IDs outside the manifest")
    gold: dict[str, dict[str, float]] = {}
    with args.benchmark.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            dataset_id = safe_id(row["sample_id"])
            if dataset_id in selected:
                gold[dataset_id] = {
                    key: float(value)
                    for key, value in row["candidate_vus_pr"].items()
                }
    if set(gold) != set(selected):
        raise ValueError("Selected targets do not exactly match benchmark")

    frozen_cases: dict[str, list[dict[str, Any]]] = {}
    for shard in manifest["shards"]:
        for row in load_jsonl(Path(shard["cases"])):
            frozen_cases[row["query_id"]] = row["cases"]

    condition_rows: dict[str, list[dict[str, Any]]] = {}
    condition_reports = {}
    for spec in args.condition:
        name, *paths = spec
        rows, report = load_condition(
            name, [Path(path) for path in paths], selected, gold, frozen_cases
        )
        condition_rows[name] = rows
        condition_reports[name] = report

    historical_rows = {
        name: load_historical(Path(path), selected, gold)
        for name, path in args.historical
    }
    historical_reports = {
        name: {
            "targets": len(rows),
            "final": summarize_stage(rows, "final"),
        }
        for name, rows in historical_rows.items()
    }
    comparisons = {}
    for condition_name, rows in condition_rows.items():
        for historical_name, reference in historical_rows.items():
            comparisons[f"{condition_name}__vs__{historical_name}"] = agreement(
                rows, reference
            )
    for left, right in (
        ("qwen_think", "deepseek_think"),
        ("qwen_nonthink", "deepseek_nonthink"),
    ):
        combined = {**condition_rows, **historical_rows}
        if left in combined and right in combined:
            comparisons[f"{left}__vs__{right}"] = agreement(
                combined[left], combined[right]
            )

    report = {
        "schema": "mars-q7-thinking-analysis-v1",
        "scope": {
            "targets": len(selected),
            "groups": dict(
                collections.Counter(item["group"] for item in selected.values())
            ),
            "restricted_targets_from_records": (
                str(args.restrict_targets_from_records)
                if args.restrict_targets_from_records is not None
                else None
            ),
            "single_run_warning": (
                "The requested 64x1 design cannot estimate within-condition "
                "stochastic ranking stability; agreement with historical "
                "non-thinking runs is reported instead."
            ),
            "historical_reference_warning": (
                "Historical non-thinking rows are paired by target and scored on "
                "the same candidate table, but their logs do not contain case "
                "hashes or first-round raw generations. They are references, not "
                "a newly rerun exact-prompt control."
            ),
            "deepseek_think_status": (
                "not_run: two probes timed out during TLS handshake before "
                "authentication; no proxy or compatible gateway is available"
            ),
        },
        "conditions": condition_reports,
        "historical_nonthinking_references": historical_reports,
        "paired_agreements": comparisons,
        "definitions": {
            "wrong_revision": (
                "Reviewer changes the Actor top-1 and the replacement has lower "
                "ground-truth VUS-PR for that target."
            ),
            "context_support": (
                "Actor candidate occurs in the frozen retrieved cases' top-1/top-5; "
                "this measures use-compatible selection, not causal attribution."
            ),
            "overreasoning_proxies": (
                "Reasoning/output length, malformed JSON, candidate hallucination, "
                "and length finish reasons; no subjective overreasoning label."
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    print(json.dumps({"output": str(args.output), "conditions": list(condition_reports)}))


if __name__ == "__main__":
    main()
