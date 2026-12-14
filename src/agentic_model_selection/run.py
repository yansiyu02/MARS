"""CLI for the standalone agentic TSAD model selector."""

from __future__ import annotations

from .paths import data_dir

import argparse
import json
from pathlib import Path
from typing import Any

from .data import BenchmarkDataset, load_benchmark
from .memory import RandomCaseMemory
from .prompts import build_actor_messages, build_critic_messages
from .selector import AgenticModelSelector


def run_single_query(args: argparse.Namespace) -> dict[str, Any]:
    datasets = load_benchmark(args.benchmark, max_records=args.max_records)
    query = _select_query(datasets, query_index=args.query_index, dataset_id=args.dataset_id)
    memory = RandomCaseMemory(datasets, seed=args.seed)
    selector = AgenticModelSelector(memory)
    result = selector.select(
        query,
        top_k=args.top_k,
        top_m=args.top_m,
        max_rounds=args.max_rounds,
        exclude_query_from_memory=args.leave_one_out,
    )
    if args.include_oracle:
        result["oracle"] = _oracle_summary(query, top_k=args.top_k)
    if args.include_prompts:
        result["llm_prompts"] = _prompt_summary(
            query,
            result=result,
            memory=memory,
            top_k=args.top_k,
            top_m=args.top_m,
            leave_one_out=args.leave_one_out,
        )
    result["settings"] = {
        "benchmark": str(args.benchmark),
        "query_index": args.query_index,
        "dataset_id": args.dataset_id,
        "top_k": args.top_k,
        "top_m": args.top_m,
        "max_rounds": args.max_rounds,
        "seed": args.seed,
        "num_loaded_datasets": len(datasets),
        "memory_backend": "random",
        "embedding_backend": None,
    }
    return result


def _prompt_summary(
    query: BenchmarkDataset,
    *,
    result: dict[str, Any],
    memory: RandomCaseMemory,
    top_k: int,
    top_m: int,
    leave_one_out: bool,
) -> dict[str, Any]:
    cases = memory.search(
        query,
        top_m=top_m,
        exclude_dataset_id=query.dataset_id if leave_one_out else None,
    )
    candidates = query.candidate_ids()
    proposal = result["interactions"][-1]["proposal"] if result.get("interactions") else {"top_k": result["top_k"]}
    return {
        "actor_messages": build_actor_messages(
            query,
            candidates=candidates,
            cases=cases,
            top_k=top_k,
            critic_feedback=None,
        ),
        "critic_messages": build_critic_messages(
            query,
            candidates=candidates,
            cases=cases,
            proposal=proposal,
        ),
    }


def _select_query(
    datasets: list[BenchmarkDataset],
    *,
    query_index: int,
    dataset_id: str | None,
) -> BenchmarkDataset:
    if not datasets:
        raise ValueError("No records were loaded from the benchmark JSONL.")

    if dataset_id is not None:
        for dataset in datasets:
            if dataset.dataset_id == dataset_id or dataset.file_name == dataset_id:
                return dataset
        raise ValueError(f"Cannot find dataset_id or file_name: {dataset_id}")

    if query_index < 0 or query_index >= len(datasets):
        raise IndexError(f"query_index={query_index} is out of range for {len(datasets)} loaded records.")
    return datasets[query_index]


def _oracle_summary(query: BenchmarkDataset, *, top_k: int) -> dict[str, Any]:
    return {
        "top_k": [
            {
                "candidate_id": candidate.candidate_id,
                "model_name": candidate.model_name,
                "local_rank": candidate.local_rank,
                "vus_pr": candidate.metrics.get("vus_pr"),
            }
            for candidate in query.ranked_candidates()[:top_k]
        ],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=data_dir() / "lm_evaluation_data.jsonl",
        help="Path to lm_evaluation_data.jsonl or a compatible JSONL file.",
    )
    parser.add_argument("--query_index", type=int, default=0)
    parser.add_argument("--dataset_id", default=None, help="Optional dataset_id/file_name selector.")
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--top_m", type=int, default=20)
    parser.add_argument("--max_rounds", type=int, default=2)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--max_records", type=int, default=None, help="Optional quick-debug load limit.")
    parser.add_argument(
        "--leave_one_out",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Exclude the query record from random case retrieval.",
    )
    parser.add_argument(
        "--include_oracle",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include true local ranks for offline debugging only.",
    )
    parser.add_argument(
        "--include_prompts",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include rendered actor/critic LLM prompts in the JSON output.",
    )
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_single_query(args)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
