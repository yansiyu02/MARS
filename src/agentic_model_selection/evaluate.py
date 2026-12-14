"""Evaluate the model-selection agent on lm_evaluation_data.jsonl.

The evaluator uses the JSONL file's candidate ranks and VUS-PR values as oracle
labels, but those labels are only used after the agent has produced a ranking.
"""

from __future__ import annotations

from .paths import data_dir

import argparse
import json
import math
import random
from pathlib import Path
from statistics import mean
from typing import Any

from .data import BenchmarkDataset, load_benchmark
from .memory import RandomCaseMemory
from .selector import AgenticModelSelector


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    datasets = load_benchmark(args.benchmark, max_records=args.max_records)
    if not datasets:
        raise ValueError(f"No records were loaded from {args.benchmark}.")

    query_indices = _select_query_indices(
        num_records=len(datasets),
        limit=args.limit,
        start=args.start,
        shuffle=args.shuffle,
        seed=args.seed,
    )
    memory = RandomCaseMemory(datasets, seed=args.seed)
    selector = AgenticModelSelector(memory)

    records = []
    for offset, query_index in enumerate(query_indices, start=1):
        query = datasets[query_index]
        result = selector.select(
            query,
            top_k=args.top_k,
            top_m=args.top_m,
            max_rounds=args.max_rounds,
            exclude_query_from_memory=args.leave_one_out,
        )
        eval_record = evaluate_one_result(query, result, top_k=args.top_k)
        eval_record["query_index"] = query_index
        eval_record["num_rounds"] = len(result.get("interactions", []))
        eval_record["critic"] = result.get("critic", {})
        records.append(eval_record)

        if args.progress_every > 0 and (offset == 1 or offset % args.progress_every == 0 or offset == len(query_indices)):
            print(f"evaluated {offset}/{len(query_indices)} queries")

    summary = summarize(records, args=args, num_loaded_records=len(datasets))
    if args.output_dir is not None:
        write_outputs(args.output_dir, summary=summary, records=records)
    return summary


def evaluate_one_result(query: BenchmarkDataset, result: dict[str, Any], *, top_k: int) -> dict[str, Any]:
    predicted = [item["candidate_id"] for item in result.get("top_k", [])[:top_k]]
    oracle = [candidate.candidate_id for candidate in query.ranked_candidates()]
    oracle_top_k = oracle[:top_k]
    rank_by_candidate = {candidate.candidate_id: candidate.local_rank for candidate in query.ranked_candidates()}
    vus_pr_by_candidate = {
        candidate.candidate_id: float(candidate.metrics.get("vus_pr", 0.0))
        for candidate in query.ranked_candidates()
    }

    predicted_top1 = predicted[0] if predicted else None
    oracle_top1 = oracle[0] if oracle else None
    predicted_top1_rank = rank_by_candidate.get(predicted_top1, math.inf) if predicted_top1 else math.inf
    predicted_top1_vus_pr = vus_pr_by_candidate.get(predicted_top1, 0.0) if predicted_top1 else 0.0
    oracle_top1_vus_pr = vus_pr_by_candidate.get(oracle_top1, 0.0) if oracle_top1 else 0.0

    return {
        "dataset_id": query.dataset_id,
        "file_name": query.file_name,
        "predicted_top_k": predicted,
        "oracle_top_k": oracle_top_k,
        "hit_at_k": float(bool(set(predicted) & set(oracle_top_k))),
        "top1_accuracy": float(predicted_top1 == oracle_top1),
        "overlap_at_k": _overlap_at_k(predicted, oracle_top_k, top_k=top_k),
        "jaccard_at_k": _jaccard(predicted, oracle_top_k),
        "ndcg_at_k": _ndcg_at_k(predicted, rank_by_candidate, top_k=top_k),
        "mrr": _reciprocal_rank(predicted, set(oracle_top_k)),
        "predicted_top1_oracle_rank": predicted_top1_rank,
        "predicted_top1_vus_pr": predicted_top1_vus_pr,
        "oracle_top1_vus_pr": oracle_top1_vus_pr,
        "top1_vus_pr_regret": max(0.0, oracle_top1_vus_pr - predicted_top1_vus_pr),
    }


def summarize(records: list[dict[str, Any]], *, args: argparse.Namespace, num_loaded_records: int) -> dict[str, Any]:
    finite_top1_ranks = [
        record["predicted_top1_oracle_rank"]
        for record in records
        if math.isfinite(float(record["predicted_top1_oracle_rank"]))
    ]
    summary = {
        "settings": {
            "benchmark": str(args.benchmark),
            "num_loaded_records": num_loaded_records,
            "num_evaluated_records": len(records),
            "top_k": args.top_k,
            "top_m": args.top_m,
            "max_rounds": args.max_rounds,
            "seed": args.seed,
            "memory_backend": "random",
            "embedding_backend": None,
            "leave_one_out": args.leave_one_out,
        },
        "metrics": {
            "hit_at_k": _safe_mean(record["hit_at_k"] for record in records),
            "top1_accuracy": _safe_mean(record["top1_accuracy"] for record in records),
            "overlap_at_k": _safe_mean(record["overlap_at_k"] for record in records),
            "jaccard_at_k": _safe_mean(record["jaccard_at_k"] for record in records),
            "ndcg_at_k": _safe_mean(record["ndcg_at_k"] for record in records),
            "mrr": _safe_mean(record["mrr"] for record in records),
            "mean_predicted_top1_oracle_rank": _safe_mean(finite_top1_ranks),
            "mean_predicted_top1_vus_pr": _safe_mean(record["predicted_top1_vus_pr"] for record in records),
            "mean_oracle_top1_vus_pr": _safe_mean(record["oracle_top1_vus_pr"] for record in records),
            "mean_top1_vus_pr_regret": _safe_mean(record["top1_vus_pr_regret"] for record in records),
            "mean_num_rounds": _safe_mean(record["num_rounds"] for record in records),
        },
    }
    return summary


def write_outputs(output_dir: Path, *, summary: dict[str, Any], records: list[dict[str, Any]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output_dir / "records.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _select_query_indices(
    *,
    num_records: int,
    limit: int | None,
    start: int,
    shuffle: bool,
    seed: int,
) -> list[int]:
    indices = list(range(start, num_records))
    if shuffle:
        random.Random(seed).shuffle(indices)
    if limit is not None:
        indices = indices[:limit]
    return indices


def _overlap_at_k(predicted: list[str], oracle_top_k: list[str], *, top_k: int) -> float:
    if top_k <= 0:
        return 0.0
    return len(set(predicted[:top_k]) & set(oracle_top_k[:top_k])) / top_k


def _jaccard(a: list[str], b: list[str]) -> float:
    set_a = set(a)
    set_b = set(b)
    union = set_a | set_b
    if not union:
        return 0.0
    return len(set_a & set_b) / len(union)


def _ndcg_at_k(predicted: list[str], rank_by_candidate: dict[str, float], *, top_k: int) -> float:
    if top_k <= 0:
        return 0.0

    def relevance(candidate_id: str) -> float:
        rank = rank_by_candidate.get(candidate_id, math.inf)
        if not math.isfinite(rank):
            return 0.0
        return 1.0 / math.log2(rank + 1.0)

    dcg = sum(relevance(candidate_id) / math.log2(index + 2.0) for index, candidate_id in enumerate(predicted[:top_k]))
    ideal_relevances = sorted((relevance(candidate_id) for candidate_id in rank_by_candidate), reverse=True)[:top_k]
    idcg = sum(rel / math.log2(index + 2.0) for index, rel in enumerate(ideal_relevances))
    if idcg <= 0.0:
        return 0.0
    return dcg / idcg


def _reciprocal_rank(predicted: list[str], relevant: set[str]) -> float:
    for index, candidate_id in enumerate(predicted, start=1):
        if candidate_id in relevant:
            return 1.0 / index
    return 0.0


def _safe_mean(values: Any) -> float:
    values = list(values)
    if not values:
        return 0.0
    return float(mean(values))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=data_dir() / "lm_evaluation_data.jsonl",
        help="Path to lm_evaluation_data.jsonl.",
    )
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/eval_random_agent"))
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--top_m", type=int, default=20)
    parser.add_argument("--max_rounds", type=int, default=2)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--max_records", type=int, default=None, help="Optional cap when loading the JSONL file.")
    parser.add_argument("--limit", type=int, default=None, help="Number of loaded records to evaluate.")
    parser.add_argument("--start", type=int, default=0, help="Start index within loaded records.")
    parser.add_argument("--shuffle", action="store_true", help="Shuffle query records before applying --limit.")
    parser.add_argument(
        "--leave_one_out",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Exclude each query record from case-memory retrieval.",
    )
    parser.add_argument("--progress_every", type=int, default=50)
    return parser.parse_args()


def main() -> None:
    summary = evaluate(parse_args())
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
