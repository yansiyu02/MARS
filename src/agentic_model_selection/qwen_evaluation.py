"""Shared evaluation loop for Qwen-actor model-selection experiments."""

from __future__ import annotations

from .paths import data_dir

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any, Protocol

from .data import BenchmarkDataset, load_benchmark
from .evaluate import evaluate_one_result, write_outputs
from .memory import RetrievedCase
from .qwen_actor import ActorSelectionRequest, MockQwenActor, QwenActor, QwenConfig, VLLMQwenActor


class MemoryBackend(Protocol):
    def search(
        self,
        query: BenchmarkDataset,
        *,
        top_m: int = 20,
        exclude_dataset_id: str | None = None,
    ) -> list[RetrievedCase]:
        """Retrieve case-memory examples."""


class ActorBackend(Protocol):
    def select_many(self, requests: list[ActorSelectionRequest]) -> list[dict[str, Any]]:
        """Return normalized actor JSON outputs."""


def run_qwen_actor_evaluation(
    args: argparse.Namespace,
    *,
    memory: MemoryBackend,
    memory_backend_name: str,
) -> dict[str, Any]:
    datasets = load_benchmark(args.benchmark, max_records=args.max_records)
    if not datasets:
        raise ValueError(f"No records were loaded from {args.benchmark}.")

    actor = build_actor(args)
    indices = select_query_indices(
        num_records=len(datasets),
        limit=args.limit,
        start=args.start,
        shuffle=args.shuffle,
        seed=args.seed,
    )

    records = []
    processed = 0
    for batch_indices in _batched(indices, max(1, args.eval_batch_size)):
        batch_queries = [datasets[index] for index in batch_indices]
        batch_cases = [
            memory.search(
                query,
                top_m=args.top_m,
                exclude_dataset_id=query.dataset_id if args.leave_one_out else None,
            )
            for query in batch_queries
        ]
        memory_base_rates = getattr(memory, "base_rates", None)
        requests = [
            ActorSelectionRequest(
                query=query,
                candidates=query.candidate_ids(),
                cases=cases,
                top_k=args.top_k,
                base_rates=memory_base_rates,
            )
            for query, cases in zip(batch_queries, batch_cases, strict=True)
        ]
        actor_outputs = actor.select_many(requests)
        for query_index, query, cases, actor_output in zip(
            batch_indices,
            batch_queries,
            batch_cases,
            actor_outputs,
            strict=True,
        ):
            records.append(_build_eval_record(args, query_index, query, cases, actor_output))

        processed += len(batch_indices)
        if args.progress_every > 0 and (
            processed == len(batch_indices) or processed % args.progress_every == 0 or processed == len(indices)
        ):
            print(f"evaluated {processed}/{len(indices)} queries")

    summary = summarize_qwen_records(
        records,
        args=args,
        num_loaded_records=len(datasets),
        memory_backend_name=memory_backend_name,
    )
    if args.output_dir is not None:
        write_outputs(args.output_dir, summary=summary, records=records)
    return summary


def add_common_qwen_eval_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=data_dir() / "lm_evaluation_data.jsonl",
    )
    parser.add_argument(
        "--memory_benchmark",
        type=Path,
        default=None,
        help="Build case-memory from this benchmark (e.g. the disjoint training "
        "split) instead of the query benchmark. Use this to avoid retrieving "
        "eval-set cases (and their oracle labels) as 'historical' memory.",
    )
    parser.add_argument(
        "--memory_max_records",
        type=int,
        default=None,
        help="Optional cap when loading the memory benchmark.",
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--top_m", type=int, default=20)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--max_records", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--leave_one_out", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--progress_every", type=int, default=10)
    parser.add_argument("--eval_batch_size", type=int, default=1, help="Batch size for actor generation. Useful with --qwen_backend vllm.")
    parser.add_argument("--qwen_backend", choices=["transformers", "vllm"], default="transformers")
    parser.add_argument(
        "--qwen_model_path",
        default=None,
        help="Local Qwen checkpoint path. Alternatively set QWEN_MODEL_PATH.",
    )
    parser.add_argument("--qwen_device", default="cuda", help='Generation device, e.g. "cuda", "cuda:0", "cpu", or "auto".')
    parser.add_argument("--qwen_dtype", default="bfloat16", choices=["float16", "bfloat16", "float32", "auto"])
    parser.add_argument("--qwen_temperature", type=float, default=0.0)
    parser.add_argument("--qwen_max_new_tokens", type=int, default=1024)
    parser.add_argument("--qwen_trust_remote_code", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--vllm_tensor_parallel_size", type=int, default=1)
    parser.add_argument("--vllm_gpu_memory_utilization", type=float, default=0.90)
    parser.add_argument("--vllm_max_model_len", type=int, default=None)
    parser.add_argument("--mock_actor", action="store_true", help="Use deterministic mock actor without loading Qwen.")
    parser.add_argument("--save_raw_actor_text", action="store_true")


def load_memory_datasets(args: argparse.Namespace) -> list[BenchmarkDataset]:
    """Load the dataset pool used to build case-memory.

    Defaults to the query benchmark for backward compatibility. Pass
    --memory_benchmark to ground memory in a disjoint historical split so the
    agent never retrieves eval-set cases (with their oracle labels).
    """

    memory_benchmark = getattr(args, "memory_benchmark", None)
    if memory_benchmark:
        return load_benchmark(memory_benchmark, max_records=getattr(args, "memory_max_records", None))
    return load_benchmark(args.benchmark, max_records=args.max_records)


def build_actor(args: argparse.Namespace) -> ActorBackend:
    if args.mock_actor:
        return MockQwenActor()
    config = QwenConfig.from_env(
        model_path=args.qwen_model_path,
        device=args.qwen_device,
        dtype=args.qwen_dtype,
        temperature=args.qwen_temperature,
        max_new_tokens=args.qwen_max_new_tokens,
        trust_remote_code=args.qwen_trust_remote_code,
        tensor_parallel_size=args.vllm_tensor_parallel_size,
        gpu_memory_utilization=args.vllm_gpu_memory_utilization,
        max_model_len=args.vllm_max_model_len,
        cuda_visible_devices=getattr(args, "qwen_cuda_visible_devices", None),
    )
    if args.qwen_backend == "vllm":
        return VLLMQwenActor(config)
    return QwenActor(config)


def select_query_indices(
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


def summarize_qwen_records(
    records: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    num_loaded_records: int,
    memory_backend_name: str,
) -> dict[str, Any]:
    finite_ranks = [
        record["predicted_top1_oracle_rank"]
        for record in records
        if isinstance(record["predicted_top1_oracle_rank"], (int, float))
        and math.isfinite(float(record["predicted_top1_oracle_rank"]))
    ]
    metrics = {
        "hit_at_k": _mean(record["hit_at_k"] for record in records),
        "top1_accuracy": _mean(record["top1_accuracy"] for record in records),
        "overlap_at_k": _mean(record["overlap_at_k"] for record in records),
        "jaccard_at_k": _mean(record["jaccard_at_k"] for record in records),
        "ndcg_at_k": _mean(record["ndcg_at_k"] for record in records),
        "mrr": _mean(record["mrr"] for record in records),
        "mean_predicted_top1_oracle_rank": _mean(finite_ranks),
        "mean_predicted_top1_vus_pr": _mean(record["predicted_top1_vus_pr"] for record in records),
        "mean_oracle_top1_vus_pr": _mean(record["oracle_top1_vus_pr"] for record in records),
        "mean_top1_vus_pr_regret": _mean(record["top1_vus_pr_regret"] for record in records),
        "mean_num_retrieved_cases": _mean(record["num_retrieved_cases"] for record in records),
        "actor_parse_error_rate": _mean(bool(record.get("actor_parse_error")) for record in records),
    }
    return {
        "settings": {
            "benchmark": str(args.benchmark),
            "num_loaded_records": num_loaded_records,
            "num_evaluated_records": len(records),
            "top_k": args.top_k,
            "top_m": args.top_m,
            "seed": args.seed,
            "memory_backend": memory_backend_name,
            "memory_benchmark": str(args.memory_benchmark) if getattr(args, "memory_benchmark", None) else None,
            "actor_backend": "mock" if args.mock_actor else "qwen",
            "qwen_backend": "mock" if args.mock_actor else args.qwen_backend,
            "qwen_model_path": args.qwen_model_path,
            "qwen_device": args.qwen_device,
            "qwen_cuda_visible_devices": getattr(args, "qwen_cuda_visible_devices", None),
            "qwen_dtype": args.qwen_dtype,
            "eval_batch_size": args.eval_batch_size,
            "leave_one_out": args.leave_one_out,
            "critic_backend": None,
        },
        "metrics": metrics,
    }


def _case_to_dict(case: RetrievedCase) -> dict[str, Any]:
    return {
        "dataset_id": case.dataset_id,
        "file_name": case.file_name,
        "retrieval_score": case.retrieval_score,
        "top_candidates": case.top_candidates,
    }


def _build_eval_record(
    args: argparse.Namespace,
    query_index: int,
    query: BenchmarkDataset,
    cases: list[RetrievedCase],
    actor_output: dict[str, Any],
) -> dict[str, Any]:
    result = {
        "dataset_id": query.dataset_id,
        "file_name": query.file_name,
        "top_k": actor_output["top_k"],
        "actor": {
            "action": actor_output.get("action"),
            "uncertainty": actor_output.get("uncertainty"),
            "evidence_used": actor_output.get("evidence_used"),
            "requested_action": actor_output.get("requested_action"),
            "parse_error": actor_output.get("parse_error"),
        },
        "interactions": [
            {
                "action": "qwen_actor_select_without_critic",
                "retrieved_cases": [_case_to_dict(case) for case in cases[:5]],
                "actor_raw_text": actor_output.get("raw_text", "")
                if args.save_raw_actor_text or actor_output.get("parse_error")
                else "",
            }
        ],
    }
    eval_record = evaluate_one_result(query, result, top_k=args.top_k)
    eval_record.update(
        {
            "query_index": query_index,
            "actor_action": actor_output.get("action"),
            "actor_uncertainty": actor_output.get("uncertainty"),
            "actor_parse_error": actor_output.get("parse_error"),
            "actor_raw_text": actor_output.get("raw_text", "")
            if args.save_raw_actor_text or actor_output.get("parse_error")
            else "",
            "num_retrieved_cases": len(cases),
        }
    )
    return eval_record


def _batched(values: list[int], batch_size: int) -> list[list[int]]:
    return [values[start : start + batch_size] for start in range(0, len(values), batch_size)]


def _mean(values: Any) -> float:
    values = list(values)
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def print_summary(summary: dict[str, Any]) -> None:
    print(json.dumps(summary, ensure_ascii=False, indent=2))
