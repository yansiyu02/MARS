"""Generate critic SFT data from the training split + real actor proposals.

This script distills the oracle ranking in ``lm_training_data.jsonl`` into
supervised targets for the ChatTS critic. For each training query it:

1. samples a small candidate subset for the query (default 12; use
   ``--critic_num_candidates``),
2. retrieves case memory (leave-one-out within the training split),
3. runs the *real* Qwen actor on that same candidate subset (so the actor,
   critic, and label all share one local model space),
4. derives the gold critic *decision* from the benchmark ranking restricted to
   the sampled subset (stop/continue/revise plus the correct local top-k ranking),
5. builds the gold *rationale* (advice + issues) either from a deterministic
   template or by distilling a strong external teacher (DeepSeek),
6. emits one SFT record whose prompt is byte-for-byte the inference-time ChatTS
   critic prompt (``build_chatts_critic_messages``) plus the gold assistant JSON.

Methodology notes:
- Training and evaluation splits are fully disjoint (different dataset families
  and sample ids), so using oracle labels here does NOT leak into the eval
  benchmark.
- The gold ``accepted_top_k`` is the oracle ordering *within the sampled
  candidate subset*. This trains the critic to rerank the local options the
  actor actually saw, rather than to recover a hidden global best candidate.
- The teacher only explains *why* the gold pick fits (grounded in series
  properties + detector mechanisms); it never sees/cites oracle metrics. See
  ``advice_builder`` for the leak guard and template fallback.

Quick smoke test without any GPU or API::

    python -m agentic_model_selection.generate_critic_sft_data \
        --benchmark assets/data/lm_training_data.jsonl \
        --output_dir outputs/critic_sft_smoke \
        --memory_backend random --mock_actor --advice_backend template --limit 8
"""

from __future__ import annotations

from .paths import chatts_repo, critic_model_path, data_dir, encoder_dir

import argparse
import hashlib
import json
import os
import random
from collections import Counter
from pathlib import Path
from typing import Any

from .advice_builder import (
    AdviceContext,
    AdviceResult,
    LLMAdviceBuilder,
    LLMAdviceConfig,
    build_template_advice,
)
from .chatts_critic import _normalize_timeseries
from .data import BenchmarkDataset, load_benchmark
from .memory import RandomCaseMemory, RetrievedCase
from .prompts import build_chatts_critic_messages
from .qwen_actor import ActorSelectionRequest
from .qwen_actor_critic_evaluation import _proposal_for_critic
from .qwen_evaluation import add_common_qwen_eval_args, build_actor, select_query_indices

_DEFAULT_TRAINING_DATA = str(data_dir() / "lm_training_data.jsonl")
_DEFAULT_MODEL_BACKGROUNDS = str(data_dir() / "model_backgrounds_concise.json")
_RAW_SCHEMA_VERSION = "candidate_subset_before_actor_action_evidence_v3"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_qwen_eval_args(parser)
    parser.set_defaults(benchmark=Path(_DEFAULT_TRAINING_DATA))

    parser.add_argument(
        "--memory_backend",
        choices=["embedding", "random"],
        default="embedding",
        help="Case-memory backend used to build the critic prompt. Use 'random' "
        "for GPU-free smoke tests.",
    )
    # Embedding-memory options (mirror evaluate_qwen_actor_critic_embedding_memory).
    parser.add_argument("--encoder_path", default=str(encoder_dir()))
    parser.add_argument("--chatts_repo", default=str(chatts_repo()))
    parser.add_argument("--base_model_path", default=str(critic_model_path()))
    parser.add_argument("--embedding_device", default="cuda")
    parser.add_argument("--embedding_batch_size", type=int, default=8)
    parser.add_argument("--embedding_max_ts_length", type=int, default=None)
    parser.add_argument("--embedding_projection_dim", type=int, default=256)
    parser.add_argument("--embedding_dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])

    # Advice/rationale backend.
    parser.add_argument(
        "--advice_backend",
        choices=["template", "deepseek"],
        default="template",
        help="How to build the gold advice/issues. 'deepseek' distills a strong "
        "external teacher over an OpenAI-compatible API.",
    )
    parser.add_argument("--model_backgrounds_path", default=_DEFAULT_MODEL_BACKGROUNDS)
    parser.add_argument("--advice_api_base", default="https://api.deepseek.com")
    parser.add_argument("--advice_model", default="deepseek-v4-pro")
    parser.add_argument(
        "--advice_api_key_env",
        default="DEEPSEEK_API_KEY",
        help="Environment variable holding the teacher API key.",
    )
    parser.add_argument("--advice_temperature", type=float, default=0.3)
    parser.add_argument("--advice_max_tokens", type=int, default=400)
    parser.add_argument("--advice_timeout", type=float, default=60.0)
    parser.add_argument("--advice_max_retries", type=int, default=4)
    parser.add_argument("--advice_workers", type=int, default=8)
    parser.add_argument(
        "--advice_reasoning_effort",
        default=None,
        choices=[None, "low", "medium", "high"],
        help="Optional DeepSeek reasoning_effort, e.g. 'high' for deepseek-v4-pro.",
    )
    parser.add_argument(
        "--advice_thinking",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Send DeepSeek thinking={type: enabled}.",
    )
    parser.add_argument(
        "--advice_cache_dir",
        type=Path,
        default=None,
        help="Directory for caching teacher responses. Defaults to "
        "<output_dir>/advice_cache.",
    )

    # Candidate subset (shorter actor + critic prompts / context).
    parser.add_argument(
        "--critic_num_candidates",
        type=int,
        default=12,
        help="Number of candidate detectors sampled before actor inference. "
        "Actor proposal, critic prompt, and gold ranking are all restricted to "
        "this same subset. Use 0 to disable subsetting (pass all candidates).",
    )
    parser.add_argument(
        "--critic_rerank_within_actor_top_k",
        type=int,
        default=0,
        help="If >0, restrict the gold accepted_top_k to only candidates that "
        "appear in the actor's top-k, re-ordered by oracle score. The critic "
        "decision (stop/continue/revise) is unchanged; only the accepted ranking "
        "is constrained. Use 0 to allow the gold ranking to draw from the full "
        "candidate subset (default).",
    )

    # Checkpoint / resume.
    parser.add_argument("--raw_file_name", default="critic_sft_raw.jsonl")
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip dataset_ids already present in the raw file and append. Use "
        "--no-resume to start a fresh run (truncates the raw file).",
    )
    parser.add_argument(
        "--retry_failed_advice",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="When resuming, retry records whose previous advice fell back to "
        "the template. The later successful record overwrites the old one during "
        "final raw-file de-duplication.",
    )

    # Label / sampling policy.
    parser.add_argument("--output_file_name", default="critic_sft_data.jsonl")
    parser.add_argument(
        "--max_per_label",
        type=int,
        default=None,
        help="If set, cap the number of emitted samples per label_type.",
    )
    parser.add_argument("--drop_parse_error", action="store_true")
    parser.add_argument(
        "--keep_ratio",
        type=float,
        default=1.0,
        help="Fraction of 'keep' (actor already correct) samples to retain.",
    )
    parser.add_argument(
        "--continue_low_support_threshold",
        type=int,
        default=1,
        help="For actor recall misses, emit a continue/retrieve_more_cases action "
        "when the gold top-1 appears in at most this many retrieved cases. "
        "Otherwise emit revise/revise_ranking from current evidence.",
    )
    parser.add_argument(
        "--ts_max_length",
        type=int,
        default=None,
        help="Optional truncation of the stored time series (keeps the last N points).",
    )
    return parser.parse_args()


def configure_actor_cuda_devices(args: argparse.Namespace) -> None:
    """Single-GPU vLLM actor wants to expose exactly one physical GPU."""

    if args.mock_actor or args.qwen_backend != "vllm":
        return
    device = str(args.qwen_device)
    if device.startswith("cuda:"):
        args.qwen_cuda_visible_devices = device.split(":", 1)[1]
        args.qwen_device = "cuda:0"
    elif device == "cuda":
        args.qwen_cuda_visible_devices = "0"
        args.qwen_device = "cuda:0"


def build_memory(args: argparse.Namespace, datasets: list[BenchmarkDataset]) -> Any:
    if args.memory_backend == "random":
        return RandomCaseMemory(datasets, seed=args.seed)
    from .embedding_memory import SelectionEmbeddingCaseMemory

    return SelectionEmbeddingCaseMemory(
        datasets,
        encoder_path=args.encoder_path,
        chatts_repo=args.chatts_repo,
        base_model_path=args.base_model_path,
        device=args.embedding_device,
        batch_size=args.embedding_batch_size,
        max_ts_length=args.embedding_max_ts_length,
        projection_dim=args.embedding_projection_dim,
        dtype=args.embedding_dtype,
    )


def load_model_backgrounds(path: str | Path) -> dict[str, str]:
    """Map candidate_id -> mechanism profile text (best-effort)."""

    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    profiles: dict[str, str] = {}
    if isinstance(raw, dict):
        for candidate_id, value in raw.items():
            if isinstance(value, dict) and isinstance(value.get("profile"), str):
                profiles[candidate_id] = value["profile"]
    return profiles


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _rng_for(seed: int, key: str) -> random.Random:
    """Deterministic per-sample RNG (stable across runs / resumes)."""

    digest = hashlib.md5(f"{seed}:{key}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _select_candidate_subset(all_candidates: list[str], *, num: int, rng: random.Random) -> list[str]:
    """Sample the candidate set before actor inference.

    The gold label is later computed within this exact subset, so we do not
    force-include the global oracle candidate. This creates a local reranking
    task over the models the actor actually saw.
    """

    valid = list(dict.fromkeys(all_candidates))
    if num <= 0 or num >= len(valid):
        return valid
    chosen = list(valid)
    rng.shuffle(chosen)
    return chosen[:num]


def _oracle_view(query: BenchmarkDataset, top_k: int, *, candidates: list[str]) -> dict[str, Any]:
    valid = set(candidates)
    ranked = [candidate for candidate in query.ranked_candidates() if candidate.candidate_id in valid]
    oracle_ids = [candidate.candidate_id for candidate in ranked]
    vus_by_id = {candidate.candidate_id: float(candidate.metrics.get("vus_pr", 0.0)) for candidate in ranked}
    return {
        "oracle_ids": oracle_ids,
        "oracle_top_k": oracle_ids[:top_k],
        "oracle_top1": oracle_ids[0] if oracle_ids else None,
        "vus_by_id": vus_by_id,
    }


def _gold_top1_support(gold_top1: str | None, cases: list[RetrievedCase]) -> tuple[int, float]:
    if gold_top1 is None:
        return 0, 0.0
    support = 0
    best_retrieval = 0.0
    for case in cases:
        if gold_top1 in case.top_candidates:
            support += 1
            try:
                best_retrieval = max(best_retrieval, float(case.retrieval_score or 0.0))
            except (TypeError, ValueError):
                pass
    return support, max(best_retrieval, 0.0)


def _retrieval_signal(cases: list[RetrievedCase], *, support: int, best_retrieval: float) -> dict[str, Any]:
    scores = []
    for case in cases:
        try:
            scores.append(float(case.retrieval_score or 0.0))
        except (TypeError, ValueError):
            continue
    max_similarity = max(scores, default=0.0)
    mean_similarity = sum(scores) / len(scores) if scores else 0.0
    support_ratio = support / max(len(cases), 1)
    if support >= 4 and best_retrieval >= 0.55:
        strength = "strong"
    elif support >= 2 or best_retrieval >= 0.45:
        strength = "medium"
    else:
        strength = "weak"
    return {
        "evidence_strength": strength,
        "max_similarity": round(max_similarity, 4),
        "mean_similarity": round(mean_similarity, 4),
        "gold_support_count": support,
        "gold_support_ratio": round(support_ratio, 4),
        "gold_best_retrieval": round(best_retrieval, 4),
    }


def _case_evidence(cases: list[RetrievedCase], limit: int = 3) -> list[dict[str, Any]]:
    evidence = []
    for case in cases[:limit]:
        mf = case.meta_features or {}
        evidence.append(
            {
                "retrieval_score": round(float(case.retrieval_score or 0.0), 4),
                "top_detectors": list(case.top_candidates[:5]),
                "meta_features": {
                    "trend": mf.get("trend"),
                    "seasonal": mf.get("seasonal"),
                    "stationary": mf.get("stationary"),
                    "type_value": mf.get("type_value"),
                    "anomaly_rate": mf.get("anomaly_rate"),
                },
            }
        )
    return evidence


def _ts_summary(time_series: Any) -> dict[str, Any]:
    if not isinstance(time_series, list) or not time_series:
        return {"length": 0}
    numeric = [float(value) for value in time_series if isinstance(value, (int, float))]
    if not numeric:
        return {"length": len(time_series)}
    return {
        "length": len(numeric),
        "min": round(min(numeric), 4),
        "max": round(max(numeric), 4),
        "mean": round(sum(numeric) / len(numeric), 4),
        "preview": [round(value, 4) for value in numeric[:8]],
    }


def _accepted_ranking(
    candidate_ids: list[str],
    *,
    confidence: float,
    top_k: int,
) -> list[dict[str, Any]]:
    return [
        {
            "candidate_id": candidate_id,
            "rank": rank,
            "confidence": round(max(0.1, confidence - 0.12 * (rank - 1)), 3),
        }
        for rank, candidate_id in enumerate(candidate_ids[:top_k], start=1)
    ]


def _non_final_candidate_order(actor_ids: list[str], candidates: list[str], *, top_k: int) -> list[str]:
    ordered = []
    for candidate_id in actor_ids + candidates:
        if candidate_id not in ordered:
            ordered.append(candidate_id)
        if len(ordered) >= top_k:
            break
    return ordered


def compute_decision(
    *,
    query: BenchmarkDataset,
    candidates: list[str],
    cases: list[RetrievedCase],
    actor_output: dict[str, Any],
    top_k: int,
    backgrounds: dict[str, str],
    continue_low_support_threshold: int = 1,
    rerank_within_actor_top_k: int = 0,
) -> tuple[dict[str, Any], AdviceContext]:
    oracle = _oracle_view(query, top_k, candidates=candidates)
    actor_ids = [item.get("candidate_id") for item in actor_output.get("top_k", []) if isinstance(item, dict)]
    actor_top1 = actor_ids[0] if actor_ids else None
    gold_top1 = oracle["oracle_top1"]
    gold_top_k = oracle["oracle_top_k"]

    vus = oracle["vus_by_id"]
    oracle_top1_vus = vus.get(gold_top1, 0.0) if gold_top1 else 0.0
    actor_top1_vus = vus.get(actor_top1, 0.0) if actor_top1 else 0.0
    regret = max(0.0, oracle_top1_vus - actor_top1_vus)
    regret_norm = _clamp(regret / (oracle_top1_vus + 1e-8), 0.0, 1.0) if oracle_top1_vus > 0 else 0.0

    if actor_output.get("parse_error"):
        label_type = "parse_error"
    elif actor_top1 is not None and actor_top1 == gold_top1:
        label_type = "keep"
    elif gold_top1 in actor_ids[:top_k]:
        label_type = "rerank_within_topk"
    else:
        label_type = "rerank_recall_miss"

    support, best_retrieval = _gold_top1_support(gold_top1, cases)
    retrieval_signal = _retrieval_signal(cases, support=support, best_retrieval=best_retrieval)
    if label_type == "keep":
        critic_decision = "stop"
        next_action = {
            "type": "none",
            "reason": "Actor ranking is acceptable; no further action is needed.",
            "top_m": 0,
            "candidate_ids": [],
        }
    elif label_type == "parse_error":
        critic_decision = "continue"
        fallback_candidates = _non_final_candidate_order(actor_ids, candidates, top_k=top_k)
        next_action = {
            "type": "revise_ranking",
            "reason": "Actor output was malformed; rerun the actor with explicit JSON-format correction.",
            "top_m": 0,
            "candidate_ids": fallback_candidates,
        }
    elif label_type == "rerank_within_topk":
        critic_decision = "revise"
        next_action = {
            "type": "revise_ranking",
            "reason": "The better candidate is already in the actor shortlist; revise the order using current evidence.",
            "top_m": 0,
            "candidate_ids": gold_top_k,
        }
    elif support <= continue_low_support_threshold:
        critic_decision = "continue"
        fallback_candidates = _non_final_candidate_order(actor_ids, candidates, top_k=top_k)
        next_action = {
            "type": "retrieve_more_cases",
            "reason": "Actor missed the best local candidate and current retrieval support is weak; rerun with more evidence.",
            "top_m": max(20, len(cases) * 2),
            "candidate_ids": fallback_candidates,
        }
    else:
        critic_decision = "revise"
        next_action = {
            "type": "revise_ranking",
            "reason": "Actor missed the best local candidate, but current evidence is sufficient to revise the ranking.",
            "top_m": 0,
            "candidate_ids": gold_top_k,
        }

    confidence_floor = 0.35 if critic_decision == "continue" else 0.55
    confidence_cap = 0.8 if critic_decision == "continue" else 0.95
    critic_confidence = round(
        _clamp(confidence_floor + 0.06 * support + 0.25 * best_retrieval, confidence_floor, confidence_cap),
        3,
    )
    if label_type == "parse_error":
        quality_score = 0.1
    elif critic_decision == "continue":
        quality_score = round(_clamp(0.35 + 0.35 * (1.0 - regret_norm), 0.2, 0.7), 3)
    else:
        quality_score = round(_clamp(1.0 - regret_norm, 0.0, 1.0), 3)

    if critic_decision == "continue":
        accepted_ids = _non_final_candidate_order(actor_ids, candidates, top_k=top_k)
    else:
        accepted_ids = gold_top_k

    # Optionally restrict accepted_ids to only candidates that appear in the
    # actor's top-k, re-sorted by oracle score. This trains the critic to
    # operate strictly within the actor's shortlist (no recall from the full
    # candidate set), matching the inference-time rerank_within_actor_top_k
    # constraint.
    if rerank_within_actor_top_k > 0:
        actor_top_set = set(actor_ids[:rerank_within_actor_top_k])
        vus = oracle["vus_by_id"]
        # Keep only candidates that are in the actor's top-k, sorted by oracle vus_pr desc
        restricted = [cid for cid in accepted_ids if cid in actor_top_set]
        # Also ensure we capture any actor top-k candidates that may have been
        # missed in accepted_ids (e.g. for "continue" decisions), sorted by oracle
        for cid in sorted(actor_top_set, key=lambda x: vus.get(x, 0.0), reverse=True):
            if cid not in restricted:
                restricted.append(cid)
        accepted_ids = restricted[:top_k]

    accepted_top_k = _accepted_ranking(accepted_ids, confidence=critic_confidence, top_k=top_k)

    facts = {
        "label_type": label_type,
        "critic_candidates": candidates,
        "weight": round(1.0 + regret_norm, 3) if label_type.startswith("rerank") else 1.0,
        "actor_top1": actor_top1,
        "gold_top1": gold_top1,
        "gold_top_k": gold_top_k,
        "accepted_top_k": accepted_top_k,
        "critic_decision": critic_decision,
        "next_action": next_action,
        "retrieval_signal": retrieval_signal,
        "evidence_strength": retrieval_signal["evidence_strength"],
        "critic_confidence": critic_confidence,
        "quality_score": quality_score,
        "actor_top1_vus_pr": round(actor_top1_vus, 6),
        "oracle_top1_vus_pr": round(oracle_top1_vus, 6),
        "top1_vus_pr_regret": round(regret, 6),
        "gold_top1_case_support": support,
    }

    advice_ctx = AdviceContext(
        dataset_id=query.dataset_id,
        file_name=query.file_name,
        label_type=label_type,
        meta_features=query.meta_features or {},
        ts_summary=_ts_summary(query.time_series),
        actor_top1=actor_top1,
        actor_top_k=actor_ids[:top_k],
        gold_top1=gold_top1,
        gold_top_k=gold_top_k,
        gold_top1_case_support=support,
        critic_decision=critic_decision,
        next_action_type=next_action["type"],
        evidence_strength=retrieval_signal["evidence_strength"],
        retrieval_signal=retrieval_signal,
        actor_top1_profile=backgrounds.get(actor_top1) if actor_top1 else None,
        gold_top1_profile=backgrounds.get(gold_top1) if gold_top1 else None,
        case_evidence=_case_evidence(cases),
        actor_parse_error=actor_output.get("parse_error"),
    )
    return facts, advice_ctx


def assemble_record(
    *,
    query: BenchmarkDataset,
    cases: list[RetrievedCase],
    actor_output: dict[str, Any],
    facts: dict[str, Any],
    advice: AdviceResult,
    ts_max_length: int | None,
    base_rates: Any | None = None,
) -> dict[str, Any]:
    candidates = facts.get("critic_candidates") or query.candidate_ids()
    proposal = _proposal_for_critic(actor_output)

    gold_output = {
        "decision": facts["critic_decision"],
        "confidence": facts["critic_confidence"],
        "quality_score": facts["quality_score"],
        "advice": advice.advice,
        "issues": advice.issues,
        "next_action": facts["next_action"],
        "accepted_top_k": facts["accepted_top_k"],
    }

    messages = build_chatts_critic_messages(
        query, candidates=candidates, cases=cases, proposal=proposal, base_rates=base_rates
    )
    sft_messages = list(messages) + [{"role": "assistant", "content": json.dumps(gold_output, ensure_ascii=False)}]

    time_series = query.time_series
    if ts_max_length is not None and isinstance(time_series, list) and len(time_series) > ts_max_length:
        time_series = time_series[-ts_max_length:]

    return {
        "messages": sft_messages,
        "timeseries": [_normalize_timeseries(time_series)],
        "ground_truth": facts["gold_top1"],
        "accepted_top_k": [item["candidate_id"] for item in facts["accepted_top_k"]],
        "candidates": candidates,
        "file_name": query.file_name,
        "dataset_id": query.dataset_id,
        "meta": {
            "raw_schema_version": _RAW_SCHEMA_VERSION,
            "label_type": facts["label_type"],
            "critic_decision": facts["critic_decision"],
            "next_action_type": facts["next_action"]["type"],
            "evidence_strength": facts["evidence_strength"],
            "retrieval_signal": facts["retrieval_signal"],
            "weight": facts["weight"],
            "advice_source": advice.source,
            "advice_failure_reason": advice.failure_reason,
            "actor_top1": facts["actor_top1"],
            "oracle_top1": facts["gold_top1"],
            "actor_parse_error": actor_output.get("parse_error"),
            "actor_top1_vus_pr": facts["actor_top1_vus_pr"],
            "oracle_top1_vus_pr": facts["oracle_top1_vus_pr"],
            "top1_vus_pr_regret": facts["top1_vus_pr_regret"],
            "gold_top1_case_support": facts["gold_top1_case_support"],
            "meta_features": query.meta_features,
        },
    }


def make_advice_builder(args: argparse.Namespace) -> LLMAdviceBuilder | None:
    if args.advice_backend == "template":
        return None
    cache_dir = args.advice_cache_dir or (Path(args.output_dir) / "advice_cache")
    return LLMAdviceBuilder(
        LLMAdviceConfig(
            api_base=args.advice_api_base,
            api_key=os.environ.get(args.advice_api_key_env, ""),
            model=args.advice_model,
            temperature=args.advice_temperature,
            max_tokens=args.advice_max_tokens,
            timeout=args.advice_timeout,
            max_retries=args.advice_max_retries,
            num_workers=args.advice_workers,
            cache_dir=cache_dir,
            reasoning_effort=args.advice_reasoning_effort,
            thinking_enabled=args.advice_thinking,
        )
    )


def build_advice_results(
    builder: LLMAdviceBuilder | None, contexts: list[AdviceContext]
) -> list[AdviceResult]:
    if builder is None or not contexts:
        return [build_template_advice(ctx) for ctx in contexts]
    return builder.build_many(contexts)


def _load_processed_ids(raw_path: Path, *, retry_failed_advice: bool) -> set[str]:
    processed: set[str] = set()
    if not raw_path.exists():
        return processed
    with raw_path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            dataset_id = record.get("dataset_id")
            if retry_failed_advice and record.get("meta", {}).get("advice_source") == "deepseek_fallback_template":
                continue
            if dataset_id and record.get("meta", {}).get("raw_schema_version") == _RAW_SCHEMA_VERSION:
                processed.add(dataset_id)
    return processed


def _load_raw_examples(raw_path: Path) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    if not raw_path.exists():
        return []
    with raw_path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("meta", {}).get("raw_schema_version") != _RAW_SCHEMA_VERSION:
                continue
            by_id[record.get("dataset_id", id(record))] = record
    return list(by_id.values())


def _apply_sampling(examples: list[dict[str, Any]], *, args: argparse.Namespace) -> list[dict[str, Any]]:
    rng = random.Random(args.seed)

    if args.drop_parse_error:
        examples = [ex for ex in examples if ex["meta"]["label_type"] != "parse_error"]

    if args.keep_ratio < 1.0:
        kept = []
        for ex in examples:
            if ex["meta"]["label_type"] == "keep" and rng.random() > args.keep_ratio:
                continue
            kept.append(ex)
        examples = kept

    if args.max_per_label is not None:
        by_label: dict[str, list[dict[str, Any]]] = {}
        for ex in examples:
            by_label.setdefault(ex["meta"]["label_type"], []).append(ex)
        balanced: list[dict[str, Any]] = []
        for label_examples in by_label.values():
            rng.shuffle(label_examples)
            balanced.extend(label_examples[: args.max_per_label])
        examples = balanced

    rng.shuffle(examples)
    return examples


def generate(args: argparse.Namespace) -> dict[str, Any]:
    datasets = load_benchmark(args.benchmark, max_records=args.max_records)
    if not datasets:
        raise ValueError(f"No records were loaded from {args.benchmark}.")

    if not args.mock_actor:
        configure_actor_cuda_devices(args)

    backgrounds = load_model_backgrounds(args.model_backgrounds_path)
    memory = build_memory(args, datasets)
    actor = build_actor(args)
    builder = make_advice_builder(args)
    indices = select_query_indices(
        num_records=len(datasets),
        limit=args.limit,
        start=args.start,
        shuffle=args.shuffle,
        seed=args.seed,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / args.raw_file_name

    processed_ids = _load_processed_ids(raw_path, retry_failed_advice=args.retry_failed_advice) if args.resume else set()
    initial_done = sum(1 for index in indices if datasets[index].dataset_id in processed_ids)
    todo_total = len(indices) - initial_done
    if initial_done:
        print(f"resuming: {initial_done} already done, {todo_total} to go")

    # Generate per batch and append immediately so the run is resumable. The
    # expensive actor + advice work is checkpointed; final sampling happens
    # afterwards over the full raw file.
    raw_mode = "a" if (args.resume and raw_path.exists()) else "w"
    processed_this_run = 0
    with raw_path.open(raw_mode, encoding="utf-8") as raw_handle:
        for batch_indices in _batched(indices, max(1, args.eval_batch_size)):
            todo = [datasets[index] for index in batch_indices if datasets[index].dataset_id not in processed_ids]
            if not todo:
                continue
            batch_cases = [
                memory.search(
                    query,
                    top_m=args.top_m,
                    exclude_dataset_id=query.dataset_id if args.leave_one_out else None,
                )
                for query in todo
            ]
            batch_candidates = [
                _select_candidate_subset(
                    query.candidate_ids(),
                    num=args.critic_num_candidates,
                    rng=_rng_for(args.seed, query.dataset_id),
                )
                for query in todo
            ]
            requests = [
                ActorSelectionRequest(query=query, candidates=candidates, cases=cases, top_k=args.top_k)
                for query, cases, candidates in zip(todo, batch_cases, batch_candidates, strict=True)
            ]
            actor_outputs = actor.select_many(requests)

            facts_list: list[dict[str, Any]] = []
            contexts: list[AdviceContext] = []
            for query, candidates, cases, actor_output in zip(
                todo, batch_candidates, batch_cases, actor_outputs, strict=True
            ):
                facts, ctx = compute_decision(
                    query=query,
                    candidates=candidates,
                    cases=cases,
                    actor_output=actor_output,
                    top_k=args.top_k,
                    backgrounds=backgrounds,
                    continue_low_support_threshold=args.continue_low_support_threshold,
                    rerank_within_actor_top_k=args.critic_rerank_within_actor_top_k,
                )
                facts_list.append(facts)
                contexts.append(ctx)

            advices = build_advice_results(builder, contexts)

            for query, cases, actor_output, facts, advice in zip(
                todo, batch_cases, actor_outputs, facts_list, advices, strict=True
            ):
                record = assemble_record(
                    query=query,
                    cases=cases,
                    actor_output=actor_output,
                    facts=facts,
                    advice=advice,
                    ts_max_length=args.ts_max_length,
                    base_rates=getattr(memory, "base_rates", None),
                )
                raw_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                processed_ids.add(query.dataset_id)
                processed_this_run += 1
            raw_handle.flush()

            if args.progress_every > 0 and (
                processed_this_run % args.progress_every == 0 or processed_this_run >= todo_total
            ):
                print(f"generated {processed_this_run}/{todo_total} proposals (this run)")

    # Phase 3 (cheap, always re-run): sampling over the full raw file.
    examples = _load_raw_examples(raw_path)
    raw_label_counts = Counter(ex["meta"]["label_type"] for ex in examples)
    raw_decision_counts = Counter(ex["meta"].get("critic_decision") for ex in examples)
    raw_next_action_counts = Counter(ex["meta"].get("next_action_type") for ex in examples)
    raw_evidence_counts = Counter(ex["meta"].get("evidence_strength") for ex in examples)
    advice_source_counts = Counter(ex["meta"].get("advice_source") for ex in examples)
    advice_failure_counts = Counter(
        ex["meta"].get("advice_failure_reason")
        for ex in examples
        if ex["meta"].get("advice_failure_reason")
    )
    emitted = _apply_sampling(examples, args=args)
    kept_label_counts = Counter(ex["meta"]["label_type"] for ex in emitted)
    kept_decision_counts = Counter(ex["meta"].get("critic_decision") for ex in emitted)
    kept_next_action_counts = Counter(ex["meta"].get("next_action_type") for ex in emitted)
    kept_evidence_counts = Counter(ex["meta"].get("evidence_strength") for ex in emitted)

    data_path = output_dir / args.output_file_name
    with data_path.open("w", encoding="utf-8") as handle:
        for ex in emitted:
            handle.write(json.dumps(ex, ensure_ascii=False) + "\n")

    summary = {
        "settings": {
            "benchmark": str(args.benchmark),
            "num_loaded_records": len(datasets),
            "num_raw_records": len(examples),
            "num_new_this_run": processed_this_run,
            "num_emitted": len(emitted),
            "top_k": args.top_k,
            "top_m": args.top_m,
            "critic_num_candidates": args.critic_num_candidates,
            "critic_rerank_within_actor_top_k": args.critic_rerank_within_actor_top_k,
            "memory_backend": args.memory_backend,
            "actor_backend": "mock" if args.mock_actor else args.qwen_backend,
            "qwen_model_path": args.qwen_model_path,
            "advice_backend": args.advice_backend,
            "advice_model": args.advice_model if args.advice_backend != "template" else None,
            "leave_one_out": args.leave_one_out,
            "resume": args.resume,
            "retry_failed_advice": args.retry_failed_advice,
            "max_per_label": args.max_per_label,
            "keep_ratio": args.keep_ratio,
            "continue_low_support_threshold": args.continue_low_support_threshold,
            "drop_parse_error": args.drop_parse_error,
            "seed": args.seed,
            "raw_file": str(raw_path),
            "output_file": str(data_path),
        },
        "label_counts_raw": dict(raw_label_counts),
        "label_counts_emitted": dict(kept_label_counts),
        "decision_counts_raw": dict(raw_decision_counts),
        "decision_counts_emitted": dict(kept_decision_counts),
        "next_action_counts_raw": dict(raw_next_action_counts),
        "next_action_counts_emitted": dict(kept_next_action_counts),
        "evidence_strength_counts_raw": dict(raw_evidence_counts),
        "evidence_strength_counts_emitted": dict(kept_evidence_counts),
        "advice_source_counts": dict(advice_source_counts),
        "advice_failure_counts": dict(advice_failure_counts),
    }
    (output_dir / "sft_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def _batched(values: list[int], batch_size: int) -> list[list[int]]:
    return [values[start : start + batch_size] for start in range(0, len(values), batch_size)]


def main() -> None:
    summary = generate(parse_args())
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
