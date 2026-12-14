"""Shared evaluation loop for Qwen actor-critic model-selection experiments."""

from __future__ import annotations

from .paths import chatts_repo, critic_model_path

import argparse
import json
import math
import os
from typing import Any, Protocol

from .chatts_critic import ChatTSCritic, ChatTSCriticConfig, VLLMChatTSCritic, register_chatts_vllm
from .data import BenchmarkDataset, load_benchmark
from .evaluate import evaluate_one_result, write_outputs
from .memory import RetrievedCase
from .qwen_actor import ActorSelectionRequest, CriticReviewRequest, MockQwenActor
from .qwen_evaluation import add_common_qwen_eval_args, build_actor, select_query_indices
from .skillhub import select_relevant_skills
from .vllm_compat import map_local_gpu_index_to_physical


class ActorBackend(Protocol):
    def select_many(self, requests: list[ActorSelectionRequest]) -> list[dict[str, Any]]:
        """Run actor proposals."""


class CriticBackend(Protocol):
    def critique_many(self, requests: list[CriticReviewRequest]) -> list[dict[str, Any]]:
        """Run critic review."""


class MemoryBackend(Protocol):
    def search(
        self,
        query: BenchmarkDataset,
        *,
        top_m: int = 20,
        exclude_dataset_id: str | None = None,
    ) -> list[RetrievedCase]:
        """Retrieve case-memory examples."""


def run_qwen_actor_critic_evaluation(
    args: argparse.Namespace,
    *,
    memory: MemoryBackend,
    memory_backend_name: str,
    skillhub: Any | None = None,
    elite_case_library: Any | None = None,
) -> dict[str, Any]:
    datasets = load_benchmark(args.benchmark, max_records=args.max_records)
    if not datasets:
        raise ValueError(f"No records were loaded from {args.benchmark}.")

    if not args.mock_actor:
        configure_actor_critic_cuda_devices(args)
        if args.critic_backend == "vllm":
            register_chatts_vllm(args.critic_chatts_repo)

    actor = build_actor(args)
    critic = build_critic(args)
    indices = select_query_indices(
        num_records=len(datasets),
        limit=args.limit,
        start=args.start,
        shuffle=args.shuffle,
        seed=args.seed,
    )

    # Build elite case library if enabled but not provided
    use_contrastive = getattr(args, "use_contrastive_cases", False)
    if use_contrastive and elite_case_library is None:
        if hasattr(memory, "elite_case_library") and memory.elite_case_library is not None:
            elite_case_library = memory.elite_case_library
        elif hasattr(memory, "datasets") and hasattr(memory, "embeddings"):
            from .elite_memory import EliteCaseLibrary

            elite_case_library = EliteCaseLibrary(
                memory.datasets,
                memory.embeddings,
                positive_ratio=getattr(args, "elite_positive_ratio", 0.3),
                negative_ratio=getattr(args, "elite_negative_ratio", 0.3),
            )
            # Cache it on the memory object for reuse
            if hasattr(memory, "elite_case_library"):
                memory.elite_case_library = elite_case_library

    # Offline-built EvolvingSkillHub (always frozen, loaded from file)
    use_evolving_skillhub = getattr(args, "use_evolving_skillhub", False)
    use_skill_reranker = getattr(args, "use_skill_reranker", False)
    use_skill_prompt = getattr(args, "use_skill_prompt", False)
    evolving_load_path = getattr(args, "evolving_skillhub_load_path", None)

    # skill_prompt_enabled: skills injected into actor prompt.
    # Backward-compatible: --use_evolving_skillhub implies prompt injection.
    # --use_skill_prompt can independently enable/disable it.
    skill_prompt_enabled = use_evolving_skillhub or use_skill_prompt

    # Load skillhub if any feature that needs it is enabled
    need_skillhub = use_evolving_skillhub or use_skill_reranker
    if need_skillhub and skillhub is None:
        from .evolving_skillhub import EvolvingSkillHub

        if evolving_load_path:
            # Load pre-built offline skillhub (always frozen)
            print(f"Loading offline evolving skillhub from {evolving_load_path}")
            skillhub = EvolvingSkillHub.load(evolving_load_path)
            print(f"  Loaded {len(skillhub.skills)} skills, "
                  f"{len(skillhub.experiences)} pre-mined experiences")
        else:
            raise ValueError(
                "SkillHub is required but no load path provided. "
                "Set --evolving_skillhub_load_path to a pre-built offline "
                "skillhub JSON file (mined from lm_training_data.jsonl). "
                "SkillHub must be pre-built offline from training data; "
                "online learning during evaluation is not supported (data leakage risk)."
            )

    # --- Skill Reranker (retrieval-stage fusion) ---
    if use_skill_reranker:
        if skillhub is None:
            raise ValueError(
                "--use_skill_reranker requires a SkillHub. "
                "Set --evolving_skillhub_load_path to a pre-built offline skillhub JSON."
            )
        from .skill_reranker import SkillReranker

        reranker = SkillReranker(
            skillhub,
            alpha=getattr(args, "skill_reranker_alpha", 0.3),
            top_k_candidates=getattr(args, "skill_reranker_top_k", 5),
            use_failure_patterns=getattr(args, "skill_reranker_use_failure_patterns", True),
        )
        # Attach to memory object (works for all memory backends with the attr)
        if hasattr(memory, "skill_reranker"):
            memory.skill_reranker = reranker
        else:
            print(
                f"[SkillReranker] WARNING: memory backend {memory_backend_name} "
                "does not support skill_reranker attribute. Reranker disabled."
            )
            use_skill_reranker = False
        if use_skill_reranker:
            print(
                f"[SkillReranker] Enabled: alpha={reranker.alpha} (skill weight), "
                f"top_k={reranker.top_k_candidates}, "
                f"use_failure_patterns={reranker.use_failure_patterns}"
            )

    # Report skill prompt status
    if skillhub is not None:
        print(f"[SkillHub] Prompt injection: {'enabled' if skill_prompt_enabled else 'disabled'}")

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
        round_results = _run_actor_critic_rounds(
            args,
            actor=actor,
            critic=critic,
            queries=batch_queries,
            cases_by_query=batch_cases,
            base_rates=getattr(memory, "base_rates", None),
            memory=memory,
            skillhub=skillhub,
            skill_prompt_enabled=skill_prompt_enabled,
            elite_case_library=elite_case_library,
        )

        for query_index, query, cases, round_result in zip(
            batch_indices,
            batch_queries,
            batch_cases,
            round_results,
            strict=True,
        ):
            records.append(
                _build_actor_critic_eval_record(
                    args,
                    query_index=query_index,
                    query=query,
                    cases=cases,
                    actor_output=round_result["actor_output"],
                    critic_output=round_result["critic_output"],
                    rounds=round_result["rounds"],
                )
            )

        processed += len(batch_indices)
        if args.progress_every > 0 and (
            processed == len(batch_indices) or processed % args.progress_every == 0 or processed == len(indices)
        ):
            print(f"evaluated {processed}/{len(indices)} queries")

    summary = summarize_actor_critic_records(
        records,
        args=args,
        num_loaded_records=len(datasets),
        memory_backend_name=memory_backend_name,
    )

    # Add skillhub stats if available
    if use_evolving_skillhub and hasattr(skillhub, "skills"):
        summary["evolving_skillhub_stats"] = {
            "total_skills": len(skillhub.skills),
            "total_experiences": len(skillhub.experiences) if hasattr(skillhub, "experiences") else 0,
            "frozen": True,  # offline skillhub is always frozen
            "skill_types": {},
            "confidence_levels": {},
        }
        from collections import Counter

        type_counts = Counter(s.skill_type for s in skillhub.skills)
        summary["evolving_skillhub_stats"]["skill_types"] = dict(type_counts)

        # Confidence level distribution (v2)
        level_counts = Counter(
            getattr(s, "confidence_level", "unknown") for s in skillhub.skills
        )
        summary["evolving_skillhub_stats"]["confidence_levels"] = dict(level_counts)

    # Add skill reranker stats if enabled
    if use_skill_reranker and hasattr(memory, "skill_reranker") and memory.skill_reranker is not None:
        rr = memory.skill_reranker
        summary["skill_reranker_stats"] = {
            "enabled": True,
            "reranker_enabled": True,
            "fusion_formula": "fused = (1-alpha)*norm_retrieval + alpha*norm_skill",
            "skill_weight": rr.alpha,
            "alpha": rr.alpha,
            "top_k_candidates": rr.top_k_candidates,
            "use_selection_patterns": rr.use_selection_patterns,
            "use_failure_patterns": rr.use_failure_patterns,
            "use_avoid_patterns": rr.use_avoid_patterns,
            "min_skill_confidence": rr.min_skill_confidence,
            "skill_prompt_enabled": skill_prompt_enabled,
            "skillhub_source": evolving_load_path or "unknown",
        }
    else:
        # Always record skill_prompt_enabled for clarity
        summary["skill_prompt_enabled"] = skill_prompt_enabled
        if not use_skill_reranker:
            summary["skill_reranker_stats"] = {
                "enabled": False,
                "reranker_enabled": False,
                "skill_prompt_enabled": skill_prompt_enabled,
            }

    if args.output_dir is not None:
        write_outputs(args.output_dir, summary=summary, records=records)

    return summary


def add_actor_critic_eval_args(parser: argparse.ArgumentParser) -> None:
    add_common_qwen_eval_args(parser)
    parser.add_argument(
        "--actor_critic_max_rounds",
        type=int,
        default=2,
        help="Maximum actor-critic rounds. continue/revise decisions trigger another actor round.",
    )
    parser.add_argument(
        "--critic_early_stop_confidence",
        type=float,
        default=0.0,
        help=(
            "If critic decision is 'stop' and confidence >= this threshold, "
            "stop further rounds even if more rounds remain. "
            "Default 0.0 (disabled, use standard round logic)."
        ),
    )
    parser.add_argument(
        "--critic_accepts_ranking",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use critic accepted_top_k as final ranking when it is valid; otherwise fall back to actor top-k.",
    )
    parser.add_argument(
        "--critic_rerank_within_actor_top_k",
        type=int,
        default=0,
        help=(
            "If > 0, restrict critic accepted_top_k to only reorder candidates "
            "that appear in the actor's top-N.  Any critic picks outside the "
            "actor top-N are ignored and filled from the actor ranking instead. "
            "Default 0 (no restriction, critic may introduce any candidate). "
            "Use 5 to only allow critic to reorder the actor's top-5."
        ),
    )
    parser.add_argument(
        "--critic_accept_confidence_threshold",
        type=float,
        default=0.0,
        help=(
            "Only use the critic's accepted_top_k when critic confidence >= "
            "this threshold.  Below the threshold, fall back to the actor "
            "ranking even if --critic_accepts_ranking is enabled.  "
            "Default 0.0 (always accept when critic_accepts_ranking is True).  "
            "Try 0.6 or 0.7 to make the critic more conservative."
        ),
    )
    parser.add_argument(
        "--critic_model_path",
        default=str(critic_model_path()),
        help="Local ChatTS critic checkpoint path.",
    )
    parser.add_argument("--critic_backend", choices=["transformers", "vllm"], default="vllm")
    parser.add_argument("--critic_device", default="cuda", help='ChatTS critic device, e.g. "cuda", "cuda:0", or "cpu".')
    parser.add_argument("--critic_dtype", default="bfloat16", choices=["float16", "bfloat16", "float32", "auto"])
    parser.add_argument("--critic_max_new_tokens", type=int, default=2048)
    parser.add_argument("--critic_trust_remote_code", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--critic_chatts_repo",
        default=str(chatts_repo()),
        help="ChatTS repo path used for vLLM registration.",
    )
    parser.add_argument("--critic_vllm_tensor_parallel_size", type=int, default=1)
    parser.add_argument("--critic_vllm_gpu_memory_utilization", type=float, default=0.90)
    parser.add_argument(
        "--critic_vllm_max_model_len",
        type=int,
        default=8192,
        help="vLLM context window for ChatTS critic. Must exceed prompt length plus --critic_max_new_tokens.",
    )
    parser.add_argument("--critic_vllm_limit_timeseries_per_prompt", type=int, default=50)
    parser.add_argument(
        "--critic_guided_retrieval",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Enable critic-guided memory retrieval in later rounds. "
            "When enabled, the critic's retrieval_guidance field controls how "
            "memory is re-retrieved for the next round instead of using the "
            "same nearest-neighbour search."
        ),
    )
    parser.add_argument(
        "--critic_retrieval_family_bonus",
        type=float,
        default=0.2,
        help="Weight of the family-bias bonus in guided retrieval (family_biased mode).",
    )
    parser.add_argument(
        "--critic_retrieval_diversity_lambda",
        type=float,
        default=0.7,
        help="MMR lambda for diversity-guided retrieval. Higher = more relevance, lower = more diversity.",
    )
    parser.add_argument(
        "--retrieval_guidance_timing",
        choices=["post_selector", "pre_selector"],
        default="post_selector",
        help=(
            "When to run retrieval guidance. post_selector uses the previous "
            "round's critic output before the next actor call. pre_selector "
            "runs a retrieval-only critic pass before the first actor call."
        ),
    )
    # --- Offline Evolving SkillHub (pre-built from training data, always frozen) ---
    parser.add_argument(
        "--use_evolving_skillhub",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Enable the offline-built EvolvingSkillHub. "
            "Must be used together with --evolving_skillhub_load_path pointing "
            "to a JSON file produced by the offline skillhub builder "
            "(mined from lm_training_data.jsonl).  The skillhub is always "
            "frozen during evaluation — no online updates, to avoid data leakage."
        ),
    )
    parser.add_argument(
        "--evolving_skillhub_load_path",
        type=str,
        default=None,
        help=(
            "Path to a pre-built evolving skillhub JSON file. "
            "Required when --use_evolving_skillhub is True. "
            "The skillhub is loaded in read-only mode — no online updates."
        ),
    )
    # --- Skill Reranker (retrieval-stage fusion) ---
    parser.add_argument(
        "--use_skill_reranker",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Enable offline Skill Reranker that fuses Dual-Gate retrieval scores "
            "with SkillHub model preference scores at the retrieval stage "
            "(NOT prompt injection).  Uses the same EvolvingSkillHub object as "
            "--use_evolving_skillhub but operates on case ranking instead of "
            "prompt context.  Requires --evolving_skillhub_load_path."
        ),
    )
    parser.add_argument(
        "--use_skill_prompt",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Inject matched skills into the actor prompt.  "
            "When --use_evolving_skillhub is enabled, this defaults to True "
            "(backward-compatible).  When only --use_skill_reranker is on, "
            "prompt injection is disabled by default — set this flag to "
            "re-enable it independently."
        ),
    )
    parser.add_argument(
        "--skill_reranker_alpha",
        type=float,
        default=0.3,
        help=(
            "Weight for SKILL score in skill reranker fusion (higher = more skill influence). "
            "1 - alpha is the weight for retrieval score. "
            "Default 0.3 (moderate skill weight).  "
            "Set to 0.0 for pure retrieval baseline, 1.0 for pure skill ranking."
        ),
    )
    parser.add_argument(
        "--skill_reranker_top_k",
        type=int,
        default=5,
        help="Number of top candidates per case to evaluate for skill match. Default 5.",
    )
    parser.add_argument(
        "--skill_reranker_use_failure_patterns",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether failure-pattern avoided models penalise case scores in the reranker.",
    )
    # --- Contrastive Case Library (positive / negative / borderline) ---
    parser.add_argument(
        "--use_contrastive_cases",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Enable contrastive case learning: show actor both positive "
            "(low-regret) and negative (high-regret) similar cases, "
            "inspired by AgenticRecTune's elite configurations + hard negatives."
        ),
    )
    parser.add_argument(
        "--contrastive_positive_count",
        type=int,
        default=4,
        help="Number of positive (low-regret) cases in contrastive learning.",
    )
    parser.add_argument(
        "--contrastive_negative_count",
        type=int,
        default=2,
        help="Number of negative (high-regret) cases in contrastive learning.",
    )
    parser.add_argument(
        "--contrastive_borderline_count",
        type=int,
        default=2,
        help="Number of borderline (medium-regret) cases in contrastive learning.",
    )
    parser.add_argument(
        "--elite_positive_ratio",
        type=float,
        default=0.3,
        help="Fraction of memory datasets classified as positive (low regret).",
    )
    parser.add_argument(
        "--elite_negative_ratio",
        type=float,
        default=0.3,
        help="Fraction of memory datasets classified as negative (high regret).",
    )


def _parse_cuda_index(device: str) -> int | None:
    if device.startswith("cuda:"):
        return int(device.split(":", 1)[1])
    if device == "cuda":
        return 0
    return None


def configure_actor_critic_cuda_devices(args: argparse.Namespace) -> None:
    """Configure CUDA visibility for actor/critic backends.

    Transformers models honor their local cuda:N after CUDA_VISIBLE_DEVICES is
    set. vLLM single-GPU LLM instances instead default to local cuda:0, so each
    vLLM loader gets a single physical GPU to expose during its own LLM init.

    All device indices passed via ``--qwen_device`` / ``--critic_device`` are
    interpreted as **local** indices within the currently visible GPU set
    (i.e. the value of ``CUDA_VISIBLE_DEVICES`` if set, otherwise all physical
    GPUs).  For vLLM backends we resolve these to physical GPU indices so the
    per-instance ``CUDA_VISIBLE_DEVICES`` pinning works correctly regardless of
    the global environment.
    """

    if args.mock_actor:
        return

    vllm_device_specs: list[tuple[str, int]] = []
    global_device_specs: list[tuple[str, int]] = []
    actor_idx = _parse_cuda_index(args.qwen_device)
    critic_idx = _parse_cuda_index(args.critic_device)
    if actor_idx is not None:
        if args.qwen_backend == "vllm":
            vllm_device_specs.append(("qwen_device", actor_idx))
            # Resolve local index -> physical index for vLLM subprocess pinning.
            args.qwen_cuda_visible_devices = str(map_local_gpu_index_to_physical(actor_idx))
        else:
            global_device_specs.append(("qwen_device", actor_idx))
    if critic_idx is not None:
        if args.critic_backend == "vllm":
            vllm_device_specs.append(("critic_device", critic_idx))
            # Resolve local index -> physical index for vLLM subprocess pinning.
            args.critic_cuda_visible_devices = str(map_local_gpu_index_to_physical(critic_idx))
        else:
            global_device_specs.append(("critic_device", critic_idx))

    physical_gpus: list[int] = []
    for _, gpu_index in global_device_specs:
        # gpu_index from args is a local index; resolve to physical.
        physical_idx = map_local_gpu_index_to_physical(gpu_index)
        if physical_idx not in physical_gpus:
            physical_gpus.append(physical_idx)

    if physical_gpus:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(index) for index in physical_gpus)
        for attr, gpu_index in global_device_specs:
            # After re-mapping global CUDA_VISIBLE_DEVICES, local indices
            # correspond to positions in the physical_gpus list.
            physical_idx = map_local_gpu_index_to_physical(gpu_index)
            setattr(args, attr, f"cuda:{physical_gpus.index(physical_idx)}")

    for attr, _ in vllm_device_specs:
        # Each vLLM engine subprocess will see exactly one physical GPU, so its
        # local device is cuda:0 even if the requested physical GPU was cuda:2.
        setattr(args, attr, "cuda:0")


def build_critic(args: argparse.Namespace) -> CriticBackend:
    if args.mock_actor:
        return MockQwenActor()
    config = ChatTSCriticConfig(
        model_path=args.critic_model_path,
        device=args.critic_device,
        dtype=args.critic_dtype,
        max_new_tokens=args.critic_max_new_tokens,
        trust_remote_code=args.critic_trust_remote_code,
        chatts_repo=args.critic_chatts_repo,
        tensor_parallel_size=args.critic_vllm_tensor_parallel_size,
        gpu_memory_utilization=args.critic_vllm_gpu_memory_utilization,
        max_model_len=args.critic_vllm_max_model_len,
        limit_timeseries_per_prompt=args.critic_vllm_limit_timeseries_per_prompt,
        cuda_visible_devices=getattr(args, "critic_cuda_visible_devices", None),
    )
    if args.critic_backend == "vllm":
        return VLLMChatTSCritic(config)
    return ChatTSCritic(config)


def _proposal_for_critic(actor_output: dict[str, Any]) -> dict[str, Any]:
    return {
        "action": actor_output.get("action"),
        "top_k": actor_output.get("top_k", []),
        "uncertainty": actor_output.get("uncertainty"),
        "evidence_used": actor_output.get("evidence_used", {}),
        "requested_action": actor_output.get("requested_action", {}),
        "parse_error": actor_output.get("parse_error"),
    }


def _pre_selector_proposal(candidate_ids: list[str], *, top_k: int) -> dict[str, Any]:
    """Minimal schema-compatible proposal for pre-selector retrieval checks."""

    return {
        "action": "pre_selector_retrieval_check",
        "top_k": [
            {
                "candidate_id": candidate_id,
                "rank": rank,
                "confidence": 0.0,
            }
            for rank, candidate_id in enumerate(candidate_ids[:top_k], start=1)
        ],
        "uncertainty": "unknown_before_selector",
        "evidence_used": {},
        "requested_action": {"type": "retrieve_more_cases"},
        "parse_error": None,
    }


def _apply_guided_retrieval(
    *,
    state: dict[str, Any],
    guidance: dict[str, Any],
    memory: MemoryBackend,
    top_m: int,
    leave_one_out: bool,
    family_bonus: float,
    diversity_lambda: float,
) -> bool:
    if not guidance or not guidance.get("should_retrieve_more"):
        return False

    search_fn = getattr(memory, "guided_search", None)
    if search_fn is not None:
        new_cases = search_fn(
            state["query"],
            top_m=top_m,
            guidance=guidance,
            exclude_dataset_id=state["query"].dataset_id if leave_one_out else None,
            family_bonus_weight=family_bonus,
            diversity_lambda=diversity_lambda,
        )
    else:
        num_more = int(guidance.get("num_more_cases") or top_m)
        new_cases = memory.search(
            state["query"],
            top_m=max(top_m, num_more),
            exclude_dataset_id=state["query"].dataset_id if leave_one_out else None,
        )
    state["cases"] = new_cases
    return True


def _run_actor_critic_rounds(
    args: argparse.Namespace,
    *,
    actor: ActorBackend,
    critic: CriticBackend,
    queries: list[BenchmarkDataset],
    cases_by_query: list[list[RetrievedCase]],
    base_rates: Any | None = None,
    memory: MemoryBackend | None = None,
    skillhub: Any | None = None,
    skill_prompt_enabled: bool = False,
    elite_case_library: Any | None = None,
) -> list[dict[str, Any]]:
    states = [
        {
            "query": query,
            "cases": cases,
            "candidate_ids": query.candidate_ids(),
            "critic_feedback": None,
            "actor_output": None,
            "critic_output": None,
            "rounds": [],
            "active": True,
            "contrastive_cases": None,
        }
        for query, cases in zip(queries, cases_by_query, strict=True)
    ]

    guided_retrieval = getattr(args, "critic_guided_retrieval", False)
    guidance_timing = getattr(args, "retrieval_guidance_timing", "post_selector")
    family_bonus = getattr(args, "critic_retrieval_family_bonus", 0.2)
    diversity_lambda = getattr(args, "critic_retrieval_diversity_lambda", 0.7)
    leave_one_out = getattr(args, "leave_one_out", False)
    top_m = getattr(args, "top_m", 20)
    use_contrastive_cases = getattr(args, "use_contrastive_cases", False)
    contrastive_positive_count = getattr(args, "contrastive_positive_count", 4)
    contrastive_negative_count = getattr(args, "contrastive_negative_count", 2)
    contrastive_borderline_count = getattr(args, "contrastive_borderline_count", 2)

    for round_index in range(max(1, args.actor_critic_max_rounds)):
        active_indices = [index for index, state in enumerate(states) if state["active"]]
        if not active_indices:
            break

        # --- pre-selector retrieval guidance for the first actor call --------
        if guided_retrieval and guidance_timing == "pre_selector" and round_index == 0 and memory is not None:
            pre_requests = [
                CriticReviewRequest(
                    query=states[index]["query"],
                    candidates=states[index]["candidate_ids"],
                    cases=states[index]["cases"],
                    proposal=_pre_selector_proposal(states[index]["candidate_ids"], top_k=args.top_k),
                    base_rates=base_rates,
                )
                for index in active_indices
            ]
            pre_outputs = critic.critique_many(pre_requests)
            for index, pre_output in zip(active_indices, pre_outputs, strict=True):
                state = states[index]
                guidance = pre_output.get("retrieval_guidance") or {}
                retrieved = _apply_guided_retrieval(
                    state=state,
                    guidance=guidance,
                    memory=memory,
                    top_m=top_m,
                    leave_one_out=leave_one_out,
                    family_bonus=family_bonus,
                    diversity_lambda=diversity_lambda,
                )
                state["rounds"].append(
                    {
                        "round": 0,
                        "action": "pre_selector_retrieval_guidance",
                        "critic_decision": pre_output.get("decision"),
                        "critic_confidence": pre_output.get("confidence"),
                        "critic_retrieval_guidance": guidance,
                        "critic_parse_error": pre_output.get("parse_error"),
                        "retrieved_more": retrieved,
                    }
                )

        # --- post-selector guided retrieval for round >= 1 -------------------
        if guided_retrieval and guidance_timing == "post_selector" and round_index > 0 and memory is not None:
            for index in active_indices:
                state = states[index]
                critic_output = state.get("critic_output") or {}
                guidance = dict(critic_output.get("retrieval_guidance") or {})
                # Enhance retrieval guidance with missing_families from structured feedback:
                # if the critic identified missing families, switch to family_biased mode
                missing_families = critic_output.get("missing_families", []) or []
                if missing_families and not guidance.get("should_retrieve_more"):
                    # If critic says missing families but didn't request retrieval,
                    # still do family-biased retrieval for better next-round evidence.
                    guidance["should_retrieve_more"] = True
                    guidance["retrieval_priority"] = "family_biased"
                    guidance["target_families"] = list(missing_families)[:3]
                    guidance["num_more_cases"] = top_m
                    guidance["reason"] = f"Retrieving cases for missing families: {', '.join(missing_families[:3])}"
                elif missing_families and guidance.get("retrieval_priority") == "family_biased":
                    # Merge missing_families into target_families, deduplicate, cap at 3
                    existing_families = list(guidance.get("target_families", []) or [])
                    for fam in missing_families:
                        if fam not in existing_families:
                            existing_families.append(fam)
                    guidance["target_families"] = existing_families[:3]
                _apply_guided_retrieval(
                    state=state,
                    guidance=guidance,
                    memory=memory,
                    top_m=top_m,
                    leave_one_out=leave_one_out,
                    family_bonus=family_bonus,
                    diversity_lambda=diversity_lambda,
                )

        # --- Build contrastive cases for each active query (round 1 only) ---
        if use_contrastive_cases and elite_case_library is not None and round_index == 0:
            _build_contrastive_cases(
                states=states,
                active_indices=active_indices,
                elite_lib=elite_case_library,
                memory=memory,
                leave_one_out=leave_one_out,
                positive_count=contrastive_positive_count,
                negative_count=contrastive_negative_count,
                borderline_count=contrastive_borderline_count,
            )

        # --- Build selection skills (supports both static dict and EvolvingSkillHub)
        #     Only populated if skill_prompt_enabled is True.
        def _get_skills(query: BenchmarkDataset) -> dict[str, Any]:
            if not skill_prompt_enabled:
                return {}
            if skillhub is None:
                return {}
            if hasattr(skillhub, "select_relevant_skills") and callable(getattr(skillhub, "select_relevant_skills")):
                return skillhub.select_relevant_skills(
                    query.meta_features,
                    file_name=query.file_name,
                )
            return select_relevant_skills(
                skillhub,
                query.meta_features,
                file_name=query.file_name,
            )

        actor_requests = [
            ActorSelectionRequest(
                query=states[index]["query"],
                candidates=states[index]["candidate_ids"],
                cases=states[index]["cases"],
                top_k=args.top_k,
                critic_feedback=states[index]["critic_feedback"],
                base_rates=base_rates,
                selection_skills=_get_skills(states[index]["query"]),
                contrastive_cases=states[index]["contrastive_cases"] if use_contrastive_cases else None,
            )
            for index in active_indices
        ]
        actor_outputs = actor.select_many(actor_requests)
        critic_requests = [
            CriticReviewRequest(
                query=states[index]["query"],
                candidates=states[index]["candidate_ids"],
                cases=states[index]["cases"],
                proposal=_proposal_for_critic(actor_output),
                base_rates=base_rates,
            )
            for index, actor_output in zip(active_indices, actor_outputs, strict=True)
        ]
        critic_outputs = critic.critique_many(critic_requests)

        for index, actor_output, critic_output in zip(active_indices, actor_outputs, critic_outputs, strict=True):
            state = states[index]
            state["actor_output"] = actor_output
            state["critic_output"] = critic_output
            state["rounds"].append(
                {
                    "round": round_index + 1,
                    "actor_action": actor_output.get("action"),
                    "actor_uncertainty": actor_output.get("uncertainty"),
                    "actor_parse_error": actor_output.get("parse_error"),
                    "actor_top_k": actor_output.get("top_k", []),
                    "critic_decision": critic_output.get("decision"),
                    "critic_confidence": critic_output.get("confidence"),
                    "critic_quality_score": critic_output.get("quality_score"),
                    "critic_advice": critic_output.get("advice"),
                    "critic_issues": critic_output.get("issues", []),
                    "critic_next_action": critic_output.get("next_action", {}),
                    "critic_replacements": critic_output.get("replacements", []),
                    "critic_missing_families": critic_output.get("missing_families", []),
                    "critic_overrepresented_families": critic_output.get("overrepresented_families", []),
                    "critic_good_candidates": critic_output.get("good_candidates", []),
                    "critic_bad_candidates": critic_output.get("bad_candidates", []),
                    "critic_retrieval_guidance": critic_output.get("retrieval_guidance", {}),
                    "critic_retrieval_direction": critic_output.get("retrieval_direction", {}),
                    "critic_uncertainty_estimate": critic_output.get("uncertainty_estimate", {}),
                    "critic_accepted_top_k": critic_output.get("accepted_top_k", []),
                    "critic_parse_error": critic_output.get("parse_error"),
                }
            )

            decision = critic_output.get("decision")
            confidence = float(critic_output.get("confidence") or 0.0)
            parse_error = critic_output.get("parse_error")

            is_last_round = round_index >= max(1, args.actor_critic_max_rounds) - 1
            early_stop_threshold = getattr(args, "critic_early_stop_confidence", 0.0)

            # Default: stop on last round, continue otherwise if critic says so
            should_rerun = (
                decision in {"continue", "revise"}
                and not is_last_round
            )

            # Enhanced early stop with confidence threshold
            if early_stop_threshold > 0.0 and decision == "stop" and not is_last_round:
                if confidence >= early_stop_threshold:
                    # High-confidence stop: trust it, stop early
                    should_rerun = False
                else:
                    # Low-confidence stop: don't trust it, force continue
                    should_rerun = True

            # Conservative: on parse error, default to continue (not stop)
            if parse_error and not is_last_round:
                should_rerun = True

            state["active"] = should_rerun
            state["critic_feedback"] = _critic_feedback_for_actor(critic_output, round_index=round_index + 1)

    return [
        {
            "actor_output": state["actor_output"],
            "critic_output": state["critic_output"],
            "rounds": state["rounds"],
        }
        for state in states
    ]


def _build_contrastive_cases(
    *,
    states: list[dict[str, Any]],
    active_indices: list[int],
    elite_lib: Any,
    memory: Any,
    leave_one_out: bool,
    positive_count: int,
    negative_count: int,
    borderline_count: int,
) -> None:
    """Build contrastive case sets (positive/negative/borderline) for each query.

    Uses the EliteCaseLibrary to retrieve similar cases from each category
    so the actor can learn from both successes and failures.
    """
    # The elite library has its own embeddings; use them for search
    for index in active_indices:
        state = states[index]
        query = state["query"]
        # Get query embedding from memory if available
        query_emb = None
        if hasattr(memory, "_encode_datasets"):
            try:
                query_emb = memory._encode_datasets([query])[0]
            except Exception:
                query_emb = None

        if query_emb is None:
            continue

        exclude_id = query.dataset_id if leave_one_out else None
        contrastive = elite_lib.search_contrastive(
            query_emb,
            top_m=positive_count + negative_count + borderline_count,
            positive_count=positive_count,
            negative_count=negative_count,
            borderline_count=borderline_count,
            exclude_dataset_id=exclude_id,
        )
        state["contrastive_cases"] = contrastive


def _critic_feedback_for_actor(critic_output: dict[str, Any], *, round_index: int) -> dict[str, Any]:
    return {
        "round": round_index,
        "decision": critic_output.get("decision"),
        "advice": critic_output.get("advice"),
        "issues": critic_output.get("issues", []),
        "next_action": critic_output.get("next_action", {}),
        "quality_score": critic_output.get("quality_score"),
        "confidence": critic_output.get("confidence"),
        "retrieval_guidance": critic_output.get("retrieval_guidance", {}),
        "replacements": critic_output.get("replacements", []),
        "missing_families": critic_output.get("missing_families", []),
        "overrepresented_families": critic_output.get("overrepresented_families", []),
        "good_candidates": critic_output.get("good_candidates", []),
        "bad_candidates": critic_output.get("bad_candidates", []),
        "retrieval_direction": critic_output.get("retrieval_direction", {}),
        "uncertainty_estimate": critic_output.get("uncertainty_estimate", {}),
    }


def _verify_selector_output(
    selector_output: dict[str, Any],
    *,
    candidate_ids: list[str],
    top_k: int,
) -> dict[str, Any]:
    valid_candidates = set(candidate_ids)
    top_items = selector_output.get("top_k", [])
    issues: list[str] = []
    seen: set[str] = set()
    valid_count = 0

    if selector_output.get("parse_error"):
        issues.append("selector_parse_error")
    if not isinstance(top_items, list):
        issues.append("top_k_not_list")
        top_items = []

    for item in top_items[:top_k]:
        candidate_id = item.get("candidate_id") if isinstance(item, dict) else None
        if candidate_id not in valid_candidates:
            issues.append("invalid_candidate_id")
            continue
        if candidate_id in seen:
            issues.append("duplicate_candidate_id")
            continue
        seen.add(candidate_id)
        valid_count += 1

    if valid_count == 0:
        issues.append("empty_valid_top_k")
    elif valid_count < min(top_k, len(candidate_ids)):
        issues.append("short_top_k")

    return {
        "role": "Verifier",
        "valid": not issues,
        "safe_to_use": valid_count > 0 and "invalid_candidate_id" not in issues and "top_k_not_list" not in issues,
        "issues": sorted(set(issues)),
        "valid_top_k_count": valid_count,
        "expected_top_k": min(top_k, len(candidate_ids)),
    }


def _build_actor_critic_eval_record(
    args: argparse.Namespace,
    *,
    query_index: int,
    query: BenchmarkDataset,
    cases: list[RetrievedCase],
    actor_output: dict[str, Any],
    critic_output: dict[str, Any],
    rounds: list[dict[str, Any]],
) -> dict[str, Any]:
    verifier_output = _verify_selector_output(actor_output, candidate_ids=query.candidate_ids(), top_k=args.top_k)
    final_top_k = _final_top_k(
        actor_output=actor_output,
        critic_output=critic_output,
        top_k=args.top_k,
        use_critic=args.critic_accepts_ranking and float(critic_output.get("confidence") or 0.0) >= getattr(args, "critic_accept_confidence_threshold", 0.0),
        rerank_within_actor_top_k=getattr(args, "critic_rerank_within_actor_top_k", 0),
    )
    result = {
        "dataset_id": query.dataset_id,
        "file_name": query.file_name,
        "top_k": final_top_k,
        "actor": {
            "action": actor_output.get("action"),
            "uncertainty": actor_output.get("uncertainty"),
            "parse_error": actor_output.get("parse_error"),
        },
        "selector": {
            "role": "Selector",
            "backend": "qwen",
            "action": actor_output.get("action"),
            "uncertainty": actor_output.get("uncertainty"),
            "parse_error": actor_output.get("parse_error"),
        },
        "verifier": verifier_output,
        "critic": {
            "decision": critic_output.get("decision"),
            "confidence": critic_output.get("confidence"),
            "quality_score": critic_output.get("quality_score"),
            "advice": critic_output.get("advice"),
            "issues": critic_output.get("issues", []),
            "next_action": critic_output.get("next_action", {}),
            "retrieval_guidance": critic_output.get("retrieval_guidance", {}),
            "parse_error": critic_output.get("parse_error"),
        },
        "retrieval_guide": {
            "role": "RetrievalGuide",
            "decision": critic_output.get("decision"),
            "confidence": critic_output.get("confidence"),
            "next_action": critic_output.get("next_action", {}),
            "retrieval_guidance": critic_output.get("retrieval_guidance", {}),
            "parse_error": critic_output.get("parse_error"),
        },
        "interactions": [
            {
                "action": "selector_select",
                "retrieved_cases": [_case_to_dict(case) for case in cases[:5]],
                "actor_raw_text": actor_output.get("raw_text", "")
                if args.save_raw_actor_text or actor_output.get("parse_error")
                else "",
            },
            {
                "action": "retrieval_guide_check",
                "critic_raw_text": critic_output.get("raw_text", "")
                if args.save_raw_actor_text or critic_output.get("parse_error")
                else "",
            },
        ],
        "rounds": rounds,
    }
    eval_record = evaluate_one_result(query, result, top_k=args.top_k)
    eval_record.update(
        {
            "query_index": query_index,
            "actor_action": actor_output.get("action"),
            "actor_uncertainty": actor_output.get("uncertainty"),
            "actor_parse_error": actor_output.get("parse_error"),
            "selector_action": actor_output.get("action"),
            "selector_uncertainty": actor_output.get("uncertainty"),
            "selector_parse_error": actor_output.get("parse_error"),
            "verifier_valid": verifier_output["valid"],
            "verifier_safe_to_use": verifier_output["safe_to_use"],
            "verifier_issues": verifier_output["issues"],
            "critic_decision": critic_output.get("decision"),
            "critic_confidence": critic_output.get("confidence"),
            "critic_quality_score": critic_output.get("quality_score"),
            "critic_advice": critic_output.get("advice"),
            "critic_parse_error": critic_output.get("parse_error"),
            "critic_retrieval_guidance": critic_output.get("retrieval_guidance", {}),
            "retrieval_guide_decision": critic_output.get("decision"),
            "retrieval_guide_confidence": critic_output.get("confidence"),
            "retrieval_guide_parse_error": critic_output.get("parse_error"),
            "retrieval_guide_guidance": critic_output.get("retrieval_guidance", {}),
            "final_source": "critic" if final_top_k != actor_output.get("top_k", [])[: args.top_k] else "actor",
            "num_actor_critic_rounds": len(rounds),
            "num_selector_rounds": len([round_item for round_item in rounds if round_item.get("round", 0) > 0]),
            "num_retrieved_cases": len(cases),
        }
    )
    return eval_record


def _final_top_k(
    *,
    actor_output: dict[str, Any],
    critic_output: dict[str, Any],
    top_k: int,
    use_critic: bool,
    rerank_within_actor_top_k: int = 0,
) -> list[dict[str, Any]]:
    actor_top_k = list(actor_output.get("top_k", []))[:top_k]
    accepted = list(critic_output.get("accepted_top_k", []))[:top_k]
    if not use_critic or not accepted:
        return actor_top_k

    accepted_ids = [item.get("candidate_id") for item in accepted if isinstance(item, dict)]
    if not accepted_ids:
        return actor_top_k

    # When rerank_within_actor_top_k > 0, only allow critic to reorder
    # candidates that appear in the actor's top-N.  Critic picks outside
    # that set are dropped and filled from the actor ranking instead,
    # which prevents the critic from introducing low-quality candidates
    # from the full candidate pool.
    if rerank_within_actor_top_k > 0:
        actor_top_n_ids = {
            item.get("candidate_id")
            for item in list(actor_output.get("top_k", []))[:rerank_within_actor_top_k]
            if isinstance(item, dict) and item.get("candidate_id") is not None
        }
        accepted = [
            item for item in accepted
            if isinstance(item, dict) and item.get("candidate_id") in actor_top_n_ids
        ]
        if not accepted:
            return actor_top_k

    actor_by_id = {
        item.get("candidate_id"): item
        for item in actor_top_k
        if isinstance(item, dict) and item.get("candidate_id") is not None
    }
    final = []
    seen = set()
    for item in accepted:
        candidate_id = item.get("candidate_id")
        if candidate_id in seen:
            continue
        seen.add(candidate_id)
        actor_item = actor_by_id.get(candidate_id, {})
        final.append(
            {
                "candidate_id": candidate_id,
                "rank": len(final) + 1,
                "confidence": float(item.get("confidence", actor_item.get("confidence", 0.0)) or 0.0),
                "rationale": str(actor_item.get("rationale", "Accepted by critic.")),
            }
        )
        if len(final) >= top_k:
            break

    for item in actor_top_k:
        candidate_id = item.get("candidate_id") if isinstance(item, dict) else None
        if candidate_id in seen:
            continue
        final.append({**item, "rank": len(final) + 1})
        seen.add(candidate_id)
        if len(final) >= top_k:
            break
    return final


def summarize_actor_critic_records(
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
        "selector_parse_error_rate": _mean(bool(record.get("selector_parse_error")) for record in records),
        "verifier_valid_rate": _mean(bool(record.get("verifier_valid")) for record in records),
        "verifier_safe_to_use_rate": _mean(bool(record.get("verifier_safe_to_use")) for record in records),
        "critic_parse_error_rate": _mean(bool(record.get("critic_parse_error")) for record in records),
        "retrieval_guide_parse_error_rate": _mean(bool(record.get("retrieval_guide_parse_error")) for record in records),
        "critic_stop_rate": _mean(record.get("critic_decision") == "stop" for record in records),
        "retrieval_guide_stop_rate": _mean(record.get("retrieval_guide_decision") == "stop" for record in records),
        "critic_used_rate": _mean(record.get("final_source") == "critic" for record in records),
        "mean_actor_critic_rounds": _mean(record["num_actor_critic_rounds"] for record in records),
        "mean_selector_rounds": _mean(record.get("num_selector_rounds", record["num_actor_critic_rounds"]) for record in records),
        "actor_rerun_rate": _mean(record["num_actor_critic_rounds"] > 1 for record in records),
    }

    # --- per-round metrics: hit@k, ndcg@k, decision distribution ---
    max_rounds = getattr(args, "actor_critic_max_rounds", 2)
    top_k_val = args.top_k
    round_metrics: dict[str, Any] = {}
    for round_num in range(1, max_rounds + 1):
        round_entries = []
        for record in records:
            rounds = record.get("rounds", [])
            # Find the round entry with matching round number (actor+critic round)
            round_entry = None
            for r in rounds:
                if r.get("round") == round_num:
                    round_entry = r
                    break
            if round_entry is None:
                continue
            round_entries.append((record, round_entry))

        if not round_entries:
            continue

        # Compute hit_at_k and ndcg for actor_top_k at this round
        round_hits = []
        round_ndcgs = []
        round_decisions = []
        for record, round_entry in round_entries:
            actor_top_k = round_entry.get("actor_top_k", [])
            predicted_ids = [item.get("candidate_id") for item in actor_top_k if isinstance(item, dict)]
            oracle_top_k = record.get("oracle_top_k", [])
            if oracle_top_k and predicted_ids:
                hit = float(bool(set(predicted_ids) & set(oracle_top_k)))
                round_hits.append(hit)
                # NDCG@k
                dcg = 0.0
                for i, pid in enumerate(predicted_ids[:top_k_val]):
                    if pid in oracle_top_k[:top_k_val]:
                        dcg += 1.0 / math.log2(i + 2)
                idcg = sum(1.0 / math.log2(i + 2) for i in range(min(top_k_val, len(oracle_top_k))))
                ndcg = dcg / idcg if idcg > 0 else 0.0
                round_ndcgs.append(ndcg)
            decision = round_entry.get("critic_decision", "")
            if decision:
                round_decisions.append(decision)

        from collections import Counter
        decision_counts = Counter(round_decisions)

        round_metrics[f"round{round_num}_count"] = len(round_entries)
        if round_hits:
            round_metrics[f"round{round_num}_actor_hit_at_k"] = _mean(round_hits)
        if round_ndcgs:
            round_metrics[f"round{round_num}_actor_ndcg_at_k"] = _mean(round_ndcgs)
        round_metrics[f"round{round_num}_critic_decision_distribution"] = dict(decision_counts)

        # Also compute critic accepted_top_k hit rate
        critic_hits = []
        critic_ndcgs = []
        for record, round_entry in round_entries:
            accepted_top_k = round_entry.get("critic_accepted_top_k", [])
            predicted_ids = [item.get("candidate_id") for item in accepted_top_k if isinstance(item, dict)]
            oracle_top_k = record.get("oracle_top_k", [])
            if oracle_top_k and predicted_ids:
                hit = float(bool(set(predicted_ids) & set(oracle_top_k)))
                critic_hits.append(hit)
                dcg = 0.0
                for i, pid in enumerate(predicted_ids[:top_k_val]):
                    if pid in oracle_top_k[:top_k_val]:
                        dcg += 1.0 / math.log2(i + 2)
                idcg = sum(1.0 / math.log2(i + 2) for i in range(min(top_k_val, len(oracle_top_k))))
                ndcg = dcg / idcg if idcg > 0 else 0.0
                critic_ndcgs.append(ndcg)
        if critic_hits:
            round_metrics[f"round{round_num}_critic_hit_at_k"] = _mean(critic_hits)
        if critic_ndcgs:
            round_metrics[f"round{round_num}_critic_ndcg_at_k"] = _mean(critic_ndcgs)

        # Replacement / family feedback statistics
        replacement_counts = [
            len(round_entry.get("critic_replacements", []))
            for _, round_entry in round_entries
        ]
        round_metrics[f"round{round_num}_mean_replacements"] = _mean(replacement_counts) if replacement_counts else 0.0

        missing_fam_records = sum(
            1 for _, round_entry in round_entries
            if round_entry.get("critic_missing_families")
        )
        round_metrics[f"round{round_num}_missing_families_rate"] = (
            missing_fam_records / len(round_entries) if round_entries else 0.0
        )

        overrep_fam_records = sum(
            1 for _, round_entry in round_entries
            if round_entry.get("critic_overrepresented_families")
        )
        round_metrics[f"round{round_num}_overrepresented_families_rate"] = (
            overrep_fam_records / len(round_entries) if round_entries else 0.0
        )

    metrics.update(round_metrics)

    # --- retrieval guidance stats (only meaningful when --critic_guided_retrieval) ---
    guidance_records = [
        record for record in records
        if record.get("critic_retrieval_guidance")
    ]
    if guidance_records:
        from collections import Counter
        priority_counts = Counter()
        anomaly_type_counts = Counter()
        should_retrieve_count = 0
        total_num_more = 0.0
        num_more_count = 0
        all_target_families: Counter = Counter()
        for record in guidance_records:
            g = record["critic_retrieval_guidance"]
            if g.get("should_retrieve_more"):
                should_retrieve_count += 1
            priority = g.get("retrieval_priority", "unknown")
            if priority:
                priority_counts[priority] += 1
            atype = g.get("target_anomaly_type", "")
            if atype:
                anomaly_type_counts[atype] += 1
            nm = g.get("num_more_cases")
            if isinstance(nm, (int, float)) and nm > 0:
                total_num_more += float(nm)
                num_more_count += 1
            for fam in g.get("target_families", []) or []:
                all_target_families[fam] += 1

        metrics["retrieval_guidance_rate"] = len(guidance_records) / max(len(records), 1)
        metrics["retrieval_should_retrieve_rate"] = should_retrieve_count / max(len(guidance_records), 1)
        metrics["retrieval_priority_distribution"] = dict(priority_counts)
        metrics["retrieval_anomaly_type_distribution"] = dict(anomaly_type_counts)
        metrics["retrieval_mean_num_more_cases"] = total_num_more / max(num_more_count, 1)
        metrics["retrieval_top_target_families"] = all_target_families.most_common(10)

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
            "selector_role": "main_selection_model",
            "selector_backend": "mock" if args.mock_actor else "qwen",
            "verifier_role": "deterministic_answer_checker",
            "retrieval_guide_role": "memory_sufficiency_and_retrieval_controller",
            "offline_logger_role": "evaluation_records_only_not_available_at_inference",
            "critic_backend": "mock" if args.mock_actor else "chatts",
            "critic_inference_backend": "mock" if args.mock_actor else args.critic_backend,
            "critic_model_path": args.critic_model_path,
            "critic_device": args.critic_device,
            "critic_cuda_visible_devices": getattr(args, "critic_cuda_visible_devices", None),
            "critic_dtype": args.critic_dtype,
            "critic_chatts_repo": args.critic_chatts_repo,
            "qwen_backend": "mock" if args.mock_actor else args.qwen_backend,
            "qwen_model_path": args.qwen_model_path,
            "qwen_device": args.qwen_device,
            "qwen_cuda_visible_devices": getattr(args, "qwen_cuda_visible_devices", None),
            "qwen_dtype": args.qwen_dtype,
            "eval_batch_size": args.eval_batch_size,
            "actor_critic_max_rounds": args.actor_critic_max_rounds,
            "critic_early_stop_confidence": args.critic_early_stop_confidence,
            "critic_accepts_ranking": args.critic_accepts_ranking,
            "leave_one_out": args.leave_one_out,
            "critic_guided_retrieval": getattr(args, "critic_guided_retrieval", False),
            "retrieval_guidance_timing": getattr(args, "retrieval_guidance_timing", "post_selector"),
            "critic_retrieval_family_bonus": getattr(args, "critic_retrieval_family_bonus", 0.2),
            "critic_retrieval_diversity_lambda": getattr(args, "critic_retrieval_diversity_lambda", 0.7),
            "selection_skillhub_path": str(getattr(args, "selection_skillhub_path", None)) if getattr(args, "selection_skillhub_path", None) else None,
            "selection_skillhub_enabled": bool(getattr(args, "selection_skillhub_path", None)),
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


def _batched(values: list[int], batch_size: int) -> list[list[int]]:
    return [values[start : start + batch_size] for start in range(0, len(values), batch_size)]


def _mean(values: Any) -> float:
    values = list(values)
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def print_summary(summary: dict[str, Any]) -> None:
    print(json.dumps(summary, ensure_ascii=False, indent=2))
