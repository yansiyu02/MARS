#!/usr/bin/env python3
"""Run a frozen non-thinking MARS control condition."""
from __future__ import annotations
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import PROJECT_ROOT, RUNTIME_ROOT, require_execution_opt_in

import argparse
import datetime as dt
import importlib.util
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(str(PROJECT_ROOT))
SOURCE = RUNTIME_ROOT
Q7_RUNNER = ROOT / "reviewer_experiments/q7_thinking/run_condition.py"
sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(ROOT / "rerun"))

from agentic_model_selection.chatts_critic import _normalize_timeseries
from agentic_model_selection.prompts import build_actor_messages
from agentic_model_selection.qwen_actor import (
    ActorSelectionRequest,
    QwenConfig,
    VLLMQwenActor,
    _with_json_reminder,
    parse_json_object,
)
from launch_support import ATTENTION_CONFIG, make_llm_factory, sha256

_spec = importlib.util.spec_from_file_location("q7_frozen_runner", Q7_RUNNER)
if _spec is None or _spec.loader is None:
    raise RuntimeError(f"Cannot load {Q7_RUNNER}")
q7 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(q7)

SUMMARY_SYSTEM = """You are a time-series analyst. Inspect only the supplied raw
time series. Describe observable temporal structure without recommending,
ranking, naming, or discussing anomaly-detection models or configurations.
Return exactly one JSON object and no prose."""

SUMMARY_USER = """Analyze this raw target time series: <ts><ts/>

Return:
{
  "trend": "observable trend or level shifts",
  "periodicity": "observable periodic or repeated structure",
  "noise": "noise/variability characteristics",
  "anomaly_shapes": ["observable spikes, dips, shifts, or unusual segments"],
  "scales": ["relevant short/medium/long temporal scales"],
  "stationarity": "observable stationarity",
  "summary": "concise evidence-only temporal summary"
}
Do not mention any candidate, detector, model, historical case, or ranking."""


def append_jsonl(path: Path, value: dict[str, Any], lock: threading.Lock) -> None:
    q7.append_jsonl(path, value, lock)


class InstrumentedNonThinkingQwen:
    """Archived non-thinking actor with raw-generation diagnostics."""

    def __init__(self, config: QwenConfig, log_path: Path) -> None:
        class CapturingActor(VLLMQwenActor):
            def _generate(self, prompts: list[str]) -> list[str]:
                from vllm import SamplingParams

                outputs = self.llm.generate(
                    prompts,
                    SamplingParams(
                        temperature=self.config.temperature,
                        max_tokens=self.config.max_new_tokens,
                    ),
                )
                self.last_generation_meta = [
                    {
                        "finish_reason": output.outputs[0].finish_reason,
                        "stop_reason": output.outputs[0].stop_reason,
                        "output_token_count": len(output.outputs[0].token_ids),
                    }
                    for output in outputs
                ]
                return [output.outputs[0].text.strip() for output in outputs]

        self.backend = CapturingActor(config)
        self.log_path = log_path
        self.lock = threading.Lock()
        self.rounds: dict[str, int] = {}

    def select_many(self, requests: list[ActorSelectionRequest]) -> list[dict[str, Any]]:
        messages = [
            _with_json_reminder(
                build_actor_messages(
                    request.query,
                    candidates=request.candidates,
                    cases=request.cases,
                    top_k=request.top_k,
                    critic_feedback=request.critic_feedback,
                    base_rates=request.base_rates,
                    selection_skills=request.selection_skills,
                    contrastive_cases=request.contrastive_cases,
                )
            )
            for request in requests
        ]
        started = time.monotonic()
        outputs = self.backend.select_many(requests)
        elapsed = time.monotonic() - started
        metas = getattr(self.backend, "last_generation_meta", [{} for _ in outputs])
        for request, prompt_messages, output, meta in zip(
            requests, messages, outputs, metas, strict=True
        ):
            dataset_id = request.query.dataset_id
            round_number = self.rounds.get(dataset_id, 0) + 1
            self.rounds[dataset_id] = round_number
            raw = str(output.get("raw_text", ""))
            append_jsonl(
                self.log_path,
                {
                    "backend": "qwen3.5-9b-vllm",
                    "thinking": False,
                    "dataset_id": dataset_id,
                    "round": round_number,
                    "messages_sha256": q7.json_hash(prompt_messages),
                    "case_ids": [case.dataset_id for case in request.cases],
                    "candidate_ids_sha256": q7.json_hash(request.candidates),
                    "batch_seconds": elapsed,
                    **meta,
                    "raw_text": raw,
                    "parse_error": output.get("parse_error"),
                    **q7.parse_raw_diagnostics(raw, request.candidates),
                },
                self.lock,
            )
        return outputs


def _summary_messages() -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SUMMARY_SYSTEM},
        {"role": "user", "content": SUMMARY_USER},
    ]


def _summary_feedback(raw: str) -> tuple[dict[str, Any], str | None]:
    try:
        parsed = parse_json_object(raw)
        if not isinstance(parsed, dict):
            raise ValueError("summary is not an object")
        error = None
    except (ValueError, json.JSONDecodeError) as exc:
        parsed = {"summary": raw[:4000]}
        error = f"{type(exc).__name__}: {exc}"
    return (
        {
            "round": 0,
            "decision": "independent_temporal_summary",
            "advice": parsed,
            "issues": [],
            "next_action": {"type": "rank_once"},
            "quality_score": None,
            "confidence": None,
            "retrieval_guidance": {},
            "replacements": [],
            "missing_families": [],
            "overrepresented_families": [],
            "good_candidates": [],
            "bad_candidates": [],
            "retrieval_direction": {},
            "uncertainty_estimate": {},
        },
        error,
    )


def make_temporal_once_rounds(summary_log: Path):
    """Return a loop replacement: independent ChatTS summary, then one actor call."""
    lock = threading.Lock()

    def run_rounds(
        args: argparse.Namespace,
        *,
        actor: Any,
        critic: Any,
        queries: list[Any],
        cases_by_query: list[list[Any]],
        base_rates: Any = None,
        memory: Any = None,
        skillhub: Any = None,
        skill_prompt_enabled: bool = False,
        elite_case_library: Any = None,
    ) -> list[dict[str, Any]]:
        del memory, elite_case_library
        messages = _summary_messages()
        prompt = critic._format_prompt(messages)
        inputs = [
            {
                "prompt": prompt,
                "multi_modal_data": {
                    "timeseries": [_normalize_timeseries(query.time_series)]
                },
            }
            for query in queries
        ]
        started = time.monotonic()
        raw_summaries = critic._generate(inputs)
        summary_seconds = time.monotonic() - started
        feedbacks: list[dict[str, Any]] = []
        errors: list[str | None] = []
        for query, cases, raw in zip(
            queries, cases_by_query, raw_summaries, strict=True
        ):
            feedback, error = _summary_feedback(raw)
            feedbacks.append(feedback)
            errors.append(error)
            candidate_ids = query.candidate_ids()
            forbidden_case_ids = [case.dataset_id for case in cases]
            append_jsonl(
                summary_log,
                {
                    "dataset_id": query.dataset_id,
                    "messages_sha256": q7.json_hash(messages),
                    "prompt_contains_candidate_id": any(
                        candidate_id in prompt for candidate_id in candidate_ids
                    ),
                    "prompt_contains_case_id": any(
                        case_id in prompt for case_id in forbidden_case_ids
                    ),
                    "candidate_ids_sha256": q7.json_hash(candidate_ids),
                    "case_ids_sha256": q7.json_hash(forbidden_case_ids),
                    "batch_seconds": summary_seconds,
                    "raw_text": raw,
                    "parse_error": error,
                    "parsed_summary": feedback["advice"],
                },
                lock,
            )

        def skills(query: Any) -> Any:
            if not skill_prompt_enabled or skillhub is None:
                return {}
            selector = getattr(skillhub, "select_relevant_skills", None)
            if callable(selector):
                return selector(query.meta_features, file_name=query.file_name)
            return {}

        actor_requests = [
            ActorSelectionRequest(
                query=query,
                candidates=query.candidate_ids(),
                cases=cases,
                top_k=args.top_k,
                critic_feedback=feedback,
                base_rates=base_rates,
                selection_skills=skills(query),
            )
            for query, cases, feedback in zip(
                queries, cases_by_query, feedbacks, strict=True
            )
        ]
        actor_outputs = actor.select_many(actor_requests)
        results = []
        for actor_output, feedback, error in zip(
            actor_outputs, feedbacks, errors, strict=True
        ):
            critic_output = {
                "decision": "stop",
                "confidence": 0.0,
                "quality_score": None,
                "advice": feedback["advice"],
                "issues": [],
                "next_action": {"type": "none"},
                "replacements": [],
                "missing_families": [],
                "overrepresented_families": [],
                "good_candidates": [],
                "bad_candidates": [],
                "retrieval_guidance": {},
                "retrieval_direction": {},
                "uncertainty_estimate": {},
                "accepted_top_k": [],
                "parse_error": error,
                "raw_text": "",
            }
            rounds = [
                {
                    "round": 1,
                    "condition": "temporal_summary_once",
                    "actor_action": actor_output.get("action"),
                    "actor_uncertainty": actor_output.get("uncertainty"),
                    "actor_parse_error": actor_output.get("parse_error"),
                    "actor_top_k": actor_output.get("top_k", []),
                    "critic_decision": "independent_summary_before_actor",
                    "critic_confidence": None,
                    "critic_advice": feedback["advice"],
                    "critic_parse_error": error,
                    "critic_accepted_top_k": [],
                }
            ]
            results.append(
                {
                    "actor_output": actor_output,
                    "critic_output": critic_output,
                    "rounds": rounds,
                }
            )
        return results

    return run_rounds


def main() -> None:
    require_execution_opt_in()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--condition", choices=["mars3", "temporal_summary_once"], required=True
    )
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--actor-max-tokens", type=int, default=1024)
    parser.add_argument("--actor-gpu-utilization", type=float, default=0.8)
    parser.add_argument("--reviewer-gpu-utilization", type=float, default=0.7)
    cli = parser.parse_args()
    if cli.output.exists():
        raise FileExistsError(f"Refusing to overwrite {cli.output}")
    cli.output.mkdir(parents=True)

    args = q7.parse_historical_args(
        cli.benchmark,
        cli.output,
        limit=cli.limit,
        actor_max_tokens=cli.actor_max_tokens,
        actor_gpu_utilization=cli.actor_gpu_utilization,
        reviewer_gpu_utilization=cli.reviewer_gpu_utilization,
    )
    args.actor_critic_max_rounds = 3
    if cli.condition == "temporal_summary_once":
        args.actor_critic_max_rounds = 1
        args.critic_accepts_ranking = False
    memory = q7.FrozenMemory(cli.cases)

    execution_path = cli.output / "execution.json"
    actor_log = cli.output / "actor_generations.jsonl"
    trace_path = cli.output / "rounds.observed.jsonl"
    summary_log = cli.output / "temporal_summaries.jsonl"
    execution = {
        "schema": "mars-single-vs-iter-run-v1",
        "status": "running",
        "condition": cli.condition,
        "thinking": False,
        "started_at": dt.datetime.now().astimezone().isoformat(),
        "benchmark": str(cli.benchmark),
        "benchmark_sha256": sha256(cli.benchmark),
        "cases": str(cli.cases),
        "cases_sha256": sha256(cli.cases),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "attention_config": ATTENTION_CONFIG,
        "temperature": args.qwen_temperature,
        "actor_max_tokens": args.qwen_max_new_tokens,
        "reviewer_max_tokens": args.critic_max_new_tokens,
        "max_rounds": args.actor_critic_max_rounds,
    }
    execution_path.write_text(json.dumps(execution, indent=2) + "\n")

    from agentic_model_selection.vllm_compat import (
        apply_vllm_transformers_compat_patches,
    )

    apply_vllm_transformers_compat_patches()
    import vllm
    import agentic_model_selection.qwen_actor_critic_evaluation as loop

    original_llm = vllm.LLM
    original_build_actor = loop.build_actor
    original_builder = loop._build_actor_critic_eval_record
    original_rounds = loop._run_actor_critic_rounds
    vllm.LLM = make_llm_factory(
        original_llm, cli.output / "engine_configs.jsonl"
    )
    trace_lock = threading.Lock()

    def build_actor(run_args: argparse.Namespace) -> InstrumentedNonThinkingQwen:
        return InstrumentedNonThinkingQwen(
            QwenConfig.from_env(
                model_path=run_args.qwen_model_path,
                device=run_args.qwen_device,
                dtype=run_args.qwen_dtype,
                temperature=run_args.qwen_temperature,
                max_new_tokens=run_args.qwen_max_new_tokens,
                trust_remote_code=run_args.qwen_trust_remote_code,
                tensor_parallel_size=run_args.vllm_tensor_parallel_size,
                gpu_memory_utilization=run_args.vllm_gpu_memory_utilization,
                max_model_len=run_args.vllm_max_model_len,
                cuda_visible_devices=getattr(
                    run_args, "qwen_cuda_visible_devices", None
                ),
            ),
            actor_log,
        )

    def observed_builder(*builder_args: Any, **kwargs: Any) -> dict[str, Any]:
        result = original_builder(*builder_args, **kwargs)
        append_jsonl(
            trace_path,
            {
                "dataset_id": kwargs["query"].dataset_id,
                "file_name": kwargs["query"].file_name,
                "rounds": kwargs["rounds"],
                "actor_output": kwargs["actor_output"],
                "critic_output": kwargs["critic_output"],
                "frozen_cases_sha256": memory.case_hash_by_id[
                    kwargs["query"].dataset_id
                ],
            },
            trace_lock,
        )
        return result

    loop.build_actor = build_actor
    loop._build_actor_critic_eval_record = observed_builder
    if cli.condition == "temporal_summary_once":
        loop._run_actor_critic_rounds = make_temporal_once_rounds(summary_log)

    try:
        summary = loop.run_qwen_actor_critic_evaluation(
            args,
            memory=memory,
            memory_backend_name="frozen_exact_post_curator_top20",
        )
        execution.update(
            status="completed",
            finished_at=dt.datetime.now().astimezone().isoformat(),
            records=args.limit,
            summary=summary,
            records_sha256=sha256(cli.output / "records.jsonl"),
            traces_sha256=sha256(trace_path),
            generations_sha256=sha256(actor_log),
            temporal_summaries_sha256=(
                sha256(summary_log) if summary_log.exists() else None
            ),
        )
    except BaseException as exc:
        execution.update(
            status="failed",
            finished_at=dt.datetime.now().astimezone().isoformat(),
            error=f"{type(exc).__name__}: {exc}",
        )
        raise
    finally:
        loop.build_actor = original_build_actor
        loop._build_actor_critic_eval_record = original_builder
        loop._run_actor_critic_rounds = original_rounds
        vllm.LLM = original_llm
        execution_path.write_text(
            json.dumps(execution, indent=2, ensure_ascii=False, default=str) + "\n"
        )


if __name__ == "__main__":
    main()
