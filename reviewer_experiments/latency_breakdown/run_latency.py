#!/usr/bin/env python3
"""Run archived MARS with non-invasive phase timing for reviewer latency."""
from __future__ import annotations
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import PROJECT_ROOT, RUNTIME_ROOT, read_audit, require_execution_opt_in

import argparse
import datetime as dt
import functools
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback
from typing import Any, Callable

ROOT = Path(str(PROJECT_ROOT))
SOURCE = RUNTIME_ROOT
sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(ROOT / "rerun"))

from launch_support import ATTENTION_CONFIG, make_llm_factory, sha256


class Recorder:
    def __init__(self, output: Path, warmup_ids: set[str], measured_ids: set[str]) -> None:
        self.output = output
        self.warmup_ids = warmup_ids
        self.measured_ids = measured_ids
        self.events: list[dict[str, Any]] = []
        self.lock = threading.Lock()
        self.sequence = 0
        self.context = threading.local()
        self.query_started: dict[str, float] = {}

    def cohort(self, dataset_ids: list[str]) -> str:
        values = {
            "warmup" if item in self.warmup_ids
            else "measured" if item in self.measured_ids
            else "other"
            for item in dataset_ids
        }
        return values.pop() if len(values) == 1 else "mixed"

    def emit(
        self,
        phase: str,
        seconds: float,
        *,
        dataset_ids: list[str] | None = None,
        **extra: Any,
    ) -> None:
        ids = list(dataset_ids or [])
        with self.lock:
            sequence = self.sequence
            self.sequence += 1
            self.events.append(
                {
                    "schema": "mars-latency-event-v1",
                    "sequence": sequence,
                    "phase": phase,
                    "seconds": seconds,
                    "dataset_ids": ids,
                    "cohort": self.cohort(ids) if ids else "run",
                    "monotonic_recorded_at": time.monotonic(),
                    **extra,
                }
            )

    def save(self) -> None:
        path = self.output / "events.jsonl"
        with path.open("x", encoding="utf-8") as stream:
            for event in self.events:
                stream.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")


def parse_historical_args(benchmark: Path, output: Path, limit: int) -> argparse.Namespace:
    import agentic_model_selection.evaluate_dual_encoder_actor_critic as entry

    plan = read_audit(ROOT / "audit/mapped_cli_NOT_EXECUTED.json")
    argv = list(plan["argv_without_python_executable"][2:])
    argv[argv.index("--benchmark") + 1] = str(benchmark)
    argv[argv.index("--output_dir") + 1] = str(output)
    argv[argv.index("--progress_every") + 1] = "8"
    argv += ["--limit", str(limit)]
    previous = sys.argv
    try:
        sys.argv = ["mars-latency", *argv]
        parsed = entry.parse_args()
    finally:
        sys.argv = previous
    parsed.max_records = None
    parsed.start = 0
    parsed.shuffle = False
    return parsed


def gpu_snapshot() -> dict[str, Any]:
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,uuid,memory.total,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    completed = subprocess.run(command, check=False, text=True, capture_output=True)
    return {
        "command": command,
        "returncode": completed.returncode,
        "stdout": completed.stdout.splitlines(),
        "stderr": completed.stderr.strip(),
    }


def timed_call(
    recorder: Recorder,
    phase: str,
    function: Callable[..., Any],
    *args: Any,
    dataset_ids: list[str] | None = None,
    **kwargs: Any,
) -> Any:
    started = time.monotonic()
    try:
        return function(*args, **kwargs)
    finally:
        recorder.emit(phase, time.monotonic() - started, dataset_ids=dataset_ids)


def install_memory_timing(recorder: Recorder) -> Callable[[], None]:
    from agentic_model_selection.embedding_memory import DualEncoderCaseMemory
    from agentic_model_selection.skill_reranker import SkillReranker

    original_load = DualEncoderCaseMemory._load_encoder
    original_encode = DualEncoderCaseMemory._encode_datasets
    original_rerank = SkillReranker.rerank

    @functools.wraps(original_load)
    def load_encoder(instance: Any) -> Any:
        started = time.monotonic()
        result = original_load(instance)
        recorder.emit("offline_encoder_load", time.monotonic() - started)
        return result

    @functools.wraps(original_encode)
    def encode(instance: Any, datasets: list[Any]) -> Any:
        ids = [str(item.dataset_id) for item in datasets]
        started = time.monotonic()
        result = original_encode(instance, datasets)
        phase = "offline_memory_encode" if len(datasets) > 1 else "online_query_encode"
        recorder.emit(
            phase,
            time.monotonic() - started,
            dataset_ids=ids if len(datasets) == 1 else None,
            rows=len(datasets),
            batch_size=getattr(instance, "batch_size", None),
        )
        return result

    @functools.wraps(original_rerank)
    def rerank(instance: Any, cases: Any, meta_features: Any, file_name: str) -> Any:
        query_id = getattr(recorder.context, "search_query_id", None)
        started = time.monotonic()
        result = original_rerank(instance, cases, meta_features, file_name)
        recorder.emit(
            "online_curator",
            time.monotonic() - started,
            dataset_ids=[query_id] if query_id else [],
            input_cases=len(cases),
            output_cases=len(result),
        )
        return result

    DualEncoderCaseMemory._load_encoder = load_encoder
    DualEncoderCaseMemory._encode_datasets = encode
    SkillReranker.rerank = rerank

    def restore() -> None:
        DualEncoderCaseMemory._load_encoder = original_load
        DualEncoderCaseMemory._encode_datasets = original_encode
        SkillReranker.rerank = original_rerank

    return restore


def instrument_memory(memory: Any, recorder: Recorder) -> Callable[[], None]:
    original = memory.search

    @functools.wraps(original)
    def search(query: Any, *args: Any, **kwargs: Any) -> Any:
        dataset_id = str(query.dataset_id)
        recorder.query_started.setdefault(dataset_id, time.monotonic())
        recorder.context.search_query_id = dataset_id
        before = len(recorder.events)
        started = time.monotonic()
        try:
            result = original(query, *args, **kwargs)
        finally:
            recorder.context.search_query_id = None
        total = time.monotonic() - started
        nested = sum(
            event["seconds"]
            for event in recorder.events[before:]
            if event["phase"] in {"online_query_encode", "online_curator"}
        )
        recorder.emit(
            "online_vector_search_and_case_build",
            max(0.0, total - nested),
            dataset_ids=[dataset_id],
            residual_from_search_wall=True,
        )
        recorder.emit(
            "online_search_total",
            total,
            dataset_ids=[dataset_id],
            returned_cases=len(result),
            started_monotonic=started,
            finished_monotonic=time.monotonic(),
        )
        return result

    memory.search = search

    def restore() -> None:
        memory.search = original

    return restore


def install_prompt_timing(recorder: Recorder) -> Callable[[], None]:
    import agentic_model_selection.qwen_actor as actor_module
    import agentic_model_selection.chatts_critic as critic_module

    original_actor = actor_module.build_actor_messages
    original_critic = critic_module.build_chatts_critic_messages

    @functools.wraps(original_actor)
    def actor_messages(*args: Any, **kwargs: Any) -> Any:
        started = time.monotonic()
        result = original_actor(*args, **kwargs)
        context = getattr(recorder.context, "actor_context", {})
        index = context.get("prompt_index", 0)
        ids = context.get("dataset_ids", [])
        dataset_ids = ids[index : index + 1]
        context["prompt_index"] = index + 1
        recorder.emit(
            "online_actor_prompt_build",
            time.monotonic() - started,
            dataset_ids=dataset_ids,
            invocation=context.get("invocation"),
        )
        return result

    @functools.wraps(original_critic)
    def critic_messages(*args: Any, **kwargs: Any) -> Any:
        started = time.monotonic()
        result = original_critic(*args, **kwargs)
        context = getattr(recorder.context, "reviewer_context", {})
        index = context.get("prompt_index", 0)
        ids = context.get("dataset_ids", [])
        dataset_ids = ids[index : index + 1]
        context["prompt_index"] = index + 1
        recorder.emit(
            "online_reviewer_prompt_build",
            time.monotonic() - started,
            dataset_ids=dataset_ids,
            invocation=context.get("invocation"),
        )
        return result

    actor_module.build_actor_messages = actor_messages
    critic_module.build_chatts_critic_messages = critic_messages

    def restore() -> None:
        actor_module.build_actor_messages = original_actor
        critic_module.build_chatts_critic_messages = original_critic

    return restore


def instrument_generate(
    backend: Any,
    recorder: Recorder,
    *,
    role: str,
    context_name: str,
) -> Callable[[], None]:
    original = backend.llm.generate

    @functools.wraps(original)
    def generate(*args: Any, **kwargs: Any) -> Any:
        context = getattr(recorder.context, context_name, {})
        started = time.monotonic()
        outputs = original(*args, **kwargs)
        seconds = time.monotonic() - started
        token_counts = [len(item.outputs[0].token_ids) for item in outputs]
        finish_reasons = [item.outputs[0].finish_reason for item in outputs]
        prompt_token_counts = [
            len(getattr(item, "prompt_token_ids", None) or []) for item in outputs
        ]
        recorder.emit(
            f"online_{role}_generation",
            seconds,
            dataset_ids=context.get("dataset_ids", []),
            invocation=context.get("invocation"),
            batch_size=len(outputs),
            prompt_token_counts=prompt_token_counts,
            output_token_counts=token_counts,
            finish_reasons=finish_reasons,
        )
        return outputs

    backend.llm.generate = generate

    def restore() -> None:
        backend.llm.generate = original

    return restore


class TimedBackend:
    def __init__(self, backend: Any, recorder: Recorder, role: str) -> None:
        self.backend = backend
        self.recorder = recorder
        self.role = role
        self.invocation = 0
        self.generate_restore = instrument_generate(
            backend,
            recorder,
            role=role,
            context_name=f"{role}_context",
        )

    def _call(self, method: str, requests: list[Any]) -> Any:
        ids = [str(request.query.dataset_id) for request in requests]
        self.invocation += 1
        context = {"dataset_ids": ids, "invocation": self.invocation, "prompt_index": 0}
        setattr(self.recorder.context, f"{self.role}_context", context)
        started = time.monotonic()
        outputs = getattr(self.backend, method)(requests)
        seconds = time.monotonic() - started
        generation = next(
            (
                event["seconds"]
                for event in reversed(self.recorder.events)
                if event["phase"] == f"online_{self.role}_generation"
                and event.get("invocation") == self.invocation
            ),
            0.0,
        )
        self.recorder.emit(
            f"online_{self.role}_request_total",
            seconds,
            dataset_ids=ids,
            invocation=self.invocation,
            batch_size=len(requests),
            non_generation_residual_seconds=max(0.0, seconds - generation),
            output_object_ids=[id(item) for item in outputs],
        )
        setattr(self.recorder.context, f"{self.role}_context", {})
        return outputs

    def select_many(self, requests: list[Any]) -> Any:
        if self.role != "actor":
            raise AttributeError("select_many is only valid for actor")
        return self._call("select_many", requests)

    def critique_many(self, requests: list[Any]) -> Any:
        if self.role != "reviewer":
            raise AttributeError("critique_many is only valid for reviewer")
        return self._call("critique_many", requests)

    def close(self) -> None:
        self.generate_restore()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.backend, name)


def instrument_skillhub(skillhub: Any, recorder: Recorder) -> Callable[[], None]:
    original = skillhub.select_relevant_skills

    @functools.wraps(original)
    def select(meta_features: Any, *args: Any, **kwargs: Any) -> Any:
        started = time.monotonic()
        result = original(meta_features, *args, **kwargs)
        recorder.emit(
            "online_skill_selection",
            time.monotonic() - started,
            selected_sections=len(result) if hasattr(result, "__len__") else None,
        )
        return result

    skillhub.select_relevant_skills = select

    def restore() -> None:
        skillhub.select_relevant_skills = original

    return restore


def main() -> None:
    require_execution_opt_in()
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args_cli = parser.parse_args()
    if args_cli.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args_cli.output}")
    inputs = json.loads(args_cli.inputs_manifest.read_text())
    benchmark = Path(inputs["combined_benchmark"])
    warmup_ids = set(inputs["warmup_ids"])
    measured_ids = set(inputs["measured_ids"])
    if len(warmup_ids) != 8 or len(measured_ids) != 64 or warmup_ids & measured_ids:
        raise ValueError("Expected disjoint 8-row warm-up and 64-row measured cohorts")

    args_cli.output.mkdir(parents=True)
    recorder = Recorder(args_cli.output, warmup_ids, measured_ids)
    execution_path = args_cli.output / "execution.json"
    execution: dict[str, Any] = {
        "schema": "mars-latency-run-v1",
        "status": "running",
        "started_at": dt.datetime.now().astimezone().isoformat(),
        "inputs_manifest": str(args_cli.inputs_manifest),
        "inputs_manifest_sha256": sha256(args_cli.inputs_manifest),
        "benchmark": str(benchmark),
        "benchmark_sha256": sha256(benchmark),
        "warmup_count": 8,
        "measured_count": 0 if args_cli.smoke else 64,
        "mode": "smoke_warmup_batch_only" if args_cli.smoke else "warmup8_measured64",
        "candidate_detectors_executed": False,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_before": gpu_snapshot(),
        "attention_config": ATTENTION_CONFIG,
        "packages": {
            name: importlib.metadata.version(name)
            for name in ["torch", "vllm", "transformers", "numpy", "peft"]
        },
    }
    execution_path.write_text(json.dumps(execution, indent=2) + "\n")

    restores: list[Callable[[], None]] = []
    timed_backends: list[TimedBackend] = []
    try:
        from agentic_model_selection.vllm_compat import apply_vllm_transformers_compat_patches
        apply_vllm_transformers_compat_patches()
        import vllm
        import agentic_model_selection.qwen_actor_critic_evaluation as loop
        from agentic_model_selection.embedding_memory import DualEncoderCaseMemory
        from agentic_model_selection.evolving_skillhub import EvolvingSkillHub
        from agentic_model_selection.qwen_evaluation import load_memory_datasets

        record_limit = 8 if args_cli.smoke else 72
        historical_args = parse_historical_args(benchmark, args_cli.output, record_limit)
        execution["parsed_args"] = vars(historical_args)
        original_llm = vllm.LLM
        timed_factory_base = make_llm_factory(original_llm, args_cli.output / "engine_configs.jsonl")

        @functools.wraps(original_llm)
        def timed_llm(*args: Any, **kwargs: Any) -> Any:
            started = time.monotonic()
            result = timed_factory_base(*args, **kwargs)
            recorder.emit(
                "model_engine_initialization",
                time.monotonic() - started,
                model=kwargs.get("model", args[0] if args else None),
            )
            return result

        vllm.LLM = timed_llm
        restores.append(lambda: setattr(vllm, "LLM", original_llm))
        restores.append(install_memory_timing(recorder))
        restores.append(install_prompt_timing(recorder))

        memory_rows = timed_call(recorder, "offline_memory_data_load", load_memory_datasets, historical_args)
        memory_started = time.monotonic()
        memory = DualEncoderCaseMemory(
            memory_rows,
            checkpoint_path=historical_args.checkpoint_path,
            experiments_repo=historical_args.experiments_repo,
            config_path=historical_args.encoder_config_path,
            device=historical_args.embedding_device,
            batch_size=historical_args.embedding_batch_size,
            projection_dim=historical_args.embedding_projection_dim,
            dtype=historical_args.embedding_dtype,
        )
        recorder.emit(
            "offline_memory_total",
            time.monotonic() - memory_started,
            rows=len(memory_rows),
        )
        restores.append(instrument_memory(memory, recorder))

        skill_started = time.monotonic()
        skillhub = EvolvingSkillHub.load(historical_args.evolving_skillhub_load_path)
        recorder.emit(
            "offline_skillhub_load",
            time.monotonic() - skill_started,
            skills=len(skillhub.skills),
            experiences=len(skillhub.experiences),
        )
        restores.append(instrument_skillhub(skillhub, recorder))

        original_actor_builder = loop.build_actor
        original_critic_builder = loop.build_critic
        original_result_builder = loop._build_actor_critic_eval_record
        original_target_loader = loop.load_benchmark

        @functools.wraps(original_target_loader)
        def load_targets(*loader_args: Any, **loader_kwargs: Any) -> Any:
            started = time.monotonic()
            result = original_target_loader(*loader_args, **loader_kwargs)
            recorder.emit(
                "online_target_data_load_and_parse",
                time.monotonic() - started,
                rows=len(result),
            )
            return result

        def build_actor(run_args: argparse.Namespace) -> TimedBackend:
            started = time.monotonic()
            backend = original_actor_builder(run_args)
            recorder.emit("online_actor_initialization", time.monotonic() - started)
            timed = TimedBackend(backend, recorder, "actor")
            timed_backends.append(timed)
            return timed

        def build_reviewer(run_args: argparse.Namespace) -> TimedBackend:
            started = time.monotonic()
            backend = original_critic_builder(run_args)
            recorder.emit("online_reviewer_initialization", time.monotonic() - started)
            timed = TimedBackend(backend, recorder, "reviewer")
            timed_backends.append(timed)
            return timed

        @functools.wraps(original_result_builder)
        def build_result(*builder_args: Any, **builder_kwargs: Any) -> Any:
            dataset_id = str(builder_kwargs["query"].dataset_id)
            started = time.monotonic()
            result = original_result_builder(*builder_args, **builder_kwargs)
            seconds = time.monotonic() - started
            recorder.emit("online_result_and_metric", seconds, dataset_ids=[dataset_id])
            query_start = recorder.query_started.get(dataset_id)
            result_finished = time.monotonic()
            if query_start is not None:
                recorder.emit(
                    "online_target_end_to_end",
                    result_finished - query_start,
                    dataset_ids=[dataset_id],
                    definition="search_start_to_result_built_in_batched_execution",
                    started_monotonic=query_start,
                    finished_monotonic=result_finished,
                )
            return result

        loop.build_actor = build_actor
        loop.build_critic = build_reviewer
        loop._build_actor_critic_eval_record = build_result
        loop.load_benchmark = load_targets
        restores.extend(
            [
                lambda: setattr(loop, "build_actor", original_actor_builder),
                lambda: setattr(loop, "build_critic", original_critic_builder),
                lambda: setattr(loop, "_build_actor_critic_eval_record", original_result_builder),
                lambda: setattr(loop, "load_benchmark", original_target_loader),
            ]
        )

        online_started = time.monotonic()
        summary = loop.run_qwen_actor_critic_evaluation(
            historical_args,
            memory=memory,
            memory_backend_name="dual_gate_encoder_live_timed",
            skillhub=skillhub,
        )
        recorder.emit("online_run_total_including_warmup", time.monotonic() - online_started)
        execution.update(
            status="completed",
            summary=summary,
            records=record_limit,
            records_sha256=sha256(args_cli.output / "records.jsonl"),
        )
    except BaseException as exc:
        execution.update(
            status="failed",
            error=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(),
        )
        raise
    finally:
        for backend in reversed(timed_backends):
            try:
                backend.close()
            except Exception:
                pass
        for restore in reversed(restores):
            try:
                restore()
            except Exception:
                pass
        execution["finished_at"] = dt.datetime.now().astimezone().isoformat()
        execution["gpu_after"] = gpu_snapshot()
        recorder.save()
        execution["events_sha256"] = sha256(args_cli.output / "events.jsonl")
        execution_path.write_text(
            json.dumps(execution, indent=2, ensure_ascii=False, default=str) + "\n"
        )


if __name__ == "__main__":
    main()
