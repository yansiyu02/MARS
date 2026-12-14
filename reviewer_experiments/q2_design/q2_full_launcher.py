#!/usr/bin/env python3
"""Run archived MARS with a Q2 checkpoint while preserving audited settings."""

from __future__ import annotations
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import PROJECT_ROOT, RUNTIME_ROOT, read_audit, require_execution_opt_in, runtime_file

import datetime
import importlib.metadata
import json
import os
import sys
import traceback
from pathlib import Path


ROOT = Path(str(PROJECT_ROOT))
SOURCE = RUNTIME_ROOT
RERUN = ROOT / "rerun"
sys.path[:0] = [str(SOURCE), str(RERUN)]

from launch_support import (  # noqa: E402
    ATTENTION_CONFIG,
    make_llm_factory,
    observe_result_builder,
    sha256,
)


def parse_with(module, arguments):
    previous = sys.argv
    try:
        sys.argv = ["q2_full_mars", *arguments]
        return module.parse_args()
    finally:
        sys.argv = previous


def main() -> None:
    require_execution_opt_in()
    import agentic_model_selection.evaluate_dual_encoder_actor_critic as entry

    actual = parse_with(entry, sys.argv[1:])
    historical = read_audit(ROOT / "audit/mapped_cli_NOT_EXECUTED.json")
    expected = parse_with(entry, historical["argv_without_python_executable"][2:])
    allowed = {
        "output_dir",
        "start",
        "limit",
        "progress_every",
        "checkpoint_path",
        "encoder_config_path",
        "embedding_projection_dim",
    }
    changes = {
        key: {"expected": str(value), "actual": str(vars(actual).get(key))}
        for key, value in vars(expected).items()
        if key not in allowed and vars(actual).get(key) != value
    }
    if changes:
        raise ValueError(f"Unregistered historical setting changes: {changes}")
    if actual.start % 8:
        raise ValueError("Q2 shards must begin at an eval-batch boundary")
    output = Path(actual.output_dir).resolve()
    if not output.is_relative_to(ROOT):
        raise ValueError("Output must remain under MARS_PROJECT_ROOT")
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = Path(actual.checkpoint_path).resolve()
    encoder_config = Path(actual.encoder_config_path).resolve()
    if not checkpoint.is_file() or not encoder_config.is_file():
        raise FileNotFoundError("Q2 checkpoint or encoder config is missing")

    for item in read_audit(ROOT / "audit/runtime_file_hashes.json"):
        if sha256(runtime_file(item["path"])) != item["archive_blob_sha256"]:
            raise ValueError(f"Archived source changed: {item['path']}")
    assets = {}
    for item in read_audit(ROOT / "audit/resource_path_mapping.json"):
        if item["name"] in {"checkpoint", "encoder_config"}:
            continue
        if sha256(item["available_path"]) != item["expected_sha256"]:
            raise ValueError(f"Historical asset changed: {item['name']}")
        assets[item["name"]] = item["expected_sha256"]
    assets["checkpoint"] = sha256(checkpoint)
    assets["encoder_config"] = sha256(encoder_config)
    record = {
        "schema_version": 1,
        "started_at": datetime.datetime.now().astimezone().isoformat(),
        "status": "running",
        "argv": sys.argv[1:],
        "parsed_args": vars(actual),
        "historical_reference_commit": "6d42aa5626e924e618acf57922a4be862e2ebdb9",
        "audit_policy": "Externally supplied checks, not restored historical evidence", "runtime_layout": "installed src", "archive_files_hash_checked": len(read_audit(ROOT / "audit/runtime_file_hashes.json")),
        "assets": assets,
        "explicit_native_vllm_attention_config": ATTENTION_CONFIG,
        "environment": {
            key: os.environ.get(key)
            for key in [
                "CUDA_VISIBLE_DEVICES",
                "CUDA_HOME",
                "LD_LIBRARY_PATH",
                "HF_HOME",
                "HOME",
                "FLASHINFER_WORKSPACE_BASE",
                "VLLM_CACHE_ROOT",
            ]
        },
        "packages": {
            name: importlib.metadata.version(name)
            for name in [
                "torch",
                "vllm",
                "transformers",
                "numpy",
                "peft",
                "json-repair",
                "flashinfer-python",
            ]
        },
        "launcher_sha256": sha256(__file__),
        "launch_support_sha256": sha256(RERUN / "launch_support.py"),
        "case_observer_sha256": sha256(RERUN / "case_observer.py"),
    }
    marker = output / "launch_manifest.json"

    def save() -> None:
        marker.write_text(json.dumps(record, indent=2, default=str) + "\n")

    save()
    from agentic_model_selection.vllm_compat import (
        apply_vllm_transformers_compat_patches,
    )

    apply_vllm_transformers_compat_patches()
    import vllm

    original_llm = vllm.LLM
    vllm.LLM = make_llm_factory(original_llm, output / "engine_configs.jsonl")
    import agentic_model_selection.qwen_actor_critic_evaluation as loop

    original_builder = loop._build_actor_critic_eval_record
    loop._build_actor_critic_eval_record = observe_result_builder(
        original_builder,
        output / "records.observed.jsonl",
        output / "rounds.observed.jsonl",
    )
    from case_observer import install

    handle = install(
        output / "cases.observed.jsonl",
        metadata={
            "run_id": output.name,
            "policy": {
                key: getattr(actual, key)
                for key in [
                    "eval_batch_size",
                    "actor_critic_max_rounds",
                    "critic_guided_retrieval",
                    "use_skill_reranker",
                    "skill_reranker_top_k",
                    "use_evolving_skillhub",
                    "use_contrastive_cases",
                    "qwen_max_new_tokens",
                    "critic_max_new_tokens",
                ]
            },
            "checkpoint_sha256": assets["checkpoint"],
            "encoder_config_sha256": assets["encoder_config"],
        },
    )
    try:
        entry.main()
        final = [
            json.loads(line)
            for line in (output / "records.jsonl").read_text().splitlines()
        ]
        observed = [
            json.loads(line)
            for line in (output / "records.observed.jsonl").read_text().splitlines()
        ]
        if final != observed:
            raise AssertionError("Observer sidecar differs from original output")
        if len(final) != actual.limit:
            raise AssertionError(
                f"Expected {actual.limit} records, found {len(final)}"
            )
        record["status"] = "completed"
        record["records"] = len(final)
        record["final_records_sha256"] = sha256(output / "records.jsonl")
    except BaseException as exc:
        record["status"] = "failed"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc()
        raise
    finally:
        handle.close()
        loop._build_actor_critic_eval_record = original_builder
        vllm.LLM = original_llm
        record["finished_at"] = datetime.datetime.now().astimezone().isoformat()
        record["observer_errors"] = handle.errors
        save()


if __name__ == "__main__":
    main()
