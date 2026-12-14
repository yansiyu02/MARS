"""Validated JSON configuration translated to the original evaluation CLI."""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
from pathlib import Path
from typing import Any

MODULES = {
    "mock": "agentic_model_selection.evaluate_qwen_actor_critic_random_memory",
    "dual-encoder": "agentic_model_selection.evaluate_dual_encoder_actor_critic",
}
PATH_KEYS = {
    "benchmark", "memory_benchmark", "output_dir", "checkpoint_path",
    "encoder_config_path", "experiments_repo", "qwen_model_path", "critic_model_path",
    "critic_chatts_repo", "evolving_skillhub_load_path", "selection_skillhub_path", "encoder_text_model",
}


def load_config(path: Path) -> dict[str, Any]:
    path = path.expanduser().resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a JSON object")
    unknown = set(config) - {"schema_version", "mode", "description", "arguments"}
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    if type(config.get("schema_version")) is not int or config["schema_version"] != 1:
        raise ValueError("schema_version must be integer 1")
    if not isinstance(config.get("mode"), str) or config["mode"] not in MODULES:
        raise ValueError(f"mode must be one of {list(MODULES)}; multivariate runtime is not available")
    arguments = config.get("arguments")
    if not isinstance(arguments, dict):
        raise ValueError("arguments must be an object")
    for key, value in list(arguments.items()):
        if key in PATH_KEYS and value is not None:
            if not isinstance(value, str):
                raise ValueError(f"{key} must be a path string")
            value = os.path.expandvars(os.path.expanduser(value))
            if "$" in value:
                raise ValueError(f"Unresolved environment variable in {key}: {value}")
            candidate = Path(value)
            arguments[key] = str(candidate if candidate.is_absolute() else path.parent / candidate)
    if config["mode"] == "mock":
        if arguments.get("mock_actor") is False:
            raise ValueError("mock mode cannot disable mock_actor; use dual-encoder for real inference")
        arguments["mock_actor"] = True
    elif arguments.get("mock_actor"):
        raise ValueError("dual-encoder mode cannot silently use a mock actor")
    for key in ("benchmark", "memory_benchmark", "output_dir"):
        if not arguments.get(key):
            raise ValueError(f"Explicit {key} is required (query and memory are separate)")
    if config["mode"] == "dual-encoder":
        for key in ("checkpoint_path", "encoder_config_path", "qwen_model_path", "critic_model_path"):
            if not arguments.get(key):
                raise ValueError(f"Explicit {key} is required in dual-encoder mode")
    return config


def build_arguments(config: dict[str, Any]) -> tuple[str, list[str], argparse.Namespace]:
    # These imports build parsers only; no models are loaded.
    module_name = MODULES[config["mode"]]
    module = importlib.import_module(module_name)
    parser = module.build_parser()
    actions = {action.dest: action for action in parser._actions if action.dest != "help"}
    argv: list[str] = []
    for key, value in config["arguments"].items():
        if key not in actions:
            raise ValueError(f"Unknown runtime argument: {key}")
        if value is None:
            continue
        action = actions[key]
        option = action.option_strings[0]
        if isinstance(action, argparse.BooleanOptionalAction):
            if not isinstance(value, bool):
                raise ValueError(f"{key} must be true or false")
            argv.append(option if value else action.option_strings[1])
        elif isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
            if not isinstance(value, bool):
                raise ValueError(f"{key} must be true or false")
            if value != action.default:
                argv.append(option)
        else:
            if isinstance(value, (bool, dict, list)):
                raise ValueError(f"Invalid scalar value for {key}")
            argv.extend([option, str(value)])
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        raise ValueError("Configuration arguments rejected by runtime parser") from exc
    for key, value in vars(args).items():
        if isinstance(value, (int, float)) and not isinstance(value, bool) and not math.isfinite(value):
            raise ValueError(f"{key} must be finite")
    positive = {"top_k", "top_m", "actor_critic_max_rounds", "eval_batch_size", "embedding_batch_size",
                "embedding_projection_dim", "max_records", "memory_max_records", "limit", "progress_every",
                "qwen_max_new_tokens", "critic_max_new_tokens", "vllm_tensor_parallel_size",
                "critic_vllm_tensor_parallel_size", "vllm_max_model_len", "critic_vllm_max_model_len",
                "critic_vllm_limit_timeseries_per_prompt", "skill_reranker_top_k"}
    for key in positive:
        value = getattr(args, key, None)
        if value is not None and value <= 0:
            raise ValueError(f"{key} must be positive")
    for key in ("vllm_gpu_memory_utilization", "critic_vllm_gpu_memory_utilization"):
        if not 0 < getattr(args, key) <= 1:
            raise ValueError(f"{key} must be in (0, 1]")
    for key in ("critic_early_stop_confidence", "critic_accept_confidence_threshold", "skill_reranker_alpha",
                "elite_positive_ratio", "elite_negative_ratio", "critic_retrieval_diversity_lambda"):
        if not 0 <= getattr(args, key) <= 1:
            raise ValueError(f"{key} must be in [0, 1]")
    for key in ("start", "qwen_temperature", "critic_rerank_within_actor_top_k", "critic_retrieval_family_bonus"):
        if getattr(args, key) < 0:
            raise ValueError(f"{key} must be nonnegative")
    for context, budget in (("vllm_max_model_len", "qwen_max_new_tokens"),
                            ("critic_vllm_max_model_len", "critic_max_new_tokens")):
        if getattr(args, context) is not None and getattr(args, context) <= getattr(args, budget):
            raise ValueError(f"{context} must exceed {budget}")
    if not args.leave_one_out:
        raise ValueError("Portable evaluation requires leave_one_out=true")
    return module_name, argv, args
