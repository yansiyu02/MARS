"""Read-only input and dependency checks. Never loads pickle checkpoints or models."""
from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import math
import re
from pathlib import Path
from typing import Any


def validate_dataset(path: Path) -> dict[str, Any]:
    from agentic_model_selection.data import record_to_dataset
    ids: set[str] = set()
    pool: set[str] | None = None
    count = 0
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or not isinstance(row.get("file_name"), str):
                    raise ValueError("file_name must be a string")
                if not isinstance(row.get("meta_features", {}), dict):
                    raise ValueError("meta_features must be an object")
                candidates = row.get("candidates") or row.get("candidates_sorted_by_rank")
                if not isinstance(candidates, list) or not candidates or any(not isinstance(c, str) for c in candidates):
                    raise ValueError("candidates must be a nonempty string list")
                if len(set(candidates)) != len(candidates):
                    raise ValueError("duplicate candidate identities")
                series = row.get("time_series", row.get("input", {}).get("time_series"))
                if not isinstance(series, list) or not series:
                    raise ValueError("time_series must be a nonempty numeric array")
                # This release intentionally supports only the recovered univariate implementation.
                if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in series):
                    raise ValueError("time_series must be finite and univariate; multivariate implementation is unavailable")
                current = set(candidates)
                if pool is None:
                    pool = current
                if current != pool:
                    raise ValueError("candidate pool differs between records")
                detailed = row.get("candidate_metrics")
                for c in candidates:
                    if detailed is not None:
                        values = detailed.get(c, {})
                        rank, vus = values.get("local_rank"), values.get("vus_pr")
                    else:
                        rank, vus = row.get("candidate_ranks", {}).get(c), row.get("candidate_vus_pr", {}).get(c)
                    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in (rank, vus)):
                        raise ValueError(f"missing or nonfinite local_rank/vus_pr for {c}")
                    if rank < 1 or not 0 <= vus <= 1:
                        raise ValueError(f"invalid local_rank/vus_pr range for {c}")
                item = record_to_dataset(row)
                if item.dataset_id in ids:
                    raise ValueError(f"duplicate normalized dataset id: {item.dataset_id}")
                ids.add(item.dataset_id)
                count += 1
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
    if not count:
        raise ValueError(f"Empty dataset: {path}")
    return {"records": count, "candidates": len(pool or []), "ids": ids, "pool": pool}


def preflight(mode: str, args: Any, *, check_gpu: bool = False) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    def check(name: str, ok: bool, detail: Any) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
    packages = ["numpy"]
    if mode == "dual-encoder":
        packages += ["torch", "transformers", "peft", "einops"]
        if args.qwen_backend == "vllm" or args.critic_backend == "vllm":
            packages.append("vllm")
    for package in packages:
        try:
            check("package:" + package, True, importlib.metadata.version(package))
        except importlib.metadata.PackageNotFoundError:
            check("package:" + package, False, f"Install the matching optional dependencies; missing {package}")
    loaded = {}
    for key in ("benchmark", "memory_benchmark"):
        path = Path(getattr(args, key))
        try:
            data = validate_dataset(path)
            loaded[key] = data
            check(key, True, {"path": str(path), "records": data["records"], "candidates": data["candidates"]})
        except (OSError, ValueError) as exc:
            check(key, False, str(exc))
    if len(loaded) == 2:
        a, b = loaded["benchmark"], loaded["memory_benchmark"]
        check("split_disjoint", not a["ids"] & b["ids"], "Query and memory sample IDs must not overlap")
        check("candidate_pool", a["pool"] == b["pool"], "Query and memory must use the same candidate identities")
        check("top_k", args.top_k <= a["candidates"], f"top_k={args.top_k}, pool={a['candidates']}")
        end = a["records"] if args.limit is None else args.start + args.limit
        check("query_range", 0 <= args.start < a["records"] and end <= a["records"], f"start={args.start}, end={end}, records={a['records']}")
    if mode == "dual-encoder":
        ckpt = Path(args.checkpoint_path)
        if ckpt.is_dir():
            ckpt /= "checkpoint_best.pt"
        check("checkpoint", ckpt.is_file(), str(ckpt))
        config_path = Path(args.encoder_config_path)
        encoder_config: dict[str, Any] | None = None
        try:
            encoder_config = json.loads(config_path.read_text())
            if not isinstance(encoder_config, dict) or not encoder_config:
                raise ValueError("Encoder config must be a nonempty object matching the checkpoint")
            check("encoder_config", True, str(config_path))
        except (OSError, ValueError) as exc:
            check("encoder_config", False, str(exc))
        if isinstance(encoder_config, dict):
            from agentic_model_selection.paths import resolve_text_model
            text_model = resolve_text_model(encoder_config.get("text_model") or encoder_config.get("text_model_name") or "Qwen/Qwen3.5-0.8B-Base",
                                            config_dir=config_path.parent,
                                            override=getattr(args, "encoder_text_model", None))
            model_check(checks, "text_model", Path(text_model))
        for key in ("qwen_model_path", "critic_model_path"):
            model_check(checks, key, Path(getattr(args, key)))
        if args.critic_backend == "vllm":
            path = Path(args.critic_chatts_repo) / "chatts/vllm/chatts_vllm.py"
            check("chatts_source", path.is_file(), str(path))
        check("encoder_source", importlib.util.find_spec("selection_embed") is not None, "Bundled selection_embed package")
    if args.use_evolving_skillhub or args.use_skill_reranker or args.use_skill_prompt:
        skill = getattr(args, "evolving_skillhub_load_path", None)
        try:
            from agentic_model_selection.evolving_skillhub import EvolvingSkillHub
            if not skill:
                raise ValueError("Skill options require evolving_skillhub_load_path")
            hub = EvolvingSkillHub.load(skill)
            check("skillhub", True, {"path": skill, "skills": len(hub.skills)})
        except (OSError, ValueError, TypeError, KeyError) as exc:
            check("skillhub", False, str(exc))
    if check_gpu:
        try:
            import torch
            check("cuda", torch.cuda.is_available(), "CUDA is required for the GPU configuration")
        except (ImportError, OSError) as exc:
            check("cuda", False, str(exc))
    return {"mode": mode, "ready": all(c["ok"] for c in checks), "checks": checks,
            "verification_boundary": "File/schema/dependency preflight only; does not establish model or checkpoint compatibility"}


def model_check(checks: list[dict[str, Any]], key: str, path: Path) -> None:
    # Explicit local models keep evaluation independent of network availability.
    weights = list(path.glob("*.safetensors")) + list(path.glob("pytorch_model*.bin")) if path.is_dir() else []
    ok = path.is_dir() and (path / "config.json").is_file() and bool(weights)
    checks.append({"name": key, "ok": ok, "detail": str(path) + " (local config.json and model weight files required)"})
    if not ok:
        return
    try:
        info = json.loads((path / "config.json").read_text())
        model_type = info.get("model_type", "")
        version = importlib.metadata.version("transformers")
        major = int(re.match(r"\d+", version).group())
        if "qwen3_5" in model_type and major < 5:
            checks.append({"name": key + ":architecture", "ok": False,
                           "detail": f"{model_type} needs a Transformers release supporting Qwen3.5, installed={version}; validate your vLLM combination separately"})
    except importlib.metadata.PackageNotFoundError:
        pass  # The package check above reports missing transformers.
    except (ValueError, AttributeError) as exc:
        checks.append({"name": key + ":config", "ok": False, "detail": str(exc)})
