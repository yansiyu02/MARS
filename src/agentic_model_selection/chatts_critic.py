"""ChatTS-based critic for actor-critic model selection."""

from __future__ import annotations

from .paths import chatts_repo, critic_model_path

import os
import sys
from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np

from .qwen_actor import CriticReviewRequest, fallback_critic_output, normalize_critic_output, parse_json_object
from .prompts import build_chatts_critic_messages
from .vllm_compat import apply_vllm_transformers_compat_patches, temporary_cuda_visible_devices


@dataclass(frozen=True)
class ChatTSCriticConfig:
    model_path: str = field(default_factory=lambda: str(critic_model_path()))
    device: str = "cuda"
    dtype: str = "bfloat16"
    max_new_tokens: int = 2048
    trust_remote_code: bool = True
    chatts_repo: str = field(default_factory=lambda: str(chatts_repo()))
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.90
    max_model_len: int = 8192
    limit_timeseries_per_prompt: int = 50  # safety cap; critic uses 1 ts/prompt
    cuda_visible_devices: str | None = None


def resolve_critic_vllm_max_model_len(max_model_len: int, max_new_tokens: int) -> int:
    """Validate vLLM context length covers both prompt and generation budget."""

    if max_model_len <= max_new_tokens:
        raise ValueError(
            f"critic_vllm_max_model_len ({max_model_len}) must be greater than "
            f"critic_max_new_tokens ({max_new_tokens})."
        )
    return max_model_len


class ChatTSCritic:
    """Critic model using ChatTS with `<ts><ts/>` time-series inputs."""

    def __init__(self, config: ChatTSCriticConfig) -> None:
        self.config = config
        self.tokenizer, self.processor, self.model = self._load_model()

    def critique_many(self, requests: list[CriticReviewRequest]) -> list[dict[str, Any]]:
        if not requests:
            return []

        prompts = [
            self._format_prompt(
                build_chatts_critic_messages(
                    request.query,
                    candidates=request.candidates,
                    cases=request.cases,
                    proposal=request.proposal,
                    base_rates=request.base_rates,
                )
            )
            for request in requests
        ]
        timeseries = [_normalize_timeseries(request.query.time_series) for request in requests]
        raw_texts = self._generate(prompts, timeseries)

        outputs = []
        for request, raw_text in zip(requests, raw_texts, strict=True):
            try:
                parsed = parse_json_object(raw_text)
            except (ValueError, Exception) as exc:
                outputs.append(
                    fallback_critic_output(
                        raw_text,
                        candidates=request.candidates,
                        top_k=len(request.proposal.get("top_k", [])) or 5,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
            else:
                outputs.append(normalize_critic_output(parsed, candidates=request.candidates, raw_text=raw_text))
        return outputs

    def _format_prompt(self, messages: list[dict[str, str]]) -> str:
        return (
            f"<|im_start|>system\n{messages[0]['content']}<|im_end|>\n"
            f"<|im_start|>user\n{messages[1]['content']}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

    def _generate(self, prompts: list[str], timeseries: list[np.ndarray]) -> list[str]:
        import torch

        inputs = self.processor(
            text=prompts,
            timeseries=timeseries,
            padding=True,
            return_tensors="pt",
        )
        target_dtype = _first_parameter_dtype(self.model)
        moved_inputs = {}
        for key, value in inputs.items():
            if torch.is_tensor(value) and torch.is_floating_point(value):
                moved_inputs[key] = value.to(device=self.model.device, dtype=target_dtype)
            elif hasattr(value, "to"):
                moved_inputs[key] = value.to(self.model.device)
            else:
                moved_inputs[key] = value

        prompt_len = moved_inputs["input_ids"].shape[1]
        with torch.no_grad():
            output_ids = self.model.generate(
                **moved_inputs,
                max_new_tokens=self.config.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        return self.tokenizer.batch_decode(output_ids[:, prompt_len:], skip_special_tokens=True)

    def _load_model(self) -> tuple[Any, Any, Any]:
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

        torch_dtype = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
            "auto": "auto",
        }.get(self.config.dtype)
        if torch_dtype is None:
            raise ValueError(f"Unsupported ChatTS critic dtype: {self.config.dtype}")

        tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_path,
            trust_remote_code=self.config.trust_remote_code,
        )
        processor = AutoProcessor.from_pretrained(
            self.config.model_path,
            trust_remote_code=self.config.trust_remote_code,
            tokenizer=tokenizer,
        )
        model = AutoModelForCausalLM.from_pretrained(
            self.config.model_path,
            dtype=torch_dtype,
            trust_remote_code=self.config.trust_remote_code,
        )
        model.to(torch.device(self.config.device))
        model.eval()
        return tokenizer, processor, model


class VLLMChatTSCritic:
    """ChatTS critic using vLLM multimodal timeseries inputs."""

    def __init__(self, config: ChatTSCriticConfig) -> None:
        self.config = config
        self.llm, self.tokenizer = self._load_model()

    def critique_many(self, requests: list[CriticReviewRequest]) -> list[dict[str, Any]]:
        if not requests:
            return []

        inputs = []
        for request in requests:
            prompt = self._format_prompt(
                build_chatts_critic_messages(
                    request.query,
                    candidates=request.candidates,
                    cases=request.cases,
                    proposal=request.proposal,
                    base_rates=request.base_rates,
                )
            )
            inputs.append(
                {
                    "prompt": prompt,
                    "multi_modal_data": {
                        "timeseries": [_normalize_timeseries(request.query.time_series)],
                    },
                }
            )
        raw_texts = self._generate(inputs)

        outputs = []
        for request, raw_text in zip(requests, raw_texts, strict=True):
            try:
                parsed = parse_json_object(raw_text)
            except (ValueError, Exception) as exc:
                outputs.append(
                    fallback_critic_output(
                        raw_text,
                        candidates=request.candidates,
                        top_k=len(request.proposal.get("top_k", [])) or 5,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
            else:
                outputs.append(normalize_critic_output(parsed, candidates=request.candidates, raw_text=raw_text))
        return outputs

    def _format_prompt(self, messages: list[dict[str, str]]) -> str:
        return (
            f"<|im_start|>system\n{messages[0]['content']}<|im_end|>\n"
            f"<|im_start|>user\n{messages[1]['content']}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

    def _generate(self, inputs: list[dict[str, Any]]) -> list[str]:
        from vllm import SamplingParams

        # Greedy decoding: keep SamplingParams compatible across vLLM versions.
        # Some versions do not expose best_of, so avoid optional parameters that
        # are not needed for deterministic single-output generation.
        outputs = self.llm.generate(
            inputs,
            sampling_params=SamplingParams(
                temperature=0.0,
                max_tokens=self.config.max_new_tokens,
                n=1,
            ),
        )
        return [output.outputs[0].text.strip() for output in outputs]

    def _load_model(self) -> tuple[Any, Any]:
        if (
            self.config.cuda_visible_devices is None
            and self.config.device.startswith("cuda:")
            and "CUDA_VISIBLE_DEVICES" not in os.environ
        ):
            os.environ["CUDA_VISIBLE_DEVICES"] = self.config.device.split(":", 1)[1]
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

        register_chatts_vllm(self.config.chatts_repo)
        apply_vllm_transformers_compat_patches()

        from transformers import AutoTokenizer
        from vllm import LLM

        dtype = "auto" if self.config.dtype == "auto" else self.config.dtype
        max_model_len = resolve_critic_vllm_max_model_len(
            self.config.max_model_len,
            self.config.max_new_tokens,
        )
        with temporary_cuda_visible_devices(self.config.cuda_visible_devices):
            llm = LLM(
                model=self.config.model_path,
                trust_remote_code=self.config.trust_remote_code,
                dtype=dtype,
                max_model_len=max_model_len,
                tensor_parallel_size=self.config.tensor_parallel_size,
                gpu_memory_utilization=self.config.gpu_memory_utilization,
                # Note: critic sends 1 timeseries per prompt; config value
                # (default 50) acts as a generous safety upper bound.
                limit_mm_per_prompt={"timeseries": self.config.limit_timeseries_per_prompt},
            )
        tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_path,
            trust_remote_code=self.config.trust_remote_code,
        )
        return llm, tokenizer


def _vllm_worker_site_dir() -> Path:
    return Path(__file__).resolve().parent / "_vllm_worker_site"


def _import_chatts_vllm_bootstrap() -> Any:
    site_dir = str(_vllm_worker_site_dir())
    if site_dir not in sys.path:
        sys.path.insert(0, site_dir)
    import chatts_vllm_bootstrap

    return chatts_vllm_bootstrap


def _configure_chatts_vllm_workers(chatts_repo: str | Path) -> None:
    """Ensure spawned vLLM EngineCore processes register ChatTS before model init."""

    resolved_repo = Path(chatts_repo).resolve()
    site_dir = _vllm_worker_site_dir()
    sitecustomize = site_dir / "sitecustomize.py"
    if not sitecustomize.exists():
        raise FileNotFoundError(
            "Missing vLLM worker bootstrap file "
            f"{sitecustomize}. Sync agentic_model_selection/_vllm_worker_site/ "
            "to the runtime machine."
        )

    os.environ["AGENTIC_CHATTS_REPO"] = str(resolved_repo)

    path_entries = [str(site_dir)]
    existing = os.environ.get("PYTHONPATH", "")
    prefix = os.pathsep.join(path_entries)
    if existing:
        os.environ["PYTHONPATH"] = f"{prefix}{os.pathsep}{existing}"
    else:
        os.environ["PYTHONPATH"] = prefix

    bootstrap = _import_chatts_vllm_bootstrap()
    bootstrap.install_vllm_plugin_hook()


def register_chatts_vllm(chatts_repo: str | Path) -> Path:
    """Add ChatTS repo to import path and register its vLLM extension."""

    resolved_repo = Path(chatts_repo).resolve()
    if not (resolved_repo / "chatts" / "vllm" / "chatts_vllm.py").exists():
        resolved_repo = resolve_chatts_repo(chatts_repo)

    _configure_chatts_vllm_workers(resolved_repo)
    bootstrap = _import_chatts_vllm_bootstrap()
    try:
        bootstrap.bootstrap_chatts_vllm(resolved_repo)
    except ImportError as exc:
        raise ImportError(
            "Failed to import ChatTS vLLM registration module. This can mean "
            "either --critic_chatts_repo is wrong or ChatTS' vLLM patch is not "
            "compatible with the installed vLLM version. "
            f"Resolved repo: {resolved_repo}. Original error: {exc}"
        ) from exc
    return resolved_repo


def resolve_chatts_repo(chatts_repo: str | Path) -> Path:
    """Resolve common ChatTS repo path variants across workspaces."""

    raw = Path(chatts_repo).expanduser()
    candidates = [raw]
    if not raw.exists():
        parts = raw.parts
        if "code" in parts:
            index = len(parts) - 1 - parts[::-1].index("code")
            candidates.append(Path(*parts[: index + 1], "code", *parts[index + 1 :]))
        candidates.append(Path.cwd() / raw.name)
        candidates.append(Path.cwd().parent / raw.name)

    for candidate in candidates:
        registration_file = candidate / "chatts" / "vllm" / "chatts_vllm.py"
        if registration_file.exists():
            return candidate.resolve()

    checked = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(
        "Could not find ChatTS vLLM registration file "
        "`chatts/vllm/chatts_vllm.py`. Checked: "
        f"{checked}"
    )


def _normalize_timeseries(time_series: Any) -> list[float] | list[list[float]]:
    """Normalize benchmark time series for ChatTS processors and vLLM mm inputs.

    vLLM's multimodal serializer recursively walks nested lists; a bare
    ``np.ndarray`` is iterated element-wise into ``numpy.float32`` scalars that
    cannot be re-encoded. Always return nested Python lists instead.

    Optimisation: when the input is already a Python list of numeric scalars
    (or a list of such lists), we avoid the full numpy round-trip and coerce
    values directly to built-in Python ``float``.  The explicit coercion keeps
    vLLM's multimodal serializer away from numpy scalar types such as
    ``np.float32``, which are not always msgpack-serializable.
    """

    # --- fast path: already a Python list -----------------------------------
    if isinstance(time_series, list):
        # Empty list: nothing to normalise
        if not time_series:
            return time_series

        first = time_series[0]

        # 1-D list of numeric scalars: avoid numpy but still coerce every item
        # to a Python float for vLLM serialization safety.
        if isinstance(first, Real):
            try:
                return [float(x) for x in time_series]
            except (TypeError, ValueError):
                pass

        # 2-D list of lists: recursively normalise each row.
        elif isinstance(first, list):
            return [_normalize_timeseries(row) for row in time_series]

        # Fall through to numpy path for anything else (mixed types, etc.)

    # --- generic slow path via numpy ----------------------------------------
    arr = np.asarray(time_series, dtype=np.float32)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    return arr.tolist()


def _first_parameter_dtype(module: Any) -> Any:
    for parameter in module.parameters():
        return parameter.dtype
    raise ValueError("Cannot infer dtype from module with no parameters.")