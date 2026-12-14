"""Qwen-based actor for TSAD model selection."""

from __future__ import annotations

from .paths import actor_model_path

import json
import os
import re
from collections.abc import Mapping

try:
    import json_repair
except ImportError:  # pragma: no cover - optional dependency
    json_repair = None
from dataclasses import dataclass, field
from typing import Any

from .data import BenchmarkDataset
from .memory import RetrievedCase
from .prompts import build_actor_messages, build_critic_messages
from .vllm_compat import apply_vllm_transformers_compat_patches, temporary_cuda_visible_devices, wait_for_vllm_engine_ready


@dataclass(frozen=True)
class QwenConfig:
    model_path: str = field(default_factory=lambda: str(actor_model_path()))
    device: str = "cuda"
    dtype: str = "bfloat16"
    temperature: float = 0.0
    max_new_tokens: int = 1024
    trust_remote_code: bool = True
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.90
    max_model_len: int | None = None
    cuda_visible_devices: str | None = None

    @classmethod
    def from_env(
        cls,
        *,
        model_path: str | None = None,
        device: str = "cuda",
        dtype: str = "bfloat16",
        temperature: float = 0.0,
        max_new_tokens: int = 1024,
        trust_remote_code: bool = True,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.90,
        max_model_len: int | None = None,
        cuda_visible_devices: str | None = None,
    ) -> "QwenConfig":
        resolved_model_path = model_path or os.environ.get("QWEN_MODEL_PATH")
        return cls(
            model_path=resolved_model_path or str(actor_model_path()),
            device=device,
            dtype=dtype,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            trust_remote_code=trust_remote_code,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            cuda_visible_devices=cuda_visible_devices,
        )


@dataclass(frozen=True)
class ActorSelectionRequest:
    query: BenchmarkDataset
    candidates: list[str]
    cases: list[RetrievedCase]
    top_k: int
    critic_feedback: dict[str, Any] | None = None
    base_rates: Any | None = None
    selection_skills: Any | None = None
    contrastive_cases: dict[str, list[Any]] | None = None


@dataclass(frozen=True)
class CriticReviewRequest:
    query: BenchmarkDataset
    candidates: list[str]
    cases: list[RetrievedCase]
    proposal: dict[str, Any]
    base_rates: Any | None = None


class QwenActor:
    """Local Qwen actor loaded from a HuggingFace/Transformers checkpoint."""

    def __init__(self, config: QwenConfig) -> None:
        self.config = config
        self.tokenizer, self.model = self._load_model()

    def select(
        self,
        query: BenchmarkDataset,
        *,
        candidates: list[str],
        cases: list[RetrievedCase],
        top_k: int,
        critic_feedback: dict[str, Any] | None = None,
        base_rates: Any | None = None,
        selection_skills: Any | None = None,
        contrastive_cases: dict[str, list[Any]] | None = None,
    ) -> dict[str, Any]:
        messages = build_actor_messages(
            query,
            candidates=candidates,
            cases=cases,
            top_k=top_k,
            critic_feedback=critic_feedback,
            base_rates=base_rates,
            selection_skills=selection_skills,
            contrastive_cases=contrastive_cases,
        )
        raw_text = self._chat(messages)
        try:
            parsed = parse_json_object(raw_text)
        except (json.JSONDecodeError, ValueError) as exc:
            return fallback_actor_output(
                raw_text,
                candidates=candidates,
                top_k=top_k,
                error=f"{type(exc).__name__}: {exc}",
            )
        return normalize_actor_output(parsed, candidates=candidates, top_k=top_k, raw_text=raw_text)

    def select_many(self, requests: list[ActorSelectionRequest]) -> list[dict[str, Any]]:
        return [
            self.select(
                request.query,
                candidates=request.candidates,
                cases=request.cases,
                top_k=request.top_k,
                critic_feedback=request.critic_feedback,
                base_rates=request.base_rates,
                selection_skills=request.selection_skills,
                contrastive_cases=request.contrastive_cases,
            )
            for request in requests
        ]

    def critique_many(self, requests: list[CriticReviewRequest]) -> list[dict[str, Any]]:
        outputs = []
        for request in requests:
            messages = build_critic_messages(
                request.query,
                candidates=request.candidates,
                cases=request.cases,
                proposal=request.proposal,
                base_rates=request.base_rates,
                selection_skills=request.selection_skills,
            )
            raw_text = self._chat(messages)
            try:
                parsed = parse_json_object(raw_text)
            except (json.JSONDecodeError, ValueError) as exc:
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

    def _chat(self, messages: list[dict[str, str]]) -> str:
        import torch

        prompt_messages = _with_json_reminder(messages)
        try:
            input_ids = self.tokenizer.apply_chat_template(
                prompt_messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_tensors="pt",
            )
        except TypeError:
            input_ids = self.tokenizer.apply_chat_template(
                prompt_messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            )
        if isinstance(input_ids, Mapping) or hasattr(input_ids, "items"):
            model_inputs = {key: value.to(self.model.device) for key, value in input_ids.items()}
            prompt_length = model_inputs["input_ids"].shape[-1]
        else:
            if hasattr(input_ids, "to"):
                input_ids = input_ids.to(self.model.device)
            model_inputs = {"input_ids": input_ids}
            prompt_length = input_ids.shape[-1]
        do_sample = self.config.temperature > 0.0
        generate_kwargs = {
            "max_new_tokens": self.config.max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            generate_kwargs["temperature"] = self.config.temperature
        with torch.no_grad():
            output_ids = self.model.generate(
                **model_inputs,
                **generate_kwargs,
            )
        generated = output_ids[0, prompt_length:]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()

    def _load_model(self) -> tuple[Any, Any]:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch_dtype = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
            "auto": "auto",
        }.get(self.config.dtype)
        if torch_dtype is None:
            raise ValueError(f"Unsupported dtype: {self.config.dtype}")

        tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_path,
            trust_remote_code=self.config.trust_remote_code,
        )
        model = AutoModelForCausalLM.from_pretrained(
            self.config.model_path,
            dtype=torch_dtype,
            device_map=self.config.device if self.config.device == "auto" else None,
            trust_remote_code=self.config.trust_remote_code,
        )
        if self.config.device != "auto":
            model.to(torch.device(self.config.device))
        model.eval()
        return tokenizer, model


class VLLMQwenActor:
    """Qwen actor backed by vLLM for batched local inference."""

    def __init__(self, config: QwenConfig) -> None:
        self.config = config
        self.llm, self.tokenizer = self._load_model()

    def select(
        self,
        query: BenchmarkDataset,
        *,
        candidates: list[str],
        cases: list[RetrievedCase],
        top_k: int,
    ) -> dict[str, Any]:
        return self.select_many(
            [ActorSelectionRequest(query=query, candidates=candidates, cases=cases, top_k=top_k)]
        )[0]

    def select_many(self, requests: list[ActorSelectionRequest]) -> list[dict[str, Any]]:
        if not requests:
            return []

        prompts = [
            self._format_prompt(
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
        raw_texts = self._generate(prompts)
        outputs = []
        for request, raw_text in zip(requests, raw_texts, strict=True):
            try:
                parsed = parse_json_object(raw_text)
            except (json.JSONDecodeError, ValueError) as exc:
                outputs.append(
                    fallback_actor_output(
                        raw_text,
                        candidates=request.candidates,
                        top_k=request.top_k,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
            else:
                outputs.append(
                    normalize_actor_output(
                        parsed,
                        candidates=request.candidates,
                        top_k=request.top_k,
                        raw_text=raw_text,
                    )
                )
        return outputs

    def critique_many(self, requests: list[CriticReviewRequest]) -> list[dict[str, Any]]:
        if not requests:
            return []

        prompts = [
            self._format_prompt(
                build_critic_messages(
                    request.query,
                    candidates=request.candidates,
                    cases=request.cases,
                    proposal=request.proposal,
                    base_rates=request.base_rates,
                )
            )
            for request in requests
        ]
        raw_texts = self._generate(prompts)
        outputs = []
        for request, raw_text in zip(requests, raw_texts, strict=True):
            try:
                parsed = parse_json_object(raw_text)
            except (json.JSONDecodeError, ValueError) as exc:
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
        prompt_messages = _with_json_reminder(messages)
        try:
            return self.tokenizer.apply_chat_template(
                prompt_messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(
                prompt_messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    def _generate(self, prompts: list[str]) -> list[str]:
        from vllm import SamplingParams

        sampling_params = SamplingParams(
            temperature=self.config.temperature,
            max_tokens=self.config.max_new_tokens,
        )
        outputs = self.llm.generate(prompts, sampling_params)
        return [output.outputs[0].text.strip() for output in outputs]

    def _load_model(self) -> tuple[Any, Any]:
        if (
            self.config.cuda_visible_devices is None
            and self.config.device.startswith("cuda:")
            and "CUDA_VISIBLE_DEVICES" not in os.environ
        ):
            os.environ["CUDA_VISIBLE_DEVICES"] = self.config.device.split(":", 1)[1]

        apply_vllm_transformers_compat_patches()
        from vllm import LLM
        from transformers import AutoTokenizer

        dtype = "auto" if self.config.dtype == "auto" else self.config.dtype
        kwargs: dict[str, Any] = {
            "model": self.config.model_path,
            "trust_remote_code": self.config.trust_remote_code,
            "dtype": dtype,
            "tensor_parallel_size": self.config.tensor_parallel_size,
            "gpu_memory_utilization": self.config.gpu_memory_utilization,
        }
        if self.config.max_model_len is not None:
            kwargs["max_model_len"] = self.config.max_model_len
        with temporary_cuda_visible_devices(self.config.cuda_visible_devices):
            llm = LLM(**kwargs)
            # Ensure engine subprocess is fully initialized and has created its
            # CUDA context on the correct device before we restore the global
            # CUDA_VISIBLE_DEVICES.
            wait_for_vllm_engine_ready(llm)
        tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_path,
            trust_remote_code=self.config.trust_remote_code,
        )
        return llm, tokenizer


class MockQwenActor:
    """Deterministic mock for smoke tests without loading Qwen."""

    def select(
        self,
        query: BenchmarkDataset,
        *,
        candidates: list[str],
        cases: list[RetrievedCase],
        top_k: int,
    ) -> dict[str, Any]:
        del query
        scores: dict[str, float] = {}
        for case in cases:
            for rank, candidate_id in enumerate(case.top_candidates, start=1):
                if candidate_id in candidates:
                    scores[candidate_id] = scores.get(candidate_id, 0.0) + 1.0 / rank
        ordered = sorted(candidates, key=lambda candidate_id: scores.get(candidate_id, 0.0), reverse=True)[:top_k]
        return {
            "action": "final_answer",
            "top_k": [
                {
                    "candidate_id": candidate_id,
                    "rank": rank,
                    "confidence": 0.0,
                    "rationale": "Mock actor ranks candidates by retrieved case top-candidate frequency.",
                }
                for rank, candidate_id in enumerate(ordered, start=1)
            ],
            "uncertainty": 1.0,
            "raw_text": "",
        }

    def select_many(self, requests: list[ActorSelectionRequest]) -> list[dict[str, Any]]:
        return [
            self.select(
                request.query,
                candidates=request.candidates,
                cases=request.cases,
                top_k=request.top_k,
            )
            for request in requests
        ]

    def critique_many(self, requests: list[CriticReviewRequest]) -> list[dict[str, Any]]:
        outputs = []
        for request in requests:
            top_k = request.proposal.get("top_k", [])
            outputs.append(
                {
                    "decision": "stop",
                    "confidence": 0.0,
                    "quality_score": 0.0,
                    "advice": "The proposal is accepted by the mock critic.",
                    "issues": [],
                    "next_action": {"type": "none", "reason": "", "top_m": 0, "candidate_ids": []},
                    "accepted_top_k": [
                        {
                            "candidate_id": item.get("candidate_id"),
                            "rank": index,
                            "confidence": float(item.get("confidence", 0.0) or 0.0),
                        }
                        for index, item in enumerate(top_k, start=1)
                        if isinstance(item, dict)
                    ],
                    "raw_text": "",
                    "parse_error": None,
                }
            )
        return outputs


def parse_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from text with multiple fallback strategies.

    Strategies are attempted in order:
    1. Direct json.loads on the full text.
    2. Extract content from a ```json ... ``` code block and parse it.
    3. Find the first ``{`` and last ``}`` and parse the substring.
    4. Repair-based fallbacks on the brace-extracted substring:
       a. Trailing comma fix: remove commas immediately before ``}`` or ``]``.
       b. Single-quote to double-quote fix: replace single-quoted string
          delimiters with double quotes (heuristic).
       c. Unquoted key fix: add double quotes around bare identifier keys
          that precede ``:``.
       d. Newline-in-string fix: replace literal newlines inside JSON string
          values with ``\\n`` (heuristic).
       e. Truncated JSON fix: append missing closing ``}`` / ``]`` brackets
          when the JSON appears truncated.
       f. Optional ``json_repair`` tokenizer-level repair as a last resort.

    If none of the strategies produce a valid JSON object, the original
    :class:`json.JSONDecodeError` is re-raised.
    """
    original_error: json.JSONDecodeError | None = None

    # Strategy 1: direct parse
    try:
        value = json.loads(text)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError as exc:
        original_error = exc

    # Strategy 2: extract from ```json ... ``` code block
    match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL)
    if match:
        try:
            value = json.loads(match.group(1).strip())
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError as exc:
            if original_error is None:
                original_error = exc

    # Strategy 3: brace extraction
    start = text.find("{")
    if start < 0:
        if original_error is not None:
            raise original_error
        raise ValueError("Actor response must be a JSON object.")

    end = text.rfind("}")
    if end > start:
        candidate = text[start : end + 1]
    else:
        # No closing brace found — use everything from the opening brace.
        # This lets the truncated-JSON repair step try to close it.
        candidate = text[start:]

    try:
        value = json.loads(candidate)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError as exc:
        if original_error is None:
            original_error = exc

    # Strategy 4: repair fallbacks on the brace-extracted candidate
    repaired = _try_json_repairs(candidate)
    if repaired is not None and isinstance(repaired, dict):
        return repaired

    if original_error is not None:
        raise original_error
    raise ValueError("Actor response must be a JSON object.")


def _try_json_repairs(candidate: str) -> Any:
    """Attempt a sequence of heuristic JSON repairs on *candidate*.

    Returns the parsed value on the first successful repair, or ``None`` if
    none of the repairs produce valid JSON.
    """

    def _try_parse(s: str) -> Any:
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            return None

    # 4a. Trailing comma fix
    fixed = re.sub(r",\s*([}\]])", r"\1", candidate)
    if fixed != candidate:
        result = _try_parse(fixed)
        if result is not None:
            return result
        candidate = fixed

    # 4b. Single-quote to double-quote fix (heuristic)
    # Replace single quotes that appear to delimit JSON strings, i.e. those
    # that follow {, comma, :, [, or start-of-string, and precede :, comma,
    # }, ], or end-of-string.  We do this by walking through the string and
    # toggling a "string" state only for single quotes that look like
    # delimiters.
    fixed = _single_quotes_to_double(candidate)
    if fixed != candidate:
        result = _try_parse(fixed)
        if result is not None:
            return result
        candidate = fixed

    # 4c. Unquoted key fix
    # Match bare identifier-like keys that precede a colon and are preceded
    # by {, comma, or start-of-string (ignoring whitespace).
    fixed = re.sub(
        r'([{,]\s*)([A-Za-z_]\w*)\s*:',
        lambda m: f'{m.group(1)}"{m.group(2)}":',
        candidate,
    )
    # Also handle the case where the key is at the very start of the string
    # (after possible whitespace) — candidate starts with { so this is
    # covered by the pattern above, but we also try keys at the start of
    # lines for robustness.
    fixed = re.sub(
        r'(?m)^(\s*)([A-Za-z_]\w*)\s*:',
        lambda m: f'{m.group(1)}"{m.group(2)}":',
        fixed,
    )
    if fixed != candidate:
        result = _try_parse(fixed)
        if result is not None:
            return result
        candidate = fixed

    # 4d. Newline-in-string fix (heuristic)
    # Find double-quoted string-like spans that contain literal newlines and
    # replace the newlines with \n.  This is a best-effort pass.
    fixed = _fix_newlines_in_strings(candidate)
    if fixed != candidate:
        result = _try_parse(fixed)
        if result is not None:
            return result
        candidate = fixed

    # 4e. Truncated JSON fix
    # Count opening vs closing braces/brackets and append missing closers.
    fixed = _close_truncated_json(candidate)
    if fixed != candidate:
        result = _try_parse(fixed)
        if result is not None:
            return result
        candidate = fixed

    # 4f. json_repair tokenizer-level fallback.  This handles malformed
    # string contents (for example unescaped quotes in candidate IDs) better
    # than regex-based heuristics.
    if json_repair is not None:
        try:
            return json_repair.loads(candidate, skip_json_loads=True)
        except Exception:
            return None

    return None


def _single_quotes_to_double(text: str) -> str:
    """Heuristically replace single-quoted JSON string delimiters with double quotes.

    Walks through the string character by character.  Single quotes that
    appear to delimit strings (i.e. they are preceded by JSON structural
    characters like ``{``, ``,``, ``:``, ``[`` or whitespace at the start of
    a value, or they close a string before ``:``, ``,``, ``}``, ``]``) are
    replaced with double quotes.  Single quotes inside already-double-quoted
    strings are left alone.
    """
    result: list[str] = []
    in_double = False
    in_single = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]

        if in_double:
            result.append(ch)
            if ch == "\\" and i + 1 < n:
                result.append(text[i + 1])
                i += 2
                continue
            if ch == '"':
                in_double = False
            i += 1
            continue

        if in_single:
            if ch == "\\" and i + 1 < n:
                result.append(text[i : i + 2])
                i += 2
                continue
            if ch == "'":
                # Check if this looks like a closing quote
                # Look ahead for non-whitespace
                j = i + 1
                while j < n and text[j] in " \t\n\r":
                    j += 1
                if j >= n or text[j] in ":,}]":
                    result.append('"')
                    in_single = False
                    i += 1
                    continue
            result.append(ch)
            i += 1
            continue

        # Not currently inside a string
        if ch == '"':
            in_double = True
            result.append(ch)
            i += 1
            continue

        if ch == "'":
            # Check if this looks like an opening quote
            # Look behind for non-whitespace
            prev = ""
            for k in range(i - 1, -1, -1):
                if text[k] not in " \t\n\r":
                    prev = text[k]
                    break
            if prev in "{,:[":
                result.append('"')
                in_single = True
                i += 1
                continue

        result.append(ch)
        i += 1

    # If we ended inside a "single-quoted" string, close it with double quote
    if in_single:
        result.append('"')

    return "".join(result)


def _fix_newlines_in_strings(text: str) -> str:
    """Heuristically replace literal newlines inside double-quoted strings with \\n.

    Walks through the string and, when inside a double-quoted span, replaces
    raw newline characters with the escape sequence ``\\n``.
    """
    result: list[str] = []
    in_string = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_string:
            if ch == "\\" and i + 1 < n:
                result.append(text[i : i + 2])
                i += 2
                continue
            if ch == '"':
                in_string = False
                result.append(ch)
                i += 1
                continue
            if ch == "\n":
                result.append("\\n")
                i += 1
                continue
            if ch == "\r":
                # Convert \r\n or standalone \r inside strings
                if i + 1 < n and text[i + 1] == "\n":
                    result.append("\\n")
                    i += 2
                    continue
                result.append("\\n")
                i += 1
                continue
            result.append(ch)
            i += 1
            continue

        if ch == '"':
            in_string = True
            result.append(ch)
            i += 1
            continue

        result.append(ch)
        i += 1

    return "".join(result)


def _close_truncated_json(text: str) -> str:
    """Append missing closing braces/brackets to truncated JSON.

    Counts opening and closing ``{`` / ``[`` characters (ignoring those
    inside double-quoted strings) and appends the necessary closing
    characters in reverse order so that all opened structures are closed.
    """
    stack: list[str] = []
    in_string = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_string:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue

        if ch == '"':
            in_string = True
            i += 1
            continue

        if ch == "{":
            stack.append("}")
        elif ch == "[":
            stack.append("]")
        elif ch == "}" and stack and stack[-1] == "}":
            stack.pop()
        elif ch == "]" and stack and stack[-1] == "]":
            stack.pop()

        i += 1

    if not stack:
        return text

    # Append closers in reverse order
    return text + "".join(reversed(stack))


def normalize_actor_output(
    output: dict[str, Any],
    *,
    candidates: list[str],
    top_k: int,
    raw_text: str,
) -> dict[str, Any]:
    valid = set(candidates)
    seen: set[str] = set()
    normalized_top_k = []
    for item in output.get("top_k", []):
        if not isinstance(item, dict):
            continue
        candidate_id = item.get("candidate_id")
        if candidate_id not in valid or candidate_id in seen:
            continue
        seen.add(candidate_id)
        normalized_top_k.append(
            {
                "candidate_id": candidate_id,
                "rank": len(normalized_top_k) + 1,
                "confidence": float(item.get("confidence", 0.0) or 0.0),
                "rationale": str(item.get("rationale", "")),
            }
        )
        if len(normalized_top_k) >= top_k:
            break

    for candidate_id in candidates:
        if len(normalized_top_k) >= top_k:
            break
        if candidate_id in seen:
            continue
        normalized_top_k.append(
            {
                "candidate_id": candidate_id,
                "rank": len(normalized_top_k) + 1,
                "confidence": 0.0,
                "rationale": "Filled by evaluator because actor returned fewer valid candidates.",
            }
        )

    return {
        "action": output.get("action", "select"),
        "top_k": normalized_top_k,
        "uncertainty": float(output.get("uncertainty", 1.0) or 0.0),
        "evidence_used": output.get("evidence_used", {}),
        "requested_action": output.get("requested_action", {}),
        "raw_text": raw_text,
        "parse_error": None,
    }


def repair_critic_json(
    output: dict[str, Any],
    *,
    candidates: list[str] | None = None,
) -> dict[str, Any]:
    """Lightweight early repair pass for parsed critic JSON output.

    Ensures that the expected top-level fields exist and have the correct
    types so that downstream normalization code never crashes on missing or
    malformed fields.  This function may mutate *output* in place and
    returns the same dict.

    Repairs performed:
    - ``decision``: defaults to ``"continue"`` if missing or not a string in
      ``{"stop", "continue", "revise", "abort"}``.
    - ``accepted_top_k``: defaults to ``[]`` if missing or not a list.
    - ``confidence`` / ``quality_score``: coerced to float, default ``0.0``.
    - ``advice``: coerced to string, default ``""``.
    - ``issues``: defaults to ``[]`` if missing or not a list.
    - ``next_action``: defaults to ``{}`` if missing or not a dict.
    - ``good_candidates``: list of critic-endorsed candidates, defaults ``[]``.
    - ``bad_candidates``: list of critic-rejected candidates with reasons, defaults ``[]``.
    - ``retrieval_direction``: dict with retrieval guidance details, defaults ``{}``.
    - ``uncertainty_estimate``: dict with per-candidate uncertainty, defaults ``{}``.
    """
    # decision
    valid_decisions = {"stop", "continue", "revise", "abort"}
    decision = output.get("decision")
    if not isinstance(decision, str) or decision not in valid_decisions:
        output["decision"] = "continue"

    # accepted_top_k
    if not isinstance(output.get("accepted_top_k"), list):
        output["accepted_top_k"] = []

    # confidence
    try:
        output["confidence"] = float(output.get("confidence", 0.0) or 0.0)
    except (TypeError, ValueError):
        output["confidence"] = 0.0

    # quality_score
    try:
        output["quality_score"] = float(output.get("quality_score", 0.0) or 0.0)
    except (TypeError, ValueError):
        output["quality_score"] = 0.0

    # advice
    advice = output.get("advice")
    if not isinstance(advice, str):
        output["advice"] = str(advice) if advice is not None else ""

    # issues
    if not isinstance(output.get("issues"), list):
        output["issues"] = []

    # next_action
    if not isinstance(output.get("next_action"), dict):
        output["next_action"] = {}

    # retrieval_guidance
    if not isinstance(output.get("retrieval_guidance"), dict):
        output["retrieval_guidance"] = _default_retrieval_guidance()

    # good_candidates (structured positive feedback)
    if not isinstance(output.get("good_candidates"), list):
        output["good_candidates"] = []

    # bad_candidates (structured negative feedback with reasons)
    if not isinstance(output.get("bad_candidates"), list):
        output["bad_candidates"] = []

    # retrieval_direction (structured retrieval guidance)
    if not isinstance(output.get("retrieval_direction"), dict):
        output["retrieval_direction"] = {}

    # uncertainty_estimate (structured uncertainty per-candidate)
    if not isinstance(output.get("uncertainty_estimate"), dict):
        output["uncertainty_estimate"] = {}

    return output


def _default_retrieval_guidance() -> dict[str, Any]:
    return {
        "should_retrieve_more": False,
        "target_families": [],
        "target_anomaly_type": "",
        "retrieval_priority": "similarity",
        "num_more_cases": 0,
        "reason": "",
    }


def _normalize_retrieval_guidance(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return _default_retrieval_guidance()

    guidance = _default_retrieval_guidance()
    guidance["should_retrieve_more"] = bool(value.get("should_retrieve_more", False))

    target_families = value.get("target_families", [])
    if isinstance(target_families, list):
        guidance["target_families"] = [str(family) for family in target_families if isinstance(family, (str, int, float))]

    anomaly_type = value.get("target_anomaly_type", "")
    guidance["target_anomaly_type"] = str(anomaly_type) if anomaly_type is not None else ""

    priority = str(value.get("retrieval_priority", "similarity") or "similarity")
    if priority not in {"similarity", "diversity", "family_biased", "contrastive"}:
        priority = "similarity"
    guidance["retrieval_priority"] = priority

    try:
        num_more_cases = int(value.get("num_more_cases", 0) or 0)
    except (TypeError, ValueError):
        num_more_cases = 0
    guidance["num_more_cases"] = max(num_more_cases, 0)

    reason = value.get("reason", "")
    guidance["reason"] = str(reason) if reason is not None else ""
    return guidance


def _normalize_replacements(value: Any, *, valid: set[str]) -> list[dict[str, str]]:
    """Normalize the replacements field from critic output.

    Each replacement has ``remove``, ``add``, and optionally ``reason``.
    Only keep entries where both remove and add are valid candidate_ids.
    """
    if not isinstance(value, list):
        return []
    result = []
    seen: set[tuple[str, str]] = set()
    for item in value:
        if not isinstance(item, dict):
            continue
        remove = item.get("remove", "")
        add = item.get("add", "")
        reason = str(item.get("reason", ""))
        if not isinstance(remove, str) or not isinstance(add, str):
            continue
        if remove not in valid or add not in valid:
            continue
        if remove == add:
            continue
        key = (remove, add)
        if key in seen:
            continue
        seen.add(key)
        result.append({"remove": remove, "add": add, "reason": reason})
    return result


def _normalize_family_list(value: Any) -> list[str]:
    """Normalize a list of family names (missing_families / overrepresented_families)."""
    if not isinstance(value, list):
        return []
    result = []
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, str):
            continue
        family = item.strip()
        if not family or family in seen:
            continue
        seen.add(family)
        result.append(family)
    return result


def _normalize_candidate_list(
    value: Any,
    *,
    valid: set[str],
    include_reason: bool = False,
) -> list[dict[str, Any]]:
    """Normalize a list of candidate entries (good_candidates / bad_candidates).

    Each entry may be a string (candidate_id) or a dict with at least
    ``candidate_id``.  When ``include_reason`` is True, also keep a
    ``reason`` field if present.
    """
    if not isinstance(value, list):
        return []
    result = []
    seen: set[str] = set()
    for item in value:
        if isinstance(item, str):
            cid = item
            reason = ""
        elif isinstance(item, dict):
            cid = item.get("candidate_id", "")
            reason = str(item.get("reason", ""))
        else:
            continue
        if not isinstance(cid, str) or cid not in valid or cid in seen:
            continue
        seen.add(cid)
        entry = {"candidate_id": cid}
        if include_reason:
            entry["reason"] = reason
        result.append(entry)
    return result


def _normalize_retrieval_direction(value: Any) -> dict[str, Any]:
    """Normalize the structured retrieval_direction field.

    This is a richer version of retrieval_guidance that includes more details
    about WHY a certain retrieval direction is recommended.
    """
    if not isinstance(value, dict):
        return {
            "direction": "similarity",
            "reason": "",
            "underrepresented_families": [],
            "evidence_gap": "",
            "confidence": 0.0,
        }
    return {
        "direction": str(value.get("direction", "similarity") or "similarity"),
        "reason": str(value.get("reason", "") or ""),
        "underrepresented_families": [
            str(f) for f in value.get("underrepresented_families", []) if isinstance(f, (str, int, float))
        ],
        "evidence_gap": str(value.get("evidence_gap", "") or ""),
        "confidence": float(value.get("confidence", 0.0) or 0.0),
    }


def _normalize_uncertainty_estimate(value: Any, *, valid: set[str]) -> dict[str, Any]:
    """Normalize per-candidate uncertainty estimates.

    Returns a dict mapping candidate_id to uncertainty float (0-1), plus
    an overall uncertainty level.
    """
    result: dict[str, Any] = {
        "overall": 0.5,
        "per_candidate": {},
    }
    if not isinstance(value, dict):
        return result

    try:
        result["overall"] = float(value.get("overall", 0.5) or 0.5)
    except (TypeError, ValueError):
        result["overall"] = 0.5

    per_cand = value.get("per_candidate", {})
    if isinstance(per_cand, dict):
        for cid, unc in per_cand.items():
            if cid in valid:
                try:
                    result["per_candidate"][cid] = float(unc or 0.5)
                except (TypeError, ValueError):
                    pass

    return result


def normalize_critic_output(
    output: dict[str, Any],
    *,
    candidates: list[str],
    raw_text: str,
) -> dict[str, Any]:
    # Lightweight early repair pass so downstream code can assume well-formed
    # top-level structure even when the raw JSON is missing fields.
    output = repair_critic_json(output, candidates=candidates)

    valid_decisions = {"stop", "continue", "revise", "abort"}
    decision = str(output.get("decision", "continue"))
    if decision not in valid_decisions:
        decision = "continue"

    valid = set(candidates)
    accepted_top_k = []
    seen: set[str] = set()
    for item in output.get("accepted_top_k", []):
        if not isinstance(item, dict):
            continue
        candidate_id = item.get("candidate_id")
        if candidate_id not in valid or candidate_id in seen:
            continue
        seen.add(candidate_id)
        accepted_top_k.append(
            {
                "candidate_id": candidate_id,
                "rank": len(accepted_top_k) + 1,
                "confidence": float(item.get("confidence", 0.0) or 0.0),
            }
        )

    next_action = output.get("next_action", {})
    if not isinstance(next_action, dict):
        next_action = {}

    retrieval_guidance = _normalize_retrieval_guidance(output.get("retrieval_guidance"))

    # Structured replacement suggestions
    replacements = _normalize_replacements(output.get("replacements", []), valid=valid)

    # Missing / overrepresented family feedback
    missing_families = _normalize_family_list(output.get("missing_families", []))
    overrepresented_families = _normalize_family_list(output.get("overrepresented_families", []))

    # Good/bad candidates (structured feedback)
    good_candidates = _normalize_candidate_list(output.get("good_candidates", []), valid=valid)
    bad_candidates = _normalize_candidate_list(output.get("bad_candidates", []), valid=valid, include_reason=True)

    # Retrieval direction (structured retrieval guidance)
    retrieval_direction = _normalize_retrieval_direction(output.get("retrieval_direction", {}))

    # Uncertainty estimate
    uncertainty_estimate = _normalize_uncertainty_estimate(output.get("uncertainty_estimate", {}), valid=valid)

    return {
        "decision": decision,
        "confidence": float(output.get("confidence", 0.0) or 0.0),
        "quality_score": float(output.get("quality_score", 0.0) or 0.0),
        "advice": str(output.get("advice") or output.get("critique") or output.get("suggestion") or ""),
        "issues": [str(issue) for issue in output.get("issues", []) if isinstance(issue, (str, int, float))],
        "next_action": next_action,
        "retrieval_guidance": retrieval_guidance,
        "replacements": replacements,
        "missing_families": missing_families,
        "overrepresented_families": overrepresented_families,
        "accepted_top_k": accepted_top_k,
        "good_candidates": good_candidates,
        "bad_candidates": bad_candidates,
        "retrieval_direction": retrieval_direction,
        "uncertainty_estimate": uncertainty_estimate,
        "raw_text": raw_text,
        "parse_error": None,
    }


def fallback_critic_output(
    raw_text: str,
    *,
    error: str,
    candidates: list[str] | None = None,
    top_k: int | None = None,
) -> dict[str, Any]:
    recovered = _recover_candidates_from_text(raw_text, candidates=candidates or [], top_k=top_k or 0)
    return {
        "decision": "continue",
        "confidence": 0.0,
        "quality_score": 0.0,
        "advice": "Return valid JSON and revise the ranking using the provided query, cases, candidate evidence, and candidate list.",
        "issues": ["Critic returned malformed JSON."],
        "next_action": {
            "type": "revise_ranking",
            "reason": "Malformed critic output; keep actor proposal for evaluation fallback.",
            "top_m": 0,
            "candidate_ids": [],
        },
        "retrieval_guidance": _default_retrieval_guidance(),
        "replacements": [],
        "missing_families": [],
        "overrepresented_families": [],
        "accepted_top_k": [
            {
                "candidate_id": candidate_id,
                "rank": rank,
                "confidence": 0.0,
            }
            for rank, candidate_id in enumerate(recovered, start=1)
        ],
        "good_candidates": [],
        "bad_candidates": [],
        "retrieval_direction": _normalize_retrieval_direction({}),
        "uncertainty_estimate": {"overall": 1.0, "per_candidate": {}},
        "raw_text": raw_text,
        "parse_error": error,
    }


def fallback_actor_output(
    raw_text: str,
    *,
    candidates: list[str],
    top_k: int,
    error: str,
) -> dict[str, Any]:
    """Recover a valid actor output when the LLM emits malformed JSON."""

    recovered = _recover_candidates_from_text(raw_text, candidates=candidates, top_k=top_k)
    seen = set(recovered)
    for candidate_id in candidates:
        if len(recovered) >= top_k:
            break
        if candidate_id in seen:
            continue
        recovered.append(candidate_id)
        seen.add(candidate_id)

    return {
        "action": "parse_error_fallback",
        "top_k": [
            {
                "candidate_id": candidate_id,
                "rank": rank,
                "confidence": 0.0,
                "rationale": "Recovered by evaluator because actor returned malformed JSON.",
            }
            for rank, candidate_id in enumerate(recovered[:top_k], start=1)
        ],
        "uncertainty": 1.0,
        "evidence_used": {},
        "requested_action": {},
        "raw_text": raw_text,
        "parse_error": error,
    }


def _recover_candidates_from_text(raw_text: str, *, candidates: list[str], top_k: int) -> list[str]:
    positions = []
    for candidate_id in candidates:
        candidate_variants = {
            candidate_id,
            json.dumps(candidate_id, ensure_ascii=False)[1:-1],
        }
        matching_positions = [raw_text.find(variant) for variant in candidate_variants if raw_text.find(variant) >= 0]
        if matching_positions:
            positions.append((min(matching_positions), candidate_id))
    positions.sort(key=lambda item: item[0])

    recovered = []
    seen = set()
    for _, candidate_id in positions:
        if candidate_id in seen:
            continue
        recovered.append(candidate_id)
        seen.add(candidate_id)
        if len(recovered) >= top_k:
            break
    return recovered


def _with_json_reminder(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    if not messages:
        return messages
    copied = [dict(message) for message in messages]
    copied[-1]["content"] = (
        copied[-1]["content"]
        + "\n\nReminder: output exactly one valid JSON object. Do not wrap it in markdown."
    )
    return copied
