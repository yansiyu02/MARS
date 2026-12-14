"""Compatibility patches for vLLM + transformers version mismatches."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any


def apply_vllm_transformers_compat_patches() -> None:
    """Apply runtime patches needed before loading vLLM models."""
    _patch_transformers_special_tokens_for_vllm()
    _patch_transformers_rope_validation_for_vllm()


def get_physical_gpu_indices() -> list[int]:
    """Resolve physical GPU indices from CUDA_VISIBLE_DEVICES.

    When CUDA_VISIBLE_DEVICES is set, ``cuda:0`` in PyTorch maps to the
    first *listed* physical GPU, not physical GPU 0.  This function returns
    the list of physical GPU indices that correspond to the currently
    visible devices, in order.

    If CUDA_VISIBLE_DEVICES is not set, returns ``[0, 1, ..., N-1]`` where
    ``N`` is the number of physically available GPUs (queried via torch).
    """

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        # CUDA_VISIBLE_DEVICES uses physical GPU indices, comma-separated.
        # MIG devices and UUIDs are not handled here.
        result: list[int] = []
        for part in visible.split(","):
            part = part.strip()
            if not part:
                continue
            try:
                result.append(int(part))
            except ValueError:
                # Could be a UUID / MIG identifier; fall back to torch.
                break
        else:
            return result

    # Fallback: query actual device count from torch.
    try:
        import torch

        return list(range(torch.cuda.device_count()))
    except ImportError:
        return [0]


def map_local_gpu_index_to_physical(local_index: int) -> int:
    """Convert a local CUDA device index to a physical GPU index.

    When CUDA_VISIBLE_DEVICES="2,3", local ``cuda:0`` is physical GPU 2
    and local ``cuda:1`` is physical GPU 3.
    """

    physical_gpus = get_physical_gpu_indices()
    if local_index < 0 or local_index >= len(physical_gpus):
        raise IndexError(
            f"Local GPU index {local_index} is out of range for "
            f"{len(physical_gpus)} visible GPU(s) "
            f"(physical: {physical_gpus})."
        )
    return physical_gpus[local_index]


@contextmanager
def temporary_cuda_visible_devices(cuda_visible_devices: str | None) -> Iterator[None]:
    """Temporarily constrain GPUs while vLLM spawns its engine process.

    vLLM single-GPU LLM instances choose local cuda:0 from CUDA_VISIBLE_DEVICES.
    When two LLM instances live in one Python process, exposing "0,2" makes both
    default to physical GPU 0. Setting the env only during each LLM construction
    lets each engine subprocess inherit a single physical GPU.

    ``cuda_visible_devices`` must contain **physical** GPU indices, not local
    indices within an already-filtered CUDA_VISIBLE_DEVICES set.
    """

    if cuda_visible_devices is None:
        yield
        return

    previous = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = previous


def wait_for_vllm_engine_ready(llm: Any) -> None:
    """Ensure the vLLM engine subprocess is fully initialized and responsive.

    The V1 engine uses a spawned subprocess that reads CUDA_VISIBLE_DEVICES
    at process-start time, but model loading and CUDA context creation happen
    asynchronously.  To be safe we perform a lightweight round-trip RPC to
    the engine while CUDA_VISIBLE_DEVICES is still pinned in the parent.

    Uses ``get_supported_tasks`` which is a cheap utility RPC already
    called by the LLM constructor; re-calling it forces a fresh round-trip
    and confirms the engine is alive and answering requests.
    """

    try:
        # Cheap round-trip to engine process to confirm it is up and has
        # already created its CUDA context on the correct device.
        _ = llm.llm_engine.get_supported_tasks()
    except Exception:
        # If the engine doesn't support this RPC (unlikely on v0.17), fall
        # back to checking a basic attribute that requires the engine to
        # be initialized.
        _ = llm.llm_engine.model_config


def _patch_transformers_special_tokens_for_vllm() -> None:
    """vLLM expects this tokenizer property, but some custom backends omit it."""
    from transformers.tokenization_utils_base import PreTrainedTokenizerBase

    def all_special_tokens_extended(self: Any) -> list[Any]:
        return list(getattr(self, "all_special_tokens", []))

    if not hasattr(PreTrainedTokenizerBase, "all_special_tokens_extended"):
        setattr(PreTrainedTokenizerBase, "all_special_tokens_extended", property(all_special_tokens_extended))


def _patch_transformers_rope_validation_for_vllm() -> None:
    """vLLM 0.17 passes ignore_keys_at_rope_validation as list; transformers 5.x expects set."""
    try:
        from transformers.modeling_rope_utils import RotaryEmbeddingConfigMixin
    except ImportError:
        return

    if getattr(RotaryEmbeddingConfigMixin, "_agentic_rope_patch_applied", False):
        return

    if not hasattr(RotaryEmbeddingConfigMixin, "convert_rope_params_to_dict"):
        return

    original = RotaryEmbeddingConfigMixin.convert_rope_params_to_dict

    def patched_convert_rope_params_to_dict(self: Any, **kwargs: Any) -> dict[str, Any]:
        keys = kwargs.get("ignore_keys_at_rope_validation")
        if isinstance(keys, list):
            kwargs = dict(kwargs)
            kwargs["ignore_keys_at_rope_validation"] = set(keys)
        existing = getattr(self, "ignore_keys_at_rope_validation", None)
        if isinstance(existing, list):
            self.ignore_keys_at_rope_validation = set(existing)
        return original(self, **kwargs)

    RotaryEmbeddingConfigMixin.convert_rope_params_to_dict = patched_convert_rope_params_to_dict
    RotaryEmbeddingConfigMixin._agentic_rope_patch_applied = True
