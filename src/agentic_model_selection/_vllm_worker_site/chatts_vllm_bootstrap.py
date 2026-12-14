"""Self-contained ChatTS registration for vLLM worker subprocesses."""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path
from typing import Any

_BOOTSTRAP_FLAG = "_agentic_chatts_vllm_bootstrapped"
_PLUGIN_HOOK_FLAG = "_agentic_chatts_plugin_hook_installed"


def main() -> None:
  install_vllm_plugin_hook()
  repo = os.environ.get("AGENTIC_CHATTS_REPO")
  if repo:
    bootstrap_chatts_vllm(repo)


def install_vllm_plugin_hook() -> None:
  try:
    import vllm.plugins as vllm_plugins
  except ImportError:
    return

  if getattr(vllm_plugins, _PLUGIN_HOOK_FLAG, False):
    return

  original = vllm_plugins.load_general_plugins

  def load_general_plugins_with_chatts() -> None:
    original()
    repo = os.environ.get("AGENTIC_CHATTS_REPO")
    if repo:
      bootstrap_chatts_vllm(repo)

  vllm_plugins.load_general_plugins = load_general_plugins_with_chatts
  setattr(vllm_plugins, _PLUGIN_HOOK_FLAG, True)


def bootstrap_chatts_vllm(chatts_repo: str | Path) -> None:
  resolved_repo = Path(chatts_repo).resolve()
  repo_key = str(resolved_repo)
  if getattr(bootstrap_chatts_vllm, _BOOTSTRAP_FLAG, None) == repo_key:
    return

  if str(resolved_repo) not in sys.path:
    sys.path.insert(0, str(resolved_repo))

  _patch_vllm_multimodal_utils_for_chatts()
  import chatts.vllm.chatts_vllm  # noqa: F401

  from chatts.vllm import chatts_vllm

  _patch_chatts_vllm_processor_api(chatts_vllm)
  _patch_chatts_vllm_model_api(chatts_vllm)
  setattr(bootstrap_chatts_vllm, _BOOTSTRAP_FLAG, repo_key)


def _patch_vllm_multimodal_utils_for_chatts() -> None:
  try:
    import vllm.model_executor.models.utils as model_utils
  except ImportError:
    return

  if not hasattr(model_utils, "merge_multimodal_embeddings") and hasattr(
    model_utils, "_merge_multimodal_embeddings"
  ):
    setattr(
      model_utils,
      "merge_multimodal_embeddings",
      getattr(model_utils, "_merge_multimodal_embeddings"),
    )

  try:
    import vllm.utils as vllm_utils
    import vllm.utils.collection_utils as collection_utils

    if not hasattr(vllm_utils, "is_list_of") and hasattr(collection_utils, "is_list_of"):
      setattr(vllm_utils, "is_list_of", collection_utils.is_list_of)
  except ImportError:
    pass

  try:
    import vllm.multimodal.inputs as mm_inputs
    import vllm.multimodal.parse as mm_parse
    import vllm.multimodal.processing as mm_processing
  except ImportError:
    return

  aliases = {
    "MultiModalDataDict": (mm_inputs, mm_parse),
    "MultiModalFieldConfig": (mm_inputs,),
    "MultiModalDataItems": (mm_parse,),
  }
  for name, modules in aliases.items():
    if hasattr(mm_processing, name):
      continue
    for module in modules:
      if hasattr(module, name):
        setattr(mm_processing, name, getattr(module, name))
        break

  if "vllm.multimodal.profiling" not in sys.modules and hasattr(
    mm_processing, "BaseDummyInputsBuilder"
  ):
    profiling_module = types.ModuleType("vllm.multimodal.profiling")
    setattr(
      profiling_module,
      "BaseDummyInputsBuilder",
      getattr(mm_processing, "BaseDummyInputsBuilder"),
    )
    sys.modules["vllm.multimodal.profiling"] = profiling_module


def _patch_chatts_vllm_processor_api(chatts_vllm: Any) -> None:
  if getattr(chatts_vllm, "_agentic_chatts_vllm_patch_applied", False):
    return

  processor_cls = chatts_vllm.Qwen2TSMultiModalProcessor
  processing_info_cls = chatts_vllm.Qwen2TSProcessingInfo
  data_parser_cls = chatts_vllm.Qwen2TSDataParser
  _patch_chatts_vllm_data_parser(data_parser_cls)

  if hasattr(processor_cls, "_get_data_parser"):
    def get_data_parser(self: Any) -> Any:
      return data_parser_cls(expected_hidden_size=self._get_expected_hidden_size())

    processing_info_cls.get_data_parser = get_data_parser
    delattr(processor_cls, "_get_data_parser")

  dummy_builder_cls = chatts_vllm.Qwen2TSDummyInputsBuilder
  original_get_dummy_mm_data = dummy_builder_cls.get_dummy_mm_data

  def get_dummy_mm_data(
    self: Any,
    seq_len: int,
    mm_counts: dict[str, int],
    mm_options: dict[str, Any] | None = None,
  ) -> Any:
    if mm_options is None:
      return original_get_dummy_mm_data(self, seq_len, mm_counts)
    try:
      return original_get_dummy_mm_data(self, seq_len, mm_counts, mm_options)
    except TypeError:
      return original_get_dummy_mm_data(self, seq_len, mm_counts)

  dummy_builder_cls.get_dummy_mm_data = get_dummy_mm_data
  chatts_vllm._agentic_chatts_vllm_patch_applied = True


def _patch_chatts_vllm_model_api(chatts_vllm: Any) -> None:
  """Ensure vLLM v1 profiling can parse dummy/real ChatTS timeseries inputs."""

  parse_fn = getattr(chatts_vllm, "parse_and_validate_ts_input", None)
  if parse_fn is None:
    return

  for model_name in ("Qwen2TSForCausalLM", "Qwen3TSForCausalLM"):
    model_cls = getattr(chatts_vllm, model_name, None)
    if model_cls is None:
      continue

    if getattr(model_cls, "_agentic_embed_multimodal_patch_applied", False):
      continue

    def _parse_and_validate_ts_input(self: Any, **kwargs: Any) -> Any:
      timeseries = kwargs.pop("timeseries", None)
      param = next(self.parameters())
      return parse_fn(timeseries, device=param.device, dtype=param.dtype)

    def embed_multimodal(self: Any, **kwargs: Any) -> Any:
      embeddings = self.get_multimodal_embeddings(**kwargs)
      if embeddings is None:
        return []
      return embeddings

    model_cls._parse_and_validate_ts_input = _parse_and_validate_ts_input
    if not hasattr(model_cls, "embed_multimodal"):
      model_cls.embed_multimodal = embed_multimodal
    model_cls._agentic_embed_multimodal_patch_applied = True


def _patch_chatts_vllm_data_parser(data_parser_cls: type[Any]) -> None:
  if getattr(data_parser_cls, "_agentic_data_parser_patch_applied", False):
    return

  if not hasattr(data_parser_cls, "_is_empty"):
    def _is_empty(self: Any, data: Any) -> bool:
      if data is None:
        return True
      if hasattr(data, "__len__"):
        return len(data) == 0
      return False

    data_parser_cls._is_empty = _is_empty

  if not hasattr(data_parser_cls, "_is_embeddings"):
    def _is_embeddings(self: Any, data: Any) -> bool:
      return data_parser_cls.is_embeddings(data)

    data_parser_cls._is_embeddings = _is_embeddings

  data_parser_cls._agentic_data_parser_patch_applied = True
