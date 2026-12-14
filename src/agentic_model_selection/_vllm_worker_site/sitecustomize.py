"""Auto-imported in vLLM EngineCore / worker subprocesses."""

from __future__ import annotations

try:
  import chatts_vllm_bootstrap

  chatts_vllm_bootstrap.main()
except Exception:
  import traceback

  traceback.print_exc()

