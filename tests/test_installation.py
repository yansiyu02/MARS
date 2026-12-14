from pathlib import Path
import subprocess
import sys


def test_builtin_encoder_is_discoverable():
    import importlib.util
    spec = importlib.util.find_spec("selection_embed")
    assert spec is not None


def test_worker_bootstrap_is_included():
    import agentic_model_selection
    root = Path(agentic_model_selection.__file__).parent
    assert (root / "_vllm_worker_site/chatts_vllm_bootstrap.py").is_file()
    assert (root / "_vllm_worker_site/sitecustomize.py").is_file()


def test_help_entrypoints_without_loading_models():
    modules = ["agentic_ts_model_selection", "agentic_model_selection.run", "agentic_model_selection.evaluate",
               "agentic_model_selection.evaluate_dual_encoder_actor_critic",
               "agentic_model_selection.evaluate_qwen_actor_critic_random_memory",
               "agentic_model_selection.evaluate_qwen_actor_critic_embedding_memory"]
    for module in modules:
        result = subprocess.run([sys.executable, "-m", module, "--help"], capture_output=True, text=True)
        assert result.returncode == 0, (module, result.stderr)
        assert "usage:" in result.stdout
