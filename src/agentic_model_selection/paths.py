"""Portable locations for optional local datasets, repositories and model assets.

Explicit command-line paths take precedence over these defaults. Environment
variables are read when helpers are called; no directories are created and no
models are downloaded. In a source checkout the default root is the project
containing ``src/agentic_model_selection``. Installed deployments can set
``MARS_PROJECT_ROOT`` (otherwise the current working directory is used).
"""

from __future__ import annotations

import os
from pathlib import Path


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else default


def project_root() -> Path:
    """Return MARS_PROJECT_ROOT, the source project, or the working directory."""
    value = os.environ.get("MARS_PROJECT_ROOT")
    if value:
        return Path(value).expanduser()
    package_dir = Path(__file__).resolve().parent
    if package_dir.parent.name == "src":
        return package_dir.parent.parent
    return Path.cwd()


def data_dir() -> Path:
    return _env_path("MARS_DATA_DIR", project_root() / "assets" / "data")


def model_dir() -> Path:
    return _env_path("MARS_MODEL_DIR", project_root() / "assets" / "models")


def chatts_repo() -> Path:
    return _env_path("MARS_CHATTS_REPO", project_root() / "assets" / "ChatTS")


def encoder_dir() -> Path:
    return _env_path(
        "MARS_ENCODER_DIR", project_root() / "assets" / "encoders" / "selection_embedding_ckpt"
    )


def actor_model_path() -> Path:
    """Keep the historical QWEN_MODEL_PATH override for actor deployments."""
    return _env_path("QWEN_MODEL_PATH", model_dir() / "Qwen3.5-9B")


def critic_model_path() -> Path:
    return model_dir() / "ChatTS-8B"


def dual_encoder_checkpoint() -> Path:
    return encoder_dir() / "dual_gate_loss_lambda_0.7" / "checkpoint_best.pt"


def resolve_text_model(
    configured: str,
    *,
    config_dir: str | Path | None = None,
    override: str | None = None,
) -> str:
    """Resolve CLI > MARS_TEXT_MODEL_PATH > encoder config, preserving Hub IDs.

    Relative local paths in the config are anchored to its directory when they
    exist there or explicitly start with ./ or ../. CLI/env paths instead use
    the working directory, as other explicit runtime paths do.
    """
    explicit = override or os.environ.get("MARS_TEXT_MODEL_PATH")
    value = explicit or configured
    expanded = Path(value).expanduser()
    if expanded.is_absolute():
        return str(expanded)
    base = Path.cwd() if explicit or config_dir is None else Path(config_dir)
    candidate = base / expanded
    if candidate.exists() or value.startswith(("./", "../")):
        return str(candidate.resolve())
    return value
