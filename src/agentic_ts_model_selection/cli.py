"""Small, dependency-light CLI for setup, demonstration and real evaluation."""
from __future__ import annotations

import argparse
import datetime as dt
from importlib import resources
import json
import os
from pathlib import Path
import subprocess
import sys

from . import __version__
from .config import build_arguments, load_config
from .doctor import preflight


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Portable MARS model-selection project")
    p.add_argument("--version", action="version", version=__version__)
    commands = p.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init", help="Create demo inputs and editable real-model config in a project directory")
    init.add_argument("--directory", type=Path, default=Path.cwd())
    demo = commands.add_parser("demo", help="Run the original actor-critic loop with synthetic data and mock LLMs; no GPU/downloads")
    demo.add_argument("--output", type=Path, default=Path("outputs/demo"))
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--limit", type=int, default=4)
    for name in ("doctor", "evaluate"):
        cmd = commands.add_parser(name, help="Read-only asset checks" if name == "doctor" else "Run an explicitly configured evaluation")
        cmd.add_argument("--config", type=Path, required=True)
        cmd.add_argument("--check-gpu", action="store_true", help="Probe CUDA availability without loading models")
        if name == "evaluate":
            cmd.add_argument("--dry-run", action="store_true", help="Print command and preflight; do not launch inference")
    return p


def copy_resource(name: str, target: Path) -> None:
    if target.exists():
        raise FileExistsError(f"Will not overwrite {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    content = resources.files("agentic_ts_model_selection").joinpath("examples", name).read_bytes()
    target.write_bytes(content)


def initialize(directory: Path) -> None:
    directory = directory.expanduser().resolve()
    targets = {"demo_queries.jsonl": directory / "examples/demo_queries.jsonl",
               "demo_memory.jsonl": directory / "examples/demo_memory.jsonl",
               "demo.json": directory / "configs/demo.json",
               "dual_encoder.json": directory / "configs/dual_encoder.json"}
    existing = [str(path) for path in targets.values() if path.exists()]
    if existing:
        raise FileExistsError(f"Initialization would overwrite existing files: {existing}")
    for name, path in targets.items():
        copy_resource(name, path)
    for relative in ("assets/data", "assets/models", "assets/ChatTS", "assets/encoders/selection_embedding_ckpt/dual_gate_loss_lambda_0.7"):
        (directory / relative).mkdir(parents=True, exist_ok=True)
    print(f"Initialized {directory}\nRun: mars-ts evaluate --config {directory / 'configs/demo.json'}")


def execute(config_path: Path, *, dry_run: bool = False, check_gpu: bool = False) -> int:
    config_path = config_path.expanduser().resolve()
    config = load_config(config_path)
    module, argv, args = build_arguments(config)
    report = preflight(config["mode"], args, check_gpu=check_gpu)
    command = [sys.executable, "-m", module, *argv]
    report["command"] = command
    if dry_run or not report["ready"]:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report["ready"] else 2
    output = Path(args.output_dir).resolve()
    # No accidental overwrite of a previous run; use a new run directory.
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    if any(output == Path(getattr(args, key)).resolve() for key in ("benchmark", "memory_benchmark")):
        raise ValueError("Output must not replace input data")
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"package_version": __version__, "mode": config["mode"],
                "mock_inference": config["mode"] == "mock",
                "config": config, "preflight": report,
                "started_at": dt.datetime.now(dt.timezone.utc).isoformat(), "status": "running"}
    marker = output / "portable_run_manifest.json"
    marker.write_text(json.dumps(manifest, indent=2) + "\n")
    environment = dict(os.environ)
    if config["mode"] == "dual-encoder":
        environment["HF_HUB_OFFLINE"] = "1"
        environment["TRANSFORMERS_OFFLINE"] = "1"
    # Preserve importability both from a checkout and from an installed wheel,
    # even when launching from another directory.
    source_root = str(Path(__file__).resolve().parents[1])
    environment["PYTHONPATH"] = source_root + (os.pathsep + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else "")
    try:
        completed = subprocess.run(command, env=environment, cwd=config_path.parent, check=False)
        manifest["return_code"] = completed.returncode
        manifest["status"] = "completed" if completed.returncode == 0 else "failed"
        return completed.returncode
    except BaseException as exc:
        manifest["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        manifest["finished_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
        marker.write_text(json.dumps(manifest, indent=2) + "\n")


def demo(output: Path, seed: int, limit: int) -> int:
    if not 1 <= limit <= 4:
        raise ValueError("Demo limit must be between 1 and 4")
    output = output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new demo output directory: {output}")
    output.mkdir(parents=True)
    for name in ("demo_queries.jsonl", "demo_memory.jsonl"):
        copy_resource(name, output / "inputs" / name)
    config = {"schema_version": 1, "mode": "mock", "description": "SYNTHETIC DEMO, not historical MARS results",
              "arguments": {"benchmark": "inputs/demo_queries.jsonl", "memory_benchmark": "inputs/demo_memory.jsonl",
                            "output_dir": "evaluation", "seed": seed, "limit": limit, "top_k": 5, "top_m": 20,
                            "actor_critic_max_rounds": 3, "mock_actor": True, "eval_batch_size": 2,
                            "use_evolving_skillhub": False, "use_skill_reranker": False,
                            "use_skill_prompt": False, "use_contrastive_cases": False}}
    path = output / "demo_config.json"
    path.write_text(json.dumps(config, indent=2) + "\n")
    print("Synthetic demo: random retrieval + deterministic mock Actor/Reviewer. No real model accuracy claim.", flush=True)
    return execute(path)


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command == "init":
            initialize(args.directory)
            return 0
        if args.command == "demo":
            return demo(args.output, args.seed, args.limit)
        if args.command == "doctor":
            config = load_config(args.config)
            _, _, parsed = build_arguments(config)
            report = preflight(config["mode"], parsed, check_gpu=args.check_gpu)
            print(json.dumps(report, indent=2, ensure_ascii=False))
            return 0 if report["ready"] else 2
        return execute(args.config, dry_run=args.dry_run, check_gpu=args.check_gpu)
    except (OSError, ValueError, ImportError) as exc:
        print(f"mars-ts: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("mars-ts: interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
