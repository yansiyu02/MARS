"""Evaluate dual-gate encoder memory + Qwen actor-critic.

Uses the dual-encoder (temporal + text + gate fusion) from
selection_embedding_experiments instead of the ChatTS encoder.
"""

from __future__ import annotations

from .paths import dual_encoder_checkpoint

import argparse

from .embedding_memory import DualEncoderCaseMemory
from .skillhub import load_skillhub
from .qwen_actor_critic_evaluation import (
    add_actor_critic_eval_args,
    print_summary,
    run_qwen_actor_critic_evaluation,
)
from .qwen_evaluation import load_memory_datasets
from .evolving_skillhub import EvolvingSkillHub


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_actor_critic_eval_args(parser)
    parser.add_argument(
        "--checkpoint_path",
        default=str(dual_encoder_checkpoint()),
        help="Path to checkpoint_best.pt (or directory containing it).",
    )
    parser.add_argument(
        "--experiments_repo",
        default=None,
        help="Optional fallback repository if selection_embed is not installed.",
    )
    parser.add_argument(
        "--encoder_config_path",
        default=None,
        help="Optional path to config.json for the encoder experiment.",
    )
    parser.add_argument(
        "--encoder_text_model", default=None,
        help="Override the encoder config text model with a local path or Hub ID.",
    )
    parser.add_argument("--embedding_device", default="cuda")
    parser.add_argument("--embedding_batch_size", type=int, default=8)
    parser.add_argument("--embedding_projection_dim", type=int, default=256)
    parser.add_argument("--embedding_dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument(
        "--selection_skillhub_path",
        default=None,
        help="Optional Selection SkillHub JSON built from historical training memory.",
    )
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def main() -> None:
    args = parse_args()
    datasets = load_memory_datasets(args)
    memory = DualEncoderCaseMemory(
        datasets,
        checkpoint_path=args.checkpoint_path,
        experiments_repo=args.experiments_repo,
        config_path=args.encoder_config_path,
        text_model_name=args.encoder_text_model,
        device=args.embedding_device,
        batch_size=args.embedding_batch_size,
        projection_dim=args.embedding_projection_dim,
        dtype=args.embedding_dtype,
    )

    # Build skillhub: evolving (frozen, pre-trained only) or static
    skillhub = None
    if getattr(args, "use_evolving_skillhub", False):
        if not args.evolving_skillhub_load_path:
            raise ValueError(
                "When --use_evolving_skillhub is enabled, "
                "--evolving_skillhub_load_path is required. "
                "The skillhub must be pre-built offline from training data using "
                "scripts/build_offline_skillhub.py. "
                "Online skillhub learning during evaluation is prohibited to "
                "prevent data leakage from evaluation benchmarks."
            )
        print(f"Loading offline evolving skillhub from {args.evolving_skillhub_load_path}")
        skillhub = EvolvingSkillHub.load(args.evolving_skillhub_load_path)
    else:
        skillhub = load_skillhub(args.selection_skillhub_path)

    summary = run_qwen_actor_critic_evaluation(
        args,
        memory=memory,
        memory_backend_name="dual_gate_encoder",
        skillhub=skillhub,
    )
    summary["settings"]["checkpoint_path"] = args.checkpoint_path
    summary["settings"]["experiments_repo"] = args.experiments_repo
    summary["settings"]["encoder_text_model"] = args.encoder_text_model
    print_summary(summary)


if __name__ == "__main__":
    main()
