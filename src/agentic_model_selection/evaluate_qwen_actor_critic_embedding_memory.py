"""Evaluate selection-embedding memory + Qwen actor-critic."""

from __future__ import annotations

from .paths import chatts_repo, critic_model_path, encoder_dir

import argparse

from .embedding_memory import SelectionEmbeddingCaseMemory
from .skillhub import load_skillhub
from .qwen_actor_critic_evaluation import (
    add_actor_critic_eval_args,
    print_summary,
    run_qwen_actor_critic_evaluation,
)
from .qwen_evaluation import load_memory_datasets
from .evolving_skillhub import EvolvingSkillHub


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_actor_critic_eval_args(parser)
    parser.add_argument(
        "--encoder_path",
        default=str(encoder_dir()),
        help="Path containing projection.pt and ts_encoder.pt.",
    )
    parser.add_argument(
        "--chatts_repo",
        default=str(chatts_repo()),
        help="ChatTS repo path used only for importing the selection encoder class.",
    )
    parser.add_argument(
        "--base_model_path",
        default=str(critic_model_path()),
        help="Base ChatTS model path.",
    )
    parser.add_argument("--embedding_device", default="cuda")
    parser.add_argument("--embedding_batch_size", type=int, default=8)
    parser.add_argument("--embedding_max_ts_length", type=int, default=None)
    parser.add_argument("--embedding_projection_dim", type=int, default=256)
    parser.add_argument("--embedding_dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument(
        "--selection_skillhub_path",
        default=None,
        help="Optional Selection SkillHub JSON built from historical training memory.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    datasets = load_memory_datasets(args)
    memory = SelectionEmbeddingCaseMemory(
        datasets,
        encoder_path=args.encoder_path,
        chatts_repo=args.chatts_repo,
        base_model_path=args.base_model_path,
        device=args.embedding_device,
        batch_size=args.embedding_batch_size,
        max_ts_length=args.embedding_max_ts_length,
        projection_dim=args.embedding_projection_dim,
        dtype=args.embedding_dtype,
    )

    # Build skillhub: offline evolving or static
    skillhub = None
    if getattr(args, "use_evolving_skillhub", False):
        if args.evolving_skillhub_load_path:
            skillhub = EvolvingSkillHub.load(args.evolving_skillhub_load_path)
        else:
            raise ValueError(
                "--use_evolving_skillhub requires --evolving_skillhub_load_path. "
                "SkillHub must be pre-built offline from training data."
            )
    else:
        skillhub = load_skillhub(args.selection_skillhub_path)

    summary = run_qwen_actor_critic_evaluation(
        args,
        memory=memory,
        memory_backend_name="selection_embedding",
        skillhub=skillhub,
    )
    summary["settings"]["encoder_path"] = args.encoder_path
    summary["settings"]["chatts_repo"] = args.chatts_repo
    summary["settings"]["base_model_path"] = args.base_model_path
    print_summary(summary)


if __name__ == "__main__":
    main()
