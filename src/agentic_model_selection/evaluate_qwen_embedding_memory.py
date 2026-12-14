"""Evaluate selection-embedding memory + Qwen actor + no critic."""

from __future__ import annotations

from .paths import chatts_repo, encoder_dir

import argparse

from .embedding_memory import SelectionEmbeddingCaseMemory
from .qwen_evaluation import (
    add_common_qwen_eval_args,
    load_memory_datasets,
    print_summary,
    run_qwen_actor_evaluation,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_qwen_eval_args(parser)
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
        default=None,
        help=(
            "Base ChatTS model path. Defaults to --encoder_path. If --encoder_path only "
            "contains trainable weights, pass the original ChatTS model checkpoint here."
        ),
    )
    parser.add_argument("--embedding_device", default="cuda")
    parser.add_argument("--embedding_batch_size", type=int, default=8)
    parser.add_argument("--embedding_max_ts_length", type=int, default=None)
    parser.add_argument("--embedding_projection_dim", type=int, default=256)
    parser.add_argument("--embedding_dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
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
    summary = run_qwen_actor_evaluation(args, memory=memory, memory_backend_name="selection_embedding")
    summary["settings"]["encoder_path"] = args.encoder_path
    summary["settings"]["chatts_repo"] = args.chatts_repo
    summary["settings"]["base_model_path"] = args.base_model_path or args.encoder_path
    print_summary(summary)


if __name__ == "__main__":
    main()
