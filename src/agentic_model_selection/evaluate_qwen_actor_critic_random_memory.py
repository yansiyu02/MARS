"""Evaluate random-memory + Qwen actor-critic."""

from __future__ import annotations

import argparse

from .memory import RandomCaseMemory
from .qwen_actor_critic_evaluation import (
    add_actor_critic_eval_args,
    print_summary,
    run_qwen_actor_critic_evaluation,
)
from .qwen_evaluation import load_memory_datasets


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_actor_critic_eval_args(parser)
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def main() -> None:
    args = parse_args()
    datasets = load_memory_datasets(args)
    memory = RandomCaseMemory(datasets, seed=args.seed)
    summary = run_qwen_actor_critic_evaluation(args, memory=memory, memory_backend_name="random")
    print_summary(summary)


if __name__ == "__main__":
    main()
