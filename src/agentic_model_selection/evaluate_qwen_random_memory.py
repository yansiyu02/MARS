"""Evaluate random-memory + Qwen actor + no critic."""

from __future__ import annotations

import argparse

from .memory import RandomCaseMemory
from .qwen_evaluation import (
    add_common_qwen_eval_args,
    load_memory_datasets,
    print_summary,
    run_qwen_actor_evaluation,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_qwen_eval_args(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    datasets = load_memory_datasets(args)
    memory = RandomCaseMemory(datasets, seed=args.seed)
    summary = run_qwen_actor_evaluation(args, memory=memory, memory_backend_name="random")
    print_summary(summary)


if __name__ == "__main__":
    main()
