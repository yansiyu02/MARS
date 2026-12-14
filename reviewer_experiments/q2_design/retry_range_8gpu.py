#!/usr/bin/env python3
"""Retry one missing query range on all eight GPUs, then resume the queue."""

from __future__ import annotations
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import PROJECT_ROOT, require_execution_opt_in

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

from run_full_remaining import GPU_PAIRS, run_shard
from run_full_selected import merge_condition


ROOT = Path(str(PROJECT_ROOT))
RESUME = ROOT / "reviewer_experiments/q2_design/resume_full_remaining.py"


def split_range(start: int, limit: int) -> list[tuple[int, int]]:
    full_batches, remainder = divmod(limit, 8)
    batches_per_shard, extra_batches = divmod(full_batches, len(GPU_PAIRS))
    limits = [
        (batches_per_shard + (shard_id < extra_batches)) * 8
        for shard_id in range(len(GPU_PAIRS))
    ]
    limits[-1] += remainder
    shards = []
    cursor = start
    for shard_limit in limits:
        shards.append((cursor, shard_limit))
        cursor += shard_limit
    return shards


def main() -> None:
    require_execution_opt_in()
    parser = argparse.ArgumentParser()
    parser.add_argument("output_root", type=Path)
    parser.add_argument("condition")
    parser.add_argument("start", type=int)
    parser.add_argument("limit", type=int)
    args = parser.parse_args()

    state = json.loads((args.output_root / "queue_manifest.json").read_text())
    run_dir = Path(state["selection"][args.condition]["run_dir"])
    condition_dir = args.output_root / args.condition
    errors: list[str] = []
    threads = []
    stamp = time.strftime("%Y%m%dT%H%M%S")
    shards = split_range(args.start, args.limit)
    for shard_id, (gpu_pair, (start, limit)) in enumerate(
        zip(GPU_PAIRS, shards, strict=True)
    ):
        thread = threading.Thread(
            target=run_shard,
            args=(
                gpu_pair,
                run_dir,
                condition_dir / f"shard_range_retry{shard_id}_{stamp}",
                start,
                limit,
                errors,
            ),
            name=f"{args.condition}-range-retry-{gpu_pair}",
        )
        threads.append(thread)
        thread.start()
        time.sleep(15)
    for thread in threads:
        thread.join()
    if errors:
        raise SystemExit(errors)

    merge_condition(condition_dir)
    subprocess.run(
        [sys.executable, str(RESUME), str(args.output_root)],
        check=True,
    )


if __name__ == "__main__":
    main()
