#!/usr/bin/env python3
"""Retry the missing periods_1 range on all eight GPUs, then resume the queue."""

from __future__ import annotations
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import PROJECT_ROOT, require_execution_opt_in

import subprocess
import sys
import threading
import time
from pathlib import Path

from run_full_remaining import GPU_PAIRS, run_shard
from run_full_selected import merge_condition


ROOT = Path(str(PROJECT_ROOT))
OUTPUT_ROOT = (
    ROOT
    / "reviewer_experiments/q2_design/"
    "full_mars_remaining_20261030T1404Z"
)
RUN_DIR = (
    ROOT
    / "reviewer_experiments/q2_design/runs/"
    "multiseed_fixedsplit_20261029T1434_fixedsplit/periods_1/seed_42"
)
SHARDS = ((1088, 96), (1184, 88), (1272, 88), (1360, 92))


def main() -> None:
    require_execution_opt_in()
    condition_dir = OUTPUT_ROOT / "periods_1"
    errors: list[str] = []
    threads = []
    stamp = time.strftime("%Y%m%dT%H%M%S")
    for shard_id, (gpu_pair, (start, limit)) in enumerate(
        zip(GPU_PAIRS, SHARDS, strict=True)
    ):
        thread = threading.Thread(
            target=run_shard,
            args=(
                gpu_pair,
                RUN_DIR,
                condition_dir / f"shard3_split{shard_id}_{stamp}",
                start,
                limit,
                errors,
            ),
            name=f"periods-1-retry-{gpu_pair}",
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
        [
            sys.executable,
            str(
                ROOT
                / "reviewer_experiments/q2_design/resume_full_remaining.py"
            ),
            str(OUTPUT_ROOT),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
