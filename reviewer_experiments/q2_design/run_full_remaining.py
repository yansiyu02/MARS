#!/usr/bin/env python3
"""Run the six remaining Q2 configurations sequentially with four GPU shards."""

from __future__ import annotations
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import PROJECT_ROOT, require_execution_opt_in

import argparse
import datetime
import json
import os
import subprocess
import threading
import time
from pathlib import Path

from run_full_selected import command, merge_condition


ROOT = Path(str(PROJECT_ROOT))
GPU_PAIRS = ("0,1", "2,3", "4,5", "6,7")
SHARDS = ((0, 368), (368, 360), (728, 360), (1088, 364))
CONDITIONS = (
    "length_2048",
    "periods_1",
    "periods_5",
    "dims_64_64_proj128",
    "dims_256_256_proj512",
    "selection_similarity_equal_weights",
)


def write_manifest(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def run_shard(
    gpu_pair: str,
    run_dir: Path,
    output_dir: Path,
    start: int,
    limit: int,
    errors: list[str],
) -> None:
    environment = dict(os.environ)
    environment["MARS_CUDA_VISIBLE_DEVICES"] = gpu_pair
    environment["VLLM_HOST_IP"] = "127.0.0.1"
    environment["NCCL_SOCKET_IFNAME"] = "lo"
    environment["GLOO_SOCKET_IFNAME"] = "lo"
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with (output_dir.parent / f"{output_dir.name}.log").open("w") as log:
        process = subprocess.run(
            command(run_dir, output_dir, start, limit),
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    if process.returncode:
        errors.append(f"{output_dir}: return code {process.returncode}")


def main() -> None:
    require_execution_opt_in()
    parser = argparse.ArgumentParser()
    parser.add_argument("matrix_root", type=Path)
    parser.add_argument(
        "--tag", default=time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    )
    args = parser.parse_args()
    screen = json.loads((args.matrix_root / "screen_1452_summary.json").read_text())
    selected = {
        condition: Path(screen["groups"][condition]["representative_run_dir"])
        for condition in CONDITIONS
    }
    output_root = (
        ROOT / "reviewer_experiments/q2_design" / f"full_mars_remaining_{args.tag}"
    )
    output_root.mkdir(parents=True, exist_ok=False)
    queue_manifest = output_root / "queue_manifest.json"
    state = {
        "schema_version": 1,
        "started_at": datetime.datetime.now().astimezone().isoformat(),
        "status": "running",
        "protocol": {
            "conditions": list(CONDITIONS),
            "gpu_pairs": list(GPU_PAIRS),
            "shards": [
                {"start": start, "limit": limit} for start, limit in SHARDS
            ],
            "condition_scheduling": "sequential",
            "shard_scheduling": "four-way parallel",
        },
        "selection": {
            condition: {
                "seed": screen["groups"][condition]["representative_seed"],
                "run_dir": str(run_dir),
                "status": "pending",
            }
            for condition, run_dir in selected.items()
        },
    }
    write_manifest(queue_manifest, state)

    results = {}
    for condition, run_dir in selected.items():
        state["selection"][condition]["status"] = "running"
        state["selection"][condition]["started_at"] = (
            datetime.datetime.now().astimezone().isoformat()
        )
        write_manifest(queue_manifest, state)
        errors: list[str] = []
        threads = []
        for shard_id, (gpu_pair, (start, limit)) in enumerate(
            zip(GPU_PAIRS, SHARDS, strict=True)
        ):
            thread = threading.Thread(
                target=run_shard,
                args=(
                    gpu_pair,
                    run_dir,
                    output_root / condition / f"shard{shard_id}",
                    start,
                    limit,
                    errors,
                ),
                name=f"{condition}-{gpu_pair}",
            )
            threads.append(thread)
            thread.start()
        for thread in threads:
            thread.join()
        if errors:
            state["status"] = "failed"
            state["selection"][condition]["status"] = "failed"
            state["selection"][condition]["errors"] = errors
            write_manifest(queue_manifest, state)
            raise SystemExit(errors)
        results[condition] = merge_condition(output_root / condition)
        state["selection"][condition]["status"] = "complete"
        state["selection"][condition]["finished_at"] = (
            datetime.datetime.now().astimezone().isoformat()
        )
        write_manifest(queue_manifest, state)

    state["status"] = "complete"
    state["finished_at"] = datetime.datetime.now().astimezone().isoformat()
    write_manifest(queue_manifest, state)
    (output_root / "comparison.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "selection": state["selection"],
                "results": results,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )
    print(output_root)


if __name__ == "__main__":
    main()
