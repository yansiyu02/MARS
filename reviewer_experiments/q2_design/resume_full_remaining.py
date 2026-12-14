#!/usr/bin/env python3
"""Resume the remaining Q2 full-MARS queue after the 4B evaluation."""

from __future__ import annotations
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import require_execution_opt_in

import argparse
import datetime
import json
import threading
import time
from pathlib import Path

from run_full_remaining import CONDITIONS, GPU_PAIRS, SHARDS, run_shard
from run_full_selected import merge_condition


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def process_alive(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text().split()[2]
    except (FileNotFoundError, ProcessLookupError):
        return False
    return state != "Z"


def main() -> None:
    require_execution_opt_in()
    parser = argparse.ArgumentParser()
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--wait-pid", type=int)
    args = parser.parse_args()
    if args.wait_pid is not None:
        while process_alive(args.wait_pid):
            time.sleep(30)

    manifest_path = args.output_root / "queue_manifest.json"
    state = json.loads(manifest_path.read_text())
    state["status"] = "running"
    state["resumed_at"] = datetime.datetime.now().astimezone().isoformat()

    for condition in CONDITIONS:
        condition_dir = args.output_root / condition
        summary_path = condition_dir / "summary_merged.json"
        if summary_path.exists():
            state["selection"][condition]["status"] = "complete"
            continue
        completed_ranges = {
            (
                json.loads(
                    (path.parent / "launch_manifest.json").read_text()
                )["parsed_args"]["start"],
                json.loads(
                    (path.parent / "launch_manifest.json").read_text()
                )["parsed_args"]["limit"],
            )
            for path in condition_dir.glob("shard*/records.jsonl")
        }
        covered_indices = {
            index
            for start, limit in completed_ranges
            for index in range(start, start + limit)
        }
        if covered_indices == set(range(1452)):
            merge_condition(condition_dir)
            state["selection"][condition]["status"] = "complete"
            state["selection"][condition]["finished_at"] = (
                datetime.datetime.now().astimezone().isoformat()
            )
            write_json(manifest_path, state)
            continue

        run_dir = Path(state["selection"][condition]["run_dir"])
        state["selection"][condition]["status"] = "running"
        state["selection"][condition]["started_at"] = (
            datetime.datetime.now().astimezone().isoformat()
        )
        state["selection"][condition].pop("errors", None)
        write_json(manifest_path, state)
        errors: list[str] = []
        threads = []
        for shard_id, (gpu_pair, (start, limit)) in enumerate(
            zip(GPU_PAIRS, SHARDS, strict=True)
        ):
            if (start, limit) in completed_ranges:
                continue
            output_dir = condition_dir / f"shard{shard_id}"
            if output_dir.exists():
                output_dir = condition_dir / (
                    f"shard{shard_id}_retry_"
                    f"{time.strftime('%Y%m%dT%H%M%S')}"
                )
            thread = threading.Thread(
                target=run_shard,
                args=(
                    gpu_pair,
                    run_dir,
                    output_dir,
                    start,
                    limit,
                    errors,
                ),
                name=f"{condition}-{gpu_pair}",
            )
            threads.append(thread)
            thread.start()
            time.sleep(15)
        for thread in threads:
            thread.join()
        if errors:
            state["status"] = "failed"
            state["selection"][condition]["status"] = "failed"
            state["selection"][condition]["errors"] = errors
            write_json(manifest_path, state)
            raise SystemExit(errors)
        merge_condition(condition_dir)
        state["selection"][condition]["status"] = "complete"
        state["selection"][condition]["finished_at"] = (
            datetime.datetime.now().astimezone().isoformat()
        )
        write_json(manifest_path, state)

    state["status"] = "complete"
    state["finished_at"] = datetime.datetime.now().astimezone().isoformat()
    write_json(manifest_path, state)


if __name__ == "__main__":
    main()
