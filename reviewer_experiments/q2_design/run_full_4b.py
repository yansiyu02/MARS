#!/usr/bin/env python3
"""Run the full 1452-query MARS evaluation for the Qwen3.5-4B encoder."""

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
from pathlib import Path

from run_full_selected import merge_condition, run_job


GPU_PAIRS = ("2,3", "4,5", "6,7")
SHARDS = ((0, 488), (488, 480), (968, 484))


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def main() -> None:
    require_execution_opt_in()
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = args.output_dir / "queue_manifest.json"
    manifest = {
        "schema_version": 1,
        "status": "running",
        "started_at": datetime.datetime.now().astimezone().isoformat(),
        "run_dir": str(args.run_dir),
        "gpu_pairs": list(GPU_PAIRS),
        "shards": [
            {"start": start, "limit": limit} for start, limit in SHARDS
        ],
    }
    write_json(manifest_path, manifest)

    errors: list[str] = []
    threads = []
    condition_dir = args.output_dir / "text_encoder_4b"
    for shard_id, (gpu_pair, (start, limit)) in enumerate(
        zip(GPU_PAIRS, SHARDS, strict=True)
    ):
        thread = threading.Thread(
            target=run_job,
            args=(
                gpu_pair,
                args.run_dir,
                condition_dir / f"shard{shard_id}",
                start,
                limit,
                errors,
            ),
            name=f"text-encoder-4b-{gpu_pair}",
        )
        threads.append(thread)
        thread.start()
    for thread in threads:
        thread.join()

    if errors:
        manifest["status"] = "failed"
        manifest["errors"] = errors
        manifest["finished_at"] = datetime.datetime.now().astimezone().isoformat()
        write_json(manifest_path, manifest)
        raise SystemExit(errors)

    manifest["result"] = merge_condition(condition_dir)
    manifest["status"] = "complete"
    manifest["finished_at"] = datetime.datetime.now().astimezone().isoformat()
    write_json(manifest_path, manifest)


if __name__ == "__main__":
    main()
