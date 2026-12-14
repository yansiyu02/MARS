#!/usr/bin/env python3
"""Retry incomplete fixed-split Q2 runs in an existing run directory."""

from __future__ import annotations
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import require_execution_opt_in

import json
import os
import subprocess
import threading
import time
from pathlib import Path

import run_multiseed as matrix


def write_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> None:
    require_execution_opt_in()
    root = Path(os.environ["MARS_RETRY_ROOT"])
    gpus = [
        int(value)
        for value in os.environ.get("MARS_RETRY_GPUS", "0,2,4,6").split(",")
    ]
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    conditions = {condition.name: condition for condition in matrix.CONDITIONS}
    jobs: list[tuple[str, matrix.Condition, int]] = []
    for condition in matrix.CONDITIONS:
        for seed in matrix.SEEDS:
            run_name = f"{condition.name}/seed_{seed}"
            record = manifest["runs"].get(run_name)
            if record is None or record.get("status") != "complete":
                jobs.append((run_name, condition, seed))

    lock = threading.Lock()
    queues = {gpu: [] for gpu in gpus}
    for index, job in enumerate(jobs):
        queues[gpus[index % len(gpus)]].append(job)

    def worker(gpu: int) -> None:
        for run_name, condition, seed in queues[gpu]:
            attempt = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
            output_dir = root / "retries" / run_name / attempt
            output_dir.mkdir(parents=True, exist_ok=False)
            command = matrix.build_command(condition, seed, output_dir)
            data_dir = Path(condition.data_dir)
            with lock:
                old_record = manifest["runs"].get(run_name)
                history = list(old_record.get("attempt_history", [])) if old_record else []
                if old_record:
                    history.append(
                        {
                            key: old_record.get(key)
                            for key in (
                                "status",
                                "gpu",
                                "started_unix",
                                "finished_unix",
                                "duration_seconds",
                                "returncode",
                                "output_dir",
                            )
                        }
                    )
                record = {
                    "condition": condition.name,
                    "seed": seed,
                    "split_seed": 42,
                    "gpu": gpu,
                    "status": "running",
                    "started_unix": time.time(),
                    "output_dir": str(output_dir),
                    "command": command,
                    "datasets_sha256": matrix.sha256(data_dir / "datasets.jsonl"),
                    "triplets_sha256": matrix.sha256(data_dir / "triplets.jsonl"),
                    "attempt_history": history,
                }
                manifest["runs"][run_name] = record
                write_json(manifest_path, manifest)

            environment = dict(os.environ)
            environment.update(
                {
                    "MARS_CUDA_VISIBLE_DEVICES": str(gpu),
                    "MARS_SPLIT_SEED": "42",
                    "PYTORCH_ALLOC_CONF": "expandable_segments:True",
                }
            )
            with (output_dir / "train.log").open("w") as log:
                process = subprocess.run(
                    command,
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    text=True,
                    check=False,
                )
            with lock:
                record["finished_unix"] = time.time()
                record["duration_seconds"] = (
                    record["finished_unix"] - record["started_unix"]
                )
                record["returncode"] = process.returncode
                record["status"] = (
                    "complete" if process.returncode == 0 else "failed"
                )
                write_json(manifest_path, manifest)

    threads = [threading.Thread(target=worker, args=(gpu,)) for gpu in gpus]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    failures = [
        name
        for name, record in manifest["runs"].items()
        if record.get("status") != "complete"
    ]
    if failures:
        raise SystemExit(f"Failed runs: {failures}")
    print(root)


if __name__ == "__main__":
    main()
