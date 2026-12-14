#!/usr/bin/env python3
"""Run and summarize 1452-to-3453 Stage-1 screening for all checkpoints."""

from __future__ import annotations
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import PROJECT_ROOT, require_execution_opt_in

import argparse
import json
import os
import statistics
import subprocess
import threading
from pathlib import Path


ROOT = Path(str(PROJECT_ROOT))
RUN_SH = ROOT / "env/run.sh"
SCREEN = ROOT / "reviewer_experiments/q2_design/screen_1452.py"


Run = tuple[Path, str, int]


def worker(gpu: int, queue: list[Run], matrix_root: Path, errors: list[str]):
    for run_dir, _, _ in queue:
        output = run_dir / "screen_1452.json"
        environment = dict(os.environ)
        environment["MARS_CUDA_VISIBLE_DEVICES"] = str(gpu)
        with (run_dir / "screen_1452.log").open("w") as log:
            process = subprocess.run(
                [
                    "bash",
                    str(RUN_SH),
                    str(SCREEN),
                    "--run_dir",
                    str(run_dir),
                    "--output",
                    str(output),
                ],
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
        if process.returncode:
            errors.append(
                f"{run_dir.relative_to(matrix_root)} returned {process.returncode}"
            )


def summarize(matrix_root: Path, runs: list[Run]) -> dict:
    records = []
    for run_dir, condition, seed in runs:
        payload = json.loads((run_dir / "screen_1452.json").read_text())
        records.append(
            {
                "condition": condition,
                "seed": seed,
                "run_dir": str(run_dir),
                "metrics": payload["summary"]["overall"],
                "timing_seconds": payload["timing_seconds"],
            }
        )
    grouped = {}
    for condition in sorted({record["condition"] for record in records}):
        items = sorted(
            [record for record in records if record["condition"] == condition],
            key=lambda item: item["seed"],
        )
        metric_names = list(items[0]["metrics"])
        aggregate = {}
        for metric in metric_names:
            values = [item["metrics"][metric] for item in items]
            aggregate[metric] = {
                "values": values,
                "mean": float(statistics.mean(values)),
                "std": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
            }
        ndcg_values = [item["metrics"]["ndcg_at_5"] for item in items]
        median_value = statistics.median(ndcg_values)
        representative = min(
            items,
            key=lambda item: (
                abs(item["metrics"]["ndcg_at_5"] - median_value),
                item["seed"],
            ),
        )
        grouped[condition] = {
            "seeds": items,
            "aggregate": aggregate,
            "representative_seed": representative["seed"],
            "representative_run_dir": representative["run_dir"],
        }
    baseline = grouped["baseline"]
    baseline_by_seed = {
        item["seed"]: item["metrics"]["ndcg_at_5"]
        for item in baseline["seeds"]
    }
    paired_deltas = {}
    for condition, group in grouped.items():
        deltas = [
            item["metrics"]["ndcg_at_5"] - baseline_by_seed[item["seed"]]
            for item in group["seeds"]
        ]
        paired_deltas[condition] = {
            "values": deltas,
            "mean": float(statistics.mean(deltas)),
            "std": float(statistics.stdev(deltas)) if len(deltas) > 1 else 0.0,
        }
    winner = max(
        (name for name in grouped if name != "baseline"),
        key=lambda name: grouped[name]["aggregate"]["ndcg_at_5"]["mean"],
    )
    return {
        "schema_version": 1,
        "matrix_root": str(matrix_root),
        "selection_metric": "1452-query cross-retrieval NDCG@5 mean",
        "groups": grouped,
        "paired_ndcg_at_5_delta_vs_baseline": paired_deltas,
        "winner": winner,
        "full_mars_selection": {
            "baseline": {
                "seed": grouped["baseline"]["representative_seed"],
                "run_dir": grouped["baseline"]["representative_run_dir"],
            },
            "winner": {
                "condition": winner,
                "seed": grouped[winner]["representative_seed"],
                "run_dir": grouped[winner]["representative_run_dir"],
            },
        },
    }


def main() -> None:
    require_execution_opt_in()
    parser = argparse.ArgumentParser()
    parser.add_argument("matrix_root", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.matrix_root / "manifest.json").read_text())
    runs = sorted(
        [
            (
                Path(record["output_dir"]),
                record["condition"],
                int(record["seed"]),
            )
            for record in manifest["runs"].values()
            if record["status"] == "complete"
        ],
        key=lambda item: (item[1], item[2]),
    )
    if len(runs) != 24:
        raise ValueError(f"Expected 24 complete runs, found {len(runs)}")
    missing = [
        str(run_dir)
        for run_dir, _, _ in runs
        if not (run_dir / "checkpoint_best.pt").is_file()
    ]
    if missing:
        raise FileNotFoundError(f"Missing best checkpoints: {missing}")
    queues = {gpu: [] for gpu in range(8)}
    for index, run in enumerate(runs):
        queues[index % 8].append(run)
    errors: list[str] = []
    threads = [
        threading.Thread(
            target=worker,
            args=(gpu, queue, args.matrix_root, errors),
            name=f"screen-gpu-{gpu}",
        )
        for gpu, queue in queues.items()
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise SystemExit(errors)
    summary = summarize(args.matrix_root, runs)
    output = args.matrix_root / "screen_1452_summary.json"
    output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["full_mars_selection"], indent=2))


if __name__ == "__main__":
    main()
