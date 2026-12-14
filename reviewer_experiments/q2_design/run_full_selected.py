#!/usr/bin/env python3
"""Run full archived MARS for baseline and Stage-1 winner representatives."""

from __future__ import annotations
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import PROJECT_ROOT, RUNTIME_ROOT, asset_path, require_execution_opt_in

import argparse
import datetime
import json
import os
import statistics
import subprocess
import threading
import time
from pathlib import Path


ROOT = Path(str(PROJECT_ROOT))
RUN_SH = ROOT / "env/run.sh"
LAUNCHER = ROOT / "reviewer_experiments/q2_design/q2_full_launcher.py"
SOURCE = RUNTIME_ROOT
BENCHMARK = Path(str(asset_path('data/lm_evaluation_data.jsonl')))
MEMORY = Path(str(asset_path('data/lm_training_data.jsonl')))
SKILLHUB = Path(
    str(asset_path('AgenticSelection/outputs/offline_skillhub_lmtrain/skillhub_calibrated.json'))
)


def command(run_dir: Path, output_dir: Path, start: int, limit: int) -> list[str]:
    config = json.loads((run_dir / "config.json").read_text())
    return [
        "bash",
        str(RUN_SH),
        str(LAUNCHER),
        "--benchmark",
        str(BENCHMARK),
        "--memory_benchmark",
        str(MEMORY),
        "--output_dir",
        str(output_dir),
        "--checkpoint_path",
        str(run_dir / "checkpoint_best.pt"),
        "--encoder_config_path",
        str(run_dir / "config.json"),
        "--experiments_repo",
        str(RUNTIME_ROOT.parent),
        "--embedding_device",
        "cuda:0",
        "--embedding_batch_size",
        "8",
        "--embedding_projection_dim",
        str(config["projection_dim"]),
        "--embedding_dtype",
        "bfloat16",
        "--top_k",
        "5",
        "--top_m",
        "20",
        "--seed",
        "42",
        "--leave_one_out",
        "--actor_critic_max_rounds",
        "3",
        "--critic_early_stop_confidence",
        "0.7",
        "--critic_accepts_ranking",
        "--no-critic_guided_retrieval",
        "--use_skill_reranker",
        "--skill_reranker_alpha",
        "0.3",
        "--skill_reranker_top_k",
        "5",
        "--use_evolving_skillhub",
        "--evolving_skillhub_load_path",
        str(SKILLHUB),
        "--qwen_backend",
        "vllm",
        "--qwen_model_path",
        str(asset_path('models/Qwen3.5-9B')),
        "--qwen_device",
        "cuda:1",
        "--qwen_dtype",
        "bfloat16",
        "--vllm_gpu_memory_utilization",
        "0.80",
        "--eval_batch_size",
        "8",
        "--critic_backend",
        "vllm",
        "--critic_model_path",
        str(asset_path('models/ChatTS-8B')),
        "--critic_device",
        "cuda:0",
        "--critic_dtype",
        "bfloat16",
        "--critic_chatts_repo",
        str(asset_path('ChatTS')),
        "--critic_vllm_gpu_memory_utilization",
        "0.70",
        "--critic_vllm_max_model_len",
        "16384",
        "--progress_every",
        "8",
        "--start",
        str(start),
        "--limit",
        str(limit),
    ]


def run_job(
    gpu_pair: str,
    run_dir: Path,
    output_dir: Path,
    start: int,
    limit: int,
    errors: list[str],
) -> None:
    environment = dict(os.environ)
    environment["MARS_CUDA_VISIBLE_DEVICES"] = gpu_pair
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    log_path = output_dir.parent / f"{output_dir.name}.log"
    with log_path.open("w") as log:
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


def mean_metrics(records: list[dict]) -> dict:
    fields = [
        "hit_at_k",
        "top1_accuracy",
        "overlap_at_k",
        "jaccard_at_k",
        "ndcg_at_k",
        "mrr",
        "predicted_top1_oracle_rank",
        "predicted_top1_vus_pr",
        "oracle_top1_vus_pr",
        "top1_vus_pr_regret",
        "num_actor_critic_rounds",
    ]
    result = {}
    for field in fields:
        values = [
            float(record[field])
            for record in records
            if isinstance(record.get(field), (int, float))
        ]
        result[field] = float(statistics.mean(values)) if values else 0.0
    return result


def merge_condition(condition_dir: Path) -> dict:
    records = []
    manifests = []
    for shard_dir in sorted(
        path
        for path in condition_dir.glob("shard*")
        if path.is_dir() and (path / "records.jsonl").exists()
    ):
        records.extend(
            json.loads(line)
            for line in (shard_dir / "records.jsonl").read_text().splitlines()
        )
        manifests.append(
            json.loads((shard_dir / "launch_manifest.json").read_text())
        )
    records.sort(key=lambda record: record["query_index"])
    if [record["query_index"] for record in records] != list(range(1452)):
        raise AssertionError(f"Incomplete or duplicate indices in {condition_dir}")
    benchmark_rows = [
        json.loads(line) for line in BENCHMARK.read_text().splitlines() if line
    ]
    grouped: dict[str, list[dict]] = {}
    for record in records:
        dataset_name = benchmark_rows[record["query_index"]]["meta_features"][
            "dataset_name"
        ]
        grouped.setdefault(dataset_name, []).append(record)
    starts = [
        datetime.datetime.fromisoformat(manifest["started_at"])
        for manifest in manifests
    ]
    finishes = [
        datetime.datetime.fromisoformat(manifest["finished_at"])
        for manifest in manifests
    ]
    payload = {
        "schema_version": 1,
        "num_records": len(records),
        "metrics": mean_metrics(records),
        "by_dataset": {
            name: {
                "num_records": len(items),
                "metrics": mean_metrics(items),
            }
            for name, items in sorted(grouped.items())
        },
        "timing": {
            "wall_seconds": (max(finishes) - min(starts)).total_seconds(),
            "shard_seconds": [
                (finish - start).total_seconds()
                for start, finish in zip(starts, finishes, strict=True)
            ],
        },
        "shard_manifests": manifests,
    }
    (condition_dir / "records_merged.jsonl").write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    )
    (condition_dir / "summary_merged.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    )
    return payload


def main() -> None:
    require_execution_opt_in()
    parser = argparse.ArgumentParser()
    parser.add_argument("matrix_root", type=Path)
    parser.add_argument(
        "--tag", default=time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    )
    args = parser.parse_args()
    selection = json.loads(
        (args.matrix_root / "screen_1452_summary.json").read_text()
    )["full_mars_selection"]
    selected = {
        "baseline": Path(selection["baseline"]["run_dir"]),
        selection["winner"]["condition"]: Path(selection["winner"]["run_dir"]),
    }
    output_root = (
        ROOT / "reviewer_experiments/q2_design" / f"full_mars_{args.tag}"
    )
    output_root.mkdir(parents=True, exist_ok=False)
    jobs = []
    gpu_pairs = iter(("0,1", "2,3", "4,5", "6,7"))
    for condition, run_dir in selected.items():
        jobs.append(
            (
                next(gpu_pairs),
                run_dir,
                output_root / condition / "shard0",
                0,
                728,
            )
        )
        jobs.append(
            (
                next(gpu_pairs),
                run_dir,
                output_root / condition / "shard1",
                728,
                724,
            )
        )
    errors: list[str] = []
    threads = [
        threading.Thread(
            target=run_job,
            args=(*job, errors),
            name=f"full-mars-{job[0]}",
        )
        for job in jobs
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise SystemExit(errors)
    merged = {
        condition: merge_condition(output_root / condition)
        for condition in selected
    }
    comparison = {
        "schema_version": 1,
        "selection": selection,
        "results": merged,
    }
    (output_root / "comparison.json").write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False) + "\n"
    )
    print(output_root)


if __name__ == "__main__":
    main()
