#!/usr/bin/env python3
"""Launch the fixed-split, three-seed Q2 matrix across eight GPUs."""

from __future__ import annotations
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import PROJECT_ROOT, asset_path, require_execution_opt_in

import hashlib
import json
import os
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path


ROOT = Path(str(PROJECT_ROOT))
RUN_SH = ROOT / "env/run.sh"
TRAIN = ROOT / "reviewer_experiments/q2_design/accelerated_train.py"
DATA = Path(str(asset_path('selection_embedding_data')))
EQUAL_DATA = ROOT / "reviewer_experiments/q2_design/data/selection_similarity_equal"
OUTPUT_BASE = ROOT / "reviewer_experiments/q2_design/runs"
SEEDS = (42, 43, 44)


@dataclass(frozen=True)
class Condition:
    name: str
    data_dir: str = str(DATA)
    max_ts_length: int = 1024
    temporal_top_k: int = 3
    temporal_dim: int = 128
    text_dim: int = 128
    projection_dim: int = 256


CONDITIONS = (
    Condition("baseline"),
    Condition("length_512", max_ts_length=512),
    Condition("length_2048", max_ts_length=2048),
    Condition("periods_1", temporal_top_k=1),
    Condition("periods_5", temporal_top_k=5),
    Condition(
        "dims_64_64_proj128",
        temporal_dim=64,
        text_dim=64,
        projection_dim=128,
    ),
    Condition(
        "dims_256_256_proj512",
        temporal_dim=256,
        text_dim=256,
        projection_dim=512,
    ),
    Condition("selection_similarity_equal_weights", data_dir=str(EQUAL_DATA)),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def build_command(condition: Condition, seed: int, output_dir: Path) -> list[str]:
    return [
        "bash",
        str(RUN_SH),
        str(TRAIN),
        "--data_dir",
        condition.data_dir,
        "--output_dir",
        str(output_dir),
        "--model_type",
        "dual",
        "--fusion_mode",
        "gate",
        "--use_lora",
        "--text_model",
        "Qwen/Qwen3.5-0.8B-Base",
        "--max_ts_length",
        str(condition.max_ts_length),
        "--max_text_length",
        "256",
        "--temporal_top_k",
        str(condition.temporal_top_k),
        "--temporal_dim",
        str(condition.temporal_dim),
        "--text_dim",
        str(condition.text_dim),
        "--projection_dim",
        str(condition.projection_dim),
        "--temporal_d_model",
        "128",
        "--temporal_d_ff",
        "256",
        "--temporal_num_layers",
        "4",
        "--loss_type",
        "contrastive",
        "--listwise_lambda",
        "0.0",
        "--contrastive_temperature",
        "0.07",
        "--listwise_temperature",
        "0.07",
        "--listwise_temperature_true",
        "0.05",
        "--list_size",
        "8",
        "--n_lists_per_query",
        "3",
        "--batch_size",
        "8",
        "--num_epochs",
        "5",
        "--llm_lr",
        "0.0003",
        "--encoder_lr",
        "0.0001",
        "--weight_decay",
        "0.01",
        "--warmup_steps",
        "100",
        "--grad_clip",
        "1.0",
        "--seed",
        str(seed),
        "--use_bf16",
        "--grad_accum_steps",
        "2",
        "--encode_micro_batch",
        "8",
        "--eval_every_n_steps",
        "200",
        "--lora_r",
        "16",
        "--lora_alpha",
        "32",
    ]


def run_job(
    gpu: int,
    condition: Condition,
    seed: int,
    root: Path,
    manifest: dict,
    lock: threading.Lock,
) -> None:
    run_name = f"{condition.name}/seed_{seed}"
    output_dir = root / condition.name / f"seed_{seed}"
    output_dir.mkdir(parents=True, exist_ok=False)
    command = build_command(condition, seed, output_dir)
    data_dir = Path(condition.data_dir)
    record = {
        "condition": condition.name,
        "seed": seed,
        "split_seed": 42,
        "gpu": gpu,
        "status": "running",
        "started_unix": time.time(),
        "output_dir": str(output_dir),
        "command": command,
        "datasets_sha256": sha256(data_dir / "datasets.jsonl"),
        "triplets_sha256": sha256(data_dir / "triplets.jsonl"),
    }
    with lock:
        manifest["runs"][run_name] = record
        write_json(root / "manifest.json", manifest)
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
        record["status"] = "complete" if process.returncode == 0 else "failed"
        write_json(root / "manifest.json", manifest)


def gpu_worker(
    gpu: int,
    queue: list[tuple[Condition, int]],
    root: Path,
    manifest: dict,
    lock: threading.Lock,
) -> None:
    for condition, seed in queue:
        run_job(gpu, condition, seed, root, manifest, lock)


def main() -> None:
    require_execution_opt_in()
    tag = os.environ.get(
        "MARS_RUN_TAG", time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    )
    root = OUTPUT_BASE / f"multiseed_fixedsplit_{tag}"
    root.mkdir(parents=True, exist_ok=False)
    jobs = [
        (condition, seed)
        for condition in CONDITIONS
        for seed in SEEDS
    ]
    queues = {gpu: [] for gpu in range(8)}
    for index, job in enumerate(jobs):
        queues[index % 8].append(job)
    manifest = {
        "schema_version": 1,
        "tag": tag,
        "created_unix": time.time(),
        "train_script": str(TRAIN),
        "train_script_sha256": sha256(TRAIN),
        "split_seed": 42,
        "model_seeds": list(SEEDS),
        "conditions": [asdict(condition) for condition in CONDITIONS],
        "protocol": {
            "batch_size": 8,
            "grad_accum_steps": 2,
            "epochs": 5,
            "eval_every_n_steps": 200,
            "loss_type": "contrastive",
            "fused_triplet_forward": True,
            "cached_preprocessing": True,
            "cached_validation_regrets": True,
        },
        "runs": {},
    }
    write_json(root / "manifest.json", manifest)
    lock = threading.Lock()
    threads = [
        threading.Thread(
            target=gpu_worker,
            args=(gpu, queue, root, manifest, lock),
            name=f"gpu-{gpu}",
        )
        for gpu, queue in queues.items()
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    failures = [
        name
        for name, record in manifest["runs"].items()
        if record["status"] != "complete"
    ]
    if failures:
        raise SystemExit(f"Failed runs: {failures}")
    print(root)


if __name__ == "__main__":
    main()
