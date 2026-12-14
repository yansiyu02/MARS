#!/usr/bin/env python3
"""Offline Curator alpha sensitivity on the fixed 1452-target benchmark.

The expensive encoder retrieval is run once. Each alpha then reranks the exact
same Top-20 pool, isolating Curator fusion from LLM generation.
"""
from __future__ import annotations
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import PROJECT_ROOT, RUNTIME_ROOT, asset_path, require_execution_opt_in

import argparse
import datetime
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(str(PROJECT_ROOT))
SOURCE = RUNTIME_ROOT
sys.path.insert(0, str(SOURCE))

from agentic_model_selection.data import load_benchmark
from agentic_model_selection.embedding_memory import DualEncoderCaseMemory
from agentic_model_selection.evolving_skillhub import EvolvingSkillHub
from agentic_model_selection.skill_reranker import SkillReranker


ALPHAS = (0.0, 0.3, 0.5, 0.8)
MEMORY = Path(str(asset_path('data/lm_training_data.jsonl')))
TEST = Path(str(asset_path('data/lm_evaluation_data.jsonl')))
CHECKPOINT = Path(
    str(asset_path('selection_embedding_experiments/checkpoints/dual_gate_loss_lambda_0/checkpoint_best.pt'))
)
CONFIG = CHECKPOINT.with_name("config.json")
ENCODER_REPO = RUNTIME_ROOT.parent
SKILLHUB = Path(
    str(asset_path('AgenticSelection/outputs/offline_skillhub_lmtrain/skillhub_calibrated.json'))
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def transfer_regret(query, case, top_k: int = 5) -> float:
    target = {
        candidate_id: float(candidate.metrics.get("vus_pr", 0.0) or 0.0)
        for candidate_id, candidate in query.candidates.items()
    }
    oracle = max(target.values(), default=0.0)
    if oracle <= 1e-12:
        return 0.0
    transferred = max(
        (target.get(candidate.candidate_id, 0.0) for candidate in case.ranked_candidates[:top_k]),
        default=0.0,
    )
    return min(max((oracle - transferred) / oracle, 0.0), 1.0)


def metrics(regrets: np.ndarray, order: np.ndarray) -> dict[str, float]:
    gains = 1.0 - regrets

    def mean_regret(k: int) -> float:
        return float(np.mean(regrets[order[:k]]))

    def ndcg(k: int) -> float:
        discounts = 1.0 / np.log2(np.arange(k, dtype=np.float64) + 2.0)
        dcg = float(np.sum(gains[order[:k]] * discounts))
        ideal = np.argsort(-gains, kind="stable")[:k]
        idcg = float(np.sum(gains[ideal] * discounts))
        return dcg / idcg if idcg > 1e-12 else 0.0

    relevant = regrets <= 0.1
    denominator = int(relevant.sum())
    coverage = (
        float(relevant[order[:5]].sum() / denominator)
        if denominator
        else 1.0
    )
    return {
        "ndcg_at_5": ndcg(5),
        "low_regret_coverage_at_5": coverage,
        "top_1_regret": mean_regret(1),
        "top_5_avg_regret": mean_regret(5),
    }


def aggregate(rows: list[dict]) -> dict:
    keys = (
        "ndcg_at_5",
        "low_regret_coverage_at_5",
        "top_1_regret",
        "top_5_avg_regret",
    )
    result = {
        key: float(np.mean([row[key] for row in rows]))
        for key in keys
    }
    result["queries"] = len(rows)
    result["top5_changed_from_alpha0_rate"] = float(
        np.mean([row["top5_changed_from_alpha0"] for row in rows])
    )
    return result


def main() -> None:
    require_execution_opt_in()
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=1452)
    args = parser.parse_args()
    if not 1 <= args.limit <= 1452:
        raise ValueError("--limit must be in [1, 1452]")
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)

    started = time.monotonic()
    memory_datasets = load_benchmark(str(MEMORY))
    test_datasets = load_benchmark(str(TEST))[: args.limit]
    if len(memory_datasets) != 3453 or len(test_datasets) != args.limit:
        raise AssertionError("Unexpected fixed benchmark size")

    memory = DualEncoderCaseMemory(
        memory_datasets,
        checkpoint_path=CHECKPOINT,
        experiments_repo=ENCODER_REPO,
        config_path=CONFIG,
        device=args.device,
        batch_size=8,
        projection_dim=256,
        dtype="bfloat16",
        skill_reranker=None,
    )
    skillhub = EvolvingSkillHub.load(SKILLHUB)
    rerankers = {
        alpha: SkillReranker(
            skillhub,
            alpha=alpha,
            top_k_candidates=5,
            use_selection_patterns=True,
            use_failure_patterns=True,
            use_avoid_patterns=True,
        )
        for alpha in ALPHAS
    }

    per_alpha: dict[float, list[dict]] = {alpha: [] for alpha in ALPHAS}
    per_target_path = output.with_suffix(".per_target.jsonl")
    with per_target_path.open("w", encoding="utf-8") as target_file:
        for index, query in enumerate(test_datasets):
            cases = memory.search(
                query,
                top_m=20,
                exclude_dataset_id=query.dataset_id,
            )
            if len(cases) != 20:
                raise AssertionError(f"Expected Top-20 for {query.dataset_id}")
            regret_by_id = {
                case.dataset_id: transfer_regret(query, case)
                for case in cases
            }
            baseline_top5 = tuple(case.dataset_id for case in cases[:5])
            for alpha, reranker in rerankers.items():
                ranked = reranker.rerank(cases, query.meta_features, query.file_name)
                regrets = np.asarray(
                    [regret_by_id[case.dataset_id] for case in cases],
                    dtype=np.float64,
                )
                position = {case.dataset_id: i for i, case in enumerate(cases)}
                order = np.asarray(
                    [position[case.dataset_id] for case in ranked],
                    dtype=np.int64,
                )
                row = {
                    "query_index": index,
                    "dataset_id": query.dataset_id,
                    "dataset_group": query.meta_features.get("dataset_name", ""),
                    "alpha": alpha,
                    **metrics(regrets, order),
                    "top5_changed_from_alpha0": (
                        tuple(case.dataset_id for case in ranked[:5]) != baseline_top5
                    ),
                }
                per_alpha[alpha].append(row)
                target_file.write(json.dumps(row, ensure_ascii=False) + "\n")
            if (index + 1) % 50 == 0:
                print(f"PROGRESS {index + 1}/{args.limit}", flush=True)

    report = {
        "schema": "curator-alpha-sensitivity-v1",
        "status": "completed",
        "created_at": datetime.datetime.now().astimezone().isoformat(),
        "scope": (
            "Offline reranking of the identical encoder Top-20 pool; no LLM or "
            "candidate detector execution. Metrics judge transfer relevance "
            "within that fixed pool."
        ),
        "settings": {
            "alphas": ALPHAS,
            "targets": args.limit,
            "memory_rows": len(memory_datasets),
            "retrieval_top_m": 20,
            "context_top_k": 5,
            "low_regret_threshold": 0.1,
            "transfer_candidate_top_k": 5,
            "device": args.device,
        },
        "assets": {
            "memory_sha256": sha256(MEMORY),
            "test_sha256": sha256(TEST),
            "checkpoint_sha256": sha256(CHECKPOINT),
            "config_sha256": sha256(CONFIG),
            "skillhub_sha256": sha256(SKILLHUB),
            "script_sha256": sha256(Path(__file__)),
        },
        "results": {
            str(alpha): aggregate(rows)
            for alpha, rows in per_alpha.items()
        },
        "elapsed_seconds": time.monotonic() - started,
        "per_target_path": str(per_target_path),
    }
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report["results"], indent=2), flush=True)


if __name__ == "__main__":
    main()
