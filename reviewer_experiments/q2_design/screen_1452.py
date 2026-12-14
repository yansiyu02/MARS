#!/usr/bin/env python3
"""Cross-collection Stage-1 evaluation: 1452 queries against 3453 memories."""

from __future__ import annotations
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import PROJECT_ROOT, RUNTIME_ROOT, asset_path, require_execution_opt_in

import argparse
import json
import sys
import time
from collections import defaultdict
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path(str(PROJECT_ROOT))
RUNTIME = RUNTIME_ROOT
ENCODER_ROOT = RUNTIME_ROOT.parent
sys.path[:0] = [str(RUNTIME), str(RUNTIME_ROOT)]

from agentic_model_selection.data import load_benchmark  # noqa: E402
from selection_embed.data.dataset import (  # noqa: E402
    format_text_description,
    prepare_stat_features_batch,
    prepare_temporal_batch,
)
from selection_embed.eval import retrieval as retrieval_module  # noqa: E402
from selection_embed.models.text_encoder import TextEncoder  # noqa: E402
from selection_embed.training import trainer as tm  # noqa: E402


QUERY_PATH = Path(str(asset_path('data/lm_evaluation_data.jsonl')))
MEMORY_PATH = Path(str(asset_path('data/lm_training_data.jsonl')))
_original_init = TextEncoder.__init__


def compatible_init(self: TextEncoder, *args, **kwargs) -> None:
    _original_init(self, *args, **kwargs)
    self.model.config.use_cache = False


def backbone_forward(
    self: TextEncoder,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    causal = self.model.get_base_model() if hasattr(
        self.model, "get_base_model"
    ) else self.model
    hidden = causal.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        return_dict=True,
    ).last_hidden_state
    if self.pooling == "last":
        indices = (attention_mask.sum(dim=1) - 1).long()
        pooled = hidden[
            torch.arange(hidden.size(0), device=hidden.device).long(), indices
        ]
    elif self.pooling == "mean":
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1.0)
    else:
        pooled = hidden[:, 0]
    return F.normalize(self.projection(pooled), p=2, dim=1)


def dynamic_text_batch(
    datasets,
    tokenizer,
    *,
    max_length: int = 256,
    device: torch.device | None = None,
):
    encoded = tokenizer(
        [format_text_description(ds.meta_features) for ds in datasets],
        max_length=max_length,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )
    return (
        {name: tensor.to(device) for name, tensor in encoded.items()}
        if device is not None
        else encoded
    )


def encode_collection(model, datasets, config, device, batch_size=64):
    embeddings = []
    started = time.perf_counter()
    eval_config = tm.TrainingConfig(
        **{
            field.name: getattr(config, field.name)
            for field in fields(tm.TrainingConfig)
        }
    )
    eval_config.encode_micro_batch = 0
    with torch.no_grad():
        for start in range(0, len(datasets), batch_size):
            embeddings.append(
                tm.encode_batch(
                    model,
                    datasets[start : start + batch_size],
                    eval_config,
                    device,
                )
                .float()
                .cpu()
                .numpy()
            )
    return np.concatenate(embeddings), time.perf_counter() - started


def transfer_regrets(query, memory_top5):
    oracle = max(
        (
            float(candidate.metrics.get("vus_pr", 0.0) or 0.0)
            for candidate in query.candidates.values()
        ),
        default=0.0,
    )
    if oracle <= 1e-12:
        return np.zeros(len(memory_top5), dtype=np.float64)
    scores = {
        candidate_id: float(candidate.metrics.get("vus_pr", 0.0) or 0.0)
        for candidate_id, candidate in query.candidates.items()
    }
    transferred = np.fromiter(
        (
            max((scores.get(candidate_id, 0.0) for candidate_id in top5), default=0.0)
            for top5 in memory_top5
        ),
        dtype=np.float64,
        count=len(memory_top5),
    )
    return np.clip((oracle - transferred) / oracle, 0.0, 1.0)


def evaluate_cross(queries, memories, query_emb, memory_emb):
    query_norm = query_emb / np.where(
        np.linalg.norm(query_emb, axis=1, keepdims=True) == 0,
        1.0,
        np.linalg.norm(query_emb, axis=1, keepdims=True),
    )
    memory_norm = memory_emb / np.where(
        np.linalg.norm(memory_emb, axis=1, keepdims=True) == 0,
        1.0,
        np.linalg.norm(memory_emb, axis=1, keepdims=True),
    )
    memory_top5 = [
        [candidate.candidate_id for candidate in memory.ranked_candidates()[:5]]
        for memory in memories
    ]
    memory_ids = np.asarray([memory.dataset_id for memory in memories])
    rows = []
    started = time.perf_counter()
    for index, query in enumerate(queries):
        keep = memory_ids != query.dataset_id
        similarities = memory_norm[keep] @ query_norm[index]
        regrets = transfer_regrets(
            query,
            [top5 for top5, include in zip(memory_top5, keep, strict=True) if include],
        )
        order = np.argsort(-similarities)
        rows.append(
            {
                "query_id": query.dataset_id,
                "dataset_name": query.meta_features.get("dataset_name", "unknown"),
                "num_candidates": int(keep.sum()),
                "ndcg_at_5": retrieval_module.ndcg_at_k(regrets, order, 5),
                "ndcg_at_10": retrieval_module.ndcg_at_k(regrets, order, 10),
                "ndcg_at_20": retrieval_module.ndcg_at_k(regrets, order, 20),
                "recall_at_5": retrieval_module.recall_at_k(regrets, order, 5),
                "recall_at_10": retrieval_module.recall_at_k(regrets, order, 10),
                "recall_at_20": retrieval_module.recall_at_k(regrets, order, 20),
                "top_1_regret": retrieval_module.mean_top_k_regret(
                    regrets, order, 1
                ),
                "top_5_avg_regret": retrieval_module.mean_top_k_regret(
                    regrets, order, 5
                ),
                "top_10_avg_regret": retrieval_module.mean_top_k_regret(
                    regrets, order, 10
                ),
            }
        )
    return rows, time.perf_counter() - started


def aggregate(rows):
    metric_names = [
        "ndcg_at_5",
        "ndcg_at_10",
        "ndcg_at_20",
        "recall_at_5",
        "recall_at_10",
        "recall_at_20",
        "top_1_regret",
        "top_5_avg_regret",
        "top_10_avg_regret",
    ]

    def summarize(items):
        return {
            "num_queries": len(items),
            **{
                name: float(np.mean([row[name] for row in items]))
                for name in metric_names
            },
        }

    grouped = defaultdict(list)
    for row in rows:
        grouped[row["dataset_name"]].append(row)
    return {
        "overall": summarize(rows),
        "by_dataset": {
            name: summarize(items) for name, items in sorted(grouped.items())
        },
    }


def main() -> None:
    require_execution_opt_in()
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()
    TextEncoder.__init__ = compatible_init
    TextEncoder.forward = backbone_forward
    tm.prepare_text_batch = dynamic_text_batch
    tm.prepare_temporal_batch = prepare_temporal_batch
    tm.prepare_stat_features_batch = prepare_stat_features_batch

    config_data = json.loads((args.run_dir / "config.json").read_text())
    config = tm.TrainingConfig(
        **{
            field.name: config_data[field.name]
            for field in fields(tm.TrainingConfig)
            if field.name in config_data
        }
    )
    device = torch.device("cuda")
    load_started = time.perf_counter()
    model = tm.create_model(config).to(device)
    tm.load_checkpoint(
        model, args.run_dir / "checkpoint_best.pt", device=str(device)
    )
    model.eval()
    model_load_seconds = time.perf_counter() - load_started
    queries = load_benchmark(QUERY_PATH)
    memories = load_benchmark(MEMORY_PATH)
    memory_embeddings, memory_encode_seconds = encode_collection(
        model, memories, config, device, args.batch_size
    )
    query_embeddings, query_encode_seconds = encode_collection(
        model, queries, config, device, args.batch_size
    )
    rows, ranking_seconds = evaluate_cross(
        queries, memories, query_embeddings, memory_embeddings
    )
    payload = {
        "schema_version": 1,
        "run_dir": str(args.run_dir),
        "query_path": str(QUERY_PATH),
        "memory_path": str(MEMORY_PATH),
        "summary": aggregate(rows),
        "timing_seconds": {
            "model_load": model_load_seconds,
            "memory_encode": memory_encode_seconds,
            "query_encode": query_encode_seconds,
            "ranking_and_metrics": ranking_seconds,
            "total_excluding_data_load": (
                model_load_seconds
                + memory_encode_seconds
                + query_encode_seconds
                + ranking_seconds
            ),
        },
        "per_query": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload["summary"]["overall"], sort_keys=True))


if __name__ == "__main__":
    main()
