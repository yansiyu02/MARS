#!/usr/bin/env python3
"""Evaluation script for trained selection embedding models.

Usage:
    python scripts/eval.py --model_type dual --checkpoint /path/to/checkpoint_best.pt --data_dir /path/to/data
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import torch

from selection_embed.data.dataset import load_benchmark_datasets, split_datasets
from selection_embed.training.trainer import create_model, TrainingConfig, encode_batch
from selection_embed.training.utils import load_checkpoint
from selection_embed.eval.retrieval import evaluate_retrieval, format_summary_table


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate selection embedding model")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Path to data directory")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to checkpoint file")
    parser.add_argument("--model_type", type=str, default="dual",
                        choices=["temporal_only", "text_only", "dual", "stat_only"])
    parser.add_argument("--text_model", type=str, default="Qwen/Qwen2-0.5B")
    parser.add_argument("--projection_dim", type=int, default=256)
    parser.add_argument("--max_ts_length", type=int, default=1024)
    parser.add_argument("--max_text_length", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--split", type=str, default="test",
                        choices=["train", "val", "test", "all"])
    parser.add_argument("--output", type=str, default=None,
                        help="Path to save evaluation results JSON")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create a minimal config for model creation
    config = TrainingConfig(
        model_type=args.model_type,
        text_model=args.text_model,
        projection_dim=args.projection_dim,
        max_ts_length=args.max_ts_length,
        max_text_length=args.max_text_length,
        batch_size=args.batch_size,
    )

    # Create model
    print(f"Creating {args.model_type} model...")
    model = create_model(config)
    model = model.to(device)

    # Load checkpoint
    print(f"Loading checkpoint from {args.checkpoint}...")
    load_checkpoint(model, args.checkpoint, device=str(device))
    model.eval()

    # Load data
    data_dir = Path(args.data_dir)
    datasets_path = data_dir / "datasets.jsonl"
    print(f"Loading datasets from {datasets_path}...")
    all_datasets = load_benchmark_datasets(datasets_path)
    print(f"Loaded {len(all_datasets)} datasets")

    # Split
    train_ds, val_ds, test_ds = split_datasets(all_datasets)
    if args.split == "train":
        eval_datasets = train_ds
    elif args.split == "val":
        eval_datasets = val_ds
    elif args.split == "test":
        eval_datasets = test_ds
    else:
        eval_datasets = all_datasets

    print(f"Evaluating on {args.split} split: {len(eval_datasets)} datasets")

    # Encode all datasets
    print("Encoding datasets...")
    all_embeddings = []

    with torch.no_grad():
        for i in range(0, len(eval_datasets), args.batch_size):
            batch = eval_datasets[i:i + args.batch_size]
            emb = encode_batch(model, batch, config, device)
            all_embeddings.append(emb.cpu().numpy())
            if (i // args.batch_size) % 10 == 0:
                print(f"  Encoded {min(i + args.batch_size, len(eval_datasets))}/{len(eval_datasets)}")

    embeddings = np.concatenate(all_embeddings, axis=0)
    print(f"Embeddings shape: {embeddings.shape}")

    # Evaluate
    print("Running retrieval evaluation...")
    summary = evaluate_retrieval(eval_datasets, embeddings)

    # Print results
    print("\n" + "=" * 60)
    print(f"EVALUATION RESULTS ({args.split} set, {len(eval_datasets)} queries)")
    print("=" * 60)
    print(f"  NDCG@5:   {summary.ndcg_at_5:.4f}")
    print(f"  NDCG@10:  {summary.ndcg_at_10:.4f}")
    print(f"  NDCG@20:  {summary.ndcg_at_20:.4f}")
    print(f"  Recall@1:  {summary.recall_at_1:.4f}")
    print(f"  Recall@5:  {summary.recall_at_5:.4f}")
    print(f"  Recall@20: {summary.recall_at_20:.4f}")
    print(f"  Top-1 avg regret: {summary.top_1_regret_mean:.4f}")
    print(f"  Top-5 avg regret: {summary.top_5_avg_regret_mean:.4f}")
    print(f"  Top-10 avg regret: {summary.top_10_avg_regret_mean:.4f}")
    print(f"  Spearman corr: {summary.spearman_corr_mean:.4f}")

    # Save results
    if args.output:
        results = {
            "model_type": args.model_type,
            "checkpoint": args.checkpoint,
            "split": args.split,
            "num_queries": summary.num_queries,
            "ndcg_at_5": summary.ndcg_at_5,
            "ndcg_at_10": summary.ndcg_at_10,
            "ndcg_at_20": summary.ndcg_at_20,
            "recall_at_1": summary.recall_at_1,
            "recall_at_5": summary.recall_at_5,
            "recall_at_20": summary.recall_at_20,
            "top_1_regret_mean": summary.top_1_regret_mean,
            "top_5_avg_regret_mean": summary.top_5_avg_regret_mean,
            "top_10_avg_regret_mean": summary.top_10_avg_regret_mean,
            "spearman_corr_mean": summary.spearman_corr_mean,
        }
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
