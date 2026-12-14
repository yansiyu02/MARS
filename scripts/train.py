#!/usr/bin/env python3
"""Training script for selection embedding models.

Usage:
    python scripts/train.py --model_type temporal_only --data_dir /path/to/data --output_dir ./checkpoints/temporal_only
    python scripts/train.py --model_type text_only --data_dir /path/to/data --output_dir ./checkpoints/text_only
    python scripts/train.py --model_type dual --data_dir /path/to/data --output_dir ./checkpoints/dual
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from selection_embed.training.trainer import TrainingConfig, train


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train selection embedding model")

    # Data
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Path to data directory with datasets.jsonl and triplets.jsonl")
    parser.add_argument("--datasets_file", type=str, default="datasets.jsonl")
    parser.add_argument("--triplets_file", type=str, default="triplets.jsonl")
    parser.add_argument("--max_train_samples", type=int, default=None,
                        help="Limit training samples for quick testing")

    # Model
    parser.add_argument("--model_type", type=str, default="dual",
                        choices=["temporal_only", "text_only", "dual", "stat_only"],
                        help="Type of model to train")
    parser.add_argument("--projection_dim", type=int, default=256)
    parser.add_argument("--temporal_dim", type=int, default=128)
    parser.add_argument("--text_dim", type=int, default=128)
    parser.add_argument("--text_model", type=str, default="Qwen/Qwen2-0.5B",
                        help="HF model name or path for text encoder")
    parser.add_argument("--temporal_d_model", type=int, default=128)
    parser.add_argument("--temporal_d_ff", type=int, default=256)
    parser.add_argument("--temporal_num_layers", type=int, default=4)
    parser.add_argument("--temporal_top_k", type=int, default=3)
    parser.add_argument("--max_ts_length", type=int, default=1024)
    parser.add_argument("--max_text_length", type=int, default=256)
    parser.add_argument("--text_pooling", type=str, default="last",
                        choices=["last", "mean", "cls"])
    parser.add_argument("--fusion_mode", type=str, default="concat",
                        choices=["concat", "gate"])
    parser.add_argument("--use_lora", action="store_true",
                        help="Use LoRA instead of full fine-tuning for LLM")
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--meta_feature_dim", type=int, default=18,
                        help="Dimension of statistical meta features for gate fusion")

    # Training
    parser.add_argument("--loss_type", type=str, default="multi_task",
                        choices=["contrastive", "listwise", "multi_task"])
    parser.add_argument("--listwise_lambda", type=float, default=0.5)
    parser.add_argument("--contrastive_temperature", type=float, default=0.07)
    parser.add_argument("--listwise_temperature", type=float, default=0.07)
    parser.add_argument("--listwise_temperature_true", type=float, default=0.05)
    parser.add_argument("--list_size", type=int, default=8)
    parser.add_argument("--n_lists_per_query", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_epochs", type=int, default=20)
    parser.add_argument("--llm_lr", type=float, default=1e-5)
    parser.add_argument("--encoder_lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_bf16", action="store_true",
                        help="Use bfloat16 mixed precision training")
    parser.add_argument("--grad_accum_steps", type=int, default=1,
                        help="Gradient accumulation steps")
    parser.add_argument("--encode_micro_batch", type=int, default=0,
                        help="Micro-batch size for encoding (0 = no micro-batching)")

    # Validation
    parser.add_argument("--eval_every_n_steps", type=int, default=500)

    # Output
    parser.add_argument("--output_dir", type=str, default="./checkpoints/default")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    config = TrainingConfig(
        data_dir=args.data_dir,
        datasets_file=args.datasets_file,
        triplets_file=args.triplets_file,
        max_train_samples=args.max_train_samples,
        model_type=args.model_type,
        temporal_dim=args.temporal_dim,
        text_dim=args.text_dim,
        projection_dim=args.projection_dim,
        text_model=args.text_model,
        temporal_d_model=args.temporal_d_model,
        temporal_d_ff=args.temporal_d_ff,
        temporal_num_layers=args.temporal_num_layers,
        temporal_top_k=args.temporal_top_k,
        max_ts_length=args.max_ts_length,
        max_text_length=args.max_text_length,
        text_pooling=args.text_pooling,
        fusion_mode=args.fusion_mode,
        use_lora=args.use_lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        meta_feature_dim=args.meta_feature_dim,
        loss_type=args.loss_type,
        listwise_lambda=args.listwise_lambda,
        contrastive_temperature=args.contrastive_temperature,
        listwise_temperature=args.listwise_temperature,
        listwise_temperature_true=args.listwise_temperature_true,
        list_size=args.list_size,
        n_lists_per_query=args.n_lists_per_query,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        llm_lr=args.llm_lr,
        encoder_lr=args.encoder_lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        grad_clip=args.grad_clip,
        seed=args.seed,
        use_bf16=args.use_bf16,
        grad_accum_steps=args.grad_accum_steps,
        encode_micro_batch=args.encode_micro_batch,
        eval_every_n_steps=args.eval_every_n_steps,
        output_dir=args.output_dir,
    )

    print(f"Training config: {json.dumps(vars(config), indent=2, default=str)}")
    print()

    result = train(config)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Best epoch: {result.best_epoch} (step {result.best_step})")
    print(f"Best val NDCG@5: {result.best_val_ndcg_at_5:.4f}")
    print(f"Best val NDCG@20: {result.best_val_ndcg_at_20:.4f}")
    print(f"Best val Recall@5: {result.best_val_recall_at_5:.4f}")
    print(f"Best val Top-5 avg regret: {result.best_val_top5_regret:.4f}")
    print(f"Checkpoint saved to: {config.output_dir}")


if __name__ == "__main__":
    main()
