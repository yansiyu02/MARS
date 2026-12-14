"""Training loop for selection embedding models.

Supports:
- Contrastive triplet training
- Listwise ranking training
- Multi-task (combined) training
- Validation evaluation
- Checkpointing (best model + latest)
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .losses import contrastive_triplet_loss, listwise_regret_loss
from .utils import (
    get_optimizer_grouped_parameters,
    get_cosine_schedule_with_warmup,
    save_checkpoint,
    load_checkpoint,
)
from ..data.dataset import (
    BenchmarkDataset,
    SelectionTripletDataset,
    SelectionListwiseDataset,
    collate_triplet,
    collate_listwise,
    prepare_temporal_batch,
    prepare_text_batch,
    build_listwise_data,
    split_datasets,
    load_benchmark_datasets,
)
from ..eval.retrieval import evaluate_retrieval


@dataclass
class TrainingConfig:
    """Training configuration."""
    # Data
    data_dir: str = ""
    datasets_file: str = "datasets.jsonl"
    triplets_file: str = "triplets.jsonl"
    max_train_samples: int | None = None
    max_val_samples: int | None = None

    # Model
    model_type: str = "dual"  # temporal_only, text_only, dual, stat_only
    temporal_dim: int = 128
    text_dim: int = 128
    projection_dim: int = 256
    text_model: str = "Qwen/Qwen2-0.5B"
    temporal_d_model: int = 128
    temporal_d_ff: int = 256
    temporal_num_layers: int = 4
    temporal_top_k: int = 3
    max_ts_length: int = 1024
    max_text_length: int = 256
    text_pooling: str = "last"
    fusion_mode: str = "concat"
    use_lora: bool = False
    lora_r: int = 8
    lora_alpha: int = 16
    meta_feature_dim: int = 18  # Statistical meta features for gate fusion

    # Training
    loss_type: str = "multi_task"  # contrastive, listwise, multi_task
    listwise_lambda: float = 0.5
    contrastive_temperature: float = 0.07
    listwise_temperature: float = 0.07
    listwise_temperature_true: float = 0.05
    list_size: int = 8
    n_lists_per_query: int = 3

    batch_size: int = 16
    num_epochs: int = 20
    llm_lr: float = 1e-5
    encoder_lr: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 100
    grad_clip: float = 1.0
    seed: int = 42
    use_bf16: bool = False  # Use bfloat16 mixed precision
    grad_accum_steps: int = 1  # Gradient accumulation steps
    encode_micro_batch: int = 0  # Micro-batch size for encoding (0 = no micro-batching)

    # Validation
    eval_every_n_steps: int = 500
    eval_on_cpu: bool = False

    # Output
    output_dir: str = "./checkpoints"
    save_every_n_epochs: int = 1


@dataclass
class TrainingResult:
    """Training result summary."""
    best_epoch: int = 0
    best_step: int = 0
    best_val_ndcg_at_5: float = 0.0
    best_val_ndcg_at_20: float = 0.0
    best_val_recall_at_5: float = 0.0
    best_val_top5_regret: float = 1.0
    train_loss_history: list[dict] = field(default_factory=list)
    val_history: list[dict] = field(default_factory=list)


def set_seed(seed: int) -> None:
    """Set random seed for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def create_model(config: TrainingConfig):
    """Create model based on config."""
    if config.model_type == "dual":
        from ..models.dual_encoder import DualChannelEncoder
        return DualChannelEncoder(
            temporal_model_name="timesnet",
            text_model_name=config.text_model,
            projection_dim=config.projection_dim,
            temporal_dim=config.temporal_dim,
            text_dim=config.text_dim,
            fusion_mode=config.fusion_mode,
            max_ts_length=config.max_ts_length,
            max_text_length=config.max_text_length,
            use_lora=config.use_lora,
            lora_r=config.lora_r,
            lora_alpha=config.lora_alpha,
            temporal_d_model=config.temporal_d_model,
            temporal_d_ff=config.temporal_d_ff,
            temporal_num_layers=config.temporal_num_layers,
            temporal_top_k=config.temporal_top_k,
            text_pooling=config.text_pooling,
            meta_feature_dim=config.meta_feature_dim,
        )
    elif config.model_type == "temporal_only":
        from ..models.baselines import TemporalOnlyEncoder
        return TemporalOnlyEncoder(
            projection_dim=config.projection_dim,
            d_model=config.temporal_d_model,
            d_ff=config.temporal_d_ff,
            num_layers=config.temporal_num_layers,
            top_k=config.temporal_top_k,
            max_seq_len=config.max_ts_length,
        )
    elif config.model_type == "text_only":
        from ..models.baselines import TextOnlyEncoder
        return TextOnlyEncoder(
            model_name_or_path=config.text_model,
            projection_dim=config.projection_dim,
            max_length=config.max_text_length,
            pooling=config.text_pooling,
            use_lora=config.use_lora,
            lora_r=config.lora_r,
            lora_alpha=config.lora_alpha,
        )
    elif config.model_type == "stat_only":
        from ..models.baselines import StatisticalEncoder
        return StatisticalEncoder(
            input_dim=18,
            projection_dim=config.projection_dim,
            hidden_dim=128,
            num_layers=3,
        )
    else:
        raise ValueError(f"Unknown model type: {config.model_type}")


def encode_batch(model, datasets_list: list, config: TrainingConfig, device) -> torch.Tensor:
    """Encode a batch of datasets using the model.

    Handles different model types (temporal_only, text_only, dual, stat_only).
    Supports micro-batching to reduce peak memory usage.
    """
    micro_batch = config.encode_micro_batch if config.encode_micro_batch > 0 else len(datasets_list)

    if micro_batch >= len(datasets_list):
        return _encode_single_batch(model, datasets_list, config, device)

    # Micro-batching: split into smaller chunks
    all_embs = []
    for i in range(0, len(datasets_list), micro_batch):
        chunk = datasets_list[i:i + micro_batch]
        emb = _encode_single_batch(model, chunk, config, device)
        all_embs.append(emb)
    return torch.cat(all_embs, dim=0)


def _encode_single_batch(model, datasets_list: list, config: TrainingConfig, device) -> torch.Tensor:
    """Encode a single (micro) batch of datasets."""
    if config.model_type in ("dual", "temporal_only"):
        ts_batch = prepare_temporal_batch(
            datasets_list, max_length=config.max_ts_length, device=device
        )
    else:
        ts_batch = None

    if config.model_type in ("dual", "text_only"):
        text_batch = prepare_text_batch(
            datasets_list, model.text_encoder.tokenizer if hasattr(model, "text_encoder") else model.tokenizer,
            max_length=config.max_text_length, device=device,
        )
    else:
        text_batch = None

    if config.model_type == "stat_only" or config.model_type == "dual":
        from ..data.dataset import prepare_stat_features_batch
        stat_batch = prepare_stat_features_batch(datasets_list, device=device)
    else:
        stat_batch = None

    if config.model_type == "dual":
        return model(
            time_series=ts_batch,
            input_ids=text_batch["input_ids"],
            attention_mask=text_batch["attention_mask"],
            meta_features=stat_batch,
        )
    elif config.model_type == "temporal_only":
        return model(time_series=ts_batch)
    elif config.model_type == "text_only":
        return model(
            input_ids=text_batch["input_ids"],
            attention_mask=text_batch["attention_mask"],
        )
    elif config.model_type == "stat_only":
        return model(stat_features=stat_batch)
    else:
        raise ValueError(f"Unknown model type: {config.model_type}")


def train(config: TrainingConfig) -> TrainingResult:
    """Main training function.

    Parameters
    ----------
    config : TrainingConfig
        Training configuration.

    Returns
    -------
    TrainingResult
        Training results with best metrics and history.
    """
    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- Load data ---
    data_dir = Path(config.data_dir)
    datasets_path = data_dir / config.datasets_file
    triplets_path = data_dir / config.triplets_file

    print(f"Loading datasets from {datasets_path}...")
    all_datasets = load_benchmark_datasets(datasets_path)
    print(f"Loaded {len(all_datasets)} datasets")

    # Split into train/val/test
    train_datasets, val_datasets, test_datasets = split_datasets(
        all_datasets, train_frac=0.7, val_frac=0.15, seed=config.seed
    )
    print(f"Split: train={len(train_datasets)}, val={len(val_datasets)}, test={len(test_datasets)}")

    # Build listwise data if needed
    use_listwise = config.loss_type in ("listwise", "multi_task")
    use_contrastive = config.loss_type in ("contrastive", "multi_task")

    if use_listwise:
        print("Building listwise training data...")
        train_listwise = build_listwise_data(
            train_datasets,
            list_size=config.list_size,
            n_lists_per_query=config.n_lists_per_query,
            seed=config.seed,
        )
        val_listwise = build_listwise_data(
            val_datasets,
            list_size=config.list_size,
            n_lists_per_query=config.n_lists_per_query,
            seed=config.seed + 1,
        )
        print(f"Listwise data: train={len(train_listwise)}, val={len(val_listwise)}")

    # --- Create model ---
    print(f"Creating {config.model_type} model...")
    model = create_model(config)
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # --- Setup optimizer and scheduler ---
    param_groups = get_optimizer_grouped_parameters(
        model,
        llm_lr=config.llm_lr,
        encoder_lr=config.encoder_lr,
        weight_decay=config.weight_decay,
    )
    optimizer = torch.optim.AdamW(param_groups)

    # Estimate total steps
    if use_contrastive:
        n_samples = min(config.max_train_samples or len(SelectionTripletDataset(
            datasets_path, triplets_path, max_samples=config.max_train_samples
        )), 100000)  # estimate
    else:
        n_samples = len(train_listwise) if use_listwise else len(train_datasets) * config.n_lists_per_query

    steps_per_epoch = max(1, n_samples // config.batch_size)
    total_steps = steps_per_epoch * config.num_epochs
    print(f"Estimated training steps: {total_steps} ({steps_per_epoch}/epoch)")

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=config.warmup_steps,
        num_training_steps=total_steps,
    )

    # --- Setup data loaders ---
    if use_contrastive:
        train_triplet_dataset = SelectionTripletDataset(
            datasets_path, triplets_path,
            max_samples=config.max_train_samples,
            seed=config.seed,
        )
        # Filter to only train dataset IDs
        train_ids = {ds.dataset_id for ds in train_datasets}
        train_triplet_dataset.triplets = [
            t for t in train_triplet_dataset.triplets
            if t["query_id"] in train_ids and t["positive_id"] in train_ids and t["negative_id"] in train_ids
        ]
        print(f"Train triplets (filtered): {len(train_triplet_dataset)}")

        train_triplet_loader = DataLoader(
            train_triplet_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            collate_fn=collate_triplet,
            drop_last=True,
        )

    if use_listwise:
        train_listwise_dataset = SelectionListwiseDataset(datasets_path, train_listwise)
        train_listwise_loader = DataLoader(
            train_listwise_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            collate_fn=collate_listwise,
            drop_last=True,
        )

    # --- Output dir ---
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save config
    with open(output_dir / "config.json", "w") as f:
        json.dump(asdict(config), f, indent=2, default=str)

    # --- Training loop ---
    result = TrainingResult()
    global_step = 0
    best_metric = 0.0  # Higher NDCG = better

    model.train()

    for epoch in range(config.num_epochs):
        epoch_start = time.time()
        epoch_losses = {"total": 0.0, "contrastive": 0.0, "listwise": 0.0}
        n_batches = 0

        # Choose primary data loader
        if use_contrastive:
            primary_loader = train_triplet_loader
        else:
            primary_loader = train_listwise_loader

        # Create iterator for secondary loader
        if use_contrastive and use_listwise:
            listwise_iter = iter(train_listwise_loader)

        pbar = tqdm(primary_loader, desc=f"Epoch {epoch + 1}/{config.num_epochs}")
        for batch_idx, batch in enumerate(pbar):
            # --- Forward pass ---
            # Zero grad at the start of each accumulation cycle
            if batch_idx % config.grad_accum_steps == 0:
                optimizer.zero_grad()

            total_loss = torch.tensor(0.0, device=device)
            batch_losses = {}

            # Use autocast for bf16 mixed precision
            if config.use_bf16 and device.type == "cuda":
                autocast_ctx = torch.cuda.amp.autocast(dtype=torch.bfloat16)
            else:
                from contextlib import nullcontext
                autocast_ctx = nullcontext()

            with autocast_ctx:
                if use_contrastive:
                    # Contrastive triplet forward
                    query_emb = encode_batch(model, batch["query"], config, device)
                    pos_emb = encode_batch(model, batch["positive"], config, device)
                    neg_emb = encode_batch(model, batch["negative"], config, device)

                    l_contrastive = contrastive_triplet_loss(
                        query_emb, pos_emb, neg_emb,
                        temperature=config.contrastive_temperature,
                    )
                    batch_losses["contrastive"] = float(l_contrastive.item())

                    if config.loss_type == "contrastive":
                        total_loss = l_contrastive
                    else:
                        # multi_task: also compute listwise loss
                        try:
                            listwise_batch = next(listwise_iter)
                        except StopIteration:
                            listwise_iter = iter(train_listwise_loader)
                            listwise_batch = next(listwise_iter)

                        lw_query_emb = encode_batch(model, listwise_batch["query"], config, device)

                        # Encode all candidates
                        list_size = config.list_size
                        all_candidates = []
                        for candidates in listwise_batch["candidates"]:
                            all_candidates.extend(candidates)
                        all_cand_embs = encode_batch(model, all_candidates, config, device)
                        cand_embs = all_cand_embs.view(config.batch_size, list_size, -1)

                        regrets = listwise_batch["regrets"].to(device)
                        l_listwise = listwise_regret_loss(
                            lw_query_emb, cand_embs, regrets,
                            temperature=config.listwise_temperature,
                            temperature_true=config.listwise_temperature_true,
                        )
                        batch_losses["listwise"] = float(l_listwise.item())

                        total_loss = (1.0 - config.listwise_lambda) * l_contrastive +                                      config.listwise_lambda * l_listwise

                elif use_listwise:
                    # Listwise only
                    query_emb = encode_batch(model, batch["query"], config, device)

                    list_size = config.list_size
                    all_candidates = []
                    for candidates in batch["candidates"]:
                        all_candidates.extend(candidates)
                    all_cand_embs = encode_batch(model, all_candidates, config, device)
                    cand_embs = all_cand_embs.view(config.batch_size, list_size, -1)

                    regrets = batch["regrets"].to(device)
                    l_listwise = listwise_regret_loss(
                        query_emb, cand_embs, regrets,
                        temperature=config.listwise_temperature,
                        temperature_true=config.listwise_temperature_true,
                    )
                    total_loss = l_listwise
                    batch_losses["listwise"] = float(l_listwise.item())

            # Scale loss for gradient accumulation
            if config.grad_accum_steps > 1:
                total_loss = total_loss / config.grad_accum_steps

            # --- Backward ---
            total_loss.backward()

            # Only step after accumulating gradients
            if (batch_idx + 1) % config.grad_accum_steps == 0 or (batch_idx + 1) == len(primary_loader):
                if config.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            # --- Track losses ---
            batch_losses["total"] = float(total_loss.item())
            for k, v in batch_losses.items():
                epoch_losses[k] = epoch_losses.get(k, 0.0) + v
            n_batches += 1
            global_step += 1

            # Update progress bar
            pbar.set_postfix({
                "loss": f"{total_loss.item():.4f}",
                "lr": f"{optimizer.param_groups[0]['lr']:.2e}",
            })

            # --- Periodic evaluation ---
            if global_step % config.eval_every_n_steps == 0 and global_step > 0:
                val_metrics = run_validation(
                    model, val_datasets, config, device,
                    prefix=f"step-{global_step}",
                )
                result.val_history.append({
                    "step": global_step,
                    "epoch": epoch + 1,
                    **val_metrics,
                })

                # Check if best
                ndcg5 = val_metrics.get("ndcg_at_5", 0.0)
                if ndcg5 > best_metric:
                    best_metric = ndcg5
                    save_checkpoint(
                        model, optimizer, scheduler,
                        epoch + 1, global_step, best_metric,
                        output_dir, is_best=True,
                    )
                    result.best_epoch = epoch + 1
                    result.best_step = global_step
                    result.best_val_ndcg_at_5 = ndcg5
                    result.best_val_ndcg_at_20 = val_metrics.get("ndcg_at_20", 0.0)
                    result.best_val_recall_at_5 = val_metrics.get("recall_at_5", 0.0)
                    result.best_val_top5_regret = val_metrics.get("top_5_avg_regret_mean", 1.0)
                    print(f"  -> New best! NDCG@5 = {ndcg5:.4f}")

                model.train()

        # --- End of epoch ---
        epoch_time = time.time() - epoch_start
        avg_losses = {k: v / max(1, n_batches) for k, v in epoch_losses.items()}
        result.train_loss_history.append({
            "epoch": epoch + 1,
            "step": global_step,
            **avg_losses,
        })
        print(f"\nEpoch {epoch + 1}/{config.num_epochs} complete in {epoch_time:.1f}s")
        print(f"  Avg loss: {avg_losses}")

        # Save latest
        save_checkpoint(
            model, optimizer, scheduler,
            epoch + 1, global_step, best_metric,
            output_dir, is_best=False,
        )

    # --- Final evaluation on test set ---
    print("\n=== Final evaluation on test set ===")
    # Load best model
    best_ckpt = output_dir / "checkpoint_best.pt"
    if best_ckpt.exists():
        load_checkpoint(model, best_ckpt, device=str(device))

    test_metrics = run_validation(model, test_datasets, config, device, prefix="test")
    print(f"Test results: {json.dumps(test_metrics, indent=2)}")

    # Save results
    result_dict = asdict(result)
    result_dict["test_metrics"] = test_metrics
    with open(output_dir / "results.json", "w") as f:
        json.dump(result_dict, f, indent=2, default=str)

    return result


def run_validation(
    model,
    datasets: list[BenchmarkDataset],
    config: TrainingConfig,
    device,
    *,
    prefix: str = "val",
) -> dict[str, float]:
    """Run retrieval evaluation on a dataset split.

    Returns dict of metric name -> value.
    """
    model.eval()

    # Encode all datasets
    all_embeddings = []
    batch_size = config.batch_size * 2  # Larger batch for eval

    with torch.no_grad():
        for i in range(0, len(datasets), batch_size):
            batch_datasets = datasets[i:i + batch_size]
            emb = encode_batch(model, batch_datasets, config, device)
            all_embeddings.append(emb.cpu().numpy())

    embeddings = np.concatenate(all_embeddings, axis=0)

    # Evaluate
    summary = evaluate_retrieval(datasets, embeddings)

    metrics = {
        "num_queries": summary.num_queries,
        "recall_at_1": summary.recall_at_1,
        "recall_at_3": summary.recall_at_3,
        "recall_at_5": summary.recall_at_5,
        "recall_at_10": summary.recall_at_10,
        "recall_at_20": summary.recall_at_20,
        "ndcg_at_5": summary.ndcg_at_5,
        "ndcg_at_10": summary.ndcg_at_10,
        "ndcg_at_20": summary.ndcg_at_20,
        "top_1_regret_mean": summary.top_1_regret_mean,
        "top_5_avg_regret_mean": summary.top_5_avg_regret_mean,
        "top_10_avg_regret_mean": summary.top_10_avg_regret_mean,
        "spearman_corr_mean": summary.spearman_corr_mean,
    }

    print(f"\n[{prefix}] Retrieval evaluation ({len(datasets)} queries):")
    print(f"  NDCG@5:  {metrics['ndcg_at_5']:.4f}  |  NDCG@20:  {metrics['ndcg_at_20']:.4f}")
    print(f"  R@5:     {metrics['recall_at_5']:.4f}  |  R@20:     {metrics['recall_at_20']:.4f}")
    print(f"  Top-5 avg regret: {metrics['top_5_avg_regret_mean']:.4f}")
    print(f"  Spearman: {metrics['spearman_corr_mean']:.4f}")

    return metrics
