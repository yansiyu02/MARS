#!/usr/bin/env python3
"""Auditable accelerated trainer for the Q2 multi-seed experiment.

The archived source tree is not modified. This wrapper keeps the archived
optimizer, scheduler, loss, checkpoint format, and validation cadence while:

* decoupling the fixed data split seed from the model/training seed;
* encoding query/positive/negative records in one larger forward pass;
* caching deterministic input preprocessing; and
* caching validation transfer-regret labels.
"""

from __future__ import annotations
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import ENCODER_SOURCE, PROJECT_ROOT, RUNTIME_ROOT, require_execution_opt_in

import json
import os
import runpy
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm


ROOT = Path(str(PROJECT_ROOT))
ENCODER_ROOT = ENCODER_SOURCE
TRAIN_SCRIPT = ENCODER_ROOT / "scripts/train.py"
sys.path.insert(0, str(RUNTIME_ROOT))

from selection_embed.data import dataset as dataset_module  # noqa: E402
from selection_embed.data.dataset import format_text_description  # noqa: E402
from selection_embed.eval import retrieval as retrieval_module  # noqa: E402
from selection_embed.models.text_encoder import TextEncoder  # noqa: E402
from selection_embed.training import trainer as tm  # noqa: E402


_original_text_encoder_init = TextEncoder.__init__
_original_temporal_batch = dataset_module.prepare_temporal_batch
_original_stat_batch = dataset_module.prepare_stat_features_batch
_temporal_cache: dict[tuple[int, str], torch.Tensor] = {}
_stat_cache: dict[str, torch.Tensor] = {}
_token_cache: dict[tuple[int, int, str], dict[str, list[int]]] = {}
_regret_cache: dict[tuple[str, ...], list[np.ndarray]] = {}


def memory_compatible_init(self: TextEncoder, *args, **kwargs) -> None:
    _original_text_encoder_init(self, *args, **kwargs)
    self.model.config.use_cache = False


def backbone_only_forward(
    self: TextEncoder,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    causal_model = self.model
    if hasattr(causal_model, "get_base_model"):
        causal_model = causal_model.get_base_model()
    backbone = getattr(causal_model, "model", None)
    if backbone is None:
        raise RuntimeError(
            f"Cannot locate transformer backbone under {type(causal_model).__name__}"
        )
    hidden_states = backbone(
        input_ids=input_ids,
        attention_mask=attention_mask,
        return_dict=True,
    ).last_hidden_state
    if self.pooling == "last":
        if attention_mask is None:
            pooled = hidden_states[:, -1, :]
        else:
            seq_lengths = (attention_mask.sum(dim=1) - 1).long()
            batch_indices = torch.arange(
                hidden_states.size(0), device=hidden_states.device
            ).long()
            pooled = hidden_states[batch_indices, seq_lengths]
    elif self.pooling == "mean":
        if attention_mask is None:
            pooled = hidden_states.mean(dim=1)
        else:
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(
                min=1.0
            )
    elif self.pooling == "cls":
        pooled = hidden_states[:, 0, :]
    else:
        raise ValueError(f"Unknown pooling strategy: {self.pooling}")
    return F.normalize(self.projection(pooled), p=2, dim=1)


def cached_temporal_batch(
    datasets_list,
    *,
    max_length: int = 1024,
    device: torch.device | None = None,
):
    rows = []
    for ds in datasets_list:
        key = (max_length, ds.dataset_id)
        if key not in _temporal_cache:
            _temporal_cache[key] = _original_temporal_batch(
                [ds], max_length=max_length, device=None
            )[0].contiguous()
        rows.append(_temporal_cache[key])
    batch = torch.stack(rows)
    return batch.to(device) if device is not None else batch


def cached_stat_batch(datasets_list, *, device: torch.device | None = None):
    rows = []
    for ds in datasets_list:
        if ds.dataset_id not in _stat_cache:
            _stat_cache[ds.dataset_id] = _original_stat_batch([ds], device=None)[
                0
            ].contiguous()
        rows.append(_stat_cache[ds.dataset_id])
    batch = torch.stack(rows)
    return batch.to(device) if device is not None else batch


def cached_text_batch(
    datasets_list,
    tokenizer,
    *,
    max_length: int = 256,
    device: torch.device | None = None,
):
    records = []
    for ds in datasets_list:
        key = (id(tokenizer), max_length, ds.dataset_id)
        if key not in _token_cache:
            encoded = tokenizer(
                format_text_description(ds.meta_features),
                max_length=max_length,
                padding=False,
                truncation=True,
            )
            _token_cache[key] = {
                name: list(value)
                for name, value in encoded.items()
                if name in ("input_ids", "attention_mask")
            }
        records.append(_token_cache[key])
    encoded = tokenizer.pad(records, padding=True, return_tensors="pt")
    if device is not None:
        encoded = {name: value.to(device) for name, value in encoded.items()}
    return encoded


def _cached_regrets(datasets) -> list[np.ndarray]:
    key = tuple(ds.dataset_id for ds in datasets)
    if key not in _regret_cache:
        values = []
        for q_idx, query in enumerate(datasets):
            candidates = [ds for i, ds in enumerate(datasets) if i != q_idx]
            values.append(
                retrieval_module._transfer_regret_from_datasets(
                    query, candidates, top_k=5, metric="vus_pr"
                )
            )
        _regret_cache[key] = values
        print(f"Cached ground-truth regrets for {len(datasets)} queries")
    return _regret_cache[key]


def fast_validation(model, datasets, config, device, *, prefix: str = "val"):
    model.eval()
    embeddings = []
    eval_config = replace(config, encode_micro_batch=0)
    eval_batch_size = max(config.batch_size * 8, 32)
    with torch.no_grad():
        for start in range(0, len(datasets), eval_batch_size):
            embeddings.append(
                tm.encode_batch(
                    model,
                    datasets[start : start + eval_batch_size],
                    eval_config,
                    device,
                )
                .float()
                .cpu()
                .numpy()
            )
    embeddings_np = np.concatenate(embeddings)
    norms = np.linalg.norm(embeddings_np, axis=1, keepdims=True)
    normalized = embeddings_np / np.where(norms == 0, 1.0, norms)
    regrets_by_query = _cached_regrets(datasets)
    metric_rows: dict[str, list[float]] = {
        "recall_at_1": [],
        "recall_at_3": [],
        "recall_at_5": [],
        "recall_at_10": [],
        "recall_at_20": [],
        "ndcg_at_5": [],
        "ndcg_at_10": [],
        "ndcg_at_20": [],
        "top_1_regret_mean": [],
        "top_5_avg_regret_mean": [],
        "top_10_avg_regret_mean": [],
        "spearman_corr_mean": [],
    }
    for q_idx, regrets in enumerate(regrets_by_query):
        cand_idx = [i for i in range(len(datasets)) if i != q_idx]
        similarities = normalized[cand_idx] @ normalized[q_idx]
        order = np.argsort(-similarities)
        for k in (1, 3, 5, 10, 20):
            metric_rows[f"recall_at_{k}"].append(
                retrieval_module.recall_at_k(
                    regrets, order, k, low_regret_threshold=0.1
                )
            )
        for k in (5, 10, 20):
            metric_rows[f"ndcg_at_{k}"].append(
                retrieval_module.ndcg_at_k(regrets, order, k)
            )
        for k in (1, 5, 10):
            metric_rows[f"top_{k}_regret_mean" if k == 1 else f"top_{k}_avg_regret_mean"].append(
                retrieval_module.mean_top_k_regret(regrets, order, k)
            )
        metric_rows["spearman_corr_mean"].append(
            retrieval_module.spearman_correlation(regrets, similarities)
        )
    metrics = {"num_queries": len(datasets)}
    metrics.update(
        {name: float(np.mean(values)) for name, values in metric_rows.items()}
    )
    print(f"\n[{prefix}] Retrieval evaluation ({len(datasets)} queries):")
    print(
        f"  NDCG@5: {metrics['ndcg_at_5']:.4f} | "
        f"NDCG@20: {metrics['ndcg_at_20']:.4f}"
    )
    print(
        f"  R@5: {metrics['recall_at_5']:.4f} | "
        f"R@20: {metrics['recall_at_20']:.4f}"
    )
    return metrics


def accelerated_train(config):
    if config.loss_type != "contrastive":
        raise ValueError("The accelerated Q2 protocol supports contrastive loss only")
    split_seed = int(os.environ.get("MARS_SPLIT_SEED", "42"))
    tm.set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(config.data_dir)
    datasets_path = data_dir / config.datasets_file
    triplets_path = data_dir / config.triplets_file
    all_datasets = tm.load_benchmark_datasets(datasets_path)
    train_datasets, val_datasets, test_datasets = tm.split_datasets(
        all_datasets, train_frac=0.7, val_frac=0.15, seed=split_seed
    )
    print(
        f"Split seed={split_seed}: train={len(train_datasets)}, "
        f"val={len(val_datasets)}, test={len(test_datasets)}"
    )
    model = tm.create_model(config).to(device)
    print(
        f"Parameters: total={sum(p.numel() for p in model.parameters()):,}, "
        f"trainable={sum(p.numel() for p in model.parameters() if p.requires_grad):,}"
    )
    optimizer = torch.optim.AdamW(
        tm.get_optimizer_grouped_parameters(
            model,
            llm_lr=config.llm_lr,
            encoder_lr=config.encoder_lr,
            weight_decay=config.weight_decay,
        )
    )
    n_samples = min(
        config.max_train_samples
        or len(
            tm.SelectionTripletDataset(
                datasets_path,
                triplets_path,
                max_samples=config.max_train_samples,
            )
        ),
        100000,
    )
    steps_per_epoch = max(1, n_samples // config.batch_size)
    scheduler = tm.get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=config.warmup_steps,
        num_training_steps=steps_per_epoch * config.num_epochs,
    )
    triplets = tm.SelectionTripletDataset(
        datasets_path,
        triplets_path,
        max_samples=config.max_train_samples,
        seed=config.seed,
    )
    train_ids = {ds.dataset_id for ds in train_datasets}
    triplets.triplets = [
        row
        for row in triplets.triplets
        if row["query_id"] in train_ids
        and row["positive_id"] in train_ids
        and row["negative_id"] in train_ids
    ]
    print(f"Train triplets (filtered): {len(triplets)}")
    loader = DataLoader(
        triplets,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=tm.collate_triplet,
        drop_last=True,
    )
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(
        json.dumps(asdict(config), indent=2, default=str) + "\n"
    )
    protocol = {
        "schema_version": 1,
        "model_seed": config.seed,
        "split_seed": split_seed,
        "fused_triplet_forward": True,
        "cached_preprocessing": True,
        "cached_validation_regrets": True,
        "validation_cadence": config.eval_every_n_steps,
    }
    (output_dir / "accelerated_protocol.json").write_text(
        json.dumps(protocol, indent=2) + "\n"
    )

    result = tm.TrainingResult()
    global_step = 0
    best_metric = 0.0
    fused_config = replace(config, encode_micro_batch=0)
    model.train()
    for epoch in range(config.num_epochs):
        epoch_start = time.time()
        totals = {"total": 0.0, "contrastive": 0.0, "listwise": 0.0}
        n_batches = 0
        for batch_idx, batch in enumerate(
            tqdm(loader, desc=f"Epoch {epoch + 1}/{config.num_epochs}")
        ):
            if batch_idx % config.grad_accum_steps == 0:
                optimizer.zero_grad()
            with torch.amp.autocast(
                "cuda",
                dtype=torch.bfloat16,
                enabled=config.use_bf16 and device.type == "cuda",
            ):
                joined = batch["query"] + batch["positive"] + batch["negative"]
                joined_embeddings = tm.encode_batch(
                    model, joined, fused_config, device
                )
                query_emb, pos_emb, neg_emb = joined_embeddings.chunk(3, dim=0)
                contrastive = tm.contrastive_triplet_loss(
                    query_emb,
                    pos_emb,
                    neg_emb,
                    temperature=config.contrastive_temperature,
                )
                loss = contrastive / max(1, config.grad_accum_steps)
            loss.backward()
            if (batch_idx + 1) % config.grad_accum_steps == 0 or (
                batch_idx + 1
            ) == len(loader):
                if config.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), config.grad_clip
                    )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            totals["total"] += float(loss.item())
            totals["contrastive"] += float(contrastive.item())
            n_batches += 1
            global_step += 1
            if global_step % config.eval_every_n_steps == 0:
                val_metrics = fast_validation(
                    model,
                    val_datasets,
                    config,
                    device,
                    prefix=f"step-{global_step}",
                )
                result.val_history.append(
                    {"step": global_step, "epoch": epoch + 1, **val_metrics}
                )
                ndcg5 = val_metrics["ndcg_at_5"]
                if ndcg5 > best_metric:
                    best_metric = ndcg5
                    tm.save_checkpoint(
                        model,
                        optimizer,
                        scheduler,
                        epoch + 1,
                        global_step,
                        best_metric,
                        output_dir,
                        is_best=True,
                    )
                    result.best_epoch = epoch + 1
                    result.best_step = global_step
                    result.best_val_ndcg_at_5 = ndcg5
                    result.best_val_ndcg_at_20 = val_metrics["ndcg_at_20"]
                    result.best_val_recall_at_5 = val_metrics["recall_at_5"]
                    result.best_val_top5_regret = val_metrics[
                        "top_5_avg_regret_mean"
                    ]
                model.train()
        averages = {
            name: value / max(1, n_batches) for name, value in totals.items()
        }
        result.train_loss_history.append(
            {"epoch": epoch + 1, "step": global_step, **averages}
        )
        print(
            f"Epoch {epoch + 1}/{config.num_epochs} complete in "
            f"{time.time() - epoch_start:.1f}s"
        )
        tm.save_checkpoint(
            model,
            optimizer,
            scheduler,
            epoch + 1,
            global_step,
            best_metric,
            output_dir,
            is_best=False,
        )

    best_checkpoint = output_dir / "checkpoint_best.pt"
    if best_checkpoint.exists():
        tm.load_checkpoint(model, best_checkpoint, device=str(device))
    test_metrics = fast_validation(
        model, test_datasets, config, device, prefix="test"
    )
    result_dict = asdict(result)
    result_dict["test_metrics"] = test_metrics
    (output_dir / "results.json").write_text(
        json.dumps(result_dict, indent=2, default=str) + "\n"
    )
    return result


TextEncoder.__init__ = memory_compatible_init
TextEncoder.forward = backbone_only_forward
dataset_module.prepare_temporal_batch = cached_temporal_batch
dataset_module.prepare_stat_features_batch = cached_stat_batch
tm.prepare_temporal_batch = cached_temporal_batch
tm.prepare_text_batch = cached_text_batch
tm.train = accelerated_train
if __name__ == "__main__":
    require_execution_opt_in()
    runpy.run_path(str(TRAIN_SCRIPT), run_name="__main__")
