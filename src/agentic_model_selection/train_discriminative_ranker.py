"""Train a small discriminative MLP ranker for time-series anomaly detection model selection.

Takes meta_features + learnable candidate model embeddings and outputs a 0-1 fitness score.
Trained with pairwise ranking loss + pointwise regression auxiliary loss.

Usage:
    python -m agentic_model_selection.train_discriminative_ranker \
        --train_data /path/to/lm_training_data.jsonl \
        --test_data /path/to/lm_evaluation_data.jsonl \
        --output_dir outputs/discriminative_ranker_v1 \
        --gpu 2
"""

from __future__ import annotations

from .paths import data_dir

import argparse
import json
import math
import os
import random
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .data import parse_candidate_id, detector_family


# ---------------------------------------------------------------------------
# Data processing
# ---------------------------------------------------------------------------

NUMERIC_META_FEATURES = [
    "train_lens", "test_lens", "time_steps", "anomaly_rate",
    "trend", "seasonal", "stationary", "pattern", "shifting",
    "if_univariate",
]
# We'll also add dataset_name and size and type_value via one-hot / embedding
# but for the base MLP input we use 10 numeric + dataset embedding

CATEGORICAL_META_FEATURES = ["dataset_name", "size", "type_value"]


def _to_float(value: Any) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        return float(value)
    return 0.0


def extract_meta_features_numeric(sample: dict[str, Any]) -> np.ndarray:
    """Extract numeric meta features as a flat numpy array."""
    meta = sample.get("meta_features", {})
    feats = []
    for key in NUMERIC_META_FEATURES:
        feats.append(_to_float(meta.get(key, 0.0)))
    return np.array(feats, dtype=np.float32)


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            samples.append(json.loads(line))
    return samples


def build_model_vocab(samples_list: list[list[dict[str, Any]]]) -> dict[str, int]:
    """Build model name -> index mapping across multiple sample lists."""
    model_names = set()
    for samples in samples_list:
        for s in samples:
            model_names.update(s["candidate_vus_pr"].keys())
    sorted_models = sorted(model_names)
    return {name: i for i, name in enumerate(sorted_models)}


def build_dataset_vocab(samples_list: list[list[dict[str, Any]]]) -> dict[str, int]:
    """Build dataset name -> index mapping."""
    dataset_names = set()
    for samples in samples_list:
        for s in samples:
            dataset_names.add(s["meta_features"].get("dataset_name", "unknown"))
    return {name: i for i, name in enumerate(sorted(dataset_names))}


def build_size_vocab(samples_list: list[list[dict[str, Any]]]) -> dict[str, int]:
    size_values = set()
    for samples in samples_list:
        for s in samples:
            size_values.add(s["meta_features"].get("size", "medium"))
    return {v: i for i, v in enumerate(sorted(size_values))}


def build_type_vocab(samples_list: list[dict[str, Any]]) -> dict[str, int]:
    type_values = set()
    for s in samples_list:
        type_values.add(s["meta_features"].get("type_value", "unknown"))
    return {v: i for i, v in enumerate(sorted(type_values))}


def compute_feature_stats(samples: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """Compute mean and std of numeric meta features for normalization."""
    feats = np.stack([extract_meta_features_numeric(s) for s in samples])
    mean = feats.mean(axis=0)
    std = feats.std(axis=0)
    std[std < 1e-8] = 1.0  # avoid division by zero
    return mean, std


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class RankingDataset(Dataset):
    """Dataset for pairwise ranking. Each sample is a query with multiple candidates."""

    def __init__(
        self,
        samples: list[dict[str, Any]],
        model_vocab: dict[str, int],
        dataset_vocab: dict[str, int],
        size_vocab: dict[str, int],
        type_vocab: dict[str, int],
        feat_mean: np.ndarray,
        feat_std: np.ndarray,
        num_pairs_per_query: int = 32,
    ):
        self.samples = samples
        self.model_vocab = model_vocab
        self.dataset_vocab = dataset_vocab
        self.size_vocab = size_vocab
        self.type_vocab = type_vocab
        self.feat_mean = feat_mean
        self.feat_std = feat_std
        self.num_pairs_per_query = num_pairs_per_query

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self.samples[idx]
        meta = sample.get("meta_features", {})

        # Numeric features (normalized)
        numeric_feats = extract_meta_features_numeric(sample)
        numeric_feats = (numeric_feats - self.feat_mean) / self.feat_std

        # Categorical features as indices
        dataset_idx = self.dataset_vocab.get(meta.get("dataset_name", "unknown"), 0)
        size_idx = self.size_vocab.get(meta.get("size", "medium"), 0)
        type_idx = self.type_vocab.get(meta.get("type_value", "unknown"), 0)

        # Candidate model info
        cand_vus_pr = sample["candidate_vus_pr"]
        candidate_models = list(cand_vus_pr.keys())
        candidate_scores = np.array([float(cand_vus_pr[m]) for m in candidate_models], dtype=np.float32)
        candidate_indices = np.array([self.model_vocab.get(m, 0) for m in candidate_models], dtype=np.int64)

        # Sample pairs for pairwise ranking loss
        n = len(candidate_models)
        pairs_i = []
        pairs_j = []
        pair_labels = []  # +1 if model_i should be ranked higher than model_j, -1 otherwise

        if n >= 2:
            for _ in range(self.num_pairs_per_query):
                i, j = random.sample(range(n), 2)
                if candidate_scores[i] > candidate_scores[j]:
                    pairs_i.append(i)
                    pairs_j.append(j)
                    pair_labels.append(1.0)
                elif candidate_scores[j] > candidate_scores[i]:
                    pairs_i.append(j)
                    pairs_j.append(i)
                    pair_labels.append(1.0)
                # skip ties

        return {
            "numeric_feats": torch.from_numpy(numeric_feats.astype(np.float32)),
            "dataset_idx": torch.tensor(dataset_idx, dtype=torch.long),
            "size_idx": torch.tensor(size_idx, dtype=torch.long),
            "type_idx": torch.tensor(type_idx, dtype=torch.long),
            "candidate_indices": torch.from_numpy(candidate_indices),
            "candidate_scores": torch.from_numpy(candidate_scores),
            "pair_i": torch.tensor(pairs_i, dtype=torch.long) if pairs_i else torch.zeros(0, dtype=torch.long),
            "pair_j": torch.tensor(pairs_j, dtype=torch.long) if pairs_j else torch.zeros(0, dtype=torch.long),
            "pair_labels": torch.tensor(pair_labels, dtype=torch.float32) if pair_labels else torch.zeros(0, dtype=torch.float32),
            "num_candidates": n,
        }


def collate_ranking(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate variable-length candidate lists."""
    numeric_feats = torch.stack([b["numeric_feats"] for b in batch])
    dataset_idx = torch.stack([b["dataset_idx"] for b in batch])
    size_idx = torch.stack([b["size_idx"] for b in batch])
    type_idx = torch.stack([b["type_idx"] for b in batch])

    # Pad candidates
    max_cand = max(b["num_candidates"] for b in batch)
    batch_size = len(batch)
    candidate_indices = torch.zeros(batch_size, max_cand, dtype=torch.long)
    candidate_scores = torch.zeros(batch_size, max_cand, dtype=torch.float32)
    candidate_mask = torch.zeros(batch_size, max_cand, dtype=torch.bool)

    all_pair_query = []
    all_pair_i = []
    all_pair_j = []
    all_pair_labels = []

    for bi, b in enumerate(batch):
        n = b["num_candidates"]
        candidate_indices[bi, :n] = b["candidate_indices"]
        candidate_scores[bi, :n] = b["candidate_scores"]
        candidate_mask[bi, :n] = True

        # Adjust pair indices for padded tensor
        pi = b["pair_i"]
        pj = b["pair_j"]
        pl = b["pair_labels"]
        if len(pi) > 0:
            all_pair_query.extend([bi] * len(pi))
            all_pair_i.append(pi)
            all_pair_j.append(pj)
            all_pair_labels.append(pl)

    if all_pair_i:
        pair_query_idx = torch.tensor(all_pair_query, dtype=torch.long)
        pair_i = torch.cat(all_pair_i)
        pair_j = torch.cat(all_pair_j)
        pair_labels = torch.cat(all_pair_labels)
    else:
        pair_query_idx = torch.zeros(0, dtype=torch.long)
        pair_i = torch.zeros(0, dtype=torch.long)
        pair_j = torch.zeros(0, dtype=torch.long)
        pair_labels = torch.zeros(0, dtype=torch.float32)

    return {
        "numeric_feats": numeric_feats,
        "dataset_idx": dataset_idx,
        "size_idx": size_idx,
        "type_idx": type_idx,
        "candidate_indices": candidate_indices,
        "candidate_scores": candidate_scores,
        "candidate_mask": candidate_mask,
        "pair_query_idx": pair_query_idx,
        "pair_i": pair_i,
        "pair_j": pair_j,
        "pair_labels": pair_labels,
    }


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class DiscriminativeRanker(nn.Module):
    """Small MLP ranker that scores (query, candidate_model) pairs.

    Architecture:
        query_emb = [numeric_feats + dataset_emb + size_emb + type_emb]
        model_emb = learnable embedding per model
        concat -> MLP -> sigmoid -> score (0-1)
    """

    def __init__(
        self,
        num_numeric_feats: int,
        num_datasets: int,
        num_sizes: int,
        num_types: int,
        num_models: int,
        dataset_emb_dim: int = 8,
        size_emb_dim: int = 4,
        type_emb_dim: int = 4,
        model_emb_dim: int = 32,
        hidden_dim: int = 128,
        num_hidden_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.dataset_emb = nn.Embedding(num_datasets, dataset_emb_dim)
        self.size_emb = nn.Embedding(num_sizes, size_emb_dim)
        self.type_emb = nn.Embedding(num_types, type_emb_dim)
        self.model_emb = nn.Embedding(num_models, model_emb_dim)

        query_dim = num_numeric_feats + dataset_emb_dim + size_emb_dim + type_emb_dim
        input_dim = query_dim + model_emb_dim

        layers: list[nn.Module] = []
        prev_dim = input_dim
        for _ in range(num_hidden_layers):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(
        self,
        numeric_feats: torch.Tensor,
        dataset_idx: torch.Tensor,
        size_idx: torch.Tensor,
        type_idx: torch.Tensor,
        candidate_indices: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            numeric_feats: (B, num_numeric)
            dataset_idx: (B,)
            size_idx: (B,)
            type_idx: (B,)
            candidate_indices: (B, C)  C = max candidates per query

        Returns:
            scores: (B, C) in [0, 1]
        """
        B, C = candidate_indices.shape

        # Query embeddings: (B, query_dim)
        d_emb = self.dataset_emb(dataset_idx)
        s_emb = self.size_emb(size_idx)
        t_emb = self.type_emb(type_idx)
        query_emb = torch.cat([numeric_feats, d_emb, s_emb, t_emb], dim=-1)

        # Expand query to match candidates: (B, C, query_dim)
        query_expanded = query_emb.unsqueeze(1).expand(-1, C, -1)

        # Model embeddings: (B, C, model_emb_dim)
        m_emb = self.model_emb(candidate_indices)

        # Concat and score
        combined = torch.cat([query_expanded, m_emb], dim=-1)  # (B, C, input_dim)
        logits = self.mlp(combined).squeeze(-1)  # (B, C)
        scores = torch.sigmoid(logits)
        return scores


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------

def pairwise_margin_loss(
    scores: torch.Tensor,
    pair_query_idx: torch.Tensor,
    pair_i: torch.Tensor,
    pair_j: torch.Tensor,
    pair_labels: torch.Tensor,
    margin: float = 0.1,
) -> torch.Tensor:
    """Pairwise margin ranking loss.

    pair_labels = +1 means candidate at pair_i should rank higher than pair_j.
    """
    if len(pair_i) == 0:
        return torch.tensor(0.0, device=scores.device, requires_grad=True)

    scores_i = scores[pair_query_idx, pair_i]
    scores_j = scores[pair_query_idx, pair_j]
    # F.margin_ranking_loss: loss = max(0, -target * (x1 - x2) + margin)
    # where target=+1 means x1 should be ranked higher than x2
    loss = F.margin_ranking_loss(scores_i, scores_j, pair_labels, margin=margin)
    return loss


def listwise_loss(
    scores: torch.Tensor,
    candidate_scores: torch.Tensor,
    candidate_mask: torch.Tensor,
) -> torch.Tensor:
    """ListNet-style listwise loss (KL divergence between score distributions)."""
    B, C = scores.shape

    # Masked softmax
    scores_masked = scores.masked_fill(~candidate_mask, -1e9)
    pred_probs = F.softmax(scores_masked, dim=-1)

    # Target distribution: normalize VUS-PR scores
    target = candidate_scores.masked_fill(~candidate_mask, 0.0)
    target_sum = target.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    target_probs = target / target_sum
    # For numerical stability in log
    target_probs = target_probs.clamp(min=1e-8)
    target_probs = target_probs / target_probs.sum(dim=-1, keepdim=True)

    # KL divergence: target * (log(target) - log(pred))
    log_pred = torch.log(pred_probs.clamp(min=1e-8))
    log_target = torch.log(target_probs)
    kl = (target_probs * (log_target - log_pred)).sum(dim=-1)
    return kl.mean()


def pointwise_mse_loss(
    scores: torch.Tensor,
    candidate_scores: torch.Tensor,
    candidate_mask: torch.Tensor,
) -> torch.Tensor:
    """Pointwise MSE between predicted scores and normalized VUS-PR."""
    if not candidate_mask.any():
        return torch.tensor(0.0, device=scores.device, requires_grad=True)
    # Normalize VUS-PR per query to [0, 1]
    target_max = candidate_scores.max(dim=-1, keepdim=True).values.clamp(min=1e-8)
    target_norm = candidate_scores / target_max

    loss = F.mse_loss(scores[candidate_mask], target_norm[candidate_mask])
    return loss


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_ranker(
    model: DiscriminativeRanker,
    samples: list[dict[str, Any]],
    model_vocab: dict[str, int],
    dataset_vocab: dict[str, int],
    size_vocab: dict[str, int],
    type_vocab: dict[str, int],
    feat_mean: np.ndarray,
    feat_std: np.ndarray,
    device: torch.device,
    top_k: int = 5,
) -> dict[str, float]:
    """Evaluate the ranker on a list of samples.

    Returns NDCG@k, MRR, Hit@k, VUS-Regret, etc.
    """
    model.eval()

    ndcg_scores = []
    mrr_scores = []
    hit_scores = []
    vus_regret_scores = []
    top1_vus_pr_list = []
    oracle_top1_vus_pr_list = []

    for sample in samples:
        meta = sample.get("meta_features", {})

        # Build input
        numeric_feats = extract_meta_features_numeric(sample)
        numeric_feats = (numeric_feats - feat_mean) / feat_std
        numeric_tensor = torch.from_numpy(numeric_feats.astype(np.float32)).unsqueeze(0).to(device)

        dataset_idx = torch.tensor([dataset_vocab.get(meta.get("dataset_name", "unknown"), 0)], dtype=torch.long).to(device)
        size_idx = torch.tensor([size_vocab.get(meta.get("size", "medium"), 0)], dtype=torch.long).to(device)
        type_idx = torch.tensor([type_vocab.get(meta.get("type_value", "unknown"), 0)], dtype=torch.long).to(device)

        cand_vus_pr = sample["candidate_vus_pr"]
        candidate_models = list(cand_vus_pr.keys())
        candidate_indices = torch.tensor(
            [[model_vocab.get(m, 0) for m in candidate_models]],
            dtype=torch.long,
        ).to(device)

        # Forward
        scores = model(numeric_tensor, dataset_idx, size_idx, type_idx, candidate_indices)
        scores_np = scores.squeeze(0).cpu().numpy()

        # Rank candidates by predicted score
        ranked_indices = np.argsort(-scores_np)
        ranked_models = [candidate_models[i] for i in ranked_indices]

        # Oracle ranking by VUS-PR
        oracle_scores = np.array([float(cand_vus_pr[m]) for m in candidate_models])
        oracle_ranked_indices = np.argsort(-oracle_scores)
        oracle_ranked_models = [candidate_models[i] for i in oracle_ranked_indices]

        oracle_rank = {m: i + 1 for i, m in enumerate(oracle_ranked_models)}

        # NDCG@k
        k = min(top_k, len(ranked_models))
        dcg = 0.0
        for i in range(k):
            rank_pos = oracle_rank.get(ranked_models[i], len(oracle_rank))
            rel = 1.0 / math.log2(rank_pos + 1)
            dcg += rel / math.log2(i + 2)

        idcg = 0.0
        for i in range(k):
            rel = 1.0 / math.log2(i + 1 + 1)
            idcg += rel / math.log2(i + 2)

        ndcg = dcg / idcg if idcg > 0 else 0.0
        ndcg_scores.append(ndcg)

        # MRR (using top-k as relevant set)
        mrr = 0.0
        for i, m in enumerate(ranked_models):
            if m in set(oracle_ranked_models[:top_k]):
                mrr = 1.0 / (i + 1)
                break
        mrr_scores.append(mrr)

        # Hit@k
        hit = float(bool(set(ranked_models[:top_k]) & set(oracle_ranked_models[:top_k])))
        hit_scores.append(hit)

        # VUS-Regret: oracle top-1 VUS-PR minus predicted top-1 VUS-PR
        oracle_top1_vus_pr = float(cand_vus_pr[oracle_ranked_models[0]])
        predicted_top1_vus_pr = float(cand_vus_pr[ranked_models[0]])
        vus_regret = max(0.0, oracle_top1_vus_pr - predicted_top1_vus_pr)
        vus_regret_scores.append(vus_regret)
        top1_vus_pr_list.append(predicted_top1_vus_pr)
        oracle_top1_vus_pr_list.append(oracle_top1_vus_pr)

    return {
        "ndcg_at_5": float(np.mean(ndcg_scores)),
        "mrr": float(np.mean(mrr_scores)),
        "hit_at_5": float(np.mean(hit_scores)),
        "vus_regret": float(np.mean(vus_regret_scores)),
        "mean_top1_vus_pr": float(np.mean(top1_vus_pr_list)),
        "mean_oracle_top1_vus_pr": float(np.mean(oracle_top1_vus_pr_list)),
        "num_samples": len(samples),
    }


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(args: argparse.Namespace) -> dict[str, Any]:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Set device
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu")
    print(f"Using device: {device}")

    # Load data
    print("Loading training data...")
    train_samples = load_jsonl(args.train_data)
    print(f"  Loaded {len(train_samples)} training samples")

    print("Loading test data...")
    test_samples_all = load_jsonl(args.test_data)
    print(f"  Loaded {len(test_samples_all)} test samples")

    # If test_400_stratified file exists, use it; otherwise sample 400
    test_400_path = Path(args.test_400_path)
    if test_400_path.exists():
        print(f"Loading 400 stratified test set from {test_400_path}...")
        test_400_samples = load_jsonl(str(test_400_path))
    else:
        # Stratified sample of 400
        print("Creating 400 stratified test sample...")
        by_dataset: dict[str, list[dict]] = {}
        for s in test_samples_all:
            ds = s["meta_features"].get("dataset_name", "unknown")
            by_dataset.setdefault(ds, []).append(s)
        test_400_samples = []
        total = 400
        # Proportional allocation
        sizes = {k: len(v) for k, v in by_dataset.items()}
        total_test = sum(sizes.values())
        for ds, samples in by_dataset.items():
            n = max(1, int(total * len(samples) / total_test))
            test_400_samples.extend(random.sample(samples, min(n, len(samples))))
        # Adjust to exactly 400
        if len(test_400_samples) > 400:
            test_400_samples = random.sample(test_400_samples, 400)
        random.shuffle(test_400_samples)

    print(f"  Test set (400 stratified): {len(test_400_samples)} samples")

    # Split training into train/val by dataset group
    print("Splitting training data into train/val (by dataset group)...")
    dataset_groups: dict[str, list[dict]] = {}
    for s in train_samples:
        ds = s["meta_features"].get("dataset_name", "unknown")
        dataset_groups.setdefault(ds, []).append(s)

    # Use some dataset groups as validation (leave-one-dataset-group-out style)
    # We'll use a split: 80% of groups for train, 20% for val
    group_names = sorted(dataset_groups.keys())
    random.seed(args.seed + 1)
    random.shuffle(group_names)
    n_val_groups = max(1, int(len(group_names) * 0.2))
    val_groups = set(group_names[:n_val_groups])
    train_groups = set(group_names[n_val_groups:])

    train_split = []
    val_split = []
    for s in train_samples:
        ds = s["meta_features"].get("dataset_name", "unknown")
        if ds in val_groups:
            val_split.append(s)
        else:
            train_split.append(s)

    print(f"  Train split: {len(train_split)} samples (groups: {sorted(train_groups)})")
    print(f"  Val split: {len(val_split)} samples (groups: {sorted(val_groups)})")

    # Build vocabularies
    model_vocab = build_model_vocab([train_samples, test_samples_all])
    dataset_vocab = build_dataset_vocab([train_samples, test_samples_all])
    size_vocab = build_size_vocab([train_samples, test_samples_all])
    type_vocab_train = build_type_vocab(train_samples)
    # Extend type vocab with test types
    type_vocab_test = build_type_vocab(test_samples_all)
    all_types = set(type_vocab_train.keys()) | set(type_vocab_test.keys())
    type_vocab = {v: i for i, v in enumerate(sorted(all_types))}

    print(f"\nVocabularies:")
    print(f"  Models: {len(model_vocab)}")
    print(f"  Datasets: {len(dataset_vocab)}")
    print(f"  Sizes: {len(size_vocab)}")
    print(f"  Types: {len(type_vocab)}")

    # Compute feature normalization stats from training split only
    feat_mean, feat_std = compute_feature_stats(train_split)
    print(f"\nFeature stats (numeric):")
    for i, name in enumerate(NUMERIC_META_FEATURES):
        print(f"  {name}: mean={feat_mean[i]:.4f}, std={feat_std[i]:.4f}")

    # Build datasets
    train_dataset = RankingDataset(
        train_split, model_vocab, dataset_vocab, size_vocab, type_vocab,
        feat_mean, feat_std, num_pairs_per_query=args.pairs_per_query,
    )
    val_dataset = RankingDataset(
        val_split, model_vocab, dataset_vocab, size_vocab, type_vocab,
        feat_mean, feat_std, num_pairs_per_query=args.pairs_per_query,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_ranking, num_workers=args.num_workers,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        collate_fn=collate_ranking, num_workers=args.num_workers,
    )

    # Build model
    model = DiscriminativeRanker(
        num_numeric_feats=len(NUMERIC_META_FEATURES),
        num_datasets=len(dataset_vocab),
        num_sizes=len(size_vocab),
        num_types=len(type_vocab),
        num_models=len(model_vocab),
        dataset_emb_dim=args.dataset_emb_dim,
        size_emb_dim=args.size_emb_dim,
        type_emb_dim=args.type_emb_dim,
        model_emb_dim=args.model_emb_dim,
        hidden_dim=args.hidden_dim,
        num_hidden_layers=args.num_hidden_layers,
        dropout=args.dropout,
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel parameters: {num_params:,} total, {trainable_params:,} trainable")

    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Training loop
    best_val_ndcg = 0.0
    best_epoch = 0
    history = []

    print(f"\nStarting training for {args.epochs} epochs...")
    print(f"  Loss weights: pairwise={args.w_pairwise}, listwise={args.w_listwise}, pointwise={args.w_pointwise}")
    print("=" * 70)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_pairwise = 0.0
        total_listwise = 0.0
        total_pointwise = 0.0
        num_batches = 0

        epoch_start = time.time()

        for batch in train_loader:
            numeric_feats = batch["numeric_feats"].to(device)
            dataset_idx = batch["dataset_idx"].to(device)
            size_idx = batch["size_idx"].to(device)
            type_idx = batch["type_idx"].to(device)
            candidate_indices = batch["candidate_indices"].to(device)
            candidate_scores = batch["candidate_scores"].to(device)
            candidate_mask = batch["candidate_mask"].to(device)
            pair_query_idx = batch["pair_query_idx"].to(device)
            pair_i = batch["pair_i"].to(device)
            pair_j = batch["pair_j"].to(device)
            pair_labels = batch["pair_labels"].to(device)

            optimizer.zero_grad()

            scores = model(numeric_feats, dataset_idx, size_idx, type_idx, candidate_indices)

            # Compute losses
            l_pair = pairwise_margin_loss(scores, pair_query_idx, pair_i, pair_j, pair_labels, margin=args.margin)
            l_list = listwise_loss(scores, candidate_scores, candidate_mask)
            l_point = pointwise_mse_loss(scores, candidate_scores, candidate_mask)

            loss = args.w_pairwise * l_pair + args.w_listwise * l_list + args.w_pointwise * l_point

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            total_pairwise += l_pair.item()
            total_listwise += l_list.item()
            total_pointwise += l_point.item()
            num_batches += 1

        scheduler.step()
        epoch_time = time.time() - epoch_start

        avg_loss = total_loss / max(num_batches, 1)
        avg_pair = total_pairwise / max(num_batches, 1)
        avg_list = total_listwise / max(num_batches, 1)
        avg_point = total_pointwise / max(num_batches, 1)

        # Evaluate on val split
        val_metrics = evaluate_ranker(
            model, val_split, model_vocab, dataset_vocab, size_vocab, type_vocab,
            feat_mean, feat_std, device, top_k=5,
        )

        train_metrics_sample = evaluate_ranker(
            model, train_split[:200], model_vocab, dataset_vocab, size_vocab, type_vocab,
            feat_mean, feat_std, device, top_k=5,
        )

        record = {
            "epoch": epoch,
            "loss": avg_loss,
            "pairwise_loss": avg_pair,
            "listwise_loss": avg_list,
            "pointwise_loss": avg_point,
            "train_ndcg": train_metrics_sample["ndcg_at_5"],
            "val_ndcg": val_metrics["ndcg_at_5"],
            "val_mrr": val_metrics["mrr"],
            "val_vus_regret": val_metrics["vus_regret"],
            "lr": scheduler.get_last_lr()[0],
            "time_s": epoch_time,
        }
        history.append(record)

        # Print
        if epoch % args.print_every == 0 or epoch == 1 or epoch == args.epochs:
            print(
                f"Epoch {epoch:3d}/{args.epochs} | "
                f"loss={avg_loss:.4f} (pair={avg_pair:.4f}, list={avg_list:.4f}, pt={avg_point:.4f}) | "
                f"train_NDCG={train_metrics_sample['ndcg_at_5']:.4f} | "
                f"val_NDCG={val_metrics['ndcg_at_5']:.4f} | "
                f"val_MRR={val_metrics['mrr']:.4f} | "
                f"val_Regret={val_metrics['vus_regret']:.4f} | "
                f"lr={scheduler.get_last_lr()[0]:.2e} | "
                f"{epoch_time:.1f}s"
            )

        # Save best
        if val_metrics["ndcg_at_5"] > best_val_ndcg:
            best_val_ndcg = val_metrics["ndcg_at_5"]
            best_epoch = epoch
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_ndcg": best_val_ndcg,
                "val_mrr": val_metrics["mrr"],
                "val_vus_regret": val_metrics["vus_regret"],
                "config": {
                    "num_numeric_feats": len(NUMERIC_META_FEATURES),
                    "num_datasets": len(dataset_vocab),
                    "num_sizes": len(size_vocab),
                    "num_types": len(type_vocab),
                    "num_models": len(model_vocab),
                    "dataset_emb_dim": args.dataset_emb_dim,
                    "size_emb_dim": args.size_emb_dim,
                    "type_emb_dim": args.type_emb_dim,
                    "model_emb_dim": args.model_emb_dim,
                    "hidden_dim": args.hidden_dim,
                    "num_hidden_layers": args.num_hidden_layers,
                    "dropout": args.dropout,
                },
                "vocab": {
                    "model_vocab": model_vocab,
                    "dataset_vocab": dataset_vocab,
                    "size_vocab": size_vocab,
                    "type_vocab": type_vocab,
                },
                "feat_stats": {
                    "mean": feat_mean.tolist(),
                    "std": feat_std.tolist(),
                    "feature_names": NUMERIC_META_FEATURES,
                },
            }
            torch.save(checkpoint, str(output_dir / "best_model.pt"))

    print("=" * 70)
    print(f"Best model: epoch {best_epoch}, val NDCG@5={best_val_ndcg:.4f}")

    # Load best model for final evaluation
    best_ckpt = torch.load(str(output_dir / "best_model.pt"), map_location=device)
    model.load_state_dict(best_ckpt["model_state_dict"])

    # Final evaluation on 400 stratified test set
    print(f"\nFinal evaluation on 400-stratified test set...")
    test_metrics = evaluate_ranker(
        model, test_400_samples, model_vocab, dataset_vocab, size_vocab, type_vocab,
        feat_mean, feat_std, device, top_k=5,
    )
    print(f"  NDCG@5:     {test_metrics['ndcg_at_5']:.4f}")
    print(f"  MRR:        {test_metrics['mrr']:.4f}")
    print(f"  Hit@5:      {test_metrics['hit_at_5']:.4f}")
    print(f"  VUS-Regret: {test_metrics['vus_regret']:.4f}")
    print(f"  Top-1 VUS-PR: {test_metrics['mean_top1_vus_pr']:.4f}")
    print(f"  Oracle Top-1: {test_metrics['mean_oracle_top1_vus_pr']:.4f}")

    # Also evaluate on full test set
    print(f"\nFinal evaluation on full test set ({len(test_samples_all)} samples)...")
    full_test_metrics = evaluate_ranker(
        model, test_samples_all, model_vocab, dataset_vocab, size_vocab, type_vocab,
        feat_mean, feat_std, device, top_k=5,
    )
    print(f"  NDCG@5:     {full_test_metrics['ndcg_at_5']:.4f}")
    print(f"  MRR:        {full_test_metrics['mrr']:.4f}")
    print(f"  Hit@5:      {full_test_metrics['hit_at_5']:.4f}")
    print(f"  VUS-Regret: {full_test_metrics['vus_regret']:.4f}")
    print(f"  Top-1 VUS-PR: {full_test_metrics['mean_top1_vus_pr']:.4f}")
    print(f"  Oracle Top-1: {full_test_metrics['mean_oracle_top1_vus_pr']:.4f}")

    # Save results
    results = {
        "best_epoch": best_epoch,
        "best_val_ndcg": best_val_ndcg,
        "num_params": num_params,
        "trainable_params": trainable_params,
        "train_split": len(train_split),
        "val_split": len(val_split),
        "val_groups": sorted(val_groups),
        "train_groups": sorted(train_groups),
        "test_400": test_metrics,
        "test_full": full_test_metrics,
        "history": history,
        "args": vars(args),
    }

    with open(output_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\nResults saved to {output_dir / 'results.json'}")
    print(f"Best model saved to {output_dir / 'best_model.pt'}")

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train_data",
        type=str,
        default=str(data_dir() / "lm_training_data.jsonl"),
    )
    parser.add_argument(
        "--test_data",
        type=str,
        default=str(data_dir() / "lm_evaluation_data.jsonl"),
    )
    parser.add_argument(
        "--test_400_path",
        type=str,
        default=str(data_dir() / "test_400_stratified.jsonl"),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/discriminative_ranker_v1",
    )
    parser.add_argument("--gpu", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)

    # Model architecture
    parser.add_argument("--dataset_emb_dim", type=int, default=8)
    parser.add_argument("--size_emb_dim", type=int, default=4)
    parser.add_argument("--type_emb_dim", type=int, default=4)
    parser.add_argument("--model_emb_dim", type=int, default=32)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_hidden_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)

    # Training
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--pairs_per_query", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=2)

    # Loss weights
    parser.add_argument("--w_pairwise", type=float, default=1.0)
    parser.add_argument("--w_listwise", type=float, default=1.0)
    parser.add_argument("--w_pointwise", type=float, default=0.5)
    parser.add_argument("--margin", type=float, default=0.1)

    # Logging
    parser.add_argument("--print_every", type=int, default=5)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
