"""Dataset classes for selection embedding training.

Loads benchmark data from JSONL files and constructs:
- Triplet datasets (query, positive, negative) for contrastive learning
- Listwise datasets (query, ranked candidates, regrets) for listwise ranking

Compatible with data produced by ChatTS selection_embedding pipeline.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .features import extract_statistical_features, format_text_description


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class CandidatePerformance:
    """Performance of one detector/config on one benchmark dataset."""
    candidate_id: str
    model_name: str
    config: dict[str, Any]
    metrics: dict[str, float]
    local_rank: float


@dataclass
class BenchmarkDataset:
    """Aggregated benchmark information for one dataset."""
    dataset_id: str
    file_name: str
    time_series: Any
    meta_features: dict[str, Any]
    candidates: dict[str, CandidatePerformance] = field(default_factory=dict)
    _ranked_cache: list[CandidatePerformance] | None = field(default=None, init=False, repr=False)

    def ranked_candidates(self) -> list[CandidatePerformance]:
        if self._ranked_cache is not None:
            return self._ranked_cache
        self._ranked_cache = sorted(
            self.candidates.values(),
            key=lambda item: (item.local_rank, -float(item.metrics.get("vus_pr", 0.0))),
        )
        return self._ranked_cache

    def top_candidates(self, top_k: int) -> list[str]:
        return [item.candidate_id for item in self.ranked_candidates()[:top_k]]


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------

def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of dicts."""
    records = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def parse_candidate_id(candidate_id: str) -> tuple[str, dict[str, Any]]:
    """Split `ModelName_{json config}` into model name and configuration."""
    split_at = candidate_id.rfind("_{")
    if split_at < 0:
        return candidate_id, {}
    model_name = candidate_id[:split_at]
    raw_config = candidate_id[split_at + 1:]
    try:
        config = json.loads(raw_config)
    except json.JSONDecodeError:
        config = {}
    return model_name, config


def load_benchmark_datasets(datasets_path: str | Path) -> list[BenchmarkDataset]:
    """Load datasets from datasets.jsonl.

    Parameters
    ----------
    datasets_path : str or Path
        Path to datasets.jsonl file.

    Returns
    -------
    list[BenchmarkDataset]
        List of benchmark dataset objects.
    """
    records = read_jsonl(datasets_path)
    datasets = []
    for rec in records:
        candidates = {}
        for cand in rec.get("ranked_candidates", []):
            candidates[cand["candidate_id"]] = CandidatePerformance(
                candidate_id=cand["candidate_id"],
                model_name=cand.get("model_name", ""),
                config=cand.get("config", {}),
                metrics=cand.get("metrics", {}),
                local_rank=float(cand.get("local_rank", float("inf"))),
            )
        ds = BenchmarkDataset(
            dataset_id=rec["dataset_id"],
            file_name=rec.get("file_name", rec["dataset_id"]),
            time_series=rec.get("time_series", []),
            meta_features=rec.get("meta_features", {}),
            candidates=candidates,
        )
        datasets.append(ds)
    return datasets


# ---------------------------------------------------------------------------
# Transfer regret computation
# ---------------------------------------------------------------------------

def compute_transfer_regret(
    query: BenchmarkDataset,
    candidate: BenchmarkDataset,
    *,
    top_k: int = 5,
    metric: str = "vus_pr",
) -> float:
    """Compute transfer regret from query to candidate dataset.

    Transfer regret = 1 - (best transfer score / oracle score), where:
    - oracle_score = best model score on query dataset
    - transfer_score = best model score on query among top-k models from candidate

    Returns value in [0, 1]. Lower is better.
    """
    target_scores = [float(item.metrics.get(metric, 0.0) or 0.0)
                     for item in query.candidates.values()]
    oracle_score = max(target_scores, default=0.0)
    if oracle_score <= 1e-12:
        return 0.0

    transfer_score = 0.0
    for cand in candidate.ranked_candidates()[:top_k]:
        entry = query.candidates.get(cand.candidate_id)
        if entry:
            score = float(entry.metrics.get(metric, 0.0) or 0.0)
            transfer_score = max(transfer_score, score)

    raw_regret = max(0.0, oracle_score - transfer_score)
    return min(raw_regret / oracle_score, 1.0)


# ---------------------------------------------------------------------------
# Triplet dataset
# ---------------------------------------------------------------------------

class SelectionTripletDataset(Dataset):
    """Dataset yielding (query, positive, negative) triplets.

    Loads pre-computed triplets from triplets.jsonl.
    """

    def __init__(
        self,
        datasets_path: str | Path,
        triplets_path: str | Path,
        *,
        max_samples: int | None = None,
        seed: int = 42,
    ) -> None:
        datasets = load_benchmark_datasets(datasets_path)
        self.dataset_map = {ds.dataset_id: ds for ds in datasets}

        triplets = read_jsonl(triplets_path)
        rng = random.Random(seed)
        rng.shuffle(triplets)
        if max_samples is not None:
            triplets = triplets[:max_samples]
        self.triplets = triplets

    def __len__(self) -> int:
        return len(self.triplets)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        trip = self.triplets[idx]
        return {
            "query": self.dataset_map[trip["query_id"]],
            "positive": self.dataset_map[trip["positive_id"]],
            "negative": self.dataset_map[trip["negative_id"]],
            "positive_similarity": trip.get("positive_selection_similarity", 0.0),
            "negative_similarity": trip.get("negative_selection_similarity", 0.0),
            "negative_kind": trip.get("negative_kind", ""),
        }


# ---------------------------------------------------------------------------
# Listwise dataset
# ---------------------------------------------------------------------------

def build_listwise_data(
    datasets: list[BenchmarkDataset],
    *,
    list_size: int = 8,
    n_lists_per_query: int = 3,
    top_k: int = 5,
    metric: str = "vus_pr",
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build listwise training data from benchmark datasets.

    For each query dataset, constructs ranked lists of candidate datasets
    with ground-truth transfer regret labels.

    Uses stratified sampling: ensures a mix of good and bad candidates in each list.
    """
    rng = random.Random(seed)
    listwise_data = []

    # Precompute all pairwise regrets (n^2 but n=3453 so ~12M, fine for offline)
    # Actually we'll compute on the fly per query (3453 * list_size * n_lists ~ 80K ops)

    for q_idx, query in enumerate(datasets):
        # Compute regret to all other datasets
        regrets = []
        for c_idx, candidate in enumerate(datasets):
            if c_idx == q_idx:
                continue
            regret = compute_transfer_regret(query, candidate, top_k=top_k, metric=metric)
            regrets.append((c_idx, regret))

        if len(regrets) < list_size:
            continue

        # Sort by regret (best = lowest regret first)
        regrets_sorted = sorted(regrets, key=lambda x: x[1])

        for _ in range(n_lists_per_query):
            # Stratified sampling: pick from different quality buckets
            n = len(regrets_sorted)
            bucket_size = max(1, n // list_size)
            selected = []

            for i in range(list_size):
                start = i * bucket_size
                end = min(start + bucket_size, n)
                if start < end:
                    idx = rng.randint(start, end - 1)
                    selected.append(regrets_sorted[idx])

            # Shuffle the list
            rng.shuffle(selected)

            candidate_ids = [datasets[idx].dataset_id for idx, _ in selected]
            regret_values = [r for _, r in selected]
            # Selection similarity = 1 - regret
            selection_sims = [1.0 - r for r in regret_values]

            listwise_data.append({
                "query_id": query.dataset_id,
                "candidate_ids": candidate_ids,
                "regrets": regret_values,
                "selection_similarities": selection_sims,
            })

    rng.shuffle(listwise_data)
    return listwise_data


class SelectionListwiseDataset(Dataset):
    """Dataset yielding query + ranked candidate lists for listwise training."""

    def __init__(
        self,
        datasets_path: str | Path,
        listwise_data: list[dict[str, Any]],
        *,
        max_samples: int | None = None,
        seed: int = 42,
    ) -> None:
        datasets = load_benchmark_datasets(datasets_path)
        self.dataset_map = {ds.dataset_id: ds for ds in datasets}

        rng = random.Random(seed)
        data = list(listwise_data)
        rng.shuffle(data)
        if max_samples is not None:
            data = data[:max_samples]
        self.listwise = data

    def __len__(self) -> int:
        return len(self.listwise)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        entry = self.listwise[idx]
        return {
            "query": self.dataset_map[entry["query_id"]],
            "candidates": [self.dataset_map[cid] for cid in entry["candidate_ids"]],
            "regrets": entry["regrets"],
            "selection_similarities": entry.get("selection_similarities",
                                                [1.0 - r for r in entry["regrets"]]),
        }


def collate_listwise(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate listwise samples into a batch."""
    return {
        "query": [item["query"] for item in batch],
        "candidates": [item["candidates"] for item in batch],
        "regrets": torch.tensor(
            [item["regrets"] for item in batch], dtype=torch.float32
        ),
        "selection_similarities": torch.tensor(
            [item["selection_similarities"] for item in batch], dtype=torch.float32
        ),
    }


def collate_triplet(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate triplet samples into a batch."""
    return {
        "query": [item["query"] for item in batch],
        "positive": [item["positive"] for item in batch],
        "negative": [item["negative"] for item in batch],
        "positive_similarity": torch.tensor(
            [item["positive_similarity"] for item in batch], dtype=torch.float32
        ),
        "negative_similarity": torch.tensor(
            [item["negative_similarity"] for item in batch], dtype=torch.float32
        ),
    }


# ---------------------------------------------------------------------------
# Train/val/test split
# ---------------------------------------------------------------------------

def split_datasets(
    datasets: list[BenchmarkDataset],
    *,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    seed: int = 42,
) -> tuple[list[BenchmarkDataset], list[BenchmarkDataset], list[BenchmarkDataset]]:
    """Split datasets into train/val/test sets (stratified by dataset_name if possible)."""
    rng = random.Random(seed)

    # Group by dataset_name for stratified split
    groups: dict[str, list[BenchmarkDataset]] = {}
    for ds in datasets:
        name = ds.meta_features.get("dataset_name", "unknown")
        groups.setdefault(name, []).append(ds)

    train, val, test = [], [], []
    for name, group in groups.items():
        shuffled = list(group)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_train = max(1, int(n * train_frac))
        n_val = max(1, int(n * val_frac))
        n_test = n - n_train - n_val
        if n_test <= 0:
            n_test = 1
            n_train = n - n_val - n_test

        train.extend(shuffled[:n_train])
        val.extend(shuffled[n_train:n_train + n_val])
        test.extend(shuffled[n_train + n_val:])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


# ---------------------------------------------------------------------------
# Batch encoding helpers
# ---------------------------------------------------------------------------

def normalize_timeseries(
    time_series: Any,
    max_length: int | None = None,
) -> np.ndarray:
    """Normalize a time series to float32 and optionally truncate/pad."""
    arr = np.asarray(time_series, dtype=np.float32)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if max_length is not None:
        if len(arr) > max_length:
            indices = np.linspace(0, len(arr) - 1, max_length).astype(np.int64)
            arr = arr[indices]
    return arr


def prepare_temporal_batch(
    datasets_list: list[BenchmarkDataset],
    *,
    max_length: int = 1024,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Prepare a batch of time series tensors for the temporal encoder.

    Returns tensor of shape (B, 1, max_length).
    """
    batch = []
    for ds in datasets_list:
        ts = normalize_timeseries(ds.time_series, max_length=max_length)
        # Standardize each series
        std = float(np.std(ts))
        mean = float(np.mean(ts))
        if std > 1e-8:
            ts = (ts - mean) / std
        # Pad to max_length if needed
        if len(ts) < max_length:
            pad = np.zeros(max_length - len(ts), dtype=np.float32)
            ts = np.concatenate([ts, pad])
        batch.append(ts.reshape(1, -1))  # (1, max_length)

    tensor = torch.from_numpy(np.stack(batch, axis=0))  # (B, 1, max_length)
    if device is not None:
        tensor = tensor.to(device)
    return tensor


def prepare_text_batch(
    datasets_list: list[BenchmarkDataset],
    tokenizer,
    *,
    max_length: int = 256,
    device: torch.device | None = None,
) -> dict[str, torch.Tensor]:
    """Prepare a batch of text descriptions for the text encoder.

    Returns tokenizer output dict with input_ids and attention_mask.
    """
    texts = [format_text_description(ds.meta_features) for ds in datasets_list]
    encoded = tokenizer(
        texts,
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    if device is not None:
        encoded = {k: v.to(device) for k, v in encoded.items()}
    return encoded


def prepare_stat_features_batch(
    datasets_list: list[BenchmarkDataset],
    *,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Prepare a batch of statistical features.

    Returns tensor of shape (B, n_features).
    """
    from .features import features_to_tensor

    features_list = []
    for ds in datasets_list:
        ts = normalize_timeseries(ds.time_series)
        feats = extract_statistical_features(ts)
        features_list.append(feats)

    arr = features_to_tensor(features_list)
    tensor = torch.from_numpy(arr)
    if device is not None:
        tensor = tensor.to(device)
    return tensor
