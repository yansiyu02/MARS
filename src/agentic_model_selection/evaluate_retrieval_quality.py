"""Evaluate retrieval quality of selection embedding encoders.

Metrics:
- Recall@k (based on transfer regret: is a low-regret dataset in top-k?)
- NDCG@k (ranking quality relative to ground-truth regret order)
- Top-k average transfer regret (how good are the retrieved cases)
- Spearman rank correlation between similarity and -regret

Supports ablation comparisons:
- Baseline (single-channel) vs dual-channel
- Concat vs gate fusion
- Contrastive-only vs multi-task loss
- Full memory vs elite pool
"""

from __future__ import annotations

from .paths import chatts_repo

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .data import BenchmarkDataset, load_benchmark


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def recall_at_k(
    regrets: np.ndarray,
    predicted_ranks: np.ndarray,
    k: int,
    *,
    low_regret_threshold: float = 0.1,
) -> float:
    """Fraction of low-regret ground-truth datasets retrieved in top-k.

    A dataset is considered "relevant" if its transfer regret from the query
    is below ``low_regret_threshold``.  Recall@k is the fraction of relevant
    datasets that appear in the top-k predicted results.
    """
    if k >= len(regrets):
        return 1.0
    relevant_mask = regrets <= low_regret_threshold
    n_relevant = int(relevant_mask.sum())
    if n_relevant == 0:
        return 1.0  # no relevant items, vacuously true
    top_k_indices = set(predicted_ranks[:k].tolist())
    relevant_in_top_k = int(relevant_mask[list(top_k_indices)].sum())
    return relevant_in_top_k / n_relevant


def ndcg_at_k(
    regrets: np.ndarray,
    predicted_ranks: np.ndarray,
    k: int,
) -> float:
    """Normalized Discounted Cumulative Gain at k.

    Gain is defined as ``1 - regret`` (higher = better).
    Uses exponential discount: ``1 / log2(rank + 1)``.
    """
    k = min(k, len(regrets))
    if k <= 0:
        return 0.0

    gains = 1.0 - regrets  # higher is better

    # DCG of predicted ranking
    dcg = 0.0
    for i in range(k):
        idx = int(predicted_ranks[i])
        gain = float(gains[idx])
        dcg += gain / np.log2(i + 2)  # rank starts at 1

    # Ideal DCG (sorted by gain descending)
    ideal_order = np.argsort(-gains)
    idcg = 0.0
    for i in range(k):
        idx = int(ideal_order[i])
        gain = float(gains[idx])
        idcg += gain / np.log2(i + 2)

    if idcg < 1e-12:
        return 0.0
    return dcg / idcg


def mean_top_k_regret(
    regrets: np.ndarray,
    predicted_ranks: np.ndarray,
    k: int,
) -> float:
    """Average transfer regret of the top-k retrieved datasets."""
    k = min(k, len(regrets))
    if k <= 0:
        return float("nan")
    top_k_indices = predicted_ranks[:k]
    return float(np.mean(regrets[top_k_indices]))


def spearman_correlation(
    regrets: np.ndarray,
    similarities: np.ndarray,
) -> float:
    """Spearman rank correlation between similarity and -regret.

    Higher similarity should correspond to lower regret → positive correlation
    between similarity and (1 - regret).
    """
    if len(regrets) < 2:
        return 0.0
    from scipy.stats import spearmanr  # lazy import

    try:
        corr, _ = spearmanr(similarities, -regrets)
        return float(corr) if np.isfinite(corr) else 0.0
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------


def _transfer_regret_from_datasets(
    query: BenchmarkDataset,
    candidates: list[BenchmarkDataset],
    *,
    top_k: int = 5,
    metric: str = "vus_pr",
) -> np.ndarray:
    """Compute transfer regret from query to each candidate dataset."""
    regrets = np.zeros(len(candidates), dtype=np.float64)

    target_scores = [float(item.metrics.get(metric, 0.0) or 0.0) for item in query.candidates.values()]
    oracle_score = max(target_scores, default=0.0)
    if oracle_score <= 1e-12:
        return regrets

    query_top = query.top_candidates(top_k)

    for i, candidate in enumerate(candidates):
        transfer_score = max(
            (
                float(query.candidates.get(cand.candidate_id).metrics.get(metric, 0.0))
                if query.candidates.get(cand.candidate_id)
                else 0.0
            )
            for cand in candidate.ranked_candidates()[:top_k]
        )
        raw_regret = max(0.0, oracle_score - transfer_score)
        regrets[i] = min(raw_regret / oracle_score, 1.0)

    return regrets


def load_memory_datasets(args: argparse.Namespace) -> list[BenchmarkDataset]:
    """Load benchmark datasets for memory construction."""
    if args.benchmark.endswith(".jsonl"):
        datasets = load_benchmark(args.benchmark, max_records=args.max_datasets)
    else:
        # Assume it's a data dir with datasets.jsonl
        datasets_path = Path(args.benchmark) / "datasets.jsonl"
        datasets = load_benchmark(str(datasets_path), max_records=args.max_datasets)
    if not datasets:
        raise ValueError(f"No datasets loaded from {args.benchmark}")
    print(f"Loaded {len(datasets)} datasets from {args.benchmark}")
    return datasets


# ---------------------------------------------------------------------------
# Evaluation core
# ---------------------------------------------------------------------------


@dataclass
class RetrievalEvalResult:
    """Per-query retrieval evaluation result."""

    query_id: str
    num_candidates: int
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    recall_at_10: float
    recall_at_20: float
    ndcg_at_5: float
    ndcg_at_10: float
    ndcg_at_20: float
    top_1_regret: float
    top_5_avg_regret: float
    top_10_avg_regret: float
    spearman_corr: float


@dataclass
class RetrievalEvalSummary:
    """Aggregated retrieval evaluation summary."""

    num_queries: int
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    recall_at_10: float
    recall_at_20: float
    ndcg_at_5: float
    ndcg_at_10: float
    ndcg_at_20: float
    top_1_regret_mean: float
    top_5_avg_regret_mean: float
    top_10_avg_regret_mean: float
    spearman_corr_mean: float
    per_query_results: list[RetrievalEvalResult] = field(default_factory=list)


def evaluate_retrieval(
    datasets: list[BenchmarkDataset],
    embeddings: np.ndarray,
    *,
    top_k_list: list[int] | None = None,
    query_indices: list[int] | None = None,
    exclude_self: bool = True,
    low_regret_threshold: float = 0.1,
    metric: str = "vus_pr",
    transfer_top_k: int = 5,
) -> RetrievalEvalSummary:
    """Run leave-one-out retrieval evaluation on a dataset collection.

    For each query dataset:
    1. Compute embedding similarity to all other datasets
    2. Compute ground-truth transfer regret to all other datasets
    3. Compute retrieval quality metrics

    Args:
        datasets: List of benchmark datasets.
        embeddings: Embedding matrix, shape ``(n_datasets, dim)``.
        top_k_list: K values for recall/NDCG. Default: [1, 3, 5, 10, 20].
        query_indices: Which dataset indices to use as queries (default: all).
        exclude_self: Whether to exclude the query dataset from candidates.
        low_regret_threshold: Threshold for "relevant" in recall computation.
        metric: Performance metric name for regret computation.
        transfer_top_k: Top-k models used for transfer regret computation.

    Returns:
        Aggregated evaluation summary with per-query details.
    """
    if top_k_list is None:
        top_k_list = [1, 3, 5, 10, 20]
    if query_indices is None:
        query_indices = list(range(len(datasets)))

    # Normalize embeddings for cosine similarity
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    norm_emb = embeddings / norms

    results: list[RetrievalEvalResult] = []

    for q_idx in query_indices:
        query = datasets[q_idx]
        query_emb = norm_emb[q_idx]

        # Candidate indices
        if exclude_self:
            cand_indices = [i for i in range(len(datasets)) if i != q_idx]
        else:
            cand_indices = list(range(len(datasets)))

        if not cand_indices:
            continue

        cand_emb = norm_emb[cand_indices]
        similarities = cand_emb @ query_emb  # (n_candidates,)

        # Predicted ranking (highest similarity first)
        predicted_order = np.argsort(-similarities)  # indices into cand_indices array

        # Ground-truth regrets
        cand_datasets = [datasets[i] for i in cand_indices]
        regrets = _transfer_regret_from_datasets(
            query, cand_datasets, top_k=transfer_top_k, metric=metric
        )

        # Compute metrics
        def _recall(k: int) -> float:
            return recall_at_k(regrets, predicted_order, k, low_regret_threshold=low_regret_threshold)

        def _ndcg(k: int) -> float:
            return ndcg_at_k(regrets, predicted_order, k)

        def _avg_regret(k: int) -> float:
            return mean_top_k_regret(regrets, predicted_order, k)

        spearman = spearman_correlation(regrets, similarities)

        result = RetrievalEvalResult(
            query_id=query.dataset_id,
            num_candidates=len(cand_indices),
            recall_at_1=_recall(1),
            recall_at_3=_recall(3),
            recall_at_5=_recall(5),
            recall_at_10=_recall(10),
            recall_at_20=_recall(20),
            ndcg_at_5=_ndcg(5),
            ndcg_at_10=_ndcg(10),
            ndcg_at_20=_ndcg(20),
            top_1_regret=_avg_regret(1),
            top_5_avg_regret=_avg_regret(5),
            top_10_avg_regret=_avg_regret(10),
            spearman_corr=spearman,
        )
        results.append(result)

    if not results:
        return RetrievalEvalSummary(
            num_queries=0,
            recall_at_1=0.0, recall_at_3=0.0, recall_at_5=0.0,
            recall_at_10=0.0, recall_at_20=0.0,
            ndcg_at_5=0.0, ndcg_at_10=0.0, ndcg_at_20=0.0,
            top_1_regret_mean=0.0, top_5_avg_regret_mean=0.0, top_10_avg_regret_mean=0.0,
            spearman_corr_mean=0.0,
            per_query_results=[],
        )

    # Aggregate
    n = len(results)
    summary = RetrievalEvalSummary(
        num_queries=n,
        recall_at_1=float(np.mean([r.recall_at_1 for r in results])),
        recall_at_3=float(np.mean([r.recall_at_3 for r in results])),
        recall_at_5=float(np.mean([r.recall_at_5 for r in results])),
        recall_at_10=float(np.mean([r.recall_at_10 for r in results])),
        recall_at_20=float(np.mean([r.recall_at_20 for r in results])),
        ndcg_at_5=float(np.mean([r.ndcg_at_5 for r in results])),
        ndcg_at_10=float(np.mean([r.ndcg_at_10 for r in results])),
        ndcg_at_20=float(np.mean([r.ndcg_at_20 for r in results])),
        top_1_regret_mean=float(np.mean([r.top_1_regret for r in results])),
        top_5_avg_regret_mean=float(np.mean([r.top_5_avg_regret for r in results])),
        top_10_avg_regret_mean=float(np.mean([r.top_10_avg_regret for r in results])),
        spearman_corr_mean=float(np.mean([r.spearman_corr for r in results])),
        per_query_results=results,
    )
    return summary


# ---------------------------------------------------------------------------
# Comparison / ablation
# ---------------------------------------------------------------------------


def print_comparison_table(
    summaries: dict[str, RetrievalEvalSummary],
    *,
    metrics: list[str] | None = None,
) -> None:
    """Print a comparison table of multiple evaluation runs.

    Args:
        summaries: Dict mapping run name to evaluation summary.
        metrics: Which metrics to display. Defaults to a curated set.
    """
    if metrics is None:
        metrics = [
            "recall_at_5",
            "recall_at_10",
            "recall_at_20",
            "ndcg_at_5",
            "ndcg_at_10",
            "ndcg_at_20",
            "top_1_regret_mean",
            "top_5_avg_regret_mean",
            "spearman_corr_mean",
        ]

    # Header
    names = list(summaries.keys())
    col_width = max(len(n) for n in names + ["Metric"]) + 2

    print("\n" + "=" * (col_width + len(metrics) * 14))
    print(f"{'Metric':<{col_width}}", end="")
    for name in names:
        print(f"{name:>14}", end="")
    print()
    print("-" * (col_width + len(metrics) * 14))

    for metric in metrics:
        print(f"{metric:<{col_width}}", end="")
        for name in names:
            val = getattr(summaries[name], metric)
            print(f"{val:>14.4f}", end="")
        print()

    print("=" * (col_width + len(metrics) * 14))
    print(f"{'num_queries':<{col_width}}", end="")
    for name in names:
        print(f"{summaries[name].num_queries:>14}", end="")
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def add_encoder_args(parser: argparse.ArgumentParser, prefix: str = "") -> None:
    """Add encoder-related arguments to a parser."""
    p = prefix
    parser.add_argument(f"--{p}encoder_path", default=None,
                        help=f"[{prefix or 'main'}] Path containing projection.pt and ts_encoder.pt.")
    parser.add_argument(f"--{p}chatts_repo", default=str(chatts_repo()),
                        help=f"[{prefix or 'main'}] ChatTS repo path for importing encoder classes.")
    parser.add_argument(f"--{p}base_model_path", default=None,
                        help=f"[{prefix or 'main'}] Base ChatTS model path.")
    parser.add_argument(f"--{p}encoder_class", default="SelectionAwareChatTSEncoder",
                        choices=["SelectionAwareChatTSEncoder", "DualChannelSelectionEncoder"],
                        help=f"[{prefix or 'main'}] Encoder class to use.")
    parser.add_argument(f"--{p}fusion_mode", default="concat", choices=["concat", "gate"],
                        help=f"[{prefix or 'main'}] Dual-channel fusion mode (only for DualChannelSelectionEncoder).")
    parser.add_argument(f"--{p}device", default="cuda",
                        help=f"[{prefix or 'main'}] Device for encoder.")
    parser.add_argument(f"--{p}batch_size", type=int, default=8,
                        help=f"[{prefix or 'main'}] Encoding batch size.")
    parser.add_argument(f"--{p}max_ts_length", type=int, default=None,
                        help=f"[{prefix or 'main'}] Max time series length.")
    parser.add_argument(f"--{p}projection_dim", type=int, default=256,
                        help=f"[{prefix or 'main'}] Embedding dimension.")
    parser.add_argument(f"--{p}dtype", default="bfloat16",
                        choices=["float16", "bfloat16", "float32"],
                        help=f"[{prefix or 'main'}] Encoder dtype.")


def _load_embeddings_with_encoder(
    datasets: list[BenchmarkDataset],
    encoder_path: str,
    chatts_repo: str,
    base_model_path: str | None,
    encoder_class: str,
    fusion_mode: str,
    device: str,
    batch_size: int,
    max_ts_length: int | None,
    projection_dim: int,
    dtype: str,
) -> np.ndarray:
    """Load encoder and encode datasets into embeddings."""
    chatts_path = Path(chatts_repo)
    if str(chatts_path) not in sys.path:
        sys.path.insert(0, str(chatts_path))

    import torch
    from .embedding_memory import _dataset_to_encoder_record

    torch_dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[dtype]

    if encoder_class == "DualChannelSelectionEncoder":
        from chatts.selection_embedding.dual_channel_encoder import DualChannelSelectionEncoder
        model = DualChannelSelectionEncoder(
            base_model_path or encoder_path,
            projection_dim=projection_dim,
            fusion_mode=fusion_mode,
            train_llm=False,
            train_ts_encoder=False,
            max_ts_length=max_ts_length,
            torch_dtype=torch_dtype,
        )
    else:
        from chatts.selection_embedding.train import SelectionAwareChatTSEncoder
        model = SelectionAwareChatTSEncoder(
            base_model_path or encoder_path,
            projection_dim=projection_dim,
            train_llm=False,
            train_ts_encoder=False,
            max_ts_length=max_ts_length,
            torch_dtype=torch_dtype,
        )

    # Load weights
    enc_path = Path(encoder_path)
    state_device = "cpu"
    proj_path = enc_path / "projection.pt"
    ts_enc_path = enc_path / "ts_encoder.pt"

    if encoder_class == "DualChannelSelectionEncoder":
        # Try dual-channel specific weights first, fall back to baseline
        perc_path = enc_path / "perceptual_head.pt"
        cog_path = enc_path / "cognitive_head.pt"
        gate_path = enc_path / "gate_head.pt"
        if perc_path.exists() and cog_path.exists():
            model.perceptual_head.load_state_dict(torch.load(perc_path, map_location=state_device))
            model.cognitive_head.load_state_dict(torch.load(cog_path, map_location=state_device))
            if gate_path.exists() and fusion_mode == "gate":
                model.gate_head.load_state_dict(torch.load(gate_path, map_location=state_device))
        elif proj_path.exists():
            # Warm-start cognitive head from baseline
            model.load_baseline_projection(torch.load(proj_path, map_location=state_device))
    else:
        if proj_path.exists():
            model.projection.load_state_dict(torch.load(proj_path, map_location=state_device))

    if ts_enc_path.exists():
        model._get_ts_encoder().load_state_dict(torch.load(ts_enc_path, map_location=state_device))

    model.eval()
    model.to(torch.device(device))

    # Encode
    records = [_dataset_to_encoder_record(ds) for ds in datasets]
    all_embeddings = []
    dev = torch.device(device)
    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            batch = records[start:start + batch_size]
            emb = model.encode_records(batch, dev)
            all_embeddings.append(emb.detach().cpu().float().numpy())

    return np.concatenate(all_embeddings, axis=0)


def run_baseline_eval(args: argparse.Namespace) -> RetrievalEvalSummary:
    """Run evaluation with baseline (single-channel) encoder."""
    datasets = load_memory_datasets(args)

    if args.baseline_encoder_path:
        embeddings = _load_embeddings_with_encoder(
            datasets,
            encoder_path=args.baseline_encoder_path,
            chatts_repo=args.baseline_chatts_repo,
            base_model_path=args.baseline_base_model_path,
            encoder_class="SelectionAwareChatTSEncoder",
            fusion_mode="concat",
            device=args.baseline_device,
            batch_size=args.baseline_batch_size,
            max_ts_length=args.baseline_max_ts_length,
            projection_dim=args.baseline_projection_dim,
            dtype=args.baseline_dtype,
        )
    else:
        # Random baseline for quick sanity check
        rng = np.random.RandomState(args.seed)
        embeddings = rng.randn(len(datasets), args.baseline_projection_dim).astype(np.float32)
        embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)

    return evaluate_retrieval(
        datasets, embeddings,
        low_regret_threshold=args.low_regret_threshold,
        metric=args.metric,
        transfer_top_k=args.transfer_top_k,
    )


def run_dual_channel_eval(args: argparse.Namespace) -> RetrievalEvalSummary:
    """Run evaluation with dual-channel encoder."""
    datasets = load_memory_datasets(args)

    embeddings = _load_embeddings_with_encoder(
        datasets,
        encoder_path=args.dual_encoder_path or args.baseline_encoder_path,
        chatts_repo=args.dual_chatts_repo,
        base_model_path=args.dual_base_model_path,
        encoder_class="DualChannelSelectionEncoder",
        fusion_mode=args.dual_fusion_mode,
        device=args.dual_device,
        batch_size=args.dual_batch_size,
        max_ts_length=args.dual_max_ts_length,
        projection_dim=args.dual_projection_dim,
        dtype=args.dual_dtype,
    )

    return evaluate_retrieval(
        datasets, embeddings,
        low_regret_threshold=args.low_regret_threshold,
        metric=args.metric,
        transfer_top_k=args.transfer_top_k,
    )


def run_elite_eval(args: argparse.Namespace) -> RetrievalEvalSummary:
    """Run evaluation with elite pool memory."""
    datasets = load_memory_datasets(args)

    # Encode with baseline encoder (or whatever is configured)
    embeddings = _load_embeddings_with_encoder(
        datasets,
        encoder_path=args.encoder_path,
        chatts_repo=args.chatts_repo,
        base_model_path=args.base_model_path,
        encoder_class=args.encoder_class,
        fusion_mode=args.fusion_mode,
        device=args.device,
        batch_size=args.batch_size,
        max_ts_length=args.max_ts_length,
        projection_dim=args.projection_dim,
        dtype=args.dtype,
    )

    # Build elite pool
    from .elite_memory import build_elite_pool, consolidate_memory

    elite_indices, elite_stats = build_elite_pool(
        datasets, embeddings,
        top_fraction=args.elite_top_fraction,
        min_elite_count=args.elite_min_count,
        diversity_weight=args.elite_diversity_weight,
    )

    elite_datasets = [datasets[i] for i in elite_indices]
    elite_emb = embeddings[elite_indices].copy()

    if args.elite_consolidate:
        kept_local, elite_emb, cons_stats = consolidate_memory(
            elite_datasets, elite_emb,
            similarity_threshold=args.elite_consolidation_threshold,
        )
        elite_datasets = [elite_datasets[i] for i in kept_local]

    print(f"Elite pool: {elite_stats.original_size} -> {len(elite_datasets)} datasets "
          f"({len(elite_datasets)/elite_stats.original_size*100:.1f}%)")

    # Evaluate: use full dataset set as queries, but elite as retrieval corpus
    # Actually for fair comparison, we evaluate leave-one-out on the full set
    # but only retrieve from elite pool
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    norm_emb = embeddings / norms

    elite_norms = np.linalg.norm(elite_emb, axis=1, keepdims=True)
    elite_norms = np.where(elite_norms == 0, 1.0, elite_norms)
    elite_norm_emb = elite_emb / elite_norms

    # For each query (full dataset), compute similarity to elite corpus
    results = []
    for q_idx in range(len(datasets)):
        query = datasets[q_idx]
        # Check if query is in elite set (by dataset_id)
        qid = query.dataset_id
        elite_q_idx = None
        for i, ed in enumerate(elite_datasets):
            if ed.dataset_id == qid:
                elite_q_idx = i
                break

        # Similarities from query to all elite datasets
        similarities = elite_norm_emb @ norm_emb[q_idx]  # (n_elite,)
        regrets = np.zeros(len(elite_datasets), dtype=np.float64)

        # Compute ground truth regrets
        target_scores = [float(item.metrics.get(args.metric, 0.0) or 0.0) for item in query.candidates.values()]
        oracle_score = max(target_scores, default=0.0)
        if oracle_score > 1e-12:
            for i, ed in enumerate(elite_datasets):
                if elite_q_idx is not None and i == elite_q_idx:
                    regrets[i] = 0.0
                    continue
                transfer_score = max(
                    (
                        float(query.candidates.get(cand.candidate_id).metrics.get(args.metric, 0.0))
                        if query.candidates.get(cand.candidate_id)
                        else 0.0
                    )
                    for cand in ed.ranked_candidates()[:args.transfer_top_k]
                )
                raw_regret = max(0.0, oracle_score - transfer_score)
                regrets[i] = min(raw_regret / oracle_score, 1.0)

        predicted_order = np.argsort(-similarities)

        # Exclude self if present
        if elite_q_idx is not None:
            predicted_order = np.array([p for p in predicted_order if p != elite_q_idx])
            regrets_filtered = np.delete(regrets, elite_q_idx)
            # Re-index predicted_order
            predicted_order = np.array([p if p < elite_q_idx else p - 1 for p in predicted_order])
        else:
            regrets_filtered = regrets

        if len(regrets_filtered) == 0:
            continue

        result = RetrievalEvalResult(
            query_id=query.dataset_id,
            num_candidates=len(regrets_filtered),
            recall_at_1=recall_at_k(regrets_filtered, predicted_order, 1, low_regret_threshold=args.low_regret_threshold),
            recall_at_3=recall_at_k(regrets_filtered, predicted_order, 3, low_regret_threshold=args.low_regret_threshold),
            recall_at_5=recall_at_k(regrets_filtered, predicted_order, 5, low_regret_threshold=args.low_regret_threshold),
            recall_at_10=recall_at_k(regrets_filtered, predicted_order, 10, low_regret_threshold=args.low_regret_threshold),
            recall_at_20=recall_at_k(regrets_filtered, predicted_order, 20, low_regret_threshold=args.low_regret_threshold),
            ndcg_at_5=ndcg_at_k(regrets_filtered, predicted_order, 5),
            ndcg_at_10=ndcg_at_k(regrets_filtered, predicted_order, 10),
            ndcg_at_20=ndcg_at_k(regrets_filtered, predicted_order, 20),
            top_1_regret=mean_top_k_regret(regrets_filtered, predicted_order, 1),
            top_5_avg_regret=mean_top_k_regret(regrets_filtered, predicted_order, 5),
            top_10_avg_regret=mean_top_k_regret(regrets_filtered, predicted_order, 10),
            spearman_corr=spearman_correlation(regrets_filtered, similarities if elite_q_idx is None else np.delete(similarities, elite_q_idx)),
        )
        results.append(result)

    if not results:
        return RetrievalEvalSummary(
            num_queries=0, recall_at_1=0.0, recall_at_3=0.0, recall_at_5=0.0,
            recall_at_10=0.0, recall_at_20=0.0, ndcg_at_5=0.0, ndcg_at_10=0.0, ndcg_at_20=0.0,
            top_1_regret_mean=0.0, top_5_avg_regret_mean=0.0, top_10_avg_regret_mean=0.0,
            spearman_corr_mean=0.0, per_query_results=[],
        )

    n = len(results)
    return RetrievalEvalSummary(
        num_queries=n,
        recall_at_1=float(np.mean([r.recall_at_1 for r in results])),
        recall_at_3=float(np.mean([r.recall_at_3 for r in results])),
        recall_at_5=float(np.mean([r.recall_at_5 for r in results])),
        recall_at_10=float(np.mean([r.recall_at_10 for r in results])),
        recall_at_20=float(np.mean([r.recall_at_20 for r in results])),
        ndcg_at_5=float(np.mean([r.ndcg_at_5 for r in results])),
        ndcg_at_10=float(np.mean([r.ndcg_at_10 for r in results])),
        ndcg_at_20=float(np.mean([r.ndcg_at_20 for r in results])),
        top_1_regret_mean=float(np.mean([r.top_1_regret for r in results])),
        top_5_avg_regret_mean=float(np.mean([r.top_5_avg_regret for r in results])),
        top_10_avg_regret_mean=float(np.mean([r.top_10_avg_regret for r in results])),
        spearman_corr_mean=float(np.mean([r.spearman_corr for r in results])),
        per_query_results=results,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True,
                        help="Path to benchmark JSONL or data dir with datasets.jsonl.")
    parser.add_argument("--max_datasets", type=int, default=None,
                        help="Maximum number of datasets to load.")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--output_dir", default=None,
                        help="If set, save detailed results to this directory.")

    # Metric config
    parser.add_argument("--metric", default="vus_pr",
                        help="Performance metric for transfer regret.")
    parser.add_argument("--transfer_top_k", type=int, default=5,
                        help="Top-k models for transfer regret computation.")
    parser.add_argument("--low_regret_threshold", type=float, default=0.1,
                        help="Regret threshold for 'relevant' in recall computation.")

    # Mode
    parser.add_argument("--mode", default="single",
                        choices=["single", "compare", "ablation", "elite"],
                        help="Evaluation mode: single encoder, compare two encoders, full ablation, or elite pool test.")

    # Baseline encoder
    add_encoder_args(parser, prefix="baseline_")

    # Dual-channel encoder (for compare/ablation mode)
    add_encoder_args(parser, prefix="dual_")

    # Elite pool config
    parser.add_argument("--elite_top_fraction", type=float, default=0.5)
    parser.add_argument("--elite_min_count", type=int, default=10)
    parser.add_argument("--elite_diversity_weight", type=float, default=0.3)
    parser.add_argument("--elite_consolidate", action="store_true", default=True)
    parser.add_argument("--elite_consolidation_threshold", type=float, default=0.92)

    # Main encoder (for elite mode)
    add_encoder_args(parser, prefix="")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summaries: dict[str, RetrievalEvalSummary] = {}

    if args.mode == "single":
        if args.baseline_encoder_path:
            summary = run_baseline_eval(args)
            summaries["baseline"] = summary
        else:
            print("No encoder path specified. Use --baseline_encoder_path for single mode.")
            return
    elif args.mode == "compare":
        summaries["baseline"] = run_baseline_eval(args)
        if args.dual_encoder_path:
            summaries["dual_channel"] = run_dual_channel_eval(args)
        else:
            print("Warning: no --dual_encoder_path, comparing baseline only.")
    elif args.mode == "elite":
        if not args.encoder_path:
            print("Error: --encoder_path required for elite mode.")
            return
        summaries["full_memory"] = run_baseline_eval(args) if args.baseline_encoder_path else run_single_encoder_eval(args)
        summaries["elite_memory"] = run_elite_eval(args)
    elif args.mode == "ablation":
        # Full ablation: baseline vs dual-concat vs dual-gate vs elite
        if args.baseline_encoder_path:
            summaries["baseline"] = run_baseline_eval(args)
        if args.dual_encoder_path:
            args.dual_fusion_mode = "concat"
            summaries["dual_concat"] = run_dual_channel_eval(args)
            args.dual_fusion_mode = "gate"
            summaries["dual_gate"] = run_dual_channel_eval(args)

    # Print results
    print_comparison_table(summaries)

    # Save if output dir specified
    if args.output_dir:
        output_path = Path(args.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        for name, summary in summaries.items():
            safe_name = name.replace(" ", "_")
            # Summary JSON
            summary_dict = {k: v for k, v in asdict(summary).items() if k != "per_query_results"}
            (output_path / f"{safe_name}_summary.json").write_text(
                json.dumps(summary_dict, indent=2), encoding="utf-8"
            )
            # Per-query CSV
            csv_path = output_path / f"{safe_name}_per_query.csv"
            with csv_path.open("w") as f:
                if summary.per_query_results:
                    keys = list(asdict(summary.per_query_results[0]).keys())
                    f.write(",".join(keys) + "\n")
                    for r in summary.per_query_results:
                        vals = [str(getattr(r, k)) for k in keys]
                        f.write(",".join(vals) + "\n")
        print(f"\nDetailed results saved to {output_path}")


def run_single_encoder_eval(args: argparse.Namespace) -> RetrievalEvalSummary:
    """Run evaluation with a single encoder (used by elite mode)."""
    datasets = load_memory_datasets(args)
    embeddings = _load_embeddings_with_encoder(
        datasets,
        encoder_path=args.encoder_path,
        chatts_repo=args.chatts_repo,
        base_model_path=args.base_model_path,
        encoder_class=args.encoder_class,
        fusion_mode=args.fusion_mode,
        device=args.device,
        batch_size=args.batch_size,
        max_ts_length=args.max_ts_length,
        projection_dim=args.projection_dim,
        dtype=args.dtype,
    )
    return evaluate_retrieval(
        datasets, embeddings,
        low_regret_threshold=args.low_regret_threshold,
        metric=args.metric,
        transfer_top_k=args.transfer_top_k,
    )


if __name__ == "__main__":
    main()
