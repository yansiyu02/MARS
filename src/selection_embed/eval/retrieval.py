"""Retrieval quality evaluation for selection embedding.

Metrics:
- Recall@k (fraction of low-regret datasets retrieved in top-k)
- NDCG@k (ranking quality relative to ground-truth regret order)
- Top-k average transfer regret (how good are the retrieved cases)
- Spearman rank correlation between similarity and -regret

Based on AgenticSelection's evaluate_retrieval_quality.py, adapted for
the standalone experiments repo.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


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


# ---------------------------------------------------------------------------
# Individual metrics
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
    is below ``low_regret_threshold``.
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

    # Ideal DCG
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

    Higher similarity should correspond to lower regret → positive correlation.
    """
    if len(regrets) < 2:
        return 0.0
    from scipy.stats import spearmanr

    try:
        corr, _ = spearmanr(similarities, -regrets)
        return float(corr) if np.isfinite(corr) else 0.0
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# Transfer regret computation
# ---------------------------------------------------------------------------

def _transfer_regret_from_datasets(
    query,
    candidates: list,
    *,
    top_k: int = 5,
    metric: str = "vus_pr",
) -> np.ndarray:
    """Compute transfer regret from query to each candidate dataset."""
    regrets = np.zeros(len(candidates), dtype=np.float64)

    target_scores = [float(item.metrics.get(metric, 0.0) or 0.0)
                     for item in query.candidates.values()]
    oracle_score = max(target_scores, default=0.0)
    if oracle_score <= 1e-12:
        return regrets

    for i, candidate in enumerate(candidates):
        transfer_score = 0.0
        for cand in candidate.ranked_candidates()[:top_k]:
            entry = query.candidates.get(cand.candidate_id)
            if entry:
                score = float(entry.metrics.get(metric, 0.0) or 0.0)
                transfer_score = max(transfer_score, score)
        raw_regret = max(0.0, oracle_score - transfer_score)
        regrets[i] = min(raw_regret / oracle_score, 1.0)

    return regrets


# ---------------------------------------------------------------------------
# Main evaluation function
# ---------------------------------------------------------------------------

def evaluate_retrieval(
    datasets: list,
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

    Parameters
    ----------
    datasets : list[BenchmarkDataset]
        List of benchmark datasets.
    embeddings : np.ndarray
        Embedding matrix, shape ``(n_datasets, dim)``.
    top_k_list : list[int], optional
        K values for recall/NDCG. Default: [1, 3, 5, 10, 20].
    query_indices : list[int], optional
        Which dataset indices to use as queries (default: all).
    exclude_self : bool
        Whether to exclude the query dataset from candidates.
    low_regret_threshold : float
        Threshold for "relevant" in recall computation.
    metric : str
        Performance metric name for regret computation.
    transfer_top_k : int
        Top-k models used for transfer regret computation.

    Returns
    -------
    RetrievalEvalSummary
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
        predicted_order = np.argsort(-similarities)

        # Ground-truth regrets
        cand_datasets = [datasets[i] for i in cand_indices]
        regrets = _transfer_regret_from_datasets(
            query, cand_datasets, top_k=transfer_top_k, metric=metric
        )

        # Compute metrics
        def _recall(k: int) -> float:
            return recall_at_k(regrets, predicted_order, k,
                               low_regret_threshold=low_regret_threshold)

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


def format_summary_table(summaries: dict[str, RetrievalEvalSummary]) -> str:
    """Format multiple evaluation summaries as a comparison table.

    Parameters
    ----------
    summaries : dict[str, RetrievalEvalSummary]
        Mapping from model name to evaluation summary.

    Returns
    -------
    str
        Formatted table string.
    """
    metrics = [
        ("NDCG@5", "ndcg_at_5"),
        ("NDCG@10", "ndcg_at_10"),
        ("NDCG@20", "ndcg_at_20"),
        ("R@1", "recall_at_1"),
        ("R@5", "recall_at_5"),
        ("R@20", "recall_at_20"),
        ("Top-1 Regret", "top_1_regret_mean"),
        ("Top-5 Regret", "top_5_avg_regret_mean"),
        ("Spearman", "spearman_corr_mean"),
    ]

    lines = []
    # Header
    header = "| Metric | " + " | ".join(summaries.keys()) + " |"
    separator = "|" + "|".join(["---"] * (len(summaries) + 1)) + "|"
    lines.append(header)
    lines.append(separator)

    for metric_name, metric_key in metrics:
        values = []
        for name, summary in summaries.items():
            val = getattr(summary, metric_key, 0.0)
            values.append(f"{val:.4f}")
        lines.append(f"| {metric_name} | " + " | ".join(values) + " |")

    return "\n".join(lines)
