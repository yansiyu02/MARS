"""Elite pool and memory consolidation for selection-embedding case memory.

Implements:
- Pareto-optimal elite pool construction (quality + diversity trade-off)
- Memory consolidation (merging near-duplicate entries)
- Dual-channel retrieval support (perceptual + cognitive streams)
- EliteCaseLibrary: structured positive/negative/borderline case storage

Inspired by MemoryVLA's memory consolidation and AgenticRecTune's Pareto elite pool.
AgenticRecTune's elite configurations and contrastive case learning are implemented
in the EliteCaseLibrary class below.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .data import BenchmarkDataset
from .memory import RetrievedCase, compute_base_rates


# ---------------------------------------------------------------------------
# Elite pool construction (Pareto frontier)
# ---------------------------------------------------------------------------


@dataclass
class ElitePoolStats:
    """Statistics about an elite pool."""

    original_size: int
    elite_size: int
    retention_ratio: float
    avg_vus_pr: float
    avg_diversity: float


def build_elite_pool(
    datasets: list[BenchmarkDataset],
    embeddings: np.ndarray,
    *,
    top_fraction: float = 0.5,
    min_elite_count: int = 10,
    diversity_weight: float = 0.3,
    metric: str = "vus_pr",
) -> tuple[list[int], ElitePoolStats]:
    """Build a Pareto-optimal elite pool from the full dataset memory.

    Each dataset is scored on two axes:
    1. **Quality** — best model VUS-PR (how good the top detector is on this case)
    2. **Diversity** — average distance to its nearest neighbors in embedding space
       (how uniquely informative this case is)

    The elite pool is built by non-dominated sorting (Pareto frontier), then
    falling back to a composite score when more entries are needed.

    Args:
        datasets: Full list of benchmark datasets.
        embeddings: Corresponding embedding matrix, shape ``(n_datasets, dim)``.
        top_fraction: Fraction of datasets to keep (0-1).
        min_elite_count: Minimum number of datasets to keep (clamps ``top_fraction``).
        diversity_weight: Weight of diversity in composite scoring (0-1).
        metric: Quality metric name (key in ``CandidatePerformance.metrics``).

    Returns:
        Tuple of ``(elite_indices, stats)`` where ``elite_indices`` is a list
        of integer indices into ``datasets``.
    """
    n = len(datasets)
    if n == 0:
        return [], ElitePoolStats(0, 0, 0.0, 0.0, 0.0)

    target_size = max(min_elite_count, int(n * top_fraction))
    target_size = min(target_size, n)

    # --- Quality score -------------------------------------------------------
    quality_scores = np.zeros(n, dtype=np.float64)
    for i, dataset in enumerate(datasets):
        ranked = dataset.ranked_candidates()
        if ranked:
            quality_scores[i] = float(ranked[0].metrics.get(metric, 0.0))

    # --- Diversity score ----------------------------------------------------
    # Average cosine distance to nearest neighbors (higher = more unique)
    if embeddings.shape[0] == n and embeddings.shape[0] > 1:
        # Normalize for cosine similarity
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        norm_emb = embeddings / norms
        sim_matrix = norm_emb @ norm_emb.T
        # Zero out diagonal (self-similarity)
        np.fill_diagonal(sim_matrix, -np.inf)
        # Distance to nearest neighbor (1 - max_similarity)
        nearest_sim = np.max(sim_matrix, axis=1)
        diversity_scores = 1.0 - nearest_sim
    else:
        diversity_scores = np.ones(n, dtype=np.float64)

    # --- Pareto frontier (non-dominated sort) ------------------------------
    quality = quality_scores
    diversity = diversity_scores

    # Normalize both to [0, 1] for fair Pareto comparison
    def _normalize(arr: np.ndarray) -> np.ndarray:
        rng = arr.max() - arr.min()
        if rng < 1e-12:
            return np.zeros_like(arr)
        return (arr - arr.min()) / rng

    q_norm = _normalize(quality)
    d_norm = _normalize(diversity)

    # Find Pareto frontier: a point is dominated if there exists another point
    # that is >= on both dimensions and > on at least one.
    pareto_mask = np.ones(n, dtype=bool)
    for i in range(n):
        if not pareto_mask[i]:
            continue
        for j in range(n):
            if i == j or not pareto_mask[j]:
                continue
            # Check if j dominates i
            if q_norm[j] >= q_norm[i] and d_norm[j] >= d_norm[i]:
                if q_norm[j] > q_norm[i] or d_norm[j] > d_norm[i]:
                    pareto_mask[i] = False
                    break

    pareto_indices = np.where(pareto_mask)[0].tolist()

    # --- Fill up to target size --------------------------------------------
    if len(pareto_indices) >= target_size:
        # Pareto frontier is already larger than target; sort by composite score
        pareto_arr = np.array(pareto_indices)
        composite = q_norm[pareto_arr] * (1 - diversity_weight) + d_norm[pareto_arr] * diversity_weight
        sorted_idx = np.argsort(-composite)
        elite_indices = pareto_arr[sorted_idx[:target_size]].tolist()
    else:
        # Start with Pareto frontier, then add remaining by composite score
        elite_indices = list(pareto_indices)
        remaining = [i for i in range(n) if i not in set(elite_indices)]
        composite_remaining = q_norm[remaining] * (1 - diversity_weight) + d_norm[remaining] * diversity_weight
        sorted_remaining = [remaining[i] for i in np.argsort(-composite_remaining)]
        elite_indices.extend(sorted_remaining[: target_size - len(elite_indices)])

    elite_indices = sorted(elite_indices)

    stats = ElitePoolStats(
        original_size=n,
        elite_size=len(elite_indices),
        retention_ratio=len(elite_indices) / n if n > 0 else 0.0,
        avg_vus_pr=float(np.mean(quality_scores[elite_indices])),
        avg_diversity=float(np.mean(diversity_scores[elite_indices])),
    )
    return elite_indices, stats


# ---------------------------------------------------------------------------
# Memory consolidation (merging similar entries)
# ---------------------------------------------------------------------------


@dataclass
class ConsolidationStats:
    """Statistics about a memory consolidation run."""

    original_size: int
    consolidated_size: int
    merge_count: int
    avg_similarity_of_merged: float


def consolidate_memory(
    datasets: list[BenchmarkDataset],
    embeddings: np.ndarray,
    *,
    target_size: int | None = None,
    similarity_threshold: float = 0.92,
    max_merge_rounds: int = 10,
) -> tuple[list[int], np.ndarray, ConsolidationStats]:
    """Consolidate memory by merging near-duplicate entries.

    Pairs of datasets with embedding cosine similarity above
    ``similarity_threshold`` are merged. The merged entry's embedding is a
    weighted average (weighted by each dataset's top VUS-PR score), and the
    dataset with better performance is kept as the representative.

    This reduces memory size while preserving coverage of distinct dataset
    archetypes — analogous to MemoryVLA's memory consolidation mechanism.

    Args:
        datasets: Full list of benchmark datasets.
        embeddings: Corresponding embedding matrix, shape ``(n, dim)``.
        target_size: If set, keep merging until we reach this size (even if
            it means merging below ``similarity_threshold``). ``None`` means
            merge only pairs above threshold.
        similarity_threshold: Cosine similarity above which to merge pairs.
        max_merge_rounds: Maximum number of merge rounds.

    Returns:
        Tuple of ``(kept_indices, merged_embeddings, stats)``.
        ``kept_indices`` are indices into the original ``datasets`` list for
        the representative entry of each cluster. ``merged_embeddings`` is
        the new embedding matrix with the same number of rows.
    """
    n = len(datasets)
    if n <= 1:
        return list(range(n)), embeddings.copy(), ConsolidationStats(n, n, 0, 0.0)

    # Normalize embeddings
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    norm_emb = embeddings / norms

    # Quality scores for weighting
    quality = np.zeros(n, dtype=np.float64)
    for i, dataset in enumerate(datasets):
        ranked = dataset.ranked_candidates()
        if ranked:
            quality[i] = float(ranked[0].metrics.get("vus_pr", 0.0))
    quality = np.maximum(quality, 1e-8)  # avoid zero weights

    # Union-find for tracking clusters
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]  # path compression
            x = parent[x]
        return x

    def _union(x: int, y: int) -> None:
        rx, ry = _find(x), _find(y)
        if rx != ry:
            # Attach lower-quality root to higher-quality root
            if quality[rx] >= quality[ry]:
                parent[ry] = rx
            else:
                parent[rx] = ry

    total_merged = 0
    merged_similarities: list[float] = []

    for _round in range(max_merge_rounds):
        # Compute similarity matrix for current representatives
        roots = list(set(_find(i) for i in range(n)))
        if len(roots) <= 1:
            break
        if target_size is not None and len(roots) <= target_size:
            break

        # Build root index mapping
        root_idx = {root: i for i, root in enumerate(roots)}
        n_roots = len(roots)

        # Compute weighted-average embedding per cluster
        cluster_emb = np.zeros((n_roots, embeddings.shape[1]), dtype=np.float64)
        cluster_quality = np.zeros(n_roots, dtype=np.float64)
        for i in range(n):
            r = _find(i)
            ri = root_idx[r]
            w = quality[i]
            cluster_emb[ri] += w * embeddings[i]
            cluster_quality[ri] += w
        for ri in range(n_roots):
            if cluster_quality[ri] > 0:
                cluster_emb[ri] /= cluster_quality[ri]

        # Normalize cluster embeddings
        cluster_norms = np.linalg.norm(cluster_emb, axis=1, keepdims=True)
        cluster_norms = np.where(cluster_norms == 0, 1.0, cluster_norms)
        cluster_norm = cluster_emb / cluster_norms

        # Compute pairwise similarities (upper triangle)
        sim_matrix = cluster_norm @ cluster_norm.T
        np.fill_diagonal(sim_matrix, -np.inf)

        # Find pairs above threshold, sorted by similarity descending
        upper_i, upper_j = np.triu_indices(n_roots, k=1)
        pair_sims = sim_matrix[upper_i, upper_j]

        # Determine threshold for this round
        if target_size is not None and len(roots) > target_size:
            # Need to merge enough pairs to reach target_size
            n_merges_needed = len(roots) - target_size
            # Sort all pairs, take top n_merges_needed
            sorted_pair_idx = np.argsort(-pair_sims)
            pairs_to_merge = sorted_pair_idx[:n_merges_needed]
        else:
            # Only merge pairs above threshold
            pairs_to_merge = np.where(pair_sims >= similarity_threshold)[0]
            if len(pairs_to_merge) == 0:
                break
            # Sort descending for stability
            order = np.argsort(-pair_sims[pairs_to_merge])
            pairs_to_merge = pairs_to_merge[order]

        if len(pairs_to_merge) == 0:
            break

        merged_this_round = 0
        for pidx in pairs_to_merge:
            ri = upper_i[pidx]
            rj = upper_j[pidx]
            root_i = roots[ri]
            root_j = roots[rj]
            if _find(root_i) != _find(root_j):
                sim_val = float(pair_sims[pidx])
                merged_similarities.append(sim_val)
                _union(root_i, root_j)
                merged_this_round += 1

        total_merged += merged_this_round
        if merged_this_round == 0:
            break

    # Collect final clusters
    clusters: dict[int, list[int]] = {}
    for i in range(n):
        r = _find(i)
        clusters.setdefault(r, []).append(i)

    # Keep representative (root) for each cluster
    kept_indices = sorted(clusters.keys())

    # Compute final consolidated embeddings
    final_emb = np.zeros((len(kept_indices), embeddings.shape[1]), dtype=np.float32)
    kept_to_cluster = {idx: pos for pos, idx in enumerate(kept_indices)}
    for root, members in clusters.items():
        pos = kept_to_cluster[root]
        total_w = 0.0
        for m in members:
            w = quality[m]
            final_emb[pos] += w * embeddings[m].astype(np.float32)
            total_w += w
        if total_w > 0:
            final_emb[pos] /= total_w
    # L2-normalize
    final_norms = np.linalg.norm(final_emb, axis=1, keepdims=True)
    final_norms = np.where(final_norms == 0, 1.0, final_norms)
    final_emb /= final_norms

    stats = ConsolidationStats(
        original_size=n,
        consolidated_size=len(kept_indices),
        merge_count=total_merged,
        avg_similarity_of_merged=float(np.mean(merged_similarities)) if merged_similarities else 0.0,
    )
    return kept_indices, final_emb, stats


# ---------------------------------------------------------------------------
# Dual-channel memory utilities
# ---------------------------------------------------------------------------


@dataclass
class DualChannelMemory:
    """Memory store with separate perceptual and cognitive embeddings.

    Enables per-stream retrieval and gated fusion at query time.
    """

    datasets: list[BenchmarkDataset]
    perceptual_embeddings: np.ndarray  # (n, perceptual_dim)
    cognitive_embeddings: np.ndarray  # (n, cognitive_dim)
    base_rates: Any  # BaseRates
    # Pre-computed fused embeddings for fast retrieval
    fused_embeddings: np.ndarray | None = None  # (n, projection_dim)
    fusion_gate: np.ndarray | None = None  # (n, cognitive_dim) or None for concat

    @classmethod
    def from_encoder_output(
        cls,
        datasets: list[BenchmarkDataset],
        encoder_output: dict[str, np.ndarray],
        *,
        fusion_mode: str = "concat",
    ) -> DualChannelMemory:
        """Build from dual-channel encoder output dict.

        ``encoder_output`` should have keys ``"perceptual"`` and ``"cognitive"``
        with shape ``(n_datasets, dim)``.
        """
        perc = encoder_output["perceptual"]
        cog = encoder_output["cognitive"]

        if fusion_mode == "concat":
            fused = np.concatenate([perc, cog], axis=1)
            # L2-normalize
            norms = np.linalg.norm(fused, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            fused = fused / norms
            return cls(
                datasets=list(datasets),
                perceptual_embeddings=perc,
                cognitive_embeddings=cog,
                base_rates=compute_base_rates(datasets),
                fused_embeddings=fused,
                fusion_gate=None,
            )
        else:
            raise ValueError(f"Unsupported fusion_mode: {fusion_mode}")

    def search(
        self,
        query_perceptual: np.ndarray,
        query_cognitive: np.ndarray,
        *,
        top_m: int = 20,
        exclude_dataset_id: str | None = None,
        fusion_mode: str = "concat",
        perceptual_weight: float = 0.5,
    ) -> list[tuple[int, float]]:
        """Search memory using dual-channel similarity.

        Returns list of ``(dataset_index, score)`` sorted by score descending.
        """
        if fusion_mode == "concat" and self.fused_embeddings is not None:
            query_fused = np.concatenate([query_perceptual, query_cognitive])
            query_fused = query_fused / (np.linalg.norm(query_fused) + 1e-12)
            scores = self.fused_embeddings @ query_fused
        elif fusion_mode == "weighted":
            # Weighted combination of perceptual and cognitive similarities
            p_norm = query_perceptual / (np.linalg.norm(query_perceptual) + 1e-12)
            c_norm = query_cognitive / (np.linalg.norm(query_cognitive) + 1e-12)
            p_scores = self.perceptual_embeddings @ p_norm
            c_scores = self.cognitive_embeddings @ c_norm
            scores = (1 - perceptual_weight) * c_scores + perceptual_weight * p_scores
        else:
            raise ValueError(f"Unsupported fusion_mode: {fusion_mode}")

        # Build sorted index list
        order = np.argsort(-scores)
        results = []
        for idx in order:
            idx_int = int(idx)
            if exclude_dataset_id is not None:
                if self.datasets[idx_int].dataset_id == exclude_dataset_id:
                    continue
            results.append((idx_int, float(scores[idx_int])))
            if len(results) >= top_m:
                break
        return results


# ---------------------------------------------------------------------------
# Convenience: build elite memory from existing SelectionEmbeddingCaseMemory
# ---------------------------------------------------------------------------


def build_elite_memory(
    memory: Any,  # SelectionEmbeddingCaseMemory
    *,
    top_fraction: float = 0.5,
    min_elite_count: int = 10,
    diversity_weight: float = 0.3,
    consolidate: bool = True,
    consolidation_threshold: float = 0.92,
) -> tuple[list[BenchmarkDataset], np.ndarray, dict[str, Any]]:
    """Build an elite-version memory from an existing embedding memory.

    Args:
        memory: A ``SelectionEmbeddingCaseMemory`` instance.
        top_fraction: Fraction of entries to keep in elite pool.
        min_elite_count: Minimum number of entries to keep.
        diversity_weight: Weight of diversity in Pareto scoring.
        consolidate: Whether to run memory consolidation after elite selection.
        consolidation_threshold: Cosine similarity threshold for consolidation.

    Returns:
        Tuple of ``(elite_datasets, elite_embeddings, info_dict)``.
    """
    # Step 1: Elite pool selection
    elite_indices, elite_stats = build_elite_pool(
        memory.datasets,
        memory.embeddings,
        top_fraction=top_fraction,
        min_elite_count=min_elite_count,
        diversity_weight=diversity_weight,
    )

    elite_datasets = [memory.datasets[i] for i in elite_indices]
    elite_emb = memory.embeddings[elite_indices].copy()

    info: dict[str, Any] = {
        "elite_pool": elite_stats.__dict__,
    }

    # Step 2: Consolidation
    if consolidate:
        kept_local, consolidated_emb, cons_stats = consolidate_memory(
            elite_datasets,
            elite_emb,
            similarity_threshold=consolidation_threshold,
        )
        elite_datasets = [elite_datasets[i] for i in kept_local]
        elite_emb = consolidated_emb
        info["consolidation"] = cons_stats.__dict__
        info["final_size"] = len(elite_datasets)

    return elite_datasets, elite_emb, info


# ---------------------------------------------------------------------------
# Elite Case Library (positive / negative / borderline contrastive learning)
# ---------------------------------------------------------------------------


@dataclass
class EliteCaseInfo:
    """Metadata about a case in the elite library."""

    dataset_id: str
    file_name: str
    case_type: str  # "positive" | "negative" | "borderline"
    regret: float  # regret of the best-available model vs oracle (for training memory)
    oracle_top1: str  # best model on this dataset
    oracle_vus_pr: float
    worst_model: str  # worst-performing common model (for negative cases)
    worst_regret: float
    failure_reason: str  # heuristic failure reason, if derivable
    top_models: list[str]  # top-5 model names
    signature: dict[str, str]  # dataset signature buckets


class EliteCaseLibrary:
    """Structured case library with positive/negative/borderline cases.

    Inspired by AgenticRecTune's elite configurations + contrastive learning
    from both successes and failures.  Instead of showing only similar
    successful cases to the actor (which can lead to overconfidence and
    missed alternatives), the library retrieves both positive and negative
    cases so the actor can learn from contrast.

    Parameters
    ----------
    datasets:
        Full list of benchmark datasets (the memory pool).
    embeddings:
        Corresponding embedding matrix for nearest-neighbor lookup.
    positive_ratio:
        Fraction of datasets classified as positive (lowest regret).
    negative_ratio:
        Fraction of datasets classified as negative (highest regret).
    min_cases_per_type:
        Minimum number of cases per type (clamps ratios).
    metric:
        Metric key used to compute "regret" (difference between best and rest).
    """

    def __init__(
        self,
        datasets: list[BenchmarkDataset],
        embeddings: np.ndarray,
        *,
        positive_ratio: float = 0.3,
        negative_ratio: float = 0.3,
        min_cases_per_type: int = 5,
        metric: str = "vus_pr",
    ) -> None:
        self.datasets = list(datasets)
        self.embeddings = embeddings.copy()
        self.metric = metric
        self._norm_embeddings = self._normalize(self.embeddings)

        # Compute per-dataset regret (how far the best model is from the oracle
        # isn't meaningful here — instead, compute the "selection difficulty":
        # the gap between the best and the median model, which indicates how
        # much the choice matters).
        n = len(self.datasets)
        regrets = np.zeros(n, dtype=np.float64)
        oracle_top1_list = [""] * n
        oracle_vus_list = np.zeros(n, dtype=np.float64)
        worst_list = [""] * n
        worst_regret_list = np.zeros(n, dtype=np.float64)
        top_models_list: list[list[str]] = []

        for i, ds in enumerate(self.datasets):
            ranked = ds.ranked_candidates()
            if not ranked:
                regrets[i] = 0.0
                top_models_list.append([])
                continue
            vus_vals = [float(c.metrics.get(metric, 0.0)) for c in ranked]
            best_vus = vus_vals[0]
            median_vus = float(np.median(vus_vals)) if len(vus_vals) > 1 else best_vus
            regrets[i] = best_vus - median_vus  # "choice difficulty"
            oracle_top1_list[i] = ranked[0].candidate_id
            oracle_vus_list[i] = best_vus
            # Find worst among commonly-compared models (top 10)
            compare_n = min(10, len(ranked))
            worst_idx = min(range(compare_n), key=lambda j: vus_vals[j])
            worst_list[i] = ranked[worst_idx].candidate_id
            worst_regret_list[i] = best_vus - vus_vals[worst_idx]
            top_models_list.append([c.candidate_id for c in ranked[:5]])

        self._regrets = regrets
        self._oracle_top1 = oracle_top1_list
        self._oracle_vus = oracle_vus_list
        self._worst_model = worst_list
        self._worst_regret = worst_regret_list
        self._top_models = top_models_list

        # Build indices for each type
        self._build_case_library(positive_ratio, negative_ratio, min_cases_per_type)

    def _normalize(self, emb: np.ndarray) -> np.ndarray:
        """L2-normalize embeddings."""
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return emb / norms

    def _build_case_library(
        self,
        positive_ratio: float,
        negative_ratio: float,
        min_cases: int,
    ) -> None:
        """Classify datasets into positive/negative/borderline based on regret."""
        n = len(self.datasets)
        if n == 0:
            self.positive_indices: list[int] = []
            self.negative_indices: list[int] = []
            self.borderline_indices: list[int] = []
            return

        # Sort by regret (selection difficulty)
        order = np.argsort(self._regrets)

        n_pos = max(min_cases, int(n * positive_ratio))
        n_neg = max(min_cases, int(n * negative_ratio))
        n_pos = min(n_pos, n // 3)
        n_neg = min(n_neg, n // 3)

        # Lowest-regret (easiest, clearest winner) -> positive
        # These are cases where the top model clearly dominates — good examples to follow
        self.positive_indices = order[:n_pos].tolist()

        # Highest-regret (hardest, big gap between best and worst) -> negative
        # These are cases where making the wrong choice is very costly
        self.negative_indices = order[-n_neg:].tolist()

        # Everything in between -> borderline
        pos_set = set(self.positive_indices)
        neg_set = set(self.negative_indices)
        self.borderline_indices = [i for i in range(n) if i not in pos_set and i not in neg_set]

    @classmethod
    def from_memory(
        cls,
        memory: Any,  # SelectionEmbeddingCaseMemory or compatible
        *,
        positive_ratio: float = 0.3,
        negative_ratio: float = 0.3,
        min_cases_per_type: int = 5,
        metric: str = "vus_pr",
    ) -> "EliteCaseLibrary":
        """Build from an existing embedding memory instance."""
        return cls(
            datasets=memory.datasets,
            embeddings=memory.embeddings,
            positive_ratio=positive_ratio,
            negative_ratio=negative_ratio,
            min_cases_per_type=min_cases_per_type,
            metric=metric,
        )

    def _signature_for(self, index: int) -> dict[str, str]:
        """Compute signature for a dataset at the given index."""
        from .skillhub import dataset_signature

        ds = self.datasets[index]
        return dataset_signature(ds.meta_features, ds.file_name)

    def _failure_reason_for(self, index: int) -> str:
        """Heuristically derive a failure reason for a negative case."""
        ds = self.datasets[index]
        ranked = ds.ranked_candidates()
        if not ranked or len(ranked) < 3:
            return "model selection was difficult with no clear winner"

        from .memory import candidate_family

        best_family = candidate_family(ranked[0].candidate_id)
        worst_family = candidate_family(ranked[-1].candidate_id)
        best_vus = float(ranked[0].metrics.get(self.metric, 0.0))
        worst_vus = float(ranked[-1].metrics.get(self.metric, 0.0))
        gap = best_vus - worst_vus

        meta = ds.meta_features
        period = float(meta.get("periodicity_proxy", 0) or 0)
        noise = float(meta.get("noise_proxy", 0) or 0)
        anomaly_ratio = float(meta.get("anomaly_ratio_proxy", 0) or 0)

        reasons = []
        if best_family != worst_family:
            reasons.append(f"wrong family choice ({worst_family} vs {best_family})")
        if gap > 0.3:
            reasons.append(f"large performance gap ({gap:.2f} VUS-PR)")
        if period > 0.3:
            reasons.append("strong periodic signal")
        if noise > 0.5:
            reasons.append("high noise level")
        if anomaly_ratio > 0.05:
            reasons.append("dense anomalies")

        return "; ".join(reasons) if reasons else "selection difficulty was high"

    def search_contrastive(
        self,
        query_embedding: np.ndarray,
        *,
        top_m: int = 8,
        positive_count: int = 4,
        negative_count: int = 2,
        borderline_count: int = 2,
        exclude_dataset_id: str | None = None,
    ) -> dict[str, list[EliteCaseInfo]]:
        """Retrieve contrastive cases: positive, negative, and borderline.

        Parameters
        ----------
        query_embedding:
            Query embedding vector.
        top_m:
            Total number of cases to return across all types (approximate;
            actual count may be slightly less if a type has fewer neighbors).
        positive_count:
            Target number of positive (low-regret) cases.
        negative_count:
            Target number of negative (high-regret / failure) cases.
        borderline_count:
            Target number of borderline cases.
        exclude_dataset_id:
            Dataset ID to exclude (e.g. the query itself in LOO evaluation).

        Returns
        -------
        Dict with keys ``positive``, ``negative``, ``borderline``, each mapping
        to a list of ``EliteCaseInfo`` dicts sorted by similarity.
        """
        q = query_embedding.reshape(-1)
        q_norm = q / (np.linalg.norm(q) + 1e-12)
        sims = self._norm_embeddings @ q_norm

        # Build exclude mask
        n = len(self.datasets)
        exclude_mask = np.zeros(n, dtype=bool)
        if exclude_dataset_id is not None:
            for i, ds in enumerate(self.datasets):
                if ds.dataset_id == exclude_dataset_id:
                    exclude_mask[i] = True
                    break

        def _gather(indices: list[int], count: int) -> list[int]:
            if not indices:
                return []
            idx_arr = np.array(indices)
            mask = ~exclude_mask[idx_arr]
            valid = idx_arr[mask]
            if len(valid) == 0:
                return []
            sorted_idx = valid[np.argsort(-sims[valid])]
            return sorted_idx[:count].tolist()

        pos_idx = _gather(self.positive_indices, positive_count)
        neg_idx = _gather(self.negative_indices, negative_count)
        bord_idx = _gather(self.borderline_indices, borderline_count)

        return {
            "positive": [self._build_case_info(i, float(sims[i])) for i in pos_idx],
            "negative": [self._build_case_info(i, float(sims[i])) for i in neg_idx],
            "borderline": [self._build_case_info(i, float(sims[i])) for i in bord_idx],
        }

    def _build_case_info(self, index: int, similarity: float) -> EliteCaseInfo:
        ds = self.datasets[index]
        return EliteCaseInfo(
            dataset_id=ds.dataset_id,
            file_name=ds.file_name,
            case_type="",  # filled by caller
            regret=float(self._regrets[index]),
            oracle_top1=self._oracle_top1[index],
            oracle_vus_pr=float(self._oracle_vus[index]),
            worst_model=self._worst_model[index],
            worst_regret=float(self._worst_regret[index]),
            failure_reason=self._failure_reason_for(index),
            top_models=list(self._top_models[index]),
            signature=self._signature_for(index),
        )

    def search_with_negatives(
        self,
        query_embedding: np.ndarray,
        *,
        top_m: int = 20,
        negative_count: int = 3,
        exclude_dataset_id: str | None = None,
    ) -> tuple[list[int], list[int]]:
        """Simultaneously retrieve top similar + hard negative cases.

        Returns ``(top_indices, negative_indices)`` where ``top_indices`` are
        the most similar cases (positive/neutral) and ``negative_indices`` are
        similar-looking but high-regret cases (hard negatives for contrastive
        learning in the actor prompt).
        """
        q = query_embedding.reshape(-1)
        q_norm = q / (np.linalg.norm(q) + 1e-12)
        sims = self._norm_embeddings @ q_norm

        n = len(self.datasets)
        exclude_mask = np.zeros(n, dtype=bool)
        if exclude_dataset_id is not None:
            for i, ds in enumerate(self.datasets):
                if ds.dataset_id == exclude_dataset_id:
                    exclude_mask[i] = True
                    break

        valid_mask = ~exclude_mask
        neg_set = set(self.negative_indices)

        # Top similar overall (excluding negatives)
        all_indices = np.arange(n)
        non_neg_mask = valid_mask & ~np.array([i in neg_set for i in range(n)])
        non_neg_indices = all_indices[non_neg_mask]
        if len(non_neg_indices) > 0:
            order = np.argsort(-sims[non_neg_indices])
            top_indices = non_neg_indices[order][:top_m].tolist()
        else:
            top_indices = []

        # Hard negatives: similar cases that are actually failures
        neg_indices_arr = np.array([i for i in self.negative_indices if not exclude_mask[i]])
        if len(neg_indices_arr) > 0:
            neg_order = np.argsort(-sims[neg_indices_arr])
            negative_indices = neg_indices_arr[neg_order][:negative_count].tolist()
        else:
            negative_indices = []

        return top_indices, negative_indices

    @property
    def stats(self) -> dict[str, Any]:
        """Summary statistics about the case library."""
        return {
            "total_datasets": len(self.datasets),
            "positive_count": len(self.positive_indices),
            "negative_count": len(self.negative_indices),
            "borderline_count": len(self.borderline_indices),
            "mean_regret": float(np.mean(self._regrets)) if len(self._regrets) > 0 else 0.0,
            "mean_positive_regret": float(np.mean(self._regrets[self.positive_indices])) if self.positive_indices else 0.0,
            "mean_negative_regret": float(np.mean(self._regrets[self.negative_indices])) if self.negative_indices else 0.0,
            "metric": self.metric,
        }
