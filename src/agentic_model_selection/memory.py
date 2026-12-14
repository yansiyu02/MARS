"""Case-memory backends.

Embedding is intentionally not configured yet. The default memory retrieves
random historical cases, which keeps the framework independent from ChatTS or
any trained encoder.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from .data import BenchmarkDataset, CandidatePerformance


@dataclass(frozen=True)
class RetrievedCase:
    dataset_id: str
    file_name: str
    retrieval_score: float
    top_candidates: list[str]
    ranked_candidates: list[CandidatePerformance]
    meta_features: dict[str, Any]


def candidate_family(candidate_id: str) -> str:
    """Strip the config suffix so e.g. `KMeans_{...}` -> `KMeans`."""

    return candidate_id.split("{", 1)[0].rstrip("_")


@dataclass(frozen=True)
class BaseRates:
    """Global popularity of candidates/families across the whole memory pool.

    Used to debias retrieval evidence: a family that wins *everywhere* in the
    memory domain (e.g. TimesNet in the training split) is not informative when
    it shows up among a query's neighbors. We normalize neighbor support by these
    base rates so only candidates that are *unusually* favored for the query's
    neighborhood (high lift) get promoted.
    """

    candidate: dict[str, float]
    family: dict[str, float]
    global_mean: float

    def base_rate_for(self, candidate_id: str) -> float:
        if candidate_id in self.candidate:
            return self.candidate[candidate_id]
        family = candidate_family(candidate_id)
        if family in self.family:
            return self.family[family]
        return self.global_mean


def compute_base_rates(datasets: list[BenchmarkDataset], *, top_k: int = 5) -> BaseRates:
    """Fraction of memory datasets in which a candidate/family lands in top-k."""

    cand_top: dict[str, int] = {}
    cand_seen: dict[str, int] = {}
    fam_top: dict[str, int] = {}
    fam_seen: dict[str, int] = {}
    for dataset in datasets:
        ranked = dataset.ranked_candidates()
        if not ranked:
            continue
        top_ids = {candidate.candidate_id for candidate in ranked[:top_k]}
        for candidate in ranked:
            cid = candidate.candidate_id
            fam = candidate_family(cid)
            cand_seen[cid] = cand_seen.get(cid, 0) + 1
            fam_seen[fam] = fam_seen.get(fam, 0) + 1
            if cid in top_ids:
                cand_top[cid] = cand_top.get(cid, 0) + 1
                fam_top[fam] = fam_top.get(fam, 0) + 1
    candidate = {cid: cand_top.get(cid, 0) / cand_seen[cid] for cid in cand_seen}
    family = {fam: fam_top.get(fam, 0) / fam_seen[fam] for fam in fam_seen}
    global_mean = sum(candidate.values()) / len(candidate) if candidate else 1.0
    return BaseRates(candidate=candidate, family=family, global_mean=global_mean)


class RandomCaseMemory:
    """Random retrieval baseline for case memory."""

    def __init__(self, datasets: list[BenchmarkDataset], *, seed: int = 13) -> None:
        self.datasets = list(datasets)
        self.rng = random.Random(seed)
        self.base_rates = compute_base_rates(self.datasets)

    def search(
        self,
        query: BenchmarkDataset,
        *,
        top_m: int = 20,
        exclude_dataset_id: str | None = None,
    ) -> list[RetrievedCase]:
        pool = [
            dataset
            for dataset in self.datasets
            if exclude_dataset_id is None or dataset.dataset_id != exclude_dataset_id
        ]
        if not pool:
            return []

        sampled = self.rng.sample(pool, k=min(top_m, len(pool)))
        cases = []
        for dataset in sampled:
            ranked = dataset.ranked_candidates()
            cases.append(
                RetrievedCase(
                    dataset_id=dataset.dataset_id,
                    file_name=dataset.file_name,
                    retrieval_score=self.rng.random(),
                    top_candidates=[candidate.candidate_id for candidate in ranked[:5]],
                    ranked_candidates=ranked,
                    meta_features=dataset.meta_features,
                )
            )
        return cases

    def aggregate_model_prior(
        self,
        cases: list[RetrievedCase],
        *,
        candidate_ids: set[str] | None = None,
    ) -> dict[str, float]:
        """Convert retrieved historical rankings into a model utility prior."""

        scores: dict[str, float] = {}
        counts: dict[str, int] = {}
        for case in cases:
            ranked = case.ranked_candidates
            total = max(len(ranked), 1)
            for candidate in ranked:
                if candidate_ids is not None and candidate.candidate_id not in candidate_ids:
                    continue
                rank_utility = max(0.0, (total - candidate.local_rank + 1.0) / total)
                metric_utility = float(candidate.metrics.get("vus_pr", 0.0))
                utility = 0.65 * rank_utility + 0.35 * metric_utility
                scores[candidate.candidate_id] = scores.get(candidate.candidate_id, 0.0) + utility
                counts[candidate.candidate_id] = counts.get(candidate.candidate_id, 0) + 1

        return {
            candidate_id: scores[candidate_id] / max(counts[candidate_id], 1)
            for candidate_id in scores
        }
