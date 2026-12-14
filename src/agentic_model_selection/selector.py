"""Training-free main selector and critic-controlled selection loop."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

from .data import BenchmarkDataset, detector_family, parse_candidate_id
from .memory import RandomCaseMemory, RetrievedCase


@dataclass(frozen=True)
class CriticDecision:
    decision: Literal["stop", "continue"]
    confidence: float
    issues: list[str]
    next_action: str | None = None


class TrainingFreeMainSelector:
    """Deterministic proposal policy.

    This stands in for the training-free main model. It does not train and does
    not use the query's oracle ranks; it only sees candidate identities, query
    metadata, and case-memory priors.
    """

    def propose(
        self,
        query: BenchmarkDataset,
        *,
        case_prior: dict[str, float],
        retrieved_cases: list[RetrievedCase],
        top_k: int,
    ) -> dict[str, Any]:
        candidate_ids = query.candidate_ids() or sorted(case_prior)
        scored = []
        for candidate_id in candidate_ids:
            model_name, config = parse_candidate_id(candidate_id)
            family = detector_family(model_name)
            prior_score = float(case_prior.get(candidate_id, 0.0))
            compatibility = self._compatibility_score(query, model_name, family, config)
            score = 0.70 * prior_score + 0.30 * compatibility
            scored.append(
                {
                    "candidate_id": candidate_id,
                    "model_name": model_name,
                    "family": family,
                    "config": config,
                    "score": score,
                    "score_breakdown": {
                        "random_case_prior": prior_score,
                        "compatibility": compatibility,
                    },
                    "rationale": self._rationale(query, model_name, family, prior_score, compatibility),
                }
            )

        scored.sort(key=lambda item: item["score"], reverse=True)
        margin = float(scored[0]["score"] - scored[1]["score"]) if len(scored) > 1 else 0.0
        return {
            "top_k": scored[:top_k],
            "num_candidates": len(scored),
            "score_margin_top2": margin,
            "evidence": {
                "retrieved_case_count": len(retrieved_cases),
                "case_prior_coverage": sum(1 for candidate_id in candidate_ids if candidate_id in case_prior)
                / max(len(candidate_ids), 1),
            },
        }

    def _compatibility_score(
        self,
        query: BenchmarkDataset,
        model_name: str,
        family: str,
        config: dict[str, Any],
    ) -> float:
        meta = query.meta_features
        score = 0.50

        anomaly_rate = _as_float(meta.get("anomaly_rate"))
        length = _as_float(meta.get("time_steps", meta.get("test_lens", 0.0)))
        seasonal = _truthy(meta.get("seasonal"))
        trend = _truthy(meta.get("trend"))
        stationary = _truthy(meta.get("stationary"))
        is_univariate = _truthy(meta.get("if_univariate", True))

        if seasonal and family == "forecasting":
            score += 0.12
        if trend and model_name in {"DLinear", "NLinear", "TimesNet", "PatchTST", "ArimaDetector", "SarimaDetector"}:
            score += 0.08
        if not stationary and family in {"forecasting", "reconstruction"}:
            score += 0.05
        if is_univariate and family in {"isolation", "density", "other"}:
            score += 0.05
        if anomaly_rate > 0.08 and model_name in {"StatThreshold", "KMeans", "IsolationForest", "LOF", "knnski"}:
            score += 0.06
        if length and length < 512 and family in {"isolation", "density", "other"}:
            score += 0.08
        if length and length > 2048 and family in {"forecasting", "reconstruction"}:
            score += 0.06
        if any(key in config for key in ("window_size", "win_size", "seq_len")):
            score += 0.04

        return max(0.0, min(1.0, score))

    @staticmethod
    def _rationale(
        query: BenchmarkDataset,
        model_name: str,
        family: str,
        prior_score: float,
        compatibility: float,
    ) -> str:
        return (
            f"{model_name} is proposed as a {family} detector with "
            f"random_case_prior={prior_score:.3f}, compatibility={compatibility:.3f}, "
            f"dataset={query.file_name}."
        )


class RuleBasedCritic:
    """Placeholder for a future trainable critic."""

    def __init__(
        self,
        *,
        min_case_prior_coverage: float = 0.20,
        min_score_margin: float = 0.03,
    ) -> None:
        self.min_case_prior_coverage = min_case_prior_coverage
        self.min_score_margin = min_score_margin

    def evaluate(self, proposal: dict[str, Any], *, iteration: int, max_rounds: int) -> CriticDecision:
        issues = []
        evidence = proposal["evidence"]
        if evidence["retrieved_case_count"] == 0:
            issues.append("no case memory records were retrieved")
        if evidence["case_prior_coverage"] < self.min_case_prior_coverage:
            issues.append("case prior covers too few current candidates")
        if proposal["score_margin_top2"] < self.min_score_margin:
            issues.append("top candidates are too close")

        confidence = self._confidence(proposal, len(issues))
        if not issues or iteration >= max_rounds - 1:
            return CriticDecision(decision="stop", confidence=confidence, issues=issues)
        return CriticDecision(
            decision="continue",
            confidence=confidence,
            issues=issues,
            next_action="retrieve_more_random_cases",
        )

    @staticmethod
    def _confidence(proposal: dict[str, Any], num_issues: int) -> float:
        evidence = proposal["evidence"]
        confidence = 0.45
        confidence += 0.30 * max(0.0, min(1.0, evidence["case_prior_coverage"]))
        confidence += 0.20 * max(0.0, min(1.0, proposal["score_margin_top2"] * 10.0))
        confidence -= 0.08 * num_issues
        return max(0.0, min(1.0, confidence))


class AgenticModelSelector:
    """Agent loop: random retrieval, proposal, critic stop/continue."""

    def __init__(
        self,
        memory: RandomCaseMemory,
        *,
        main_selector: TrainingFreeMainSelector | None = None,
        critic: RuleBasedCritic | None = None,
    ) -> None:
        self.memory = memory
        self.main_selector = main_selector or TrainingFreeMainSelector()
        self.critic = critic or RuleBasedCritic()

    def select(
        self,
        query: BenchmarkDataset,
        *,
        top_k: int = 5,
        top_m: int = 20,
        max_rounds: int = 2,
        exclude_query_from_memory: bool = True,
    ) -> dict[str, Any]:
        interactions = []
        final_proposal: dict[str, Any] | None = None
        final_decision: CriticDecision | None = None
        candidate_ids = set(query.candidate_ids())

        for iteration in range(max(1, max_rounds)):
            current_top_m = top_m * (iteration + 1)
            retrieved_cases = self.memory.search(
                query,
                top_m=current_top_m,
                exclude_dataset_id=query.dataset_id if exclude_query_from_memory else None,
            )
            case_prior = self.memory.aggregate_model_prior(retrieved_cases, candidate_ids=candidate_ids)
            proposal = self.main_selector.propose(
                query,
                case_prior=case_prior,
                retrieved_cases=retrieved_cases,
                top_k=top_k,
            )
            decision = self.critic.evaluate(proposal, iteration=iteration, max_rounds=max_rounds)
            interactions.append(
                {
                    "iteration": iteration,
                    "action": "random_case_search_and_propose",
                    "top_m": current_top_m,
                    "retrieved_cases": [_case_to_dict(case) for case in retrieved_cases[:5]],
                    "case_prior_top": _top_items(case_prior, limit=10),
                    "proposal": proposal,
                    "critic": decision.__dict__,
                }
            )
            final_proposal = proposal
            final_decision = decision
            if decision.decision == "stop":
                break

        assert final_proposal is not None and final_decision is not None
        return {
            "dataset_id": query.dataset_id,
            "file_name": query.file_name,
            "top_k": final_proposal["top_k"],
            "critic": final_decision.__dict__,
            "interactions": interactions,
        }


def _case_to_dict(case: RetrievedCase) -> dict[str, Any]:
    return {
        "dataset_id": case.dataset_id,
        "file_name": case.file_name,
        "retrieval_score": case.retrieval_score,
        "top_candidates": case.top_candidates,
    }


def _top_items(values: dict[str, float], limit: int) -> list[dict[str, Any]]:
    return [
        {"candidate_id": candidate_id, "score": score}
        for candidate_id, score in sorted(values.items(), key=lambda item: item[1], reverse=True)[:limit]
    ]


def _as_float(value: Any) -> float:
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return 0.0


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return False
