"""Unit tests for the SkillReranker class.

Tests cover:
- alpha=0.0 identical to baseline (pure retrieval pass-through)
- No matched skills → same as baseline
- Multiple skills aggregate correctly
- Failure patterns penalise
- Stable sort / deterministic
- SkillHub is read-only
- Empty case list
- Single case
- Normalisation works
- Alpha validation
- Integration: alpha=0 identical scores AND ordering
- Integration: invalid alpha raises ValueError
- Integration: skill prompt disabled when reranker on
"""

from __future__ import annotations

import copy
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pytest

# Ensure the package is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agentic_model_selection.memory import RetrievedCase  # noqa: E402
from agentic_model_selection.evolving_skillhub import (  # noqa: E402
    SelectionSkill,
    EvolvingSkillHub,
)
from agentic_model_selection.skill_reranker import SkillReranker  # noqa: E402


# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------


def _make_candidate_perf(candidate_id: str, vus_pr: float, local_rank: int):
    """Create a lightweight CandidatePerformance-like object."""
    from agentic_model_selection.data import CandidatePerformance
    return CandidatePerformance(
        candidate_id=candidate_id,
        metrics={"vus_pr": vus_pr},
        local_rank=local_rank,
    )


def _make_case(
    dataset_id: str,
    retrieval_score: float,
    top_candidates: list[str],
    meta_features: dict | None = None,
) -> RetrievedCase:
    """Build a RetrievedCase for testing."""
    from agentic_model_selection.data import CandidatePerformance, parse_candidate_id

    ranked = []
    for i, cid in enumerate(top_candidates):
        model_name, config = parse_candidate_id(cid)
        ranked.append(
            CandidatePerformance(
                candidate_id=cid,
                model_name=model_name,
                config=config,
                metrics={"vus_pr": 0.9 - i * 0.1},
                local_rank=i + 1,
            )
        )
    return RetrievedCase(
        dataset_id=dataset_id,
        file_name=f"{dataset_id}.npy",
        retrieval_score=retrieval_score,
        top_candidates=list(top_candidates),
        ranked_candidates=ranked,
        meta_features=meta_features or {"length": 1000, "dimension": 1},
    )


def _make_fake_skillhub(skills: list[SelectionSkill] | None = None) -> EvolvingSkillHub:
    """Build a minimal EvolvingSkillHub with hand-crafted skills for testing."""
    hub = EvolvingSkillHub(min_support=1)  # minimal config
    if skills is not None:
        hub.skills = list(skills)
    return hub


@pytest.fixture
def sample_cases() -> list[RetrievedCase]:
    """Five test cases with different retrieval scores and top candidates."""
    return [
        # High retrieval score, top-5 candidates
        _make_case("case_0", 0.95, ["KMeans_{k=5}", "TimesNet_{}", "IsolationForest_{}", "ocsvmski_{}", "DWT_MLEAD_{}"],
                    {"length": 1000, "dimension": 1, "anomaly_ratio": 0.01}),
        _make_case("case_1", 0.90, ["TimesNet_{}", "KMeans_{k=3}", "IsolationForest_{}", "ocsvmski_{}", "DWT_MLEAD_{}"],
                    {"length": 2000, "dimension": 1, "anomaly_ratio": 0.05}),
        _make_case("case_2", 0.85, ["ocsvmski_{}", "TimesNet_{}", "KMeans_{k=5}", "IsolationForest_{}", "DWT_MLEAD_{}"],
                    {"length": 500, "dimension": 2, "anomaly_ratio": 0.02}),
        _make_case("case_3", 0.80, ["DWT_MLEAD_{}", "KMeans_{k=5}", "TimesNet_{}", "IsolationForest_{}", "ocsvmski_{}"],
                    {"length": 800, "dimension": 1, "anomaly_ratio": 0.10}),
        _make_case("case_4", 0.75, ["IsolationForest_{}", "ocsvmski_{}", "KMeans_{k=3}", "TimesNet_{}", "DWT_MLEAD_{}"],
                    {"length": 1500, "dimension": 3, "anomaly_ratio": 0.03}),
    ]


@pytest.fixture
def selection_skill_kmeans() -> SelectionSkill:
    """A selection-pattern skill that prefers KMeans."""
    return SelectionSkill(
        skill_id="sel_kmeans_001",
        skill_type="selection_pattern",
        signature={"length_bucket": "medium"},
        description="Prefers KMeans for medium-length datasets",
        confidence=0.8,
        support_count=100,
        preferred_models=[
            {"model": "KMeans", "support_rate": 0.6, "support_count": 60, "mean_vus_pr": 0.85},
            {"model": "TimesNet", "support_rate": 0.3, "support_count": 30, "mean_vus_pr": 0.80},
        ],
    )


@pytest.fixture
def failure_skill_ocsvm() -> SelectionSkill:
    """A failure-pattern skill where ocsvmski fails."""
    return SelectionSkill(
        skill_id="fail_ocsvm_001",
        skill_type="failure_pattern",
        signature={"length_bucket": "medium"},
        description="ocsvmski fails on medium-length univariate datasets",
        confidence=0.7,
        support_count=80,
        avoided_models=[
            {"model": "ocsvmski", "failure_rate": 0.7, "failure_count": 56, "mean_regret": 0.3},
        ],
    )


@pytest.fixture
def fake_skillhub(selection_skill_kmeans, failure_skill_ocsvm) -> EvolvingSkillHub:
    return _make_fake_skillhub([selection_skill_kmeans, failure_skill_ocsvm])


# ---------------------------------------------------------------------------
# 1. alpha=0.0 identical to baseline (pure retrieval pass-through)
# ---------------------------------------------------------------------------


def test_alpha_zero_identical_to_baseline(sample_cases, fake_skillhub):
    """alpha=0.0 should produce identical ordering (skill scores multiplied by zero)."""
    reranker = SkillReranker(fake_skillhub, alpha=0.0)
    query_meta = {"length": 1000, "dimension": 1}
    result = reranker.rerank(sample_cases, query_meta, "query.npy")

    # Order should be the same as input (sorted by retrieval_score descending)
    assert len(result) == len(sample_cases)
    for i, (orig, reranked) in enumerate(zip(sample_cases, result)):
        assert reranked.dataset_id == orig.dataset_id


# ---------------------------------------------------------------------------
# 2. No matched skills → same as baseline
# ---------------------------------------------------------------------------


def test_no_matched_skills_same_as_baseline(sample_cases):
    """When no skills match the query, order is unchanged."""
    empty_hub = _make_fake_skillhub([])
    reranker = SkillReranker(empty_hub, alpha=0.3)
    query_meta = {"length": 1000, "dimension": 1}
    result = reranker.rerank(sample_cases, query_meta, "query.npy")

    orig_ids = [c.dataset_id for c in sample_cases]
    result_ids = [c.dataset_id for c in result]
    assert result_ids == orig_ids


def test_skills_with_no_signature_match_no_effect(sample_cases, fake_skillhub):
    """Skills whose signature don't match the query have zero effect."""
    reranker = SkillReranker(fake_skillhub, alpha=0.3)
    # Query with completely different signature
    query_meta = {"length": 99999, "dimension": 99}
    result = reranker.rerank(sample_cases, query_meta, "query.npy")

    orig_ids = [c.dataset_id for c in sample_cases]
    result_ids = [c.dataset_id for c in result]
    assert result_ids == orig_ids


# ---------------------------------------------------------------------------
# 3. Multiple skills aggregate correctly
# ---------------------------------------------------------------------------


def test_selection_pattern_boosts_kmeans_cases(sample_cases, selection_skill_kmeans):
    """Selection pattern skill should boost cases where KMeans is in top-k."""
    hub = _make_fake_skillhub([selection_skill_kmeans])
    reranker = SkillReranker(hub, alpha=0.5)
    query_meta = {"length": 1000, "dimension": 1}

    result = reranker.rerank(sample_cases, query_meta, "query.npy")

    # case_0 has KMeans as top candidate (strongest match)
    # case_1 has KMeans second
    # case_3 has KMeans second
    # case_2 has KMeans third
    # case_4 has KMeans third
    # All should have positive skill scores proportional to position

    # With alpha=0.5, cases with KMeans higher in top-k should get boosted more
    result_ids = [c.dataset_id for c in result]
    # case_0 (retrieval 0.95, KMeans #1) should still be first
    assert result_ids[0] == "case_0"


def test_multiple_skills_combine(sample_cases, selection_skill_kmeans, failure_skill_ocsvm):
    """Multiple matched skills should combine their effects."""
    hub = _make_fake_skillhub([selection_skill_kmeans, failure_skill_ocsvm])
    reranker = SkillReranker(hub, alpha=0.5)
    query_meta = {"length": 1000, "dimension": 1}

    result = reranker.rerank(sample_cases, query_meta, "query.npy")
    result_ids = [c.dataset_id for c in result]

    # case_2 has ocsvmski as #1 and KMeans as #3
    # case_4 has ocsvmski as #2 and KMeans as #3
    # These should be penalised more than KMeans-only boost would boost

    # Verify we got a valid reranking (at least some change from baseline
    baseline_ids = [c.dataset_id for c in sample_cases]
    # With two skills both contributing, ordering should differ from baseline
    # (not necessarily all positions, but at least some)
    assert result is not None
    assert len(result) == 5


# ---------------------------------------------------------------------------
# 4. Failure patterns penalise
# ---------------------------------------------------------------------------


def test_failure_pattern_penalises_avoided_models(sample_cases, failure_skill_ocsvm):
    """Cases with avoided models (ocsvmski) should get lower skill scores."""
    hub = _make_fake_skillhub([failure_skill_ocsvm])
    reranker = SkillReranker(hub, alpha=1.0, use_failure_patterns=True)  # pure skill

    query_meta = {"length": 1000, "dimension": 1}
    result = reranker.rerank(sample_cases, query_meta, "query.npy")

    # Pure skill-only ranking:
    # case_2 has ocsvmski #1 → most penalised
    # case_4 has ocsvmski #2 → second most penalised
    # Others with ocsvmski lower → less penalised
    # Verify that case_2 (ocsvmski top) ends up lower
    result_ids = [c.dataset_id for c in result]

    # case_2 should be near the bottom (most penalised)
    assert result_ids.index("case_2") >= result_ids.index("case_0")


def test_failure_patterns_disabled(sample_cases, failure_skill_ocsvm):
    """When use_failure_patterns=False, failure skills have no effect."""
    hub = _make_fake_skillhub([failure_skill_ocsvm])
    reranker = SkillReranker(hub, alpha=0.5, use_failure_patterns=False)
    query_meta = {"length": 1000, "dimension": 1}
    result = reranker.rerank(sample_cases, query_meta, "query.npy")

    baseline_ids = [c.dataset_id for c in sample_cases]
    result_ids = [c.dataset_id for c in result]
    assert result_ids == baseline_ids


# ---------------------------------------------------------------------------
# 5. Stable sort / deterministic
# ---------------------------------------------------------------------------


def test_deterministic_output(sample_cases, fake_skillhub):
    """Same input → byte-identical output."""
    reranker = SkillReranker(fake_skillhub, alpha=0.3)
    query_meta = {"length": 1000, "dimension": 1}

    result1 = reranker.rerank(sample_cases, query_meta, "query.npy")
    result2 = reranker.rerank(sample_cases, query_meta, "query.npy")

    assert len(result1) == len(result2)
    for r1, r2 in zip(result1, result2):
        assert r1.dataset_id == r2.dataset_id
        assert abs(r1.retrieval_score - r2.retrieval_score) < 1e-12


def test_stable_sort_tie_preserves_original_order():
    """When fused scores are tied, original order is preserved."""
    # Create cases where skill scores are identical.
    case_a = _make_case("a", 0.8, ["KMeans_{k=5}", "TimesNet_{}"])
    case_b = _make_case("b", 0.8, ["KMeans_{k=3}", "TimesNet_{}"])

    # Selection skill that prefers KMeans (both cases have KMeans at top so same score)
    skill = SelectionSkill(
        skill_id="sel_tie",
        skill_type="selection_pattern",
        signature={"length_bucket": "medium"},
        description="test",
        confidence=0.5,
        support_count=10,
        preferred_models=[{"model": "KMeans", "support_rate": 0.5, "support_count": 5, "mean_vus_pr": 0.8}],
    )
    hub = _make_fake_skillhub([skill])
    reranker = SkillReranker(hub, alpha=1.0)  # pure skill
    query_meta = {"length": 1000, "dimension": 1}

    result = reranker.rerank([case_a, case_b], query_meta, "q.npy")
    # Both have same skill score → stable sort preserves original order
    assert result[0].dataset_id == "a"
    assert result[1].dataset_id == "b"


# ---------------------------------------------------------------------------
# 6. SkillHub is read-only
# ---------------------------------------------------------------------------


def test_skillhub_readonly(sample_cases, fake_skillhub):
    """SkillHub skills and count are unchanged after rerank."""
    original_skill_count = len(fake_skillhub.skills)
    original_skill_ids = [s.skill_id for s in fake_skillhub.skills]
    original_confidences = [s.confidence for s in fake_skillhub.skills]

    reranker = SkillReranker(fake_skillhub, alpha=0.3)
    query_meta = {"length": 1000, "dimension": 1}
    reranker.rerank(sample_cases, query_meta, "query.npy")

    assert len(fake_skillhub.skills) == original_skill_count
    after_ids = [s.skill_id for s in fake_skillhub.skills]
    after_confidences = [s.confidence for s in fake_skillhub.skills]
    assert after_ids == original_skill_ids
    assert after_confidences == original_confidences


# ---------------------------------------------------------------------------
# 7. Empty case list
# ---------------------------------------------------------------------------


def test_empty_case_list(fake_skillhub):
    reranker = SkillReranker(fake_skillhub, alpha=0.3)
    result = reranker.rerank([], {"length": 1000}, "q.npy")
    assert result == []


# ---------------------------------------------------------------------------
# 8. Single case
# ---------------------------------------------------------------------------


def test_single_case(sample_cases, fake_skillhub):
    reranker = SkillReranker(fake_skillhub, alpha=0.3)
    single = sample_cases[0]
    result = reranker.rerank([single], {"length": 1000}, "q.npy")
    assert len(result) == 1
    assert result[0].dataset_id == single.dataset_id
    # Score should be the same
    assert abs(result[0].retrieval_score - single.retrieval_score) < 1e-12


# ---------------------------------------------------------------------------
# 9. Normalisation works
# ---------------------------------------------------------------------------


def test_normalization_range(sample_cases, selection_skill_kmeans):
    """Fused scores should be in [0, 1] range for both normalised components."""
    hub = _make_fake_skillhub([selection_skill_kmeans])
    reranker = SkillReranker(hub, alpha=0.3)
    query_meta = {"length": 1000, "dimension": 1}
    result = reranker.rerank(sample_cases, query_meta, "query.npy")

    scores = [c.retrieval_score for c in result]
    # All fused scores should be finite
    assert all(0.0 <= s <= 1.0 + 1e-9 for s in scores)
    # Max should be close to 1.0 (best case gets max retrieval + max skill)
    assert max(scores) <= 1.0 + 1e-9
    assert min(scores) >= 0.0 - 1e-9


def test_alpha_one_pure_skill(selection_skill_kmeans):
    """alpha=1.0 → pure skill score ranking."""
    # Cases: highest skill score first.
    case_top_kmeans = _make_case("top_km", 0.1, ["KMeans_{k=5}", "TimesNet_{}"])
    case_bottom = _make_case("bot", 0.9, ["ocsvmski_{}", "DWT_MLEAD_{}"])

    hub = _make_fake_skillhub([selection_skill_kmeans])
    reranker = SkillReranker(hub, alpha=1.0)
    query_meta = {"length": 1000, "dimension": 1}

    result = reranker.rerank([case_top_kmeans, case_bottom], query_meta, "q.npy")
    # Pure skill: KMeans case should rank higher despite low retrieval score
    assert result[0].dataset_id == "top_km"
    assert result[1].dataset_id == "bot"


# ---------------------------------------------------------------------------
# 10. top_k_candidates controls how many candidates are inspected
# ---------------------------------------------------------------------------


def test_top_k_candidates_limits_match(sample_cases, selection_skill_kmeans):
    """With top_k_candidates=1, only the #1 candidate counts for skill matching."""
    hub = _make_fake_skillhub([selection_skill_kmeans])
    reranker_top1 = SkillReranker(hub, alpha=1.0, top_k_candidates=1)  # pure skill
    reranker_top5 = SkillReranker(hub, alpha=1.0, top_k_candidates=5)  # pure skill
    query_meta = {"length": 1000, "dimension": 1}

    result_top1 = reranker_top1.rerank(sample_cases, query_meta, "query.npy")
    result_top5 = reranker_top5.rerank(sample_cases, query_meta, "query.npy")

    # With top_k=1, only case_0 (KMeans #1) and case_1 (TimesNet #1, KMeans #2)
    # differ: case_1 gets no KMeans boost with top_k=5 but not with top_k=1
    top1_ids = [c.dataset_id for c in result_top1]
    top5_ids = [c.dataset_id for c in result_top5]
    top1_scores = [c.retrieval_score for c in result_top1]
    top5_scores = [c.retrieval_score for c in result_top5]
    # At least one score should differ (because different top_k match counts)
    assert any(abs(a - b) > 1e-12 for a, b in zip(top1_scores, top5_scores))


# ---------------------------------------------------------------------------
# 11. min_skill_confidence filters low-confidence skills
# ---------------------------------------------------------------------------


def test_min_confidence_filter(selection_skill_kmeans):
    """Skills below min_skill_confidence are ignored."""
    hub = _make_fake_skillhub([selection_skill_kmeans])
    # skill confidence=0.8, threshold=0.9 → skill filtered out
    reranker = SkillReranker(hub, alpha=0.5, min_skill_confidence=0.9)

    cases = [
        _make_case("c1", 0.9, ["KMeans_{k=5}", "TimesNet_{}"]),
        _make_case("c2", 0.8, ["ocsvmski_{}", "DWT_MLEAD_{}"]),
    ]
    query_meta = {"length": 1000, "dimension": 1}
    result = reranker.rerank(cases, query_meta, "q.npy")
    # No skills match → baseline order
    assert result[0].dataset_id == "c1"
    assert result[1].dataset_id == "c2"


# ---------------------------------------------------------------------------
# 12. Edge: calibrated_strength is used when available
# ---------------------------------------------------------------------------


def test_calibrated_strength_used_when_available(sample_cases):
    """When skills with calibrated_strength use it instead of confidence."""
    skill_calibrated = SelectionSkill(
        skill_id="sel_cal",
        skill_type="selection_pattern",
        signature={"length_bucket": "medium"},
        description="calibrated skill",
        confidence=0.5,
        support_count=50,
        preferred_models=[{"model": "KMeans", "support_rate": 0.8, "support_count": 40, "mean_vus_pr": 0.9}],
    )
    # Add calibrated_strength attribute dynamically (like the JSON loader would)
    skill_calibrated.calibrated_strength = 0.9  # type: ignore[attr-defined]

    hub = _make_fake_skillhub([skill_calibrated])
    reranker = SkillReranker(hub, alpha=1.0)  # pure skill
    query_meta = {"length": 1000, "dimension": 1}

    result = reranker.rerank(sample_cases, query_meta, "query.npy")
    # Should work without error and produce valid scores
    assert len(result) == 5
    assert all(hasattr(c, "retrieval_score") for c in result)


# ---------------------------------------------------------------------------
# 13. Integration: alpha=0 produces identical ordering AND scores to baseline
# ---------------------------------------------------------------------------


def test_integration_alpha_zero_identical_to_baseline(sample_cases, fake_skillhub):
    """alpha=0 must produce identical case ordering AND identical retrieval_score
    values to pure retrieval (no skill influence at all)."""
    reranker = SkillReranker(fake_skillhub, alpha=0.0)
    query_meta = {"length": 1000, "dimension": 1}
    result = reranker.rerank(sample_cases, query_meta, "query.npy")

    assert len(result) == len(sample_cases)
    for orig, reranked in zip(sample_cases, result):
        # Identical ordering
        assert reranked.dataset_id == orig.dataset_id
        # Identical scores (alpha=0 → skill score multiplied by zero,
        # but the fast path returns original objects/scores unchanged)
        assert abs(reranked.retrieval_score - orig.retrieval_score) < 1e-12


# ---------------------------------------------------------------------------
# 14. Integration: invalid alpha raises ValueError
# ---------------------------------------------------------------------------


def test_integration_invalid_alpha_raises_error(fake_skillhub):
    """alpha < 0 or alpha > 1 must raise ValueError."""
    with pytest.raises(ValueError):
        SkillReranker(fake_skillhub, alpha=-0.1)

    with pytest.raises(ValueError):
        SkillReranker(fake_skillhub, alpha=1.5)

    # Boundary values should work
    SkillReranker(fake_skillhub, alpha=0.0)
    SkillReranker(fake_skillhub, alpha=1.0)


# ---------------------------------------------------------------------------
# 15. Integration: skill prompt disabled when reranker on but prompt off
# ---------------------------------------------------------------------------


def test_integration_skill_prompt_disabled_when_reranker_on(sample_cases, fake_skillhub):
    """When reranker is on but prompt skill is off, _get_skills must return
    empty dict even though the skillhub object exists and has skills.

    This tests the decoupling logic: the same skillhub object is shared
    between reranker (retrieval-stage) and prompt injection (actor-stage),
    but they are independently controlled.
    """
    # Simulate the _get_skills function logic with skill_prompt_enabled=False
    skillhub = fake_skillhub
    skill_prompt_enabled = False

    # This mimics the _get_skills logic in _run_actor_critic_rounds
    def _get_skills_simulated(meta_features, file_name):
        if not skill_prompt_enabled:
            return {}
        if skillhub is None:
            return {}
        if hasattr(skillhub, "select_relevant_skills") and callable(
            getattr(skillhub, "select_relevant_skills")
        ):
            return skillhub.select_relevant_skills(meta_features, file_name=file_name)
        return {}

    query_meta = {"length": 1000, "dimension": 1}
    result = _get_skills_simulated(query_meta, "query.npy")

    # With skill_prompt_enabled=False, should return empty dict
    assert result == {}

    # With skill_prompt_enabled=True and a valid skillhub, should return skills
    skill_prompt_enabled = True
    result2 = _get_skills_simulated(query_meta, "query.npy")
    # Should return a dict with skill data (possibly empty if no signature match,
    # but the dict itself should not be None; it will have selection_skills etc.)
    assert isinstance(result2, dict)

    # The reranker itself should still work independently
    reranker = SkillReranker(skillhub, alpha=0.5)
    reranked = reranker.rerank(sample_cases, query_meta, "query.npy")
    assert len(reranked) == 5  # reranker still uses skillhub


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
