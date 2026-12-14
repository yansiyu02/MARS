"""Offline Skill Reranker for retrieval-stage score fusion.

Fuses Dual-Gate Encoder retrieval scores with offline SkillHub model preference
scores at the **retrieval/candidate-ranking stage** (NOT via prompt injection).

The SkillReranker takes a list of RetrievedCase objects and reranks them by
combining cosine similarity (retrieval score) with skill-based model preference
signals mined from training data.  The SkillHub is always read-only — no online
updates, to avoid test-data leakage.

Fusion formula::

    fused_score = (1 - alpha) * normalized_retrieval + alpha * normalized_skill

Both scores are min-max normalised across the current case list before fusion
so they live on comparable [0, 1] scales.

``alpha`` is the **skill weight**:

* ``alpha == 0.0`` → pure retrieval pass-through (identical to baseline).
* ``alpha == 1.0`` → pure skill score ranking.

When no skills match the query, the skill score is zero for all cases so
ordering again matches the baseline exactly.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from .memory import RetrievedCase, candidate_family
from .evolving_skillhub import SelectionSkill, dataset_signature


class SkillReranker:
    """Rerank retrieved cases by fusing retrieval similarity with skill preferences.

    Parameters
    ----------
    skillhub : EvolvingSkillHub
        Pre-built, frozen SkillHub object (mined from training data only).
        Must not be modified during evaluation — this class is read-only.
    alpha : float
        Weight for the **skill score** in the fusion.  ``1 - alpha`` is the
        weight for the retrieval similarity score.  Default 0.3 (moderate
        skill influence).  ``alpha=0.0`` is pure retrieval pass-through;
        ``alpha=1.0`` is pure skill ranking.
    top_k_candidates : int
        Number of top candidates per case to inspect when matching skill
        preferred/avoided models.  Default 5.
    use_selection_patterns : bool
        Whether to score selection-pattern skills (preferred models boost).
        Default True.
    use_failure_patterns : bool
        Whether to score failure-pattern skills (avoided models penalise).
        Default True.
    use_avoid_patterns : bool
        Included for interface symmetry; when True, failure_pattern avoided
        models count as negative contributions.  Default True.
    min_skill_confidence : float
        Minimum skill confidence for the skill to contribute.  Default 0.0.
    """

    def __init__(
        self,
        skillhub: Any,  # EvolvingSkillHub (typed as Any to keep import light)
        *,
        alpha: float = 0.3,
        top_k_candidates: int = 5,
        use_selection_patterns: bool = True,
        use_failure_patterns: bool = True,
        use_avoid_patterns: bool = True,
        min_skill_confidence: float = 0.0,
    ) -> None:
        if not 0.0 <= float(alpha) <= 1.0:
            raise ValueError(
                f"alpha must be in [0.0, 1.0], got {alpha}. "
                "alpha=0.0 is pure retrieval baseline, alpha=1.0 is pure skill."
            )
        self.skillhub = skillhub
        self.alpha = float(alpha)
        self.top_k_candidates = int(top_k_candidates)
        self.use_selection_patterns = use_selection_patterns
        self.use_failure_patterns = use_failure_patterns
        self.use_avoid_patterns = use_avoid_patterns
        self.min_skill_confidence = float(min_skill_confidence)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def rerank(
        self,
        cases: list[RetrievedCase],
        query_meta_features: dict[str, Any],
        query_file_name: str = "",
    ) -> list[RetrievedCase]:
        """Rerank cases by fusing retrieval score with skill preference.

        Returns a **new** list of RetrievedCase objects sorted by fused score
        in descending order.  The ``retrieval_score`` field is replaced with
        the fused score.  All other fields are preserved.

        The sort is stable with respect to the original input order, so ties
        preserve the base retrieval ranking.

        Parameters
        ----------
        cases : list[RetrievedCase]
            Cases retrieved by the base encoder, already sorted by
            retrieval_score descending.
        query_meta_features : dict
            Meta-feature dict of the query dataset, used to match skills.
        query_file_name : str
            Optional file name used for domain / dataset-group matching.

        Returns
        -------
        list[RetrievedCase]
            Re-ranked cases with ``retrieval_score`` set to the fused score.
        """
        if not cases:
            return []

        if len(cases) == 1:
            # Nothing to rerank; return as-is (preserve object identity)
            return list(cases)

        # Fast path: alpha=0.0 means skill score has zero weight — return
        # unchanged.  We still return a new list to honour "read-only" contract.
        if self.alpha <= 1e-12:
            return list(cases)

        # 1. Find matched skills for the query
        matched_skills = self._select_matched_skills(query_meta_features, query_file_name)

        # 2. If no skills match, return original order (skill score = 0 for all)
        if not matched_skills:
            return list(cases)

        # 3. Compute per-case skill score
        skill_scores = [
            self._case_skill_score(case, matched_skills)
            for case in cases
        ]

        # 4. Min-max normalise both score distributions across the case list
        retrieval_scores = [case.retrieval_score for case in cases]
        norm_retrieval = _min_max_normalize(retrieval_scores)
        norm_skill = _min_max_normalize(skill_scores)

        # 5. Fuse and re-sort (stable — preserves original order for ties)
        #    fused = (1 - alpha) * norm_retrieval + alpha * norm_skill
        fused_scores = [
            (1.0 - self.alpha) * nr + self.alpha * ns
            for nr, ns in zip(norm_retrieval, norm_skill)
        ]

        # Enumerate with original index for stable tie-breaking
        indexed = list(enumerate(fused_scores))
        # Sort by score descending, then by original index ascending (stable tie-break)
        indexed.sort(key=lambda x: (-x[1], x[0]))

        # Build new RetrievedCase objects with updated retrieval_score
        reranked: list[RetrievedCase] = []
        for orig_idx, fused in indexed:
            case = cases[orig_idx]
            new_case = replace(case, retrieval_score=float(fused))
            reranked.append(new_case)

        return reranked

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _select_matched_skills(
        self,
        meta_features: dict[str, Any],
        file_name: str,
    ) -> list[SelectionSkill]:
        """Select raw SelectionSkill objects relevant to the query.

        Uses the same signature-matching logic as
        ``EvolvingSkillHub.select_relevant_skills`` but returns the raw skill
        objects instead of actor-format dicts.
        """
        skills = getattr(self.skillhub, "skills", None)
        if not skills:
            return []

        sig = dataset_signature(meta_features, file_name)

        scored: list[tuple[float, int, SelectionSkill]] = []
        for skill in skills:
            if skill.confidence < self.min_skill_confidence:
                continue
            if skill.skill_type == "sensitive_feature":
                # Sensitive features are informational only for reranking
                continue
            if skill.skill_type == "cross_domain_pattern":
                # Skip cross-domain for now (not critical)
                continue
            if skill.skill_type == "selection_pattern" and not self.use_selection_patterns:
                continue
            if skill.skill_type == "failure_pattern" and not self.use_failure_patterns:
                continue

            # Signature match score
            skill_sig = skill.signature
            if not skill_sig:
                match_score = 0.0
            else:
                match_score = sum(
                    1 for key, value in sig.items()
                    if skill_sig.get(key) == value
                ) / max(len(skill_sig), 1)

            if match_score <= 0:
                continue

            # Combined score: match quality * confidence
            combined = match_score * 0.6 + skill.confidence * 0.4
            scored.append((combined, skill.support_count, skill))

        # Sort by combined score desc, then support_count desc, then skill_id
        # for deterministic ordering
        scored.sort(key=lambda x: (-x[0], -x[1], x[2].skill_id))

        return [s for _, _, s in scored]

    def _case_skill_score(
        self,
        case: RetrievedCase,
        matched_skills: list[SelectionSkill],
    ) -> float:
        """Compute skill-based preference score for a single case.

        The score is the sum of positive (preferred model) and negative
        (avoided model) contributions from all matched skills, normalised by
        the number of matched skills.

        Parameters
        ----------
        case : RetrievedCase
            The case to score.
        matched_skills : list[SelectionSkill]
            Skills matched to the current query.

        Returns
        -------
        float
            Aggregate skill score for this case.
        """
        if not matched_skills:
            return 0.0

        # Extract top-k candidate model families for this case
        top_k = min(self.top_k_candidates, len(case.top_candidates))
        case_families = {
            candidate_family(cid).lower()
            for cid in case.top_candidates[:top_k]
        }

        total_score = 0.0
        contributing_skills = 0

        for skill in matched_skills:
            skill_contribution = 0.0
            has_contribution = False

            if skill.skill_type == "selection_pattern" and self.use_selection_patterns:
                for pref in skill.preferred_models:
                    model_family = _skill_model_family(pref.get("model", "")).lower()
                    if model_family in case_families:
                        strength = getattr(skill, "calibrated_strength", None)
                        if strength is None:
                            # Fall back to confidence if calibrated_strength not available
                            strength = skill.confidence
                        support_rate = float(pref.get("support_rate", 0.0))
                        skill_contribution += strength * support_rate
                        has_contribution = True

            if skill.skill_type == "failure_pattern" and self.use_failure_patterns and self.use_avoid_patterns:
                for avoid in skill.avoided_models:
                    model_family = _skill_model_family(avoid.get("model", "")).lower()
                    if model_family in case_families:
                        failure_rate = float(avoid.get("failure_rate", 0.0))
                        # Negative contribution: confidence * failure_rate
                        skill_contribution -= skill.confidence * failure_rate
                        has_contribution = True

            if has_contribution:
                total_score += skill_contribution
                contributing_skills += 1

        # Normalise by number of matched skills (not just contributing ones)
        # so the score scale is comparable across queries with different
        # numbers of matched skills.
        denom = max(len(matched_skills), 1)
        return total_score / denom


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def _min_max_normalize(values: list[float]) -> list[float]:
    """Min-max normalise a list of values to [0, 1].

    If all values are identical (or the list has one element), return all zeros
    (since normalised skill score = 0 everywhere is equivalent to no effect
    when fused with retrieval that has also been normalised to a constant,
    and the stable sort preserves original order).
    """
    if not values:
        return []
    vmin = min(values)
    vmax = max(values)
    rng = vmax - vmin
    if rng < 1e-12:
        return [0.0 for _ in values]
    return [(v - vmin) / rng for v in values]


def _skill_model_family(model_name: str) -> str:
    """Extract model family name from a skill model entry.

    Skill model entries may use the same format as candidate IDs
    (e.g. ``"KMeans_{k=5}"``) or may be plain family names (e.g. ``"KMeans"``).
    This helper handles both forms.
    """
    if "_{" in model_name:
        return model_name.split("_{", 1)[0]
    return model_name
