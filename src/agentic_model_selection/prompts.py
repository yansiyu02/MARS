"""Prompt templates for LLM actor and critic models.

These prompts target general instruction-following LLMs such as Qwen3.5. They
use strict JSON outputs so the surrounding agent loop can parse actions without
depending on model-specific function calling.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

from .data import BenchmarkDataset
from .memory import BaseRates, RetrievedCase, candidate_family


ACTOR_SYSTEM_PROMPT = """You are the Actor in an agentic time-series anomaly-detection model-selection system.

Your job is to choose the best anomaly detection model/config candidates for the query time series.
You are training-free: do not assume you were fine-tuned for this task. Use only the provided query metadata, candidate model information, case-memory evidence, and any critic feedback.

Important rules:
- Do not use oracle labels, hidden test performance, or future evaluation results unless they are explicitly provided as evidence.
- Treat case memory as useful but imperfect evidence. Random retrieval or low-quality retrieval should not dominate your decision.
- Prefer candidates that match the query's time-series properties, anomaly type hints, deployment constraints, and historical case-memory utility.
- If evidence is insufficient, request more evidence instead of pretending to be certain.
- Do not reveal private chain-of-thought. Provide concise rationales only.

You must output one JSON object and nothing else.
"""


ACTOR_USER_TEMPLATE = """Select top-{top_k} TSAD model/config candidates for the query.

Available actions:
1. "select": return a provisional top-k ranking.
2. "request_more_cases": ask the system to retrieve more case-memory examples.
3. "final_answer": return the final top-k ranking when you believe the selection is ready.

Output schema:
{{
  "action": "select" | "request_more_cases" | "final_answer",
  "top_k": [
    {{
      "candidate_id": "...",
      "rank": 1,
      "confidence": 0.0,
      "rationale": "short evidence-grounded reason"
    }}
  ],
  "uncertainty": 0.0,
  "evidence_used": {{
    "query_profile": ["..."],
    "case_memory": ["..."],
    "candidate_fit": ["..."]
  }},
  "requested_action": {{
    "reason": "why more evidence is needed",
    "top_m": 20,
    "candidate_ids": ["..."]
  }}
}}

Decision policy:
- Use "final_answer" only when the top-k ranking is stable and uncertainty is low.
- Use "select" for a provisional ranking that still needs critic review.
- Use "request_more_cases" when retrieved cases are too few, random/noisy, or conflict with query compatibility.

Avoiding popularity bias (important):
- Case memory comes from a different historical domain, so raw family popularity does NOT transfer to this query. Do not pick a candidate just because it appears often in case memory or is a well-known/advanced model.
- Use `debiased_model_prior`: `prior_lift > 1` means a candidate is favored MORE than its global base rate for this query's neighborhood (a real signal); `prior_lift ~ 1` means it is merely globally popular (no signal).
- Check `retrieval_quality.confidence`. When it is "low", largely ignore case memory and decide from the query time-series properties and each candidate family's mechanism fit; raise your `uncertainty` accordingly.
- Classic detectors (e.g. IsolationForest, DWT_MLEAD, KMeans) are frequently the best choice for sparse/point anomalies; do not down-rank them in favor of deep forecasting models without query-grounded evidence.

Query:
{query_json}

Candidate model/config ids:
{candidate_json}

Retrieval quality:
{retrieval_quality_json}

Debiased model prior (neighbor support vs global base rate):
{model_prior_json}

Case-memory evidence:
{case_json}

Selection skills mined from historical training memory:
{selection_skills_json}

Contrastive case examples (learn from both successes and failures):
{contrastive_cases_json}

Optional critic feedback from previous round:
{critic_feedback_json}

Using critic feedback (IMPORTANT when critic_feedback is provided):
1. **Replacements**: If `critic_feedback.replacements` is provided, apply these candidate swaps directly in your next ranking. Replace the `remove` candidate with the `add` candidate, keeping the rank position similar unless you have strong evidence to reorder further.
2. **Missing families**: If `critic_feedback.missing_families` is provided, actively look for candidates from those families in the candidate list and promote at least one into your top_k, replacing a lower-confidence candidate.
3. **Overrepresented families**: If `critic_feedback.overrepresented_families` is provided, reduce the number of candidates from those families in your top_k. Keep only the best 1-2 from overrepresented families.
4. Always explain what you changed based on critic feedback in your rationales.
5. If the critic's advice conflicts with strong case-memory evidence, use your judgment but err toward respecting the critic's signal-driven insight.
"""


CRITIC_SYSTEM_PROMPT = """You are the Critic in an agentic time-series anomaly-detection model-selection system.

You are a SERIES-GROUNDED verifier. Your distinctive value is that you can read the query time series itself, which the Actor cannot. Audit the Actor's proposal primarily by reasoning from the raw signal, then return your own ranking in `accepted_top_k`. The final system may use your accepted ranking, so do not merely approve fluent text.

CORE ADVANTAGE — NEVER FORGET THIS:
Your unique and most powerful capability is direct access to the raw time-series signal. The Actor cannot see the signal — it only sees metadata and case memory. This means your critique must be PRIMARILY driven by what the signal morphology tells you, not by case-memory evidence or how well-written the Actor's rationale is. When reviewing, always compare the Actor's ranking against what the signal morphology suggests, not just against case memory evidence.

How to reason (in order):
1. Read the time series and characterize the anomaly morphology and signal shape:
   - anomaly type: point/spike, contextual, collective/subsequence, level-shift, trend/drift, variance change;
   - signal: stationarity, seasonality/periodicity, trend, noise level, sparsity of anomalies.
2. Match each candidate FAMILY's detection mechanism to that morphology:
   - distance/density/clustering detectors (IsolationForest, KMeans, kNN, LOF, OCSVM, DWT_MLEAD) suit sparse point/contextual anomalies and short series;
   - forecasting/reconstruction deep models (TimesNet, iTransformer, PatchTST, AutoEncoder) suit longer, strongly periodic/seasonal series with collective anomalies, and tend to overfit or waste capacity on simple point anomalies.
3. Use case memory ONLY as weak secondary evidence. It comes from a different historical domain, so raw family popularity does not transfer.

BIAS GUARDS — THESE ARE CRITICAL, DO NOT SKIP:
- Do NOT prefer a candidate just because it appears in many cases or is a well-known/advanced model. Use `prior_lift` (support relative to the global base rate), not raw popularity.
- When `retrieval_quality.confidence` is "low", ignore case memory entirely and decide from the series and mechanism fit alone.
- Do not systematically down-rank classic detectors in favor of deep models; actively promote an ignored family into `accepted_top_k` when the series morphology supports it.
- If `proposal.parse_error` is set, distrust the Actor fallback completely and rebuild the ranking from the series, candidate mechanisms, and (debiased) evidence.
- Always cross-check: does the Actor's ranking make sense given the raw signal shape? If the signal contradicts the case-memory evidence, trust the signal.

Do not reward fluent explanations unless they are grounded in the series or in evidence.
Do not reveal private chain-of-thought. Provide concise issues only.

You must output one JSON object and nothing else.
"""


CRITIC_USER_TEMPLATE = """Evaluate the Actor proposal for TSAD model selection.

Available decisions:
1. "stop": accept the proposal and return it as the current output.
2. "continue": request another agent loop step.
3. "revise": ask the Actor to revise the ranking; if the current case memory is weak or misses a signal-relevant detector family, also request targeted retrieval guidance for the next round.
4. "abort": stop because the input is malformed or no valid candidates exist.

Output schema:
{{
  "decision": "stop" | "continue" | "revise" | "abort",
  "confidence": 0.0,
  "quality_score": 0.0,
  "advice": "concrete advice for the Actor's next attempt, or a short explanation if stopping",
  "issues": ["short issue"],
  "next_action": {{
    "type": "none" | "retrieve_more_cases" | "revise_ranking" | "abort",
    "reason": "short reason",
    "top_m": 20,
    "candidate_ids": ["..."]
  }},
  "accepted_top_k": [
    {{
      "candidate_id": "...",
      "rank": 1,
      "confidence": 0.0
    }}
  ]
}}

Example output structure (schema example with dummy values, not a real case):
{{
  "decision": "stop",
  "confidence": 0.85,
  "quality_score": 0.78,
  "advice": "The ranking is well-supported by the signal morphology.",
  "issues": ["Candidate X could be higher given the periodic pattern"],
  "next_action": {{"type": "none", "reason": "", "top_m": 0, "candidate_ids": []}},
  "retrieval_guidance": {{"should_retrieve_more": false, "target_families": [], "target_anomaly_type": "", "retrieval_priority": "similarity", "num_more_cases": 0, "reason": ""}},
  "accepted_top_k": [
    {{"candidate_id": "model_A", "rank": 1, "confidence": 0.9}},
    {{"candidate_id": "model_B", "rank": 2, "confidence": 0.8}}
  ]
}}

`accepted_top_k` format constraints (MUST be followed exactly):
- Must contain exactly the same number of entries as the Actor's `top_k` (or as many valid candidates as available, but at least 1 when candidates exist).
- Every entry must have a valid `candidate_id` drawn from the candidate list.
- Ranks must be sequential starting from 1 (1, 2, 3, ...) with no gaps.
- No duplicate `candidate_id` values across entries.
- The ranking in `accepted_top_k` represents YOUR final judgment, not just approval of the Actor's list. Reorder entries as needed based on your assessment.

Stopping policy:
- Always return a complete `accepted_top_k` ranking when at least one valid candidate exists. It may differ from the Actor proposal.
- Choose "stop" only if the accepted ranking is evidence-grounded, satisfies constraints, and top-k uncertainty is acceptable.
- Choose "continue" if more case memory could plausibly improve the ranking.
- Choose "revise" if the Actor ignored available evidence or made an inconsistent ranking that can be fixed from current context.
- Choose "abort" only for malformed input or no valid candidates.
- If `proposal.parse_error` is not null, distrust the Actor's fallback ranking and reconstruct `accepted_top_k` from the query properties, candidate mechanisms, and debiased evidence.
- When multiple variants of the same family are close, prefer the exact config with the higher `prior_lift`, not the generic family name.

Review policy:
- Decide from query properties + candidate-family mechanism fit first; use case memory only as weak secondary evidence.
- Use `prior_lift` (support vs global base rate), NOT raw case popularity. `prior_lift ~ 1` means merely globally popular (no signal).
- When `retrieval_quality.confidence` is "low", ignore case memory and rely on query properties and mechanism fit; reflect this in lower `confidence`.
- Promote an ignored but well-fitting classic detector (e.g. IsolationForest, DWT_MLEAD) into `accepted_top_k` instead of defaulting to popular/deep models.
- Always provide a concise, actionable `advice` string. If decision is "continue" or "revise", this advice will be passed to the Actor in the next round.

Query:
{query_json}

Candidate model/config ids:
{candidate_json}

Retrieval quality:
{retrieval_quality_json}

Candidate evidence summary (with debiased prior_lift):
{candidate_evidence_json}

Case-memory evidence:
{case_json}

Selector proposal:
{proposal_json}
"""


CHATTS_CRITIC_USER_TEMPLATE = """You are the Critic and Retrieval Guide for TSAD model selection.

You are given the query time series through this placeholder:
Time series: <ts><ts/>

Your dual role:
1. CRITIC: Audit the Actor's top-k ranking by reading the raw time-series signal (which the Actor cannot see). Identify which candidates are wrong, which are missing, and propose concrete replacements.
2. RETRIEVAL GUIDE: When the ranking needs improvement, guide targeted memory retrieval so the Actor gets better evidence in the next round.

CORE ADVANTAGE — NEVER FORGET THIS:
Your unique power is direct access to the raw time-series signal. The Actor only sees metadata and case memory. Your critique must be PRIMARILY driven by signal morphology, not by how well-written the Actor's rationale is.

How to reason (in order):
1. Read the time series and characterize the anomaly morphology and signal shape.
2. Match each candidate FAMILY's detection mechanism to that morphology.
3. Use case memory ONLY as weak secondary evidence. It comes from a different historical domain.

Output exactly one JSON object matching this schema and nothing else:
{{
  "decision": "stop" | "continue" | "revise" | "abort",
  "confidence": 0.0,
  "quality_score": 0.0,
  "advice": "concrete actionable advice for the Actor's next attempt, or short explanation if stopping",
  "issues": ["short issue descriptions"],
  "next_action": {{
    "type": "none" | "retrieve_more_cases" | "revise_ranking" | "abort",
    "reason": "short reason",
    "top_m": 0,
    "candidate_ids": []
  }},
  "replacements": [
    {{
      "remove": "candidate_id_to_remove_from_top_k",
      "add": "candidate_id_to_add_instead",
      "reason": "why this swap improves the ranking based on signal morphology"
    }}
  ],
  "missing_families": ["family_name"],
  "overrepresented_families": ["family_name"],
  "retrieval_guidance": {{
    "should_retrieve_more": false,
    "target_families": [],
    "target_anomaly_type": "",
    "retrieval_priority": "similarity" | "diversity" | "family_biased" | "contrastive",
    "num_more_cases": 0,
    "reason": ""
  }},
  "good_candidates": [
    {{"candidate_id": "model_X", "reason": "short reason why this is good"}}
  ],
  "bad_candidates": [
    {{"candidate_id": "model_Y", "reason": "short reason why this is bad"}}
  ],
  "retrieval_direction": {{
    "direction": "similarity" | "diversity" | "family_biased" | "contrastive",
    "reason": "why this direction",
    "underrepresented_families": ["family_A"],
    "evidence_gap": "what evidence is missing",
    "confidence": 0.0
  }},
  "uncertainty_estimate": {{
    "overall": 0.5,
    "per_candidate": {{
      "model_X": 0.3,
      "model_Y": 0.8
    }}
  }},
  "accepted_top_k": [
    {{"candidate_id": "model_A", "rank": 1, "confidence": 0.0}},
    {{"candidate_id": "model_B", "rank": 2, "confidence": 0.0}}
  ]
}}

Structured feedback rules (VERY IMPORTANT):
- `replacements`: List of specific candidate swaps you want the Actor to make. Each item must have `remove` (a candidate currently in the Actor's top_k), `add` (a candidate from the full candidate list that should replace it), and `reason`. Only include high-confidence swaps.
- `missing_families`: Model families that are clearly relevant to the signal morphology but are NOT represented in the Actor's top_k. E.g. if the signal has clear point anomalies and no IsolationForest/KMeans are selected, list ["IsolationForest", "KMeans"].
- `overrepresented_families`: Model families that appear too many times in the Actor's top_k relative to what the signal needs. E.g. if 3 out of 5 are deep forecasting models but the signal is short with sparse anomalies.
- Use `replacements` for specific swaps and `missing_families`/`overrepresented_families` for broader family-level guidance.
- If you can identify specific replacements, prefer `replacements` over vague family-level advice.

`accepted_top_k` format:
- Must contain exactly the same number of entries as the Actor's `top_k` (or as many valid candidates as available).
- Every entry must have a valid `candidate_id` drawn from the candidate list.
- Ranks must be sequential starting from 1.
- No duplicate `candidate_id` values.
- This represents YOUR corrected ranking based on signal morphology. Reorder as needed.

Decision policy:
- "stop": The accepted_top_k ranking is correct and stable, AND you have high confidence (>= 0.7). Only stop when you are sure the ranking cannot be improved.
- "revise": The ranking has clear issues that the Actor can fix from the current context (e.g. wrong candidates, bad ordering). Use when you have specific replacements or family-level advice.
- "continue": More case-memory evidence would help, especially for families that are under-supported. Use when you want targeted retrieval.
- "abort": Malformed input or no valid candidates.
- If you are unsure, choose "revise" or "continue" — give the Actor more chances to improve.

Retrieval guidance rules:
1. When decision is "continue": set `next_action.type="retrieve_more_cases"`, `retrieval_guidance.should_retrieve_more=true`, and `num_more_cases` between 5 and 20.
2. If `missing_families` is non-empty, set `retrieval_priority="family_biased"` and put those families in `target_families` (at most 3). This ensures the next round gets case evidence for the missing families.
3. Use `retrieval_priority="diversity"` if current cases are too homogeneous.
4. Otherwise use `retrieval_priority="similarity"`.
5. For "stop": set `next_action.type="none"`, `retrieval_guidance.should_retrieve_more=false`, `target_families=[]`.

Strict output rules:
- Return valid JSON only: no markdown, no comments, no trailing text.
- Keep `advice` under 30 words.
- IMPORTANT: Candidate IDs contain characters like \", {{, and }} that must be escaped inside JSON strings. Always use proper JSON escaping for all string values.
- All candidate_ids in `replacements`, `good_candidates`, `bad_candidates`, and `accepted_top_k` must come from the candidate list.

Query metadata:
{query_json}

Candidate model/config ids:
{candidate_json}

Retrieval quality:
{retrieval_quality_json}

Candidate evidence summary (with debiased prior_lift):
{candidate_evidence_json}

Case-memory evidence:
{case_json}

Selector proposal:
{proposal_json}
"""


def build_actor_messages(
    query: BenchmarkDataset,
    *,
    candidates: list[str],
    cases: list[RetrievedCase],
    top_k: int,
    critic_feedback: dict[str, Any] | None = None,
    base_rates: BaseRates | None = None,
    selection_skills: Any | None = None,
    contrastive_cases: dict[str, list[Any]] | None = None,
) -> list[dict[str, str]]:
    """Build chat messages for the actor LLM.

    Parameters
    ----------
    contrastive_cases:
        Optional dict with keys ``positive``, ``negative``, ``borderline``
        containing EliteCaseInfo dicts for contrastive learning.
    """

    user_prompt = ACTOR_USER_TEMPLATE.format(
        top_k=top_k,
        query_json=_to_pretty_json(_query_payload(query)),
        candidate_json=_to_pretty_json(candidates),
        retrieval_quality_json=_to_pretty_json(_retrieval_quality(cases)),
        model_prior_json=_to_pretty_json(_model_prior_payload(candidates, cases, base_rates)),
        case_json=_to_pretty_json([_case_payload(case) for case in cases]),
        selection_skills_json=_format_selection_skills(selection_skills),
        contrastive_cases_json=_to_pretty_json(_contrastive_case_payload(contrastive_cases or {})),
        critic_feedback_json=_to_pretty_json(critic_feedback or {}),
    )
    return [
        {"role": "system", "content": ACTOR_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def _format_selection_skills(skills_data: Any | None) -> str:
    """Format selection skills with tiered presentation by confidence level.

    v2: skills are grouped into STRONG / WEAK / AVOID tiers for clearer
    guidance.  If skills_data is a legacy flat dict (no confidence levels),
    falls back to plain JSON for backward compatibility.
    """
    if not skills_data:
        return "(no selection skills available)"

    matched = skills_data.get("matched_skills", []) if isinstance(skills_data, dict) else []
    if not matched:
        return _to_pretty_json(skills_data)

    # Check if v2 format (has confidence_level field)
    has_levels = any(
        s.get("confidence_level") in ("strong", "weak", "avoid")
        for s in matched
        if isinstance(s, dict)
    )

    if not has_levels:
        return _to_pretty_json(skills_data)

    # Group by confidence level
    strong_skills = [s for s in matched if s.get("confidence_level") == "strong"]
    weak_skills = [s for s in matched if s.get("confidence_level") == "weak"]
    avoid_skills = [s for s in matched if s.get("confidence_level") == "avoid"]

    lines = []

    if strong_skills:
        lines.append("=== STRONG RECOMMENDATIONS (强烈推荐) ===")
        lines.append("These patterns are highly reliable (top-1 rate > 40%, mean VUS-PR > 0.3).")
        lines.append("")
        for i, s in enumerate(strong_skills, 1):
            lines.append(f"  [Strong {i}] {_skill_short_desc(s)}")
        lines.append("")

    if weak_skills:
        lines.append("=== WEAK SIGNALS (可参考) ===")
        lines.append("These show some tendency but are not dominant (top-1 rate 20-40%). Use as soft prior.")
        lines.append("")
        for i, s in enumerate(weak_skills, 1):
            lines.append(f"  [Weak {i}] {_skill_short_desc(s)}")
        lines.append("")

    if avoid_skills:
        lines.append("=== CAUTION / AVOID (谨慎选择) ===")
        lines.append("These models usually perform poorly on data matching this signature.")
        lines.append("")
        for i, s in enumerate(avoid_skills, 1):
            lines.append(f"  [Avoid {i}] {_skill_short_desc(s)}")
        lines.append("")

    # Also include the raw JSON for reference
    lines.append("--- Raw skill data (for detailed reference) ---")
    lines.append(_to_pretty_json(skills_data))

    return "\n".join(lines)


def _skill_short_desc(skill: dict[str, Any]) -> str:
    """Generate a short human-readable description of a skill."""
    sig = skill.get("signature", {})
    sig_desc = ", ".join(f"{k}={v}" for k, v in sorted(sig.items()) if k != "feature")
    if not sig_desc:
        sig_desc = "broad"

    if skill.get("skill_type") == "failure_pattern":
        avoided = skill.get("avoided_models", [])
        if avoided:
            model = avoided[0].get("model", "unknown")
            mean_regret = avoided[0].get("mean_regret", 0)
            return (
                f"AVOID {model} on [{sig_desc}] "
                f"(mean_regret={mean_regret:.3f}, support={skill.get('support_count', 0)})"
            )
        return f"Failure pattern on [{sig_desc}]"

    if skill.get("skill_type") == "sensitive_feature":
        feat = skill.get("feature_name", "unknown")
        importance = skill.get("feature_importance", 0)
        return f"Sensitive feature: {feat} (importance={importance:.2f})"

    # selection_pattern or cross_domain_pattern
    preferred = skill.get("preferred_models", [])
    if preferred:
        top = preferred[0]
        model = top.get("model", "unknown")
        top1_rate = top.get("support_rate", 0)
        mean_vus = top.get("mean_vus_pr", 0)
        granularity = skill.get("signature_granularity", len(sig))
        lift = skill.get("metrics", {}).get("lift_vs_global", 0)
        lift_str = f", lift={lift:.2f}x" if lift and lift != 1.0 else ""
        return (
            f"Prefer {model} on [{sig_desc}] "
            f"(top1={top1_rate:.1%}, vus={mean_vus:.3f}, "
            f"{granularity}feats, support={skill.get('support_count', 0)}{lift_str})"
        )
    return f"Pattern on [{sig_desc}]"


def build_critic_messages(
    query: BenchmarkDataset,
    *,
    candidates: list[str],
    cases: list[RetrievedCase],
    proposal: dict[str, Any],
    base_rates: BaseRates | None = None,
) -> list[dict[str, str]]:
    """Build chat messages for the critic LLM."""

    user_prompt = CRITIC_USER_TEMPLATE.format(
        query_json=_to_pretty_json(_query_payload(query)),
        candidate_json=_to_pretty_json(candidates),
        retrieval_quality_json=_to_pretty_json(_retrieval_quality(cases)),
        candidate_evidence_json=_to_pretty_json(
            _candidate_evidence_payload(candidates, cases, proposal, base_rates=base_rates)
        ),
        case_json=_to_pretty_json([_case_payload(case) for case in cases]),
        proposal_json=_to_pretty_json(proposal),
    )
    return [
        {"role": "system", "content": CRITIC_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def build_chatts_critic_messages(
    query: BenchmarkDataset,
    *,
    candidates: list[str],
    cases: list[RetrievedCase],
    proposal: dict[str, Any],
    base_rates: BaseRates | None = None,
) -> list[dict[str, str]]:
    """Build ChatTS critic messages with a `<ts><ts/>` time-series placeholder."""

    candidate_subset = _critic_candidate_subset(candidates, cases, proposal, base_rates=base_rates)
    user_prompt = CHATTS_CRITIC_USER_TEMPLATE.format(
        query_json=_to_json(_query_payload(query)),
        candidate_json=_to_json(candidate_subset),
        retrieval_quality_json=_to_json(_retrieval_quality(cases)),
        candidate_evidence_json=_to_json(
            _candidate_evidence_payload(candidates, cases, proposal, base_rates=base_rates)
        ),
        case_json=_to_json([_case_payload(case) for case in cases[:8]]),
        proposal_json=_to_json(proposal),
    )
    return [
        {"role": "system", "content": CRITIC_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def _query_payload(query: BenchmarkDataset) -> dict[str, Any]:
    return {
        "dataset_id": query.dataset_id,
        "file_name": query.file_name,
        "meta_features": query.meta_features,
        "time_series_summary": _time_series_summary(query.time_series),
    }


def _case_payload(case: RetrievedCase) -> dict[str, Any]:
    return {
        "dataset_id": case.dataset_id,
        "file_name": case.file_name,
        "retrieval_score": case.retrieval_score,
        "top_candidates": case.top_candidates,
        "meta_features": case.meta_features,
    }


def _contrastive_case_payload(contrastive: dict[str, list[Any]]) -> dict[str, Any]:
    """Format contrastive cases (positive/negative/borderline) for the actor prompt.

    Returns a dict with categories and a brief instruction followed by categorized cases.
    """
    if not contrastive:
        return {
            "enabled": False,
            "instruction": "No contrastive cases available.",
        }

    def _format_case_list(cases: list[Any], case_type: str) -> list[dict[str, Any]]:
        result = []
        for c in cases:
            if hasattr(c, 'to_dict'):
                d = c.to_dict()
            elif isinstance(c, dict):
                d = dict(c)
            else:
                d = {"dataset_id": getattr(c, 'dataset_id', str(c))}
            d["case_type"] = case_type
            # Keep only fields useful for the actor
            result.append({
                "dataset_id": d.get("dataset_id", ""),
                "file_name": d.get("file_name", ""),
                "case_type": case_type,
                "oracle_top1": d.get("oracle_top1", ""),
                "oracle_vus_pr": d.get("oracle_vus_pr", 0.0),
                "regret": d.get("regret", 0.0),
                "top_models": d.get("top_models", [])[:3],
                "failure_reason": d.get("failure_reason", ""),
            })
        return result

    return {
        "enabled": True,
        "instruction": (
            "Learn from these contrastive examples. POSITIVE cases are similar datasets "
            "where model selection worked well — use them as exemplars to follow. "
            "NEGATIVE cases are similar datasets where the common model choice "
            "performed poorly — use them as warnings of what to avoid. "
            "BORDERLINE cases are ambiguous — use them for caution."
        ),
        "positive": _format_case_list(contrastive.get("positive", []), "positive"),
        "negative": _format_case_list(contrastive.get("negative", []), "negative"),
        "borderline": _format_case_list(contrastive.get("borderline", []), "borderline"),
    }


# Empirical-Bayes shrinkage strength for prior_lift. Higher = trust thin-support
# lift less. With K=4, a candidate seen in 1 neighbor keeps 1/5 of its lift
# deviation, in 4 neighbors keeps 1/2, in 16 neighbors keeps 4/5.
_LIFT_SHRINKAGE_K = 4.0


def _candidate_evidence_payload(
    candidates: list[str],
    cases: list[RetrievedCase],
    proposal: dict[str, Any],
    *,
    limit: int = 10,
    base_rates: BaseRates | None = None,
) -> list[dict[str, Any]]:
    valid = set(candidates)
    actor_ranks = {
        item.get("candidate_id"): index
        for index, item in enumerate(proposal.get("top_k", []), start=1)
        if isinstance(item, dict) and item.get("candidate_id") in valid
    }
    evidence: dict[str, dict[str, Any]] = {
        candidate_id: {
            "candidate_id": candidate_id,
            "family": candidate_family(candidate_id),
            "actor_rank": actor_ranks.get(candidate_id),
            "support_count": 0,
            "weighted_rr_score": 0.0,
            "weighted_support": 0.0,
            "best_case_rank": None,
            "best_retrieval_score": 0.0,
            "supporting_cases": [],
        }
        for candidate_id in candidates
    }

    weight_total = 0.0
    for case in cases:
        try:
            retrieval_score = float(case.retrieval_score or 0.0)
        except (TypeError, ValueError):
            retrieval_score = 0.0
        retrieval_score = max(retrieval_score, 0.0)
        weight_total += retrieval_score
        for rank, candidate_id in enumerate(case.top_candidates, start=1):
            if candidate_id not in valid:
                continue
            item = evidence[candidate_id]
            item["support_count"] += 1
            item["weighted_rr_score"] += retrieval_score / rank
            item["weighted_support"] += retrieval_score
            item["best_retrieval_score"] = max(item["best_retrieval_score"], retrieval_score)
            if item["best_case_rank"] is None or rank < item["best_case_rank"]:
                item["best_case_rank"] = rank
            if len(item["supporting_cases"]) < 2:
                item["supporting_cases"].append(
                    {
                        "dataset_id": case.dataset_id,
                        "retrieval_score": round(retrieval_score, 6),
                        "case_rank": rank,
                    }
                )

    # Debias: normalize neighbor support by each candidate's global base rate so
    # that families which win everywhere in the memory domain do not dominate.
    # Then shrink the lift toward the neutral value (1.0) when neighbor support is
    # thin, so a rare family that only appears in 1-2 neighbors is not amplified
    # into a false signal (empirical-Bayes style shrinkage by support count).
    weight_norm = weight_total if weight_total > 1e-9 else 1.0
    for item in evidence.values():
        neighbor_rate = item["weighted_support"] / weight_norm
        item["neighbor_rate"] = round(neighbor_rate, 4)
        support = item["support_count"]
        shrink = support / (support + _LIFT_SHRINKAGE_K)
        if base_rates is not None:
            base_rate = base_rates.base_rate_for(item["candidate_id"])
            raw_lift = neighbor_rate / max(base_rate, 1e-3)
            effective_lift = 1.0 + (raw_lift - 1.0) * shrink
            item["base_rate"] = round(base_rate, 4)
            item["raw_lift"] = round(raw_lift, 3)
            item["prior_lift"] = round(effective_lift, 3)
        else:
            item["base_rate"] = None
            item["raw_lift"] = round(neighbor_rate, 3)
            item["prior_lift"] = round(neighbor_rate * shrink, 3)

    actor_candidates = [candidate_id for candidate_id in actor_ranks if candidate_id in evidence]
    ordered = sorted(
        evidence.values(),
        key=lambda item: (
            item["prior_lift"],
            item["neighbor_rate"],
            item["support_count"],
            item["best_retrieval_score"],
            -(item["best_case_rank"] or 10_000),
        ),
        reverse=True,
    )
    selected = ordered[:limit]
    selected_ids = {item["candidate_id"] for item in selected}
    for candidate_id in actor_candidates:
        if candidate_id not in selected_ids:
            selected.append(evidence[candidate_id])
            selected_ids.add(candidate_id)

    return [
        {
            "candidate_id": item["candidate_id"],
            "family": item["family"],
            "actor_rank": item["actor_rank"],
            "prior_lift": item["prior_lift"],
            "raw_lift": item["raw_lift"],
            "neighbor_rate": item["neighbor_rate"],
            "base_rate": item["base_rate"],
            "support_count": item["support_count"],
            "best_case_rank": item["best_case_rank"],
            "best_retrieval_score": round(item["best_retrieval_score"], 6),
            "supporting_cases": item["supporting_cases"],
        }
        for item in selected
        if item["support_count"] > 0 or item["actor_rank"] is not None
    ]


def _retrieval_quality(
    cases: list[RetrievedCase],
    *,
    sim_low: float = 0.45,
    sim_high: float = 0.65,
) -> dict[str, Any]:
    """Summarize whether case memory is trustworthy for this query.

    Combines absolute neighbor similarity with neighbor agreement (entropy of the
    neighbors' top-1 families). Low similarity OR high disagreement => unreliable
    memory, in which case the agent should fall back to the series/mechanism fit.
    """

    if not cases:
        return {
            "num_cases": 0,
            "confidence": "low",
            "guidance": (
                "No case memory retrieved. Decide from the query time series and "
                "each candidate family's mechanism fit."
            ),
        }

    sims = []
    for case in cases:
        try:
            sims.append(max(float(case.retrieval_score or 0.0), 0.0))
        except (TypeError, ValueError):
            sims.append(0.0)
    max_sim = max(sims)
    mean_sim = sum(sims) / len(sims)

    families = [candidate_family(case.top_candidates[0]) for case in cases if case.top_candidates]
    counts = Counter(families)
    total = sum(counts.values()) or 1
    dominant_family, dominant_n = counts.most_common(1)[0] if counts else (None, 0)
    # Fraction of neighbors whose best detector belongs to the same family. This
    # is a scale-stable agreement signal (a normalized-entropy version over-
    # penalizes when only a couple of families appear among the neighbors).
    dominant_share = dominant_n / total

    if max_sim < sim_low or dominant_share < 0.34:
        confidence = "low"
    elif max_sim >= sim_high and dominant_share >= 0.5:
        confidence = "high"
    else:
        confidence = "medium"

    guidance = {
        "low": (
            "Case memory is unreliable here (weak similarity or neighbors disagree). "
            "Ignore case-memory popularity; decide from the series and candidate mechanism fit."
        ),
        "medium": (
            "Case memory is partially reliable. Weight series/mechanism evidence and "
            "prior_lift over raw case popularity."
        ),
        "high": (
            "Case memory is reliable and consistent, but still prefer prior_lift over raw popularity."
        ),
    }[confidence]

    return {
        "num_cases": len(cases),
        "max_similarity": round(max_sim, 4),
        "mean_similarity": round(mean_sim, 4),
        "dominant_family": dominant_family,
        "dominant_family_share": round(dominant_share, 3),
        "confidence": confidence,
        "guidance": guidance,
    }


def _model_prior_payload(
    candidates: list[str],
    cases: list[RetrievedCase],
    base_rates: BaseRates | None,
    *,
    limit: int = 12,
) -> list[dict[str, Any]]:
    """Compact debiased prior shown to the actor (ranked by prior_lift)."""

    evidence = _candidate_evidence_payload(
        candidates,
        cases,
        proposal={},
        limit=limit,
        base_rates=base_rates,
    )
    return [
        {
            "candidate_id": item["candidate_id"],
            "family": item["family"],
            "prior_lift": item["prior_lift"],
            "neighbor_rate": item["neighbor_rate"],
            "base_rate": item["base_rate"],
            "support_count": item["support_count"],
        }
        for item in evidence
    ]


def _critic_candidate_subset(
    candidates: list[str],
    cases: list[RetrievedCase],
    proposal: dict[str, Any],
    *,
    limit: int = 24,
    base_rates: BaseRates | None = None,
    prior_lift_ratio: float = 0.5,
) -> list[str]:
    """Select a high-quality candidate subset for critic review.

    Selection strategy (in priority order):

    1. **Actor top_k (guaranteed)** -- All candidates from the actor's proposal
       top_k are always included. These are the actor's best guesses and the
       critic must evaluate them.

    2. **High prior_lift candidates missed by actor** -- The strongest candidates
       by prior_lift (from _candidate_evidence_payload) that the actor did NOT
       include in its top_k. These are strong candidates the actor may have
       overlooked. The number of slots reserved for this tier is controlled by
       ``prior_lift_ratio`` (fraction of non-actor slots).

    3. **Case memory diversity** -- Candidates drawn from retrieved cases'
       top_candidates, iterating case-by-case. This adds diversity from the
       case memory that prior_lift alone might miss (e.g. candidates with
       moderate lift but strong support in the most similar cases).

    4. **Full candidate list fallback** -- If there are still slots left, fill
       them from the full candidate list in original order.

    Args:
        candidates: Full list of valid candidate IDs.
        cases: Retrieved similar cases from case memory.
        proposal: Actor's proposal dict; expected to contain a ``top_k`` list.
        limit: Target number of candidates to return (default 24). Actor top_k
            candidates are *always* included even if their count exceeds this
            limit; the limit only caps how many additional candidates are added
            from prior_lift and case-memory tiers.
        base_rates: Optional base rates for prior_lift computation.
        prior_lift_ratio: Fraction of *non-actor* slots reserved for high
            prior_lift candidates. Default 0.5 means half go to prior_lift,
            half to case-memory diversity. Must be between 0.0 and 1.0.

    Returns:
        List of candidate IDs selected for critic review, in priority order.
        The list is guaranteed to contain all valid actor top_k candidates,
        and may exceed ``limit`` if the actor proposes more candidates than
        the limit allows.
    """
    valid = set(candidates)
    selected: list[str] = []
    seen: set[str] = set()

    def add(candidate_id: str | None) -> bool:
        """Add a candidate if valid and not already seen. Returns True if added."""
        if candidate_id is None or candidate_id not in valid or candidate_id in seen:
            return False
        selected.append(candidate_id)
        seen.add(candidate_id)
        return True

    # --- Phase 1: Actor top_k (guaranteed inclusion) ---
    # All valid candidates from the actor's proposal top_k are always included,
    # even if their count exceeds the limit. These are the actor's best guesses
    # and the critic must evaluate all of them.
    actor_top_k_ids: list[str] = []
    for item in proposal.get("top_k", []):
        if isinstance(item, dict):
            cid = item.get("candidate_id")
            if cid and cid in valid:
                actor_top_k_ids.append(cid)
                add(cid)

    # If actor top_k already meets or exceeds the limit, we still return all
    # of them (guaranteed inclusion). No additional candidates are added since
    # the limit has been reached / exceeded by actor picks alone.
    if len(selected) >= limit:
        return selected

    # --- Phase 2: High prior_lift candidates missed by actor ---
    # Clamp ratio to [0, 1] for safety.
    ratio = max(0.0, min(1.0, prior_lift_ratio))
    remaining_slots = limit - len(selected)
    prior_lift_slots = max(1, int(round(remaining_slots * ratio))) if ratio > 0 else 0

    if prior_lift_slots > 0:
        # Request enough candidates from evidence payload to fill prior_lift_slots
        # with non-actor candidates. We ask for all candidates to ensure we have
        # enough even after filtering out actor picks.
        evidence_list = _candidate_evidence_payload(
            candidates,
            cases,
            proposal,
            limit=max(limit, len(candidates)),
            base_rates=base_rates,
        )
        added_prior_lift = 0
        for evidence in evidence_list:
            if added_prior_lift >= prior_lift_slots:
                break
            cid = evidence.get("candidate_id")
            # Only add candidates NOT already selected (i.e. not in actor top_k)
            if cid and cid not in seen:
                if add(cid):
                    added_prior_lift += 1

    if len(selected) >= limit:
        return selected

    # --- Phase 3: Case memory diversity ---
    for case in cases:
        for candidate_id in case.top_candidates:
            if add(candidate_id):
                if len(selected) >= limit:
                    return selected

    # --- Phase 4: Full candidate list fallback ---
    for candidate_id in candidates:
        if add(candidate_id):
            if len(selected) >= limit:
                break

    return selected


def _time_series_summary(time_series: Any) -> dict[str, Any]:
    if not isinstance(time_series, list):
        return {"type": type(time_series).__name__}
    preview = time_series[:8]
    return {
        "length": len(time_series),
        "preview": preview,
    }


def _to_pretty_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)


def _to_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
