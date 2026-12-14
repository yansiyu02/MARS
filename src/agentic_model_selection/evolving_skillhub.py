"""Offline-built SkillHub for TSAD model selection.

Mined from training data (oracle rankings) to provide selection patterns,
failure patterns, sensitive features, and cross-domain patterns.  The skill
library is built **offline** from ``lm_training_data.jsonl`` and remains
**frozen** during evaluation — no online updates from test queries, to avoid
data leakage.

Originally inspired by AgenticRecTune's self-evolving SkillHub, but here all
mining happens offline so that evaluation is clean and no test oracle
information leaks into the skill library.

All mining parameters are set at build time and the resulting skill library
is serialised to JSON for reuse.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .data import BenchmarkDataset
from .skillhub import dataset_signature, dataset_group


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class SelectionSkill:
    """A single selection-pattern skill."""

    skill_id: str
    skill_type: str  # "selection_pattern" | "failure_pattern" | "sensitive_feature" | "cross_domain_pattern"
    signature: dict[str, str]  # dataset signature buckets this skill applies to
    description: str  # human-readable description
    confidence: float = 0.0  # 0-1, higher = more reliable
    support_count: int = 0  # number of datasets that support this skill
    metrics: dict[str, float] = field(default_factory=dict)  # e.g. mean_vus_pr, mean_regret
    preferred_models: list[dict[str, Any]] = field(default_factory=list)  # for selection_pattern
    avoided_models: list[dict[str, Any]] = field(default_factory=list)  # for failure_pattern
    feature_name: str = ""  # for sensitive_feature
    feature_importance: float = 0.0  # for sensitive_feature
    domains: list[str] = field(default_factory=list)  # for cross_domain_pattern
    rule: str = ""  # natural-language rule for LLM consumption

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExperienceRecord:
    """One evaluation result used to update the skillhub."""

    dataset_id: str
    file_name: str
    signature: dict[str, str]
    predicted_top1: str
    oracle_top1: str
    regret: float  # 0 = perfect, higher = worse
    oracle_vus_pr: float
    predicted_vus_pr: float
    all_candidate_regrets: dict[str, float]


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------


class EvolvingSkillHub:
    """Offline-built skill library mined from training oracle rankings.

    The skillhub is constructed offline from training data and loaded as a
    frozen (read-only) library during evaluation.  It supports the same query
    interface as the static ``skillhub`` module but can contain richer skill
    types (failure patterns, sensitive features, cross-domain patterns).

    Parameters
    ----------
    base_skillhub:
        Optional pre-built static skillhub dict (from ``skillhub.build_skillhub``)
        used to initialise the library.
    min_support:
        Minimum number of supporting datasets required to create a new skill.
    regret_threshold_positive:
        Datasets with regret <= this threshold are "success" cases.
    regret_threshold_negative:
        Datasets with regret >= this threshold are "failure" cases.
    min_confidence_for_actor:
        Only skills with confidence >= this value are returned to the actor.
    enable_failure_patterns:
        Whether to mine and return failure_pattern skills.
    enable_sensitive_features:
        Whether to mine and return sensitive_feature skills.
    enable_cross_domain:
        Whether to mine and return cross_domain_pattern skills.
    """

    def __init__(
        self,
        base_skillhub: dict[str, Any] | None = None,
        *,
        min_support: int = 5,
        regret_threshold_positive: float = 0.05,
        regret_threshold_negative: float = 0.20,
        min_confidence_for_actor: float = 0.3,
        enable_failure_patterns: bool = True,
        enable_sensitive_features: bool = True,
        enable_cross_domain: bool = False,
    ) -> None:
        self.min_support = min_support
        self.regret_threshold_positive = regret_threshold_positive
        self.regret_threshold_negative = regret_threshold_negative
        self.min_confidence_for_actor = min_confidence_for_actor
        self.enable_failure_patterns = enable_failure_patterns
        self.enable_sensitive_features = enable_sensitive_features
        self.enable_cross_domain = enable_cross_domain

        self.skills: list[SelectionSkill] = []
        self.experiences: list[ExperienceRecord] = []
        self.global_preferred_models: list[dict[str, Any]] = []

        # Per-signature running statistics (incrementally updated)
        self._sig_positive_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self._sig_positive_vus: dict[str, defaultdict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        self._sig_negative_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self._sig_negative_regret: dict[str, defaultdict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        self._sig_total: dict[str, int] = defaultdict(int)

        # Feature sensitivity tracking
        self._feature_regret_spread: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

        if base_skillhub:
            self._import_base_skillhub(base_skillhub)

    # -----------------------------------------------------------------------
    # Import / export
    # -----------------------------------------------------------------------

    def _import_base_skillhub(self, hub: dict[str, Any]) -> None:
        """Import skills from a static skillhub dict as initial skills."""
        self.global_preferred_models = list(hub.get("global_preferred_models", []))
        for skill_dict in hub.get("skills", []):
            sig = skill_dict.get("signature", {})
            sig_key = _signature_key(sig)
            preferred = skill_dict.get("preferred_models", [])
            support = int(skill_dict.get("support_count", 0))
            if not preferred:
                continue
            mean_vus = preferred[0].get("mean_oracle_vus_pr", 0.0)
            skill = SelectionSkill(
                skill_id=f"base_selection_{sig_key[:32]}_{len(self.skills)}",
                skill_type="selection_pattern",
                signature=dict(sig),
                description=(
                    f"Base pattern: for datasets with signature {sig_key}, "
                    f"prefer {preferred[0].get('model', 'unknown')} "
                    f"(support={support}, mean_vus_pr={mean_vus:.3f})."
                ),
                confidence=min(0.8, support / 20.0) if support > 0 else 0.3,
                support_count=support,
                metrics={"mean_oracle_vus_pr": float(mean_vus)},
                preferred_models=list(preferred),
                rule=skill_dict.get("rule", ""),
            )
            self.skills.append(skill)

    @classmethod
    def load(cls, path: str | Path) -> "EvolvingSkillHub":
        """Load a previously saved offline skillhub from JSON."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        hub = cls(
            min_support=data.get("min_support", 5),
            regret_threshold_positive=data.get("regret_threshold_positive", 0.05),
            regret_threshold_negative=data.get("regret_threshold_negative", 0.20),
            min_confidence_for_actor=data.get("min_confidence_for_actor", 0.3),
            enable_failure_patterns=data.get("enable_failure_patterns", True),
            enable_sensitive_features=data.get("enable_sensitive_features", True),
            enable_cross_domain=data.get("enable_cross_domain", False),
        )
        hub.global_preferred_models = list(data.get("global_preferred_models", []))
        hub.skills = [
            _skill_from_dict(skill_data) for skill_data in data.get("skills", [])
        ]
        hub.experiences = [
            ExperienceRecord(**exp_data) for exp_data in data.get("experiences", [])
        ]
        return hub

    def save(self, path: str | Path) -> None:
        """Save the current skillhub to a JSON file."""
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "min_support": self.min_support,
            "regret_threshold_positive": self.regret_threshold_positive,
            "regret_threshold_negative": self.regret_threshold_negative,
            "min_confidence_for_actor": self.min_confidence_for_actor,
            "enable_failure_patterns": self.enable_failure_patterns,
            "enable_sensitive_features": self.enable_sensitive_features,
            "enable_cross_domain": self.enable_cross_domain,
            "global_preferred_models": self.global_preferred_models,
            "skills": [skill.to_dict() for skill in self.skills],
            "experiences": [asdict(exp) for exp in self.experiences],
        }
        output_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    # -----------------------------------------------------------------------
    # Offline mining (used during skillhub construction from training data)
    # -----------------------------------------------------------------------

    def add_oracle_experience(
        self,
        dataset: BenchmarkDataset,
        *,
        oracle_top1: str,
        oracle_vus_pr: float,
        all_candidate_regrets: dict[str, float] | None = None,
    ) -> None:
        """Add one oracle training result and update running statistics.

        This is used **offline** during skillhub construction from training
        data only.  The oracle top-1 model and its VUS-PR are fed into the
        running statistics, and skills are re-mined when enough data has
        accumulated.
        """
        sig = dataset_signature(dataset.meta_features, dataset.file_name)
        sig_key = _signature_key(sig)

        record = ExperienceRecord(
            dataset_id=dataset.dataset_id,
            file_name=dataset.file_name,
            signature=sig,
            predicted_top1=oracle_top1,  # not used for offline mining
            oracle_top1=oracle_top1,
            regret=0.0,  # oracle has zero regret
            oracle_vus_pr=oracle_vus_pr,
            predicted_vus_pr=oracle_vus_pr,
            all_candidate_regrets=all_candidate_regrets or {},
        )
        self.experiences.append(record)
        self._sig_total[sig_key] += 1

        model_family = _model_family(oracle_top1)

        # --- positive (oracle best) statistics ------------------------------
        self._sig_positive_counts[sig_key][model_family] += 1
        self._sig_positive_vus[sig_key][model_family].append(oracle_vus_pr)

        # --- feature sensitivity tracking -----------------------------------
        if self.enable_sensitive_features:
            for feat_name, feat_value in sig.items():
                # Use the regret spread across all candidates for this dataset
                if all_candidate_regrets:
                    mean_regret = sum(all_candidate_regrets.values()) / max(len(all_candidate_regrets), 1)
                    self._feature_regret_spread[feat_name][feat_value].append(mean_regret)

        # Re-mine when we have enough new data (every 10 new experiences)
        if len(self.experiences) % 10 == 0:
            self._remine_skills()

    def _remine_skills(self) -> None:
        """Re-mine all skills from accumulated experience statistics.

        This replaces the existing dynamically-mined skills (not the base
        imported ones) with fresh versions derived from current statistics.
        """
        # Keep base (imported) skills, rebuild dynamic ones
        base_skills = [s for s in self.skills if s.skill_id.startswith("base_")]
        dynamic_skills: list[SelectionSkill] = []

        # --- 1. Selection patterns from positive stats ----------------------
        for sig_key, counts in self._sig_positive_counts.items():
            total = self._sig_total.get(sig_key, 0)
            if total < self.min_support:
                continue
            if sum(counts.values()) < max(2, self.min_support // 2):
                continue

            sig = _parse_signature_key(sig_key)
            preferred = _pack_model_list(counts, self._sig_positive_vus[sig_key], top_n=5)
            if not preferred:
                continue

            support = sum(counts.values())
            top_model = preferred[0]["model"]
            mean_vus = preferred[0].get("mean_vus_pr", 0.0)
            confidence = min(1.0, support / max(self.min_support * 2, 1))

            skill = SelectionSkill(
                skill_id=f"dyn_selection_{sig_key[:24]}_{len(dynamic_skills)}",
                skill_type="selection_pattern",
                signature=sig,
                description=(
                    f"Evolved selection pattern: datasets matching {sig_key} "
                    f"favor {top_model} (support={support}/{total}, "
                    f"mean_vus_pr={mean_vus:.3f})."
                ),
                confidence=confidence,
                support_count=support,
                metrics={"mean_vus_pr": float(mean_vus), "total_datasets": total},
                preferred_models=preferred,
                rule=(
                    f"For datasets with signature {sig_key}, prefer models with "
                    f"high positive support and high VUS-PR. Top choice: {top_model}."
                ),
            )
            dynamic_skills.append(skill)

        # --- 2. Failure patterns from negative stats ------------------------
        if self.enable_failure_patterns:
            for sig_key, counts in self._sig_negative_counts.items():
                total = self._sig_total.get(sig_key, 0)
                if total < self.min_support:
                    continue
                if sum(counts.values()) < max(2, self.min_support // 3):
                    continue

                sig = _parse_signature_key(sig_key)
                avoided = _pack_failure_list(counts, self._sig_negative_regret[sig_key], top_n=3)
                if not avoided:
                    continue

                support = sum(counts.values())
                worst_model = avoided[0]["model"]
                mean_regret = avoided[0].get("mean_regret", 0.0)
                confidence = min(0.9, support / max(self.min_support * 2, 1)) * 0.8

                skill = SelectionSkill(
                    skill_id=f"dyn_failure_{sig_key[:24]}_{len(dynamic_skills)}",
                    skill_type="failure_pattern",
                    signature=sig,
                    description=(
                        f"Failure pattern: for datasets matching {sig_key}, "
                        f"{worst_model} frequently has high regret "
                        f"(support={support}/{total}, mean_regret={mean_regret:.3f})."
                    ),
                    confidence=confidence,
                    support_count=support,
                    metrics={"mean_regret": float(mean_regret), "total_datasets": total},
                    avoided_models=avoided,
                    rule=(
                        f"For datasets with signature {sig_key}, AVOID models with "
                        f"high failure frequency. Most commonly bad: {worst_model}."
                    ),
                )
                dynamic_skills.append(skill)

        # --- 3. Sensitive features ------------------------------------------
        if self.enable_sensitive_features:
            for feat_name, value_map in self._feature_regret_spread.items():
                # Compute regret spread across different values of this feature
                mean_regrets = {
                    val: sum(rets) / len(rets) for val, rets in value_map.items() if len(rets) >= self.min_support
                }
                if len(mean_regrets) < 2:
                    continue
                values = list(mean_regrets.values())
                spread = max(values) - min(values)
                total_samples = sum(len(v) for v in value_map.values())
                if spread < 0.05 or total_samples < self.min_support * 2:
                    continue

                importance = min(1.0, spread * 3.0)  # 0.1 spread -> 0.3, 0.3 spread -> 0.9
                best_val = min(mean_regrets, key=mean_regrets.get)
                worst_val = max(mean_regrets, key=mean_regrets.get)

                skill = SelectionSkill(
                    skill_id=f"dyn_sensitive_{feat_name}_{len(dynamic_skills)}",
                    skill_type="sensitive_feature",
                    signature={"feature": feat_name},
                    description=(
                        f"Sensitive feature '{feat_name}': regret varies from "
                        f"{mean_regrets[best_val]:.3f} ({best_val}) to "
                        f"{mean_regrets[worst_val]:.3f} ({worst_val}), "
                        f"spread={spread:.3f}."
                    ),
                    confidence=min(0.9, total_samples / max(self.min_support * 4, 1)),
                    support_count=total_samples,
                    metrics={
                        "regret_spread": float(spread),
                        "best_value": best_val,
                        "best_value_regret": float(mean_regrets[best_val]),
                        "worst_value": worst_val,
                        "worst_value_regret": float(mean_regrets[worst_val]),
                    },
                    feature_name=feat_name,
                    feature_importance=importance,
                    rule=(
                        f"Feature '{feat_name}' strongly impacts selection quality. "
                        f"Pay close attention to this feature when selecting models."
                    ),
                )
                dynamic_skills.append(skill)

        # --- 4. Cross-domain patterns ---------------------------------------
        if self.enable_cross_domain:
            self._mine_cross_domain_patterns(dynamic_skills)

        self.skills = base_skills + dynamic_skills

    def _mine_cross_domain_patterns(self, dynamic_skills: list[SelectionSkill]) -> None:
        """Mine patterns that hold across different dataset groups (domains)."""
        # Group selection patterns by signature fields except dataset_group
        group_patterns: dict[str, list[SelectionSkill]] = defaultdict(list)
        for skill in self.skills + dynamic_skills:
            if skill.skill_type != "selection_pattern":
                continue
            sig = skill.signature
            # Remove dataset_group to find cross-group patterns
            cross_key = ";".join(
                f"{k}={v}" for k, v in sorted(sig.items()) if k != "dataset_group"
            )
            if not cross_key:
                continue
            group_patterns[cross_key].append(skill)

        for cross_key, skills in group_patterns.items():
            if len(skills) < 2:
                continue
            domains = {s.signature.get("dataset_group", "unknown") for s in skills}
            if len(domains) < 2:
                continue
            # Patterns that appear in multiple domains
            top_models = set()
            for s in skills:
                if s.preferred_models:
                    top_models.add(s.preferred_models[0]["model"])
            if len(top_models) > 1:
                continue  # Not consistent across domains

            sig = _parse_signature_key(cross_key)
            combined_support = sum(s.support_count for s in skills)
            combined_confidence = min(1.0, sum(s.confidence for s in skills) / len(skills) * 1.2)

            skill = SelectionSkill(
                skill_id=f"dyn_cross_domain_{cross_key[:24]}_{len(dynamic_skills)}",
                skill_type="cross_domain_pattern",
                signature=sig,
                description=(
                    f"Cross-domain pattern holds across {', '.join(sorted(domains))}: "
                    f"signature {cross_key} favors "
                    f"{next(iter(top_models), 'unknown')}."
                ),
                confidence=combined_confidence,
                support_count=combined_support,
                metrics={"num_domains": len(domains)},
                domains=sorted(domains),
                preferred_models=skills[0].preferred_models,
                rule=(
                    f"This selection pattern holds across multiple domains "
                    f"({', '.join(sorted(domains))}), making it a robust general rule."
                ),
            )
            dynamic_skills.append(skill)

    # -----------------------------------------------------------------------
    # Query interface (for actor)
    # -----------------------------------------------------------------------

    def select_relevant_skills(
        self,
        meta_features: dict[str, Any],
        *,
        file_name: str = "",
        max_skills: int = 5,
        include_types: list[str] | None = None,
    ) -> dict[str, Any]:
        """Find skills relevant to a query, similar to the static skillhub.

        Returns a dict that can be injected directly into the actor prompt,
        with the same top-level structure as ``select_relevant_skills`` from
        the static module for backward compatibility.
        """
        if not self.skills:
            return {
                "query_signature": {},
                "usage_instruction": _USAGE_INSTRUCTION,
                "global_preferred_models": self.global_preferred_models[:5],
                "matched_skills": [],
            }

        sig = dataset_signature(meta_features, file_name)
        include_set = set(include_types) if include_types else None

        scored: list[tuple[float, int, SelectionSkill]] = []
        for skill in self.skills:
            if skill.confidence < self.min_confidence_for_actor:
                continue
            if include_set and skill.skill_type not in include_set:
                continue

            # Score by signature match
            skill_sig = skill.signature
            if skill.skill_type == "sensitive_feature":
                # Sensitive features apply broadly
                match_score = 0.5 + 0.5 * skill.feature_importance
            elif skill.skill_type == "cross_domain_pattern":
                match_score = sum(
                    1 for key, value in sig.items()
                    if skill_sig.get(key) == value
                ) / max(len(skill_sig), 1)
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

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)

        return {
            "query_signature": sig,
            "usage_instruction": _USAGE_INSTRUCTION,
            "global_preferred_models": self.global_preferred_models[:5],
            "matched_skills": [
                _skill_to_actor_format(s)
                for _, _, s in scored[:max_skills]
            ],
        }

    def to_static_dict(self) -> dict[str, Any]:
        """Convert to the static skillhub dict format for backward compatibility."""
        return {
            "source": "evolving_skillhub",
            "num_datasets": len(self.experiences),
            "global_preferred_models": self.global_preferred_models,
            "skills": [
                {
                    "skill_type": s.skill_type,
                    "signature": s.signature,
                    "support_count": s.support_count,
                    "preferred_models": s.preferred_models,
                    "rule": s.rule,
                    "confidence": s.confidence,
                    "description": s.description,
                    "skill_id": s.skill_id,
                }
                for s in self.skills
                if s.skill_type == "selection_pattern"
            ],
            "usage_instruction": _USAGE_INSTRUCTION,
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


_USAGE_INSTRUCTION = (
    "Use these skills as mined historical priors from training data. "
    "They are derived from oracle rankings on the training set; do not "
    "treat them as ground truth for the current query. "
    "Skills with higher confidence are more reliable. Pay attention to "
    "failure_pattern (what to avoid) and sensitive_feature (what matters) "
    "skills in addition to selection_pattern (what to prefer)."
)


def _signature_key(signature: dict[str, str]) -> str:
    """Convert a signature dict to a stable string key."""
    return ";".join(f"{k}={v}" for k, v in sorted(signature.items()))


def _skill_from_dict(skill_data: dict[str, Any]) -> SelectionSkill:
    """Construct a SelectionSkill from a dict, ignoring unknown fields.

    Allows forward-compatible loading of skillhubs with extra fields
    (e.g. calibrated_strength, confidence_level) that may not be in the
    dataclass definition.  Extra fields are set as attributes on the
    returned object so they are available at runtime.
    """
    valid_fields = {f.name for f in SelectionSkill.__dataclass_fields__.values()}
    known = {k: v for k, v in skill_data.items() if k in valid_fields}
    extra = {k: v for k, v in skill_data.items() if k not in valid_fields}
    skill = SelectionSkill(**known)
    for key, value in extra.items():
        setattr(skill, key, value)
    return skill


def _parse_signature_key(key: str) -> dict[str, str]:
    """Parse a signature key string back into a dict."""
    sig: dict[str, str] = {}
    for part in key.split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            sig[k] = v
    return sig


def _model_family(candidate_id: str) -> str:
    """Extract model family from a candidate_id."""
    split_at = candidate_id.rfind("_{")
    return candidate_id[:split_at] if split_at >= 0 else candidate_id


def _pack_model_list(
    counts: Counter[str],
    vus_map: dict[str, list[float]],
    *,
    top_n: int = 5,
) -> list[dict[str, Any]]:
    """Pack model counts and VUS values into a sorted list of dicts."""
    total = sum(counts.values()) or 1
    rows = []
    for model, count in counts.most_common(top_n):
        vals = vus_map.get(model, [])
        rows.append({
            "model": model,
            "support_count": count,
            "support_rate": count / total,
            "mean_vus_pr": sum(vals) / len(vals) if vals else 0.0,
        })
    return rows


def _pack_failure_list(
    counts: Counter[str],
    regret_map: dict[str, list[float]],
    *,
    top_n: int = 3,
) -> list[dict[str, Any]]:
    """Pack failure counts and regret values into a sorted list of dicts."""
    total = sum(counts.values()) or 1
    rows = []
    for model, count in counts.most_common(top_n):
        vals = regret_map.get(model, [])
        rows.append({
            "model": model,
            "failure_count": count,
            "failure_rate": count / total,
            "mean_regret": sum(vals) / len(vals) if vals else 0.0,
        })
    return rows


def _skill_to_actor_format(skill: SelectionSkill) -> dict[str, Any]:
    """Convert a SelectionSkill to the dict format used in actor prompts."""
    result: dict[str, Any] = {
        "skill_id": skill.skill_id,
        "skill_type": skill.skill_type,
        "signature": skill.signature,
        "description": skill.description,
        "confidence": skill.confidence,
        "support_count": skill.support_count,
        "rule": skill.rule,
    }
    if skill.preferred_models:
        result["preferred_models"] = skill.preferred_models
    if skill.avoided_models:
        result["avoided_models"] = skill.avoided_models
    if skill.feature_name:
        result["feature_name"] = skill.feature_name
        result["feature_importance"] = skill.feature_importance
    if skill.domains:
        result["domains"] = skill.domains
    if skill.metrics:
        result["metrics"] = skill.metrics
    return result
