"""Advice/rationale builders for critic SFT data.

Two backends produce the ``advice`` + ``issues`` fields of the gold critic
output:

* :func:`build_template_advice` - deterministic, offline, evidence-templated.
* :class:`LLMAdviceBuilder` - distills natural-language rationale from a strong
  external teacher (e.g. DeepSeek) over an OpenAI-compatible HTTP API.

Teacher-distillation contract (important): the oracle decides *which* candidate
is correct; the teacher only explains *why* it fits, grounded in evidence the
critic can actually observe at inference time (time-series properties, detector
mechanisms, case-memory support). The teacher is therefore forbidden from
citing oracle labels, metric names, win rates, rankings, or test scores. Any
response that leaks such terms (or is otherwise malformed) falls back to the
template advice so the dataset never contains ungrounded justifications.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_PROMPT_VERSION = "v1"

# Terms the critic cannot observe at inference; their presence means the teacher
# leaked the oracle and the rationale must be discarded.
_LEAK_TERMS = (
    "oracle",
    "vus_pr",
    "vus-pr",
    "vuspr",
    "ground truth",
    "ground-truth",
    "win rate",
    "win_rate",
    "winrate",
    "test set",
    "test-set",
    "label",
    "leaderboard",
    "i was told",
    "given answer",
    "correct answer",
)

_MAX_ADVICE_CHARS = 700


@dataclass
class AdviceContext:
    """Everything needed to justify the gold decision for one sample."""

    dataset_id: str
    file_name: str
    label_type: str
    meta_features: dict[str, Any]
    ts_summary: dict[str, Any]
    actor_top1: str | None
    actor_top_k: list[str]
    gold_top1: str | None
    gold_top_k: list[str]
    gold_top1_case_support: int
    critic_decision: str = "stop"
    next_action_type: str = "none"
    evidence_strength: str = "unknown"
    retrieval_signal: dict[str, Any] = field(default_factory=dict)
    actor_top1_profile: str | None = None
    gold_top1_profile: str | None = None
    case_evidence: list[dict[str, Any]] = field(default_factory=list)
    actor_parse_error: str | None = None


@dataclass
class AdviceResult:
    advice: str
    issues: list[str]
    source: str  # "template" | "deepseek" | "deepseek_fallback_template"
    failure_reason: str | None = None


def _candidate_family(candidate_id: str | None) -> str:
    if not candidate_id:
        return "none"
    return candidate_id.split("{", 1)[0].rstrip("_")


def _candidate_config_suffix(candidate_id: str) -> str:
    start = candidate_id.find("{")
    return candidate_id[start:] if start >= 0 else ""


def _distinguishable_names(actor_top1: str | None, gold_top1: str | None) -> tuple[str, str]:
    actor_family = _candidate_family(actor_top1)
    gold_family = _candidate_family(gold_top1)
    if actor_top1 and gold_top1 and actor_family == gold_family:
        return (
            f"{actor_family} {_candidate_config_suffix(actor_top1)}".strip(),
            f"{gold_family} {_candidate_config_suffix(gold_top1)}".strip(),
        )
    return actor_family, gold_family


def _profile_summary(meta_features: dict[str, Any]) -> str:
    return (
        f"trend={meta_features.get('trend')}, seasonal={meta_features.get('seasonal')}, "
        f"stationary={meta_features.get('stationary')}, "
        f"type_value={meta_features.get('type_value')}, "
        f"anomaly_rate={meta_features.get('anomaly_rate')}"
    )


def _evidence_summary(ctx: AdviceContext) -> str:
    signal = ctx.retrieval_signal or {}
    support = signal.get("gold_support_count", ctx.gold_top1_case_support)
    support_ratio = signal.get("gold_support_ratio")
    max_similarity = signal.get("max_similarity")
    parts = [f"evidence_strength={ctx.evidence_strength}", f"support_count={support}"]
    if support_ratio is not None:
        parts.append(f"support_ratio={support_ratio}")
    if max_similarity is not None:
        parts.append(f"max_similarity={max_similarity}")
    return ", ".join(parts)


def build_template_advice(ctx: AdviceContext) -> AdviceResult:
    """Deterministic, evidence-grounded advice (no external dependency)."""

    gold_name_family = _candidate_family(ctx.gold_top1)
    actor_name, gold_name = _distinguishable_names(ctx.actor_top1, ctx.gold_top1)
    profile = _profile_summary(ctx.meta_features)
    support = ctx.gold_top1_case_support
    support_hint = (
        f"{support} retrieved case(s) rank it highly" if support > 0 else "the query time-series profile"
    )
    evidence = _evidence_summary(ctx)

    if ctx.label_type == "keep":
        return AdviceResult(
            advice=(
                f"Stop: the actor top-1 ({gold_name_family}) is acceptable. "
                f"The visible evidence does not justify changing it ({evidence}); "
                f"accept the current ranking for profile ({profile})."
            ),
            issues=[],
            source="template",
        )
    if ctx.label_type == "parse_error":
        action = "rerun the actor with a valid JSON ranking" if ctx.critic_decision == "continue" else "reconstruct the ranking"
        return AdviceResult(
            advice=(
                f"Continue: actor output was malformed; {action}. Use the valid "
                f"candidate set and visible evidence ({evidence}) before finalizing "
                f"the ranking for profile ({profile})."
            ),
            issues=["Actor produced malformed JSON; ranking reconstructed from evidence."],
            source="template",
        )
    if ctx.label_type == "rerank_within_topk":
        return AdviceResult(
            advice=(
                f"Revise: promote {gold_name} over the actor's {actor_name}. "
                f"The better candidate is already in the actor shortlist, and the current "
                f"evidence is sufficient for a ranking correction ({evidence}) for profile ({profile})."
            ),
            issues=[f"Actor mis-ranked top-1 ({actor_name}); a stronger shortlisted candidate exists."],
            source="template",
        )
    if ctx.critic_decision == "continue" and ctx.next_action_type == "retrieve_more_cases":
        return AdviceResult(
            advice=(
                f"Continue: do not finalize the actor's {actor_name} yet. It missed a plausible "
                f"alternative, but the current evidence is too weak for a direct replacement "
                f"({evidence}); retrieve more cases or rerun before finalizing the top-k for "
                f"profile ({profile})."
            ),
            issues=[f"Actor recall miss: stronger evidence is needed before replacing {actor_name}."],
            source="template",
        )
    return AdviceResult(
        advice=(
            f"Revise: replace the actor's {actor_name} with {gold_name} at top-1. "
            f"The actor missed it from the shortlist, but visible evidence is strong enough "
            f"to make a direct correction ({evidence}) for profile ({profile})."
        ),
        issues=[f"Actor recall miss: stronger candidate ({gold_name}) absent from actor top-k."],
        source="template",
    )


@dataclass(frozen=True)
class LLMAdviceConfig:
    api_base: str = "https://api.deepseek.com"
    api_key: str = ""
    model: str = "deepseek-v4-pro"
    temperature: float = 0.3
    max_tokens: int = 400
    timeout: float = 60.0
    max_retries: int = 4
    num_workers: int = 8
    cache_dir: Path | None = None
    reasoning_effort: str | None = None
    thinking_enabled: bool = False


_TEACHER_SYSTEM_PROMPT = (
    "You are a senior time-series anomaly-detection expert. You write short, "
    "evidence-grounded rationales that train a critic model to audit a junior "
    "actor's detector ranking.\n"
    "You are given: the query series properties, the actor's chosen detector, "
    "the target critic decision (stop/continue/revise), evidence strength, and "
    "optional evidence from similar historical cases. Your job is to explain WHY "
    "that action is justified by visible evidence, including when evidence is too "
    "weak to finalize and the critic should continue instead of revising.\n"
    "Rules:\n"
    "- Ground every claim in the series properties (trend, seasonality, "
    "stationarity, anomaly type, anomaly rate, shape) and detector mechanisms.\n"
    "- Write 1-3 sentences of direct, actionable advice addressed to the actor.\n"
    "- Never mention oracle labels, metric names, scores, win rates, rankings, "
    "test sets, leaderboards, or that you were told the answer. Argue purely "
    "from the data and model design.\n"
    "- Output STRICT JSON only: {\"advice\": str, \"issues\": [str]}. `issues` is a "
    "short list (0-2) of concise problems with the actor's pick."
)


class LLMAdviceBuilder:
    """Build advice via an OpenAI-compatible chat API (DeepSeek by default)."""

    def __init__(self, config: LLMAdviceConfig) -> None:
        if not config.api_key:
            raise ValueError(
                "LLM advice backend requires an API key. Set it via the env var "
                "given by --advice_api_key_env (default DEEPSEEK_API_KEY)."
            )
        self.config = config
        self._lock = threading.Lock()
        self._done = 0
        if config.cache_dir is not None:
            config.cache_dir.mkdir(parents=True, exist_ok=True)

    def build_many(self, contexts: list[AdviceContext]) -> list[AdviceResult]:
        results: list[AdviceResult | None] = [None] * len(contexts)
        with self._lock:
            self._done = 0

        def worker(index: int) -> None:
            results[index] = self._build_one(contexts[index])
            with self._lock:
                self._done += 1
                if self._done % 25 == 0 or self._done == len(contexts):
                    print(f"advice built {self._done}/{len(contexts)}")

        with ThreadPoolExecutor(max_workers=max(1, self.config.num_workers)) as pool:
            list(pool.map(worker, range(len(contexts))))

        return [result if result is not None else build_template_advice(contexts[index]) for index, result in enumerate(results)]

    def _build_one(self, ctx: AdviceContext) -> AdviceResult:
        payload = _teacher_user_payload(ctx)
        cache_key = self._cache_key(payload)
        cached = self._load_cache(cache_key)
        if cached is not None:
            return cached

        messages = [
            {"role": "system", "content": _TEACHER_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        raw, error = self._call_api(messages)
        if raw is not None:
            result, failure_reason = _validate_response_with_reason(raw, ctx)
            if result is not None:
                self._save_cache(cache_key, result)
                return result
            error = failure_reason

        # Fallback keeps the dataset clean and complete even on API/validation failure.
        fallback = build_template_advice(ctx)
        return AdviceResult(
            advice=fallback.advice,
            issues=fallback.issues,
            source="deepseek_fallback_template",
            failure_reason=error or "unknown",
        )

    def _call_api(self, messages: list[dict[str, str]]) -> tuple[str | None, str | None]:
        request_body: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "response_format": {"type": "json_object"},
        }
        if self.config.reasoning_effort:
            request_body["reasoning_effort"] = self.config.reasoning_effort
        if self.config.thinking_enabled:
            request_body["thinking"] = {"type": "enabled"}
        body = json.dumps(request_body).encode("utf-8")
        url = self.config.api_base.rstrip("/") + "/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.config.api_key}",
        }
        for attempt in range(self.config.max_retries):
            try:
                request = urllib.request.Request(url, data=body, headers=headers, method="POST")
                with urllib.request.urlopen(request, timeout=self.config.timeout) as response:
                    data = json.loads(response.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"], None
            except urllib.error.HTTPError as exc:
                error_body = _read_http_error(exc)
                error = f"http_{exc.code}: {error_body}"
                if attempt == self.config.max_retries - 1 or 400 <= exc.code < 500:
                    print(f"advice API failed: {error}")
                    return None, error
                time.sleep(min(2.0 ** attempt, 15.0))
            except (urllib.error.URLError, TimeoutError, KeyError, ValueError, json.JSONDecodeError) as exc:
                if attempt == self.config.max_retries - 1:
                    error = f"{type(exc).__name__}: {exc}"
                    print(f"advice API failed after {self.config.max_retries} attempts: {error}")
                    return None, error
                time.sleep(min(2.0 ** attempt, 15.0))
        return None, "unknown_api_error"

    def _cache_key(self, payload: dict[str, Any]) -> str:
        blob = json.dumps(
            {"payload": payload, "model": self.config.model, "prompt": _PROMPT_VERSION},
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _load_cache(self, key: str) -> AdviceResult | None:
        if self.config.cache_dir is None:
            return None
        path = self.config.cache_dir / f"{key}.json"
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return AdviceResult(
                advice=data["advice"],
                issues=list(data.get("issues", [])),
                source=data.get("source", "deepseek"),
                failure_reason=data.get("failure_reason"),
            )
        except (json.JSONDecodeError, KeyError, OSError):
            return None

    def _save_cache(self, key: str, result: AdviceResult) -> None:
        if self.config.cache_dir is None:
            return
        path = self.config.cache_dir / f"{key}.json"
        try:
            path.write_text(
                json.dumps(
                    {
                        "advice": result.advice,
                        "issues": result.issues,
                        "source": result.source,
                        "failure_reason": result.failure_reason,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
        except OSError:
            pass


def _teacher_user_payload(ctx: AdviceContext) -> dict[str, Any]:
    actor_is_correct = ctx.label_type == "keep"
    return {
        "task": "Explain the critic action from visible evidence strength.",
        "actor_is_correct": actor_is_correct,
        "actor_output_malformed": bool(ctx.actor_parse_error),
        "critic_decision": ctx.critic_decision,
        "next_action_type": ctx.next_action_type,
        "evidence_strength": ctx.evidence_strength,
        "retrieval_signal": ctx.retrieval_signal,
        "query": {
            "meta_features": ctx.meta_features,
            "time_series_summary": ctx.ts_summary,
        },
        "actor_pick": {
            "detector": ctx.actor_top1,
            "mechanism": _truncate(ctx.actor_top1_profile, 500),
        },
        "better_pick": {
            "detector": ctx.gold_top1,
            "mechanism": _truncate(ctx.gold_top1_profile, 500),
            "similar_case_support_count": ctx.gold_top1_case_support,
        },
        "similar_cases": ctx.case_evidence[:3],
        "instructions": (
            "If actor_is_correct is true, affirm the actor's pick and explain why it "
            "is appropriate (issues empty). If critic_decision is continue, explain "
            "why another actor step or more retrieval is needed instead of finalizing. "
            "If critic_decision is revise, explain why visible evidence is strong "
            "enough to revise the actor ranking. Use only series properties, evidence "
            "strength, retrieval signal, and detector mechanisms; do not reveal you "
            "were given the answer."
        ),
    }


def _truncate(text: str | None, limit: int) -> str | None:
    if text is None:
        return None
    text = text.strip()
    return text if len(text) <= limit else text[:limit].rstrip() + "..."


def _validate_response(raw: str, ctx: AdviceContext) -> AdviceResult | None:
    result, _ = _validate_response_with_reason(raw, ctx)
    return result


def _validate_response_with_reason(raw: str, ctx: AdviceContext) -> tuple[AdviceResult | None, str | None]:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        start = raw.find("{")
        end = raw.rfind("}")
        if start < 0 or end <= start:
            return None, "validation_no_json_object"
        try:
            parsed = json.loads(raw[start : end + 1])
        except json.JSONDecodeError:
            return None, "validation_invalid_json"
    if not isinstance(parsed, dict):
        return None, "validation_not_object"

    advice = parsed.get("advice")
    if not isinstance(advice, str) or not advice.strip():
        return None, "validation_missing_advice"
    advice = advice.strip()
    if len(advice) > _MAX_ADVICE_CHARS:
        advice = advice[:_MAX_ADVICE_CHARS].rstrip()

    issues_raw = parsed.get("issues", [])
    issues = [str(item).strip() for item in issues_raw if isinstance(item, (str, int, float)) and str(item).strip()] if isinstance(issues_raw, list) else []

    lowered = (advice + " " + " ".join(issues)).lower()
    for term in _LEAK_TERMS:
        if term in lowered:
            return None, f"validation_leak_term:{term}"

    return AdviceResult(advice=advice, issues=issues[:3], source="deepseek"), None


def _read_http_error(exc: urllib.error.HTTPError) -> str:
    try:
        body = exc.read().decode("utf-8", errors="replace")
    except Exception:
        body = str(exc)
    body = " ".join(body.split())
    return body[:500]
