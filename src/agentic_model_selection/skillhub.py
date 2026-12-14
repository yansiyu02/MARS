"""Selection SkillHub utilities for TSAD model selection.

The SkillHub is built offline from historical training benchmark records.  It
contains reusable model-selection patterns and is safe to use at inference
because it does not inspect evaluation labels for the current query.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .data import load_benchmark


def _model_name(candidate_id: str) -> str:
    split_at = candidate_id.rfind("_{")
    return candidate_id[:split_at] if split_at >= 0 else candidate_id


def _bucket_length(length: float) -> str:
    if length < 1000:
        return "short"
    if length < 5000:
        return "medium"
    if length < 20000:
        return "long"
    return "very_long"


def _bucket_value(value: float, *, low: float, high: float, names: tuple[str, str, str]) -> str:
    if value < low:
        return names[0]
    if value < high:
        return names[1]
    return names[2]


_KNOWN_TRAIN_DATASETS = {
    "OPPORTUNITY", "YAHOO", "GAIA", "SVDB", "NAB", "ECG",
    "Daphnet", "IOPS", "MGAB", "GHL", "Genesis",
}


def dataset_group(file_name: str, meta_features: dict[str, Any] | None = None) -> str:
    """Determine dataset group.

    Priority:
    1. meta_features['dataset_name'] if present (supports 11 training datasets)
    2. Fall back to file_name-based inference for KDD21/SMD/N-MSL/N-SMP
    """
    if meta_features is not None:
        ds_name = meta_features.get("dataset_name", "")
        if ds_name:
            return str(ds_name)

    if "UCR_Anomaly" in file_name:
        return "KDD21"
    if file_name.startswith("machine-") or file_name.startswith("machine_"):
        return "SMD"
    msl_channels = {
        "C-1", "C-2", "D-14", "D-15", "D-16", "F-4", "F-5", "F-7", "F-8",
        "M-1", "M-2", "M-3", "M-4", "M-5", "M-6", "M-7", "P-10", "P-11",
        "P-14", "P-15", "S-2", "T-4", "T-5", "T-8", "T-9", "T-12", "T-13",
    }
    channel = file_name.split("_", 1)[0].replace(".csv", "")
    return "N-MSL" if channel in msl_channels else "N-SMP"


def dataset_signature(meta_features: dict[str, Any], file_name: str = "") -> dict[str, str]:
    """Compute dataset signature with backward-compatible field mapping.

    Supports two meta_features schemas:
    - New style: dataset_name, time_steps, seasonal, anomaly_rate, stationary, if_univariate
    - Old style: length, periodicity_proxy, anomaly_ratio_proxy, noise_proxy, dimension
    """
    # --- length: prefer time_steps (new), fall back to length (old) ---
    length = 0.0
    if "time_steps" in meta_features and meta_features["time_steps"] is not None:
        length = float(meta_features["time_steps"])
    elif "length" in meta_features and meta_features["length"] is not None:
        length = float(meta_features["length"])

    # --- periodicity: prefer seasonal bool (new), fall back to periodicity_proxy (old) ---
    if "seasonal" in meta_features and meta_features["seasonal"] is not None:
        periodicity_bucket = "high" if bool(meta_features["seasonal"]) else "low"
    elif "periodicity_proxy" in meta_features and meta_features["periodicity_proxy"] is not None:
        periodicity = float(meta_features["periodicity_proxy"])
        periodicity_bucket = _bucket_value(periodicity, low=0.15, high=0.45, names=("low", "medium", "high"))
    else:
        periodicity_bucket = "low"

    # --- anomaly density: prefer anomaly_rate (new), fall back to anomaly_ratio_proxy (old) ---
    if "anomaly_rate" in meta_features and meta_features["anomaly_rate"] is not None:
        anomaly_ratio = float(meta_features["anomaly_rate"])
    elif "anomaly_ratio_proxy" in meta_features and meta_features["anomaly_ratio_proxy"] is not None:
        anomaly_ratio = float(meta_features["anomaly_ratio_proxy"])
    else:
        anomaly_ratio = 0.0
    anomaly_density_bucket = _bucket_value(anomaly_ratio, low=0.01, high=0.05, names=("sparse", "moderate", "dense"))

    # --- noise: prefer stationary bool (new -> low noise), fall back to noise_proxy (old) ---
    if "stationary" in meta_features and meta_features["stationary"] is not None:
        noise_bucket = "low" if bool(meta_features["stationary"]) else "medium"
    elif "noise_proxy" in meta_features and meta_features["noise_proxy"] is not None:
        noise = float(meta_features["noise_proxy"])
        noise_bucket = _bucket_value(noise, low=0.05, high=0.5, names=("low", "medium", "high"))
    else:
        noise_bucket = "low"

    # --- dimension: prefer if_univariate (new), fall back to dimension (old) ---
    if "if_univariate" in meta_features and meta_features["if_univariate"] is not None:
        dimension_bucket = "univariate" if bool(meta_features["if_univariate"]) else "multivariate"
    elif "dimension" in meta_features and meta_features["dimension"] is not None:
        dims = float(meta_features["dimension"])
        dimension_bucket = "multivariate" if dims > 1 else "univariate"
    else:
        dimension_bucket = "univariate"

    return {
        "length_bucket": _bucket_length(length),
        "periodicity_bucket": periodicity_bucket,
        "anomaly_density_bucket": anomaly_density_bucket,
        "noise_bucket": noise_bucket,
        "dimension_bucket": dimension_bucket,
        "dataset_group": dataset_group(file_name, meta_features),
    }


def _top_candidate(dataset: Any) -> Any | None:
    ranked = dataset.ranked_candidates()
    return ranked[0] if ranked else None


def build_skillhub(benchmark: str | Path, output_path: str | Path, *, top_n: int = 5) -> dict[str, Any]:
    datasets = load_benchmark(benchmark)
    global_counts: Counter[str] = Counter()
    global_vus: defaultdict[str, list[float]] = defaultdict(list)
    signature_counts: defaultdict[str, Counter[str]] = defaultdict(Counter)
    signature_vus: defaultdict[str, defaultdict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for dataset in datasets:
        top = _top_candidate(dataset)
        if top is None:
            continue
        model = _model_name(top.candidate_id)
        vus = float(top.metrics.get("vus_pr", 0.0) or 0.0)
        signature = dataset_signature(dataset.meta_features, dataset.file_name)
        signature_key = ";".join(f"{key}={value}" for key, value in sorted(signature.items()))
        global_counts[model] += 1
        global_vus[model].append(vus)
        signature_counts[signature_key][model] += 1
        signature_vus[signature_key][model].append(vus)

    def pack_counter(counter: Counter[str], vus_map: dict[str, list[float]]) -> list[dict[str, Any]]:
        rows = []
        total = sum(counter.values()) or 1
        for model, count in counter.most_common(top_n):
            vals = vus_map.get(model, [])
            rows.append(
                {
                    "model": model,
                    "support_count": count,
                    "support_rate": count / total,
                    "mean_oracle_vus_pr": sum(vals) / len(vals) if vals else 0.0,
                }
            )
        return rows

    skills = []
    for signature_key, counter in sorted(signature_counts.items()):
        support = sum(counter.values())
        if support < 10:
            continue
        skills.append(
            {
                "skill_type": "selection_pattern",
                "signature": dict(part.split("=", 1) for part in signature_key.split(";")),
                "support_count": support,
                "preferred_models": pack_counter(counter, signature_vus[signature_key]),
                "rule": "Prefer models with high support and high oracle VUS-PR in historical datasets matching this signature.",
            }
        )

    hub = {
        "source": str(benchmark),
        "num_datasets": len(datasets),
        "global_preferred_models": pack_counter(global_counts, global_vus),
        "skills": skills,
        "usage_instruction": (
            "Use these skills as weak historical priors. They are mined from training memory only; "
            "do not treat them as oracle labels for the current query. Prefer a skill only when its "
            "signature matches the query metadata."
        ),
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(hub, indent=2, ensure_ascii=False), encoding="utf-8")
    return hub


def load_skillhub(path: str | Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Selection SkillHub does not exist: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def select_relevant_skills(
    skillhub: dict[str, Any] | None,
    meta_features: dict[str, Any],
    *,
    file_name: str = "",
    max_skills: int = 3,
) -> dict[str, Any]:
    if not skillhub:
        return {}
    signature = dataset_signature(meta_features, file_name)
    scored = []
    for skill in skillhub.get("skills", []):
        skill_sig = skill.get("signature", {})
        score = sum(1 for key, value in signature.items() if skill_sig.get(key) == value)
        if score > 0:
            scored.append((score, int(skill.get("support_count", 0)), skill))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return {
        "query_signature": signature,
        "usage_instruction": skillhub.get("usage_instruction", ""),
        "global_preferred_models": skillhub.get("global_preferred_models", [])[:5],
        "matched_skills": [item[2] for item in scored[:max_skills]],
    }
