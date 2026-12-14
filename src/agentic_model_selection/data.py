"""Data loading utilities for `lm_evaluation_data.jsonl`-style files."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CandidatePerformance:
    """Historical performance for one detector/config on one time-series case."""

    candidate_id: str
    model_name: str
    config: dict[str, Any]
    metrics: dict[str, float]
    local_rank: float


@dataclass
class BenchmarkDataset:
    """One query/case from `lm_evaluation_data.jsonl`."""

    dataset_id: str
    file_name: str
    time_series: Any
    meta_features: dict[str, Any]
    candidates: dict[str, CandidatePerformance] = field(default_factory=dict)
    candidate_order: list[str] = field(default_factory=list)
    _ranked_cache: list[CandidatePerformance] | None = field(default=None, init=False, repr=False)

    def candidate_ids(self) -> list[str]:
        """Return available candidate ids without using oracle ranking."""

        if self.candidate_order:
            return list(self.candidate_order)
        return list(self.candidates)

    def ranked_candidates(self) -> list[CandidatePerformance]:
        """Return candidates ranked by historical/local evaluation labels."""

        if self._ranked_cache is None:
            self._ranked_cache = sorted(
                self.candidates.values(),
                key=lambda item: (item.local_rank, -float(item.metrics.get("vus_pr", 0.0))),
            )
        return self._ranked_cache


def parse_candidate_id(candidate_id: str) -> tuple[str, dict[str, Any]]:
    """Parse `ModelName_{json config}` while allowing underscores in model names."""

    split_at = candidate_id.rfind("_{")
    if split_at < 0:
        return candidate_id, {}

    model_name = candidate_id[:split_at]
    raw_config = candidate_id[split_at + 1 :]
    try:
        config = json.loads(raw_config)
    except json.JSONDecodeError:
        config = {}
    return model_name, config


def detector_family(model_name: str) -> str:
    """Coarse family tags used by the training-free selector."""

    forecasting = {"TimesNet", "PatchTST", "DLinear", "NLinear", "iTransformer", "ArimaDetector", "SarimaDetector"}
    reconstruction = {"AutoEncoder", "AnomalyTransformer", "TranAD", "USAD", "DCdetector"}
    isolation = {"IsolationForest", "LOF", "lofski", "KMeans", "ocsvmski", "knnski", "loda", "lodaski"}
    density = {"KDE", "HBOS", "hbosski", "COPOD"}

    if model_name in forecasting:
        return "forecasting"
    if model_name in reconstruction:
        return "reconstruction"
    if model_name in isolation:
        return "isolation"
    if model_name in density:
        return "density"
    return "other"


def load_benchmark(path: str | Path, *, max_records: int | None = None) -> list[BenchmarkDataset]:
    """Load JSONL records as independent query/case examples.

    `lm_evaluation_data.jsonl` already stores one sampled window per line, so
    `sample_id` is used as the case key. Older compatible files without
    `sample_id` fall back to `file_name`.
    """

    datasets: list[BenchmarkDataset] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            datasets.append(record_to_dataset(item))
            if max_records is not None and len(datasets) >= max_records:
                break
    return datasets


def record_to_dataset(item: dict[str, Any]) -> BenchmarkDataset:
    file_name = str(item["file_name"])
    raw_id = str(item.get("sample_id") or file_name)
    dataset = BenchmarkDataset(
        dataset_id=_safe_id(raw_id),
        file_name=file_name,
        time_series=item.get("time_series", item.get("input", {}).get("time_series")),
        meta_features=dict(item.get("meta_features") or {}),
        candidate_order=list(item.get("candidates") or item.get("candidates_sorted_by_rank") or []),
    )

    metrics_by_candidate = _candidate_metrics_from_record(item)
    for candidate_id, metrics in metrics_by_candidate.items():
        model_name, config = parse_candidate_id(candidate_id)
        numeric_metrics = {
            key: float(value)
            for key, value in metrics.items()
            if isinstance(value, (int, float)) and math.isfinite(float(value))
        }
        dataset.candidates[candidate_id] = CandidatePerformance(
            candidate_id=candidate_id,
            model_name=model_name,
            config=config,
            metrics=numeric_metrics,
            local_rank=float(metrics.get("local_rank", math.inf)),
        )

    if not dataset.candidate_order:
        dataset.candidate_order = list(dataset.candidates)
    return dataset


def _candidate_metrics_from_record(item: dict[str, Any]) -> dict[str, dict[str, float]]:
    if "candidate_metrics" in item:
        return item["candidate_metrics"]

    candidate_ranks = item.get("candidate_ranks", {})
    candidate_vus_pr = item.get("candidate_vus_pr", {})
    candidate_ids = item.get("candidates") or item.get("candidates_sorted_by_rank") or list(candidate_ranks)
    return {
        candidate_id: {
            "local_rank": float(candidate_ranks.get(candidate_id, math.inf)),
            "vus_pr": float(candidate_vus_pr.get(candidate_id, 0.0)),
        }
        for candidate_id in candidate_ids
    }


def _safe_id(value: str) -> str:
    return re.sub(r"[^0-9A-Za-z_.-]+", "_", value)
