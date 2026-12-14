#!/usr/bin/env python3
"""Freeze disjoint warm-up and measured inputs for the latency benchmark."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ALIASES = {"NASA-MSL-new": "N-MSL", "NASA-SMAP-new": "N-SMP"}
GROUPS = ("KDD21", "N-MSL", "N-SMP", "SMD")
WARMUP_SALT = "mars-latency-warmup-20261029-v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_id(value: object) -> str:
    return re.sub(r"[^0-9A-Za-z_.-]+", "_", str(value))


def group_of(row: dict[str, Any]) -> str:
    raw = str(row["meta_features"]["dataset_name"])
    return ALIASES.get(raw, raw)


def source_proxy(row: dict[str, Any]) -> str:
    return str(row["file_name"]).split("@", 1)[0]


def stable_key(*parts: object) -> str:
    payload = "\0".join(str(part) for part in (WARMUP_SALT, *parts))
    return hashlib.sha256(payload.encode()).hexdigest()


def choose_warmup(
    rows: list[dict[str, Any]],
    *,
    excluded_ids: set[str],
    excluded_sources: set[str],
    count: int,
) -> list[dict[str, Any]]:
    eligible = [row for row in rows if safe_id(row["sample_id"]) not in excluded_ids]
    fresh_sources = [row for row in eligible if source_proxy(row) not in excluded_sources]
    pool = fresh_sources if len({source_proxy(row) for row in fresh_sources}) >= count else eligible
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in pool:
        by_source[source_proxy(row)].append(row)
    for source, source_rows in by_source.items():
        source_rows.sort(key=lambda row: stable_key(source, row["sample_id"]))
    sources = sorted(by_source, key=lambda source: stable_key("source", source))
    selected: list[dict[str, Any]] = []
    depth = 0
    while len(selected) < count:
        added = False
        for source in sources:
            if depth < len(by_source[source]):
                selected.append(by_source[source][depth])
                added = True
                if len(selected) == count:
                    break
        if not added:
            raise ValueError(f"Only {len(selected)} warm-up rows available; need {count}")
        depth += 1
    return selected


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--measured-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--warmup-per-group", type=int, default=2)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")

    rows: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with args.benchmark.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            dataset_id = safe_id(row["sample_id"])
            if dataset_id in by_id:
                raise ValueError(f"Duplicate sample_id: {dataset_id}")
            rows.append(row)
            by_id[dataset_id] = row
            by_group[group_of(row)].append(row)

    measured_source = json.loads(args.measured_manifest.read_text())
    measured_ids = [str(item["dataset_id"]) for item in measured_source["selected"]]
    if len(measured_ids) != 64 or len(set(measured_ids)) != 64:
        raise ValueError("Measured manifest must contain exactly 64 unique rows")
    missing = set(measured_ids) - set(by_id)
    if missing:
        raise ValueError(f"Measured rows missing from benchmark: {sorted(missing)[:3]}")
    measured_rows = [by_id[dataset_id] for dataset_id in measured_ids]
    measured_sources = {
        group: {source_proxy(row) for row in measured_rows if group_of(row) == group}
        for group in GROUPS
    }

    warmup_rows: list[dict[str, Any]] = []
    for group in GROUPS:
        warmup_rows.extend(
            choose_warmup(
                by_group[group],
                excluded_ids=set(measured_ids),
                excluded_sources=measured_sources[group],
                count=args.warmup_per_group,
            )
        )
    if set(safe_id(row["sample_id"]) for row in warmup_rows) & set(measured_ids):
        raise AssertionError("Warm-up and measured rows overlap")

    args.output_dir.mkdir(parents=True)
    combined = warmup_rows + measured_rows
    benchmark_path = args.output_dir / "benchmark_warmup8_measured64.jsonl"
    write_jsonl(benchmark_path, combined)
    manifest = {
        "schema": "mars-latency-inputs-v1",
        "selection_policy": {
            "measured": "Exact 64 IDs from the frozen Q7 source-balanced manifest",
            "warmup": (
                "Two disjoint rows per group, preferring source proxies absent from "
                "the measured set, SHA-256 ordered without candidate performance"
            ),
            "ordering": "Eight warm-up rows first, then 64 measured rows",
        },
        "benchmark_source": str(args.benchmark),
        "benchmark_source_sha256": sha256(args.benchmark),
        "measured_manifest": str(args.measured_manifest),
        "measured_manifest_sha256": sha256(args.measured_manifest),
        "combined_benchmark": str(benchmark_path),
        "combined_benchmark_sha256": sha256(benchmark_path),
        "warmup_count": len(warmup_rows),
        "measured_count": len(measured_rows),
        "warmup_ids": [safe_id(row["sample_id"]) for row in warmup_rows],
        "measured_ids": measured_ids,
        "warmup_group_counts": dict(Counter(group_of(row) for row in warmup_rows)),
        "measured_group_counts": dict(Counter(group_of(row) for row in measured_rows)),
        "warmup_unique_sources": len({source_proxy(row) for row in warmup_rows}),
        "measured_unique_sources": len({source_proxy(row) for row in measured_rows}),
        "candidate_detectors_executed": False,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(args.output_dir), "rows": len(combined)}))


if __name__ == "__main__":
    main()
