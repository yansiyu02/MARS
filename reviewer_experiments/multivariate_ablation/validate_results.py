#!/usr/bin/env python3
"""Independent checks for the records-only multivariate ablation outputs."""

from __future__ import annotations
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import ASSET_ROOT, DATA_DIR, RESULTS_DIR

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean


CODE = Path(str(ASSET_ROOT))
EVALUATION = DATA_DIR / "lm_evaluation_data_M.jsonl"
LAMBDA0 = (
    RESULTS_DIR
    / ""
    "multivariate_top16_lambda0_qwen_actor_chatts_critic_n39_v1/records.jsonl"
)
DEFAULT_RESULTS = Path(__file__).resolve().parent / "results"


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def close(first: float, second: float, tolerance: float = 1e-12) -> bool:
    return abs(first - second) <= tolerance


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()
    results = args.results_dir.resolve()
    report = json.loads((results / "report.json").read_text(encoding="utf-8"))
    manifest = json.loads((results / "manifest.json").read_text(encoding="utf-8"))
    derived = read_jsonl(results / "per_record.jsonl")
    evaluation = read_jsonl(EVALUATION)
    records = read_jsonl(LAMBDA0)

    eval_by_id = {row["sample_id"]: row for row in evaluation}
    record_by_id = {row["dataset_id"]: row for row in records}
    derived_ids = [row["dataset_id"] for row in derived]
    groups = Counter(row["dataset_group"] for row in derived)

    recomputed_full = []
    recomputed_actor = []
    for dataset_id in derived_ids:
        scores = eval_by_id[dataset_id]["candidate_vus_pr"]
        record = record_by_id[dataset_id]
        recomputed_full.append(float(scores[record["selected_top_k"][0]]))
        actor_top1 = record["rounds"][0]["actor"]["top_k"][0]["candidate_id"]
        recomputed_actor.append(float(scores[actor_top1]))

    checks = {
        "report_complete": report.get("status") == "complete",
        "records_21": len(derived) == 21,
        "unique_ids_21": len(set(derived_ids)) == 21,
        "same_ids_as_evaluation": set(derived_ids) == set(eval_by_id),
        "seven_groups": len(groups) == 7,
        "three_rows_per_group": set(groups.values()) == {3},
        "msl_three": groups["MSL"] == 3,
        "m_smd_three": groups["M_SMD"] == 3,
        "candidate_count_39": all(row["candidate_count"] == 39 for row in derived),
        "full_mean_exact": close(
            mean(recomputed_full),
            report["conditions"]["full_lambda0"]["macro"]["top1_vus_pr"],
        ),
        "actor_mean_exact": close(
            mean(recomputed_actor),
            report["conditions"]["actor_round1_lambda0"]["macro"]["top1_vus_pr"],
        ),
        "reviewer_delta_exact": close(
            mean(recomputed_full) - mean(recomputed_actor),
            report["paired"]["full_minus_actor_round1"]["mean_delta_vus_pr"],
        ),
        "no_new_inference": report["analysis_scope"]["new_model_inference"] is False,
        "no_gpu_claim": report["analysis_scope"]["gpu_used"] is False,
        "report_hash": sha256(results / "report.json") == manifest["report_sha256"],
        "per_record_hash": (
            sha256(results / "per_record.jsonl") == manifest["per_record_sha256"]
        ),
        "markdown_hash": sha256(results / "REPORT.md") == manifest["markdown_sha256"],
    }
    failed = [name for name, passed in checks.items() if not passed]
    result = {
        "schema_version": "mars-multivariate-records-ablation-validation-v1",
        "passed": not failed,
        "checks": checks,
        "failed": failed,
        "group_counts": dict(sorted(groups.items())),
        "recomputed": {
            "full_top1_vus_pr": mean(recomputed_full),
            "actor_round1_top1_vus_pr": mean(recomputed_actor),
            "full_minus_actor": mean(recomputed_full) - mean(recomputed_actor),
        },
    }
    (results / "independent_validation.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
