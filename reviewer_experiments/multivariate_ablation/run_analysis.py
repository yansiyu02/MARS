#!/usr/bin/env python3
"""Records-only multivariate MARS robustness and reviewer ablation analysis."""

from __future__ import annotations
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import ASSET_ROOT, DATA_DIR, RESULTS_DIR

import argparse
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any


CODE = Path(str(ASSET_ROOT))
OUTPUTS = RESULTS_DIR
DEFAULT_OUT = Path(__file__).resolve().parent / "results"

INPUTS = {
    "evaluation": DATA_DIR / "lm_evaluation_data_M.jsonl",
    "lambda0_records": OUTPUTS
    / "multivariate_top16_lambda0_qwen_actor_chatts_critic_n39_v1/records.jsonl",
    "lambda0_validation": OUTPUTS
    / "multivariate_top16_lambda0_qwen_actor_chatts_critic_n39_v1/validation.json",
    "lambda07_records": OUTPUTS
    / "multivariate_top16_qwen_actor_chatts_critic_n39_v2/records.jsonl",
    "lambda07_validation": OUTPUTS
    / "multivariate_top16_qwen_actor_chatts_critic_n39_v2/validation.json",
    "actor_cases": OUTPUTS
    / "multivariate_top16_lambda0.7_actorcases_ablation/final_report.json",
    "diversity": OUTPUTS
    / "multivariate_top16_lambda0.7_diversity_ablation/final_report.json",
    "llm_order": OUTPUTS
    / "multivariate_llm_ms_order_sensitivity_10seeds/reports/aggregate_report.json",
    "llm_order_validation": OUTPUTS
    / "multivariate_llm_ms_order_sensitivity_10seeds/reports/independent_validation.json",
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_group(row: dict[str, Any]) -> str:
    return str(row.get("meta_features", {}).get("dataset_name") or Path(row["file_name"]).stem)


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def bootstrap_ci(values: list[float], *, seed: int = 42, iterations: int = 10_000) -> list[float]:
    rng = random.Random(seed)
    samples = [mean(rng.choices(values, k=len(values))) for _ in range(iterations)]
    return [percentile(samples, 0.025), percentile(samples, 0.975)]


def group_cluster_ci(
    deltas: dict[str, float],
    groups: dict[str, str],
    *,
    seed: int = 42,
    iterations: int = 10_000,
) -> list[float]:
    by_group: dict[str, list[float]] = defaultdict(list)
    for dataset_id, value in deltas.items():
        by_group[groups[dataset_id]].append(value)
    group_values = [mean(values) for values in by_group.values()]
    return bootstrap_ci(group_values, seed=seed, iterations=iterations)


def ranking_metrics(
    selected: list[str],
    scores: dict[str, float],
    ranks: dict[str, int],
    *,
    top_k: int = 5,
) -> dict[str, float | bool | str | None]:
    valid = [item for item in selected if item in scores][:top_k]
    predicted = valid[0] if valid else None
    oracle = min(ranks, key=lambda item: ranks[item])
    predicted_vus = float(scores[predicted]) if predicted else 0.0
    oracle_vus = float(scores[oracle])

    def relevance(candidate: str) -> float:
        rank = ranks.get(candidate)
        return 0.0 if rank is None else 1.0 / math.log2(rank + 1.0)

    dcg = sum(relevance(item) / math.log2(index + 2.0) for index, item in enumerate(valid))
    ideal = sorted((relevance(item) for item in ranks), reverse=True)[:top_k]
    idcg = sum(value / math.log2(index + 2.0) for index, value in enumerate(ideal))
    return {
        "top1_candidate": predicted,
        "top1_vus_pr": predicted_vus,
        "oracle_candidate": oracle,
        "oracle_vus_pr": oracle_vus,
        "top1_regret": max(0.0, oracle_vus - predicted_vus),
        "top1_hit": predicted == oracle,
        "ndcg_at_5": dcg / idcg if idcg else 0.0,
    }


def summarize(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["dataset_group"]].append(row[key])

    def aggregate(metrics: list[dict[str, Any]]) -> dict[str, float]:
        return {
            "n": len(metrics),
            "top1_vus_pr": mean(float(item["top1_vus_pr"]) for item in metrics),
            "top1_regret": mean(float(item["top1_regret"]) for item in metrics),
            "ndcg_at_5": mean(float(item["ndcg_at_5"]) for item in metrics),
            "top1_accuracy": mean(float(bool(item["top1_hit"])) for item in metrics),
        }

    return {
        "macro": aggregate([row[key] for row in rows]),
        "datasets": {group: aggregate(metrics) for group, metrics in sorted(grouped.items())},
    }


def paired_summary(
    rows: list[dict[str, Any]],
    minuend: str,
    subtrahend: str,
) -> dict[str, Any]:
    deltas = {
        row["dataset_id"]: float(row[minuend]["top1_vus_pr"])
        - float(row[subtrahend]["top1_vus_pr"])
        for row in rows
    }
    groups = {row["dataset_id"]: row["dataset_group"] for row in rows}
    values = list(deltas.values())
    group_means: dict[str, float] = {}
    for group in sorted(set(groups.values())):
        group_means[group] = mean(value for key, value in deltas.items() if groups[key] == group)
    tolerance = 1e-12
    return {
        "definition": f"{minuend}_minus_{subtrahend}",
        "mean_delta_vus_pr": mean(values),
        "median_delta_vus_pr": median(values),
        "improve": sum(value > tolerance for value in values),
        "worsen": sum(value < -tolerance for value in values),
        "tie": sum(abs(value) <= tolerance for value in values),
        "paired_row_bootstrap95": bootstrap_ci(values),
        "group_cluster_bootstrap95": group_cluster_ci(deltas, groups),
        "group_mean_deltas": group_means,
        "values_by_dataset_id": deltas,
    }


def build_rows(
    evaluation: list[dict[str, Any]],
    lambda0: list[dict[str, Any]],
    lambda07: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    eval_by_id = {row["sample_id"]: row for row in evaluation}
    l07_by_id = {row["dataset_id"]: row for row in lambda07}
    rows = []
    for record in lambda0:
        dataset_id = record["dataset_id"]
        source = eval_by_id[dataset_id]
        scores = {str(key): float(value) for key, value in source["candidate_vus_pr"].items()}
        ranks = {str(key): int(value) for key, value in source["candidate_ranks"].items()}
        first_actor = [
            item["candidate_id"] for item in record["rounds"][0]["actor"].get("top_k", [])
        ]
        l07_record = l07_by_id[dataset_id]
        row = {
            "dataset_id": dataset_id,
            "dataset_group": dataset_group(source),
            "candidate_count": len(scores),
            "full_lambda0": ranking_metrics(record["selected_top_k"], scores, ranks),
            "actor_round1_lambda0": ranking_metrics(first_actor, scores, ranks),
            "full_lambda07": ranking_metrics(l07_record["selected_top_k"], scores, ranks),
            "round_count_lambda0": len(record["rounds"]),
            "actor_parse_error_lambda0": bool(record.get("actor_parse_error")),
            "critic_parse_error_lambda0": bool(record.get("critic_parse_error")),
        }
        rows.append(row)
    return rows


def reviewer_transitions(
    records: list[dict[str, Any]],
    evaluation: list[dict[str, Any]],
) -> dict[str, Any]:
    eval_by_id = {row["sample_id"]: row for row in evaluation}
    deltas: list[float] = []
    by_group: dict[str, list[float]] = defaultdict(list)
    decisions: dict[str, int] = defaultdict(int)
    for record in records:
        source = eval_by_id[record["dataset_id"]]
        scores = source["candidate_vus_pr"]
        group = dataset_group(source)
        for round_record in record["rounds"]:
            actor_top = round_record["actor"].get("top_k") or []
            critic = round_record["critic"]
            decisions[str(critic.get("decision"))] += 1
            accepted = critic.get("accepted_top_k") or []
            if not actor_top or not accepted:
                continue
            actor_id = actor_top[0].get("candidate_id")
            accepted_id = accepted[0].get("candidate_id")
            if actor_id not in scores or accepted_id not in scores:
                continue
            delta = float(scores[accepted_id]) - float(scores[actor_id])
            deltas.append(delta)
            by_group[group].append(delta)
    tolerance = 1e-12
    return {
        "transitions_with_valid_top1": len(deltas),
        "improve": sum(value > tolerance for value in deltas),
        "worsen": sum(value < -tolerance for value in deltas),
        "tie": sum(abs(value) <= tolerance for value in deltas),
        "mean_delta_vus_pr": mean(deltas),
        "decisions": dict(sorted(decisions.items())),
        "dataset_mean_deltas": {
            group: mean(values) for group, values in sorted(by_group.items())
        },
    }


def validate_inputs(
    evaluation: list[dict[str, Any]],
    lambda0: list[dict[str, Any]],
    lambda07: list[dict[str, Any]],
    llm_validation: dict[str, Any],
) -> dict[str, Any]:
    eval_ids = [row["sample_id"] for row in evaluation]
    l0_ids = [row["dataset_id"] for row in lambda0]
    l07_ids = [row["dataset_id"] for row in lambda07]
    checks = {
        "evaluation_rows_21": len(evaluation) == 21,
        "lambda0_rows_21": len(lambda0) == 21,
        "lambda07_rows_21": len(lambda07) == 21,
        "all_ids_unique": len(set(eval_ids)) == len(set(l0_ids)) == len(set(l07_ids)) == 21,
        "source_order_exact": eval_ids == l0_ids == l07_ids,
        "candidate_count_39": all(len(row["candidate_vus_pr"]) == 39 for row in evaluation),
        "rounds_present": all(row.get("rounds") for row in lambda0 + lambda07),
        "llm_order_validation_passed": bool(llm_validation.get("passed")),
        "llm_order_cells_180": int(llm_validation.get("observed_records", -1)) == 180,
    }
    if not all(checks.values()):
        failed = [key for key, value in checks.items() if not value]
        raise RuntimeError(f"Input validation failed: {failed}")
    return {"passed": True, "checks": checks}


def focused_existing_results(
    actor_cases: dict[str, Any],
    diversity: dict[str, Any],
    llm_order: dict[str, Any],
) -> dict[str, Any]:
    case_conditions = actor_cases["conditions"]
    diversity_conditions = diversity["conditions"]
    return {
        "actor_case_count_lambda07": {
            count: {
                "top1_vus_pr": values["macro"]["top1_vus_pr"],
                "top1_regret": values["macro"]["top1_regret"],
                "actor_round1_top1_vus_pr": values["stage"]["actor_round1_top1_vus_pr"],
            }
            for count, values in case_conditions.items()
        },
        "retrieval_diversity_lambda07": {
            name: {
                "top1_vus_pr": values["final_top1_vus_pr"],
                "top1_regret": values["final_top1_regret"],
                "retrieved_dataset_entropy": values["retrieved_dataset_entropy"],
            }
            for name, values in diversity_conditions.items()
        },
        "candidate_order_llm_ms": {
            "validation": llm_order["validation"],
            "choice_change_vs_original_standard": llm_order[
                "choice_change_vs_original_standard"
            ],
            "cross_seed_choice_agreement": {
                method: values["pairwise_agreement_rate"]
                for method, values in llm_order["cross_seed_choice_agreement"].items()
            },
            "method_dataset_across_seeds": llm_order["method_dataset_across_seeds"],
        },
    }


def markdown_report(report: dict[str, Any]) -> str:
    full = report["conditions"]["full_lambda0"]
    actor = report["conditions"]["actor_round1_lambda0"]
    reviewer = report["paired"]["full_minus_actor_round1"]
    lambda_delta = report["paired"]["lambda0_minus_lambda07"]
    transitions = report["reviewer_direct_transitions"]
    lines = [
        "# MARS 多变量稳健性与 Reviewer 消融",
        "",
        "## 结论",
        "",
        (
            f"- λ=0 Full MARS 的21条宏平均 Top-1 VUS-PR 为 "
            f"**{full['macro']['top1_vus_pr']:.6f}**；相同记录的首轮 Actor（−Reviewer）为 "
            f"**{actor['macro']['top1_vus_pr']:.6f}**。"
        ),
        (
            f"- Full − 首轮 Actor 的平均变化为 **{reviewer['mean_delta_vus_pr']:+.6f}**，"
            f"改善/退化/持平为 {reviewer['improve']}/{reviewer['worsen']}/{reviewer['tie']}，"
            f"数据集簇 bootstrap 95% CI 为 "
            f"[{reviewer['group_cluster_bootstrap95'][0]:+.6f}, "
            f"{reviewer['group_cluster_bootstrap95'][1]:+.6f}]。"
        ),
        (
            f"- λ=0 相对 λ=0.7 的最终 Top-1 VUS-PR 变化为 "
            f"**{lambda_delta['mean_delta_vus_pr']:+.6f}**；"
            f"95% 簇 bootstrap CI 为 "
            f"[{lambda_delta['group_cluster_bootstrap95'][0]:+.6f}, "
            f"{lambda_delta['group_cluster_bootstrap95'][1]:+.6f}]。"
        ),
        (
            f"- Reviewer 有效直接接受修订共 {transitions['transitions_with_valid_top1']} 次："
            f"改善 {transitions['improve']}、退化 {transitions['worsen']}、"
            f"持平 {transitions['tie']}。"
        ),
        "",
        "## 各数据集：Full 与 −Reviewer",
        "",
        "| 数据集 | n | Full VUS-PR | −Reviewer VUS-PR | 差值 | Full regret |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for group, full_values in full["datasets"].items():
        actor_values = actor["datasets"][group]
        lines.append(
            f"| {group} | {full_values['n']} | {full_values['top1_vus_pr']:.6f} | "
            f"{actor_values['top1_vus_pr']:.6f} | "
            f"{full_values['top1_vus_pr'] - actor_values['top1_vus_pr']:+.6f} | "
            f"{full_values['top1_regret']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## MSL 与 M_SMD",
            "",
            (
                f"- MSL：Full {full['datasets']['MSL']['top1_vus_pr']:.6f}，"
                f"−Reviewer {actor['datasets']['MSL']['top1_vus_pr']:.6f}，"
                f"变化 {reviewer['group_mean_deltas']['MSL']:+.6f}。"
            ),
            (
                f"- M_SMD：Full {full['datasets']['M_SMD']['top1_vus_pr']:.6f}，"
                f"−Reviewer {actor['datasets']['M_SMD']['top1_vus_pr']:.6f}，"
                f"变化 {reviewer['group_mean_deltas']['M_SMD']:+.6f}。"
            ),
            "- 两组都只有3条记录，不应将组内差异解释为稳定总体效应。",
            "",
            "## 既有稳健性实验",
            "",
        ]
    )
    cases = report["existing_robustness"]["actor_case_count_lambda07"]
    for count in ("5", "10", "20"):
        lines.append(
            f"- Actor案例数 {count}：Top-1 VUS-PR "
            f"{cases[count]['top1_vus_pr']:.6f}。"
        )
    diversity = report["existing_robustness"]["retrieval_diversity_lambda07"]
    lines.append(
        f"- 检索多样性开启：{diversity['diversity_on']['top1_vus_pr']:.6f}；"
        f"同期关闭重放："
        f"{diversity['current_source_diversity_off_replay']['top1_vus_pr']:.6f}。"
    )
    order = report["existing_robustness"]["candidate_order_llm_ms"]
    lines.append(
        f"- LLM-MS候选顺序实验覆盖180个单元；meta/meta-CoT跨seed选择一致率分别为 "
        f"{order['cross_seed_choice_agreement']['llm_ms_meta']:.3f}/"
        f"{order['cross_seed_choice_agreement']['llm_ms_meta_cot']:.3f}。"
    )
    lines.extend(
        [
            "",
            "## 边界",
            "",
            "- 本次是对冻结历史推理记录的重新评分与配对分析，没有启动新的模型推理。",
            "- 缺失匹配的多变量源码、Top16 selector和原SkillHub，因此没有伪造 −Curator 或新检索消融。",
            "- 当前简化源码会忽略9个 channel_aggregator 权重并展平多通道输入，不能用于科学复现。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    missing = [str(path) for path in INPUTS.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing inputs: {missing}")

    evaluation = read_jsonl(INPUTS["evaluation"])
    lambda0 = read_jsonl(INPUTS["lambda0_records"])
    lambda07 = read_jsonl(INPUTS["lambda07_records"])
    actor_cases = read_json(INPUTS["actor_cases"])
    diversity = read_json(INPUTS["diversity"])
    llm_order = read_json(INPUTS["llm_order"])
    llm_validation = read_json(INPUTS["llm_order_validation"])

    validation = validate_inputs(evaluation, lambda0, lambda07, llm_validation)
    rows = build_rows(evaluation, lambda0, lambda07)
    report = {
        "schema_version": "mars-multivariate-records-ablation-v1",
        "status": "complete",
        "analysis_scope": {
            "rows": 21,
            "datasets": 7,
            "candidate_count": 39,
            "new_model_inference": False,
            "gpu_used": False,
            "reason": (
                "Matching multivariate source, Top16 selector and SkillHub are unavailable; "
                "the surviving simplified loader is semantically incompatible."
            ),
        },
        "validation": validation,
        "conditions": {
            "full_lambda0": summarize(rows, "full_lambda0"),
            "actor_round1_lambda0": summarize(rows, "actor_round1_lambda0"),
            "full_lambda07": summarize(rows, "full_lambda07"),
        },
        "paired": {
            "full_minus_actor_round1": paired_summary(
                rows, "full_lambda0", "actor_round1_lambda0"
            ),
            "lambda0_minus_lambda07": paired_summary(
                rows, "full_lambda0", "full_lambda07"
            ),
        },
        "reviewer_direct_transitions": reviewer_transitions(lambda0, evaluation),
        "existing_robustness": focused_existing_results(
            actor_cases, diversity, llm_order
        ),
        "input_sha256": {name: sha256(path) for name, path in INPUTS.items()},
        "limitations": [
            "Only 21 rows are available, with three rows per dataset.",
            "The no-reviewer condition is the recorded first Actor proposal, not a new rerun.",
            "Actor-case and diversity robustness records use the lambda=0.7 encoder.",
            "No no-curator or data-similarity rerun is claimed.",
        ],
    }

    with (output_dir / "per_record.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "REPORT.md").write_text(markdown_report(report), encoding="utf-8")
    manifest = {
        "report_sha256": sha256(output_dir / "report.json"),
        "per_record_sha256": sha256(output_dir / "per_record.jsonl"),
        "markdown_sha256": sha256(output_dir / "REPORT.md"),
        "input_sha256": report["input_sha256"],
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": "complete", "output_dir": str(output_dir)}, indent=2))


if __name__ == "__main__":
    main()
