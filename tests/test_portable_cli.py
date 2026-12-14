from __future__ import annotations
import json
from pathlib import Path
import subprocess
import sys

import pytest
from agentic_ts_model_selection.cli import initialize, demo, execute
from agentic_ts_model_selection.config import load_config, build_arguments
from agentic_ts_model_selection.doctor import validate_dataset, preflight


def setup_project(tmp_path):
    initialize(tmp_path)
    return tmp_path / "configs/demo.json"


def test_init_and_preflight(tmp_path):
    path = setup_project(tmp_path)
    config = load_config(path)
    module, argv, args = build_arguments(config)
    assert module.endswith("random_memory")
    assert "--mock_actor" in argv
    assert Path(args.benchmark).is_absolute()
    report = preflight("mock", args)
    assert report["ready"], report
    assert validate_dataset(Path(args.benchmark))["records"] == 4
    assert validate_dataset(Path(args.memory_benchmark))["records"] == 24
    with pytest.raises(FileExistsError):
        initialize(tmp_path)


def test_end_to_end_demo_and_no_overwrite(tmp_path):
    output = tmp_path / "demo"
    assert demo(output, 42, 4) == 0
    result = output / "evaluation"
    manifest = json.loads((result / "portable_run_manifest.json").read_text())
    assert manifest["status"] == "completed"
    assert manifest["mode"] == "mock"
    rows = [json.loads(x) for x in (result / "records.jsonl").read_text().splitlines()]
    assert len(rows) == 4
    assert len({r["dataset_id"] for r in rows}) == 4
    assert all(len(r["predicted_top_k"]) == 5 for r in rows)
    with pytest.raises(FileExistsError):
        demo(output, 42, 4)


def test_seed_deterministic(tmp_path):
    demo(tmp_path / "one", 42, 2)
    demo(tmp_path / "two", 42, 2)
    def rankings(path):
        return [json.loads(x)["predicted_top_k"] for x in path.read_text().splitlines()]
    assert rankings(tmp_path / "one/evaluation/records.jsonl") == rankings(tmp_path / "two/evaluation/records.jsonl")


@pytest.mark.parametrize("mutation", [
    lambda c: c.update(mode="multivariate"),
    lambda c: c.update(schema_version=0),
    lambda c: c["arguments"].update(mock_actor=False),
    lambda c: c["arguments"].pop("memory_benchmark"),
    lambda c: c["arguments"].update(benchmark="$UNSET_MARS_DEMO_VARIABLE/data.jsonl"),
])
def test_bad_config(tmp_path, mutation):
    p = setup_project(tmp_path)
    c = json.loads(p.read_text()); mutation(c); p.write_text(json.dumps(c))
    with pytest.raises(ValueError):
        load_config(p)


@pytest.mark.parametrize("key,value", [("typo", 1), ("top_k", 0), ("leave_one_out", False), ("limit", -1), ("use_skill_reranker", "true"),
                                       ("qwen_temperature", "NaN"), ("vllm_gpu_memory_utilization", "NaN"),
                                       ("qwen_max_new_tokens", -1), ("vllm_tensor_parallel_size", 0),
                                       ("critic_early_stop_confidence", 1.2), ("critic_vllm_gpu_memory_utilization", 1.1)])
def test_bad_runtime_arguments(tmp_path, key, value):
    p = setup_project(tmp_path)
    c = json.loads(p.read_text()); c["arguments"][key] = value; p.write_text(json.dumps(c))
    with pytest.raises(ValueError):
        build_arguments(load_config(p))


def test_preflight_missing_real_assets(tmp_path):
    p = setup_project(tmp_path).with_name("dual_encoder.json")
    conf = load_config(p)
    _, _, args = build_arguments(conf)
    report = preflight("dual-encoder", args)
    assert not report["ready"]
    assert not next(c for c in report["checks"] if c["name"] == "checkpoint")["ok"]
    assert execute(p, dry_run=True) == 2
    assert not Path(args.output_dir).exists()


def test_dataset_invalid_and_duplicate_ids(tmp_path):
    p = setup_project(tmp_path)
    row = json.loads((tmp_path / "examples/demo_queries.jsonl").read_text().splitlines()[0])
    data = tmp_path / "bad.jsonl"
    row["time_series"] = [float("nan")]
    data.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="finite"):
        validate_dataset(data)
    row["time_series"] = [1., 2.]
    data.write_text((json.dumps(row) + "\n") * 2)
    with pytest.raises(ValueError, match="duplicate normalized"):
        validate_dataset(data)


def test_split_overlap_rejected(tmp_path):
    p = setup_project(tmp_path)
    c = json.loads(p.read_text()); c["arguments"]["memory_benchmark"] = c["arguments"]["benchmark"]
    p.write_text(json.dumps(c))
    _, _, args = build_arguments(load_config(p))
    report = preflight("mock", args)
    assert not report["ready"]
    assert not next(c for c in report["checks"] if c["name"] == "split_disjoint")["ok"]


def test_dry_run_does_not_write_output(tmp_path):
    p = setup_project(tmp_path)
    assert execute(p, dry_run=True) == 0
    assert not (tmp_path / "outputs").exists()


def test_empty_encoder_config_is_not_ready(tmp_path):
    setup_project(tmp_path)
    path = tmp_path / "configs/dual_encoder.json"
    raw = json.loads(path.read_text())
    raw["arguments"].pop("encoder_text_model", None)
    path.write_text(json.dumps(raw))
    config = load_config(path)
    _, _, args = build_arguments(config)
    encoder = Path(args.encoder_config_path)
    encoder.parent.mkdir(parents=True, exist_ok=True)
    encoder.write_text("{}")
    report = preflight("dual-encoder", args)
    assert not report["ready"]
    assert not next(c for c in report["checks"] if c["name"] == "encoder_config")["ok"]
    assert not next(c for c in report["checks"] if c["name"] == "text_model")["ok"]


def test_text_model_name_alias_matches_runtime(tmp_path):
    setup_project(tmp_path)
    path = tmp_path / "configs/dual_encoder.json"
    raw = json.loads(path.read_text()); raw["arguments"].pop("encoder_text_model", None)
    path.write_text(json.dumps(raw))
    _, _, args = build_arguments(load_config(path))
    encoder = Path(args.encoder_config_path)
    encoder.parent.mkdir(parents=True, exist_ok=True)
    local = encoder.parent / "local-text"; local.mkdir()
    (local / "config.json").write_text('{"model_type":"test"}')
    (local / "model.safetensors").write_bytes(b"test-only-placeholder-never-loaded")
    encoder.write_text(json.dumps({"text_model_name": "./local-text"}))
    report = preflight("dual-encoder", args)
    assert next(c for c in report["checks"] if c["name"] == "text_model")["ok"]
