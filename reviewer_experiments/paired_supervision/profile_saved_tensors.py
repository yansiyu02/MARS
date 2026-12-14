#!/usr/bin/env python3
"""Profile saved tensors using identity hooks on the frozen 24-case graph.

No offload, no production changes. Logical saved bytes count each pack call;
this is not a measurement of simultaneously live or uniquely owned GPU bytes.
"""
from __future__ import annotations
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import PROJECT_ROOT, RUNTIME_ROOT, require_execution_opt_in
import argparse
from collections import Counter, defaultdict
import gc
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
STRICT = PROJECT_ROOT
SOURCE = RUNTIME_ROOT
sys.path.insert(0, str(SOURCE))
from test_saved_tensors_offload import file_sha, named_sha, save_json, capture_rng, rng_summary


def summarize(records, parameter_name_map):
    total = sum(row["logical_bytes"] for row in records)
    thresholds = {}
    for mib in (1, 4, 8, 16, 32):
        selected = [row for row in records if row["logical_bytes"] >= mib * 2**20]
        param = [row for row in selected if row["parameter_storage"]]
        other = [row for row in selected if not row["parameter_storage"]]
        thresholds[str(mib)] = {
            "minimum_mib_inclusive": mib, "selected_pack_calls": len(selected),
            "all_pack_calls": len(records),
            "selected_call_fraction": len(selected) / max(1, len(records)),
            "selected_logical_bytes": sum(row["logical_bytes"] for row in selected),
            "logical_byte_fraction": sum(row["logical_bytes"] for row in selected) / max(1, total),
            "remaining_logical_bytes": sum(row["logical_bytes"] for row in records if row["logical_bytes"] < mib * 2**20),
            "parameter_storage_pack_calls": len(param),
            "parameter_storage_logical_bytes": sum(row["logical_bytes"] for row in param),
            "other_pack_calls": len(other),
            "other_logical_bytes": sum(row["logical_bytes"] for row in other),
        }
    grouped = defaultdict(lambda: {"pack_calls": 0, "logical_bytes": 0, "parameter_storage_calls": 0})
    for row in records:
        key = (tuple(row["shape"]), row["dtype"], row["logical_bytes"])
        item = grouped[key]
        item["pack_calls"] += 1
        item["logical_bytes"] += row["logical_bytes"]
        item["parameter_storage_calls"] += int(row["parameter_storage"])
    groups = [{"shape": list(key[0]), "dtype": key[1], "bytes_per_tensor": key[2], **value}
              for key, value in grouped.items()]
    groups.sort(key=lambda item: (-item["logical_bytes"], -item["bytes_per_tensor"]))
    unique_storage = {}
    for row in records:
        unique_storage.setdefault(row["storage_key"], row["storage_bytes"])
    by_role = {}
    for role in ("query", "positive", "negative", "loss"):
        rows = [row for row in records if row["stage"] == role]
        by_role[role] = {"pack_calls": len(rows), "logical_bytes": sum(row["logical_bytes"] for row in rows)}
    return {"total_pack_calls": len(records), "total_logical_saved_bytes": total,
            "thresholds": thresholds, "by_stage": by_role,
            "largest_tensor": max(records, key=lambda row: row["logical_bytes"]),
            "groups_by_cumulative_bytes": groups,
            "parameter_storage_logical_bytes": sum(row["logical_bytes"] for row in records if row["parameter_storage"]),
            "observed_unique_storage_keys": len(unique_storage),
            "observed_unique_storage_bytes": sum(unique_storage.values()),
            "storage_dedup_caveat": "Allocation addresses may be reused; union is not simultaneous live memory or releasable bytes",
            "parameter_storage_names": parameter_name_map}


def main():
    require_execution_opt_in()
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise RuntimeError("Refuse to overwrite profiling artifacts")
    start = time.monotonic()
    report = {"status": "starting", "script_sha256": file_sha(__file__),
              "hook_behavior": "pack returns its original tensor; unpack returns its original tensor",
              "offload_enabled": False, "examples_per_role": 8, "encoded_examples": 24,
              "listwise_branch_covered": False, "optimizer_covered": False}
    records = []
    try:
        import torch
        from selection_embed.training import trainer
        from selection_embed.data.dataset import load_benchmark_datasets
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "5" or torch.cuda.device_count() != 1:
            raise RuntimeError("This diagnostic is authorized only on physical GPU5")
        probe = ROOT / "probes/preference_seed42_batch4"
        execution = json.loads((probe / "execution.json").read_text())
        config = trainer.TrainingConfig(**execution["effective_config"])
        stored = json.loads((probe / "batches.jsonl").read_text().splitlines()[0])
        ids = {role: stored[role] for role in ("query", "positive", "negative")}
        if any(len(value) != 8 for value in ids.values()):
            raise RuntimeError("Expected original eight-example roles")
        data = load_benchmark_datasets(Path(config.data_dir) / config.datasets_file)
        index = {row.dataset_id: row for row in data}
        batches = {role: [index[item] for item in group] for role, group in ids.items()}
        report.update(batch_ids=ids, probe_batches_sha256=file_sha(probe / "batches.jsonl"),
                      source_trainer_sha256=file_sha(SOURCE / "selection_embed/training/trainer.py"),
                      torch_version=torch.__version__, gpu_name=torch.cuda.get_device_name(0),
                      cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
        trainer.set_seed(config.seed)
        model = trainer.create_model(config)
        initial_hash = named_sha((name, value) for name, value in model.named_parameters() if value.requires_grad)
        if initial_hash != execution["observer"]["initial_trainable_sha256"]:
            raise RuntimeError("Initial parameters do not match the saved probe")
        model.to("cuda")
        model.train()
        storage_parameters = defaultdict(list)
        for name, value in model.named_parameters():
            storage_parameters[f"{value.device}:{value.untyped_storage().data_ptr()}"] .append(name)
        storage_labels = {}
        parameter_labels = {}
        stage = "query"
        unpack_calls = 0

        def pack(tensor):
            storage = tensor.untyped_storage()
            raw_key = f"{tensor.device}:{storage.data_ptr()}"
            if raw_key not in storage_labels:
                storage_labels[raw_key] = f"storage_{len(storage_labels)}"
            label = storage_labels[raw_key]
            parameter_names = storage_parameters.get(raw_key, [])
            if parameter_names:
                parameter_labels[label] = parameter_names
            records.append({"pack_index": len(records), "stage": stage,
                            "shape": list(tensor.shape), "stride": list(tensor.stride()),
                            "dtype": str(tensor.dtype), "device": str(tensor.device),
                            "numel": tensor.numel(), "element_size": tensor.element_size(),
                            "logical_bytes": tensor.numel() * tensor.element_size(),
                            "requires_grad": tensor.requires_grad, "is_leaf": tensor.is_leaf,
                            "storage_key": label, "storage_bytes": storage.nbytes(),
                            "storage_offset": tensor.storage_offset(),
                            "parameter_storage": bool(parameter_names)})
            return tensor

        def unpack(tensor):
            nonlocal unpack_calls
            unpack_calls += 1
            return tensor

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        rng_start = capture_rng(torch)
        free, total = torch.cuda.mem_get_info()
        report.update(status="running", initial_trainable_sha256=initial_hash,
                      start_rng=rng_summary(rng_start), device_free_before_bytes=free,
                      device_total_bytes=total)
        save_json(output / "report.json", report)
        graph_start = time.monotonic()
        with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                embeddings = {}
                for role in ("query", "positive", "negative"):
                    stage = role
                    embeddings[role] = trainer.encode_batch(model, batches[role], config, torch.device("cuda"))
                stage = "loss"
                loss = trainer.contrastive_triplet_loss(embeddings["query"], embeddings["positive"], embeddings["negative"],
                                                       temperature=config.contrastive_temperature)
                scaled = loss / config.grad_accum_steps
            scaled.backward()
        torch.cuda.synchronize()
        gradient_items = [(name, value.grad) for name, value in model.named_parameters() if value.requires_grad]
        if any(value is None or not bool(torch.isfinite(value).all()) for _, value in gradient_items):
            raise FloatingPointError("Missing or nonfinite gradients in resident profiling pass")
        (output / "saved_tensors.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
        stats = summarize(records, parameter_labels)
        report.update(status="completed", statistics=stats, unpack_calls=unpack_calls,
                      contrastive_loss=float(loss.detach()), scaled_loss=float(scaled.detach()),
                      gradient_sha256=named_sha(gradient_items), end_rng=rng_summary(capture_rng(torch)),
                      graph_seconds=time.monotonic() - graph_start,
                      cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                      elapsed_seconds=time.monotonic() - start)
        save_json(output / "report.json", report)
        print(json.dumps({key: report[key] for key in ("status", "contrastive_loss", "gradient_sha256",
                                                     "cuda_peak_allocated_bytes", "graph_seconds")}), flush=True)
        print(json.dumps({"thresholds": stats["thresholds"], "largest_tensor": stats["largest_tensor"]}), flush=True)
    except BaseException as exc:
        (output / "saved_tensors_partial.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
        report.update(status="failed", exception=repr(exc), traceback=traceback.format_exc(),
                      elapsed_seconds=time.monotonic() - start)
        save_json(output / "report.json", report)
        raise


if __name__ == "__main__":
    main()
