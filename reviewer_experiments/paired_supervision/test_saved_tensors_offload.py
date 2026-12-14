#!/usr/bin/env python3
"""Real frozen-model saved-tensor storage diagnostic, not a training run.

Runs the saved probe's query/positive/negative batch with resident tensors,
CPU-saved tensors, and resident tensors again. No optimizer or listwise branch
is exercised. The production trainer, model source, and harness stay unchanged.
"""
from __future__ import annotations
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import PROJECT_ROOT, RUNTIME_ROOT, require_execution_opt_in

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
STRICT = PROJECT_ROOT
SOURCE = RUNTIME_ROOT
sys.path.insert(0, str(SOURCE))


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def tensor_bytes(tensor):
    return tensor.detach().cpu().contiguous().reshape(-1).view(__import__("torch").uint8).numpy().tobytes()


def tensor_sha(tensor):
    return hashlib.sha256(tensor_bytes(tensor)).hexdigest()


def named_sha(items):
    digest = hashlib.sha256()
    for name, value in sorted(items):
        digest.update((name + str(tuple(value.shape)) + str(value.dtype)).encode())
        digest.update(tensor_bytes(value))
    return digest.hexdigest()


def capture_rng(torch):
    return {"cpu": torch.get_rng_state().clone(),
            "cuda": [state.clone() for state in torch.cuda.get_rng_state_all()]}


def rng_summary(state):
    return {"cpu_sha256": tensor_sha(state["cpu"]),
            "cuda_sha256": [tensor_sha(item) for item in state["cuda"]]}


def compare_tensor(left, right):
    import torch
    metadata_equal = left.shape == right.shape and left.dtype == right.dtype
    if not metadata_equal:
        return {"metadata_equal": False, "exact_equal": False,
                "left_shape": list(left.shape), "right_shape": list(right.shape),
                "left_dtype": str(left.dtype), "right_dtype": str(right.dtype)}
    finite = bool(torch.isfinite(left).all() and torch.isfinite(right).all())
    equal = torch.equal(left, right)
    result = {"metadata_equal": True, "dtype": str(left.dtype), "shape": list(left.shape),
              "elements": left.numel(), "both_finite": finite, "exact_equal": equal,
              "unequal_elements": int(torch.count_nonzero(left != right))}
    if finite and left.numel():
        a, b = left.double(), right.double()
        delta = (a - b).abs()
        denominator = torch.maximum(a.abs(), b.abs()).clamp_min(1e-12)
        result.update(max_abs=float(delta.max()), max_relative=float((delta / denominator).max()),
                      allclose_rtol1e_5_atol1e_7=bool(torch.allclose(a, b, rtol=1e-5, atol=1e-7)))
    else:
        result.update(max_abs=None, max_relative=None, allclose_rtol1e_5_atol1e_7=False)
    return result


def compare_passes(left, right):
    import torch
    names = sorted(set(left["gradients"]) | set(right["gradients"]))
    gradients = {}
    for name in names:
        a, b = left["gradients"].get(name), right["gradients"].get(name)
        if a is None or b is None:
            gradients[name] = {"left_is_none": a is None, "right_is_none": b is None,
                               "exact_equal": a is None and b is None}
        else:
            gradients[name] = compare_tensor(a, b)
    embeddings = {key: compare_tensor(left["embeddings"][key], right["embeddings"][key])
                  for key in ("query", "positive", "negative")}
    losses = {key: compare_tensor(left[key], right[key])
              for key in ("contrastive_loss", "scaled_loss")}
    rng_equal = (torch.equal(left["rng_end"]["cpu"], right["rng_end"]["cpu"])
                 and len(left["rng_end"]["cuda"]) == len(right["rng_end"]["cuda"])
                 and all(torch.equal(a, b) for a, b in zip(left["rng_end"]["cuda"], right["rng_end"]["cuda"])))
    return {"all_embeddings_exact": all(item["exact_equal"] for item in embeddings.values()),
            "all_losses_exact": all(item["exact_equal"] for item in losses.values()),
            "all_gradients_exact": all(item["exact_equal"] for item in gradients.values()),
            "gradient_name_sets_equal": set(left["gradients"]) == set(right["gradients"]),
            "gradient_tensor_count": len(names),
            "mismatched_gradient_names": [name for name, item in gradients.items() if not item["exact_equal"]],
            "end_rng_exact": rng_equal, "embeddings": embeddings, "losses": losses,
            "gradients": gradients}


def main():
    require_execution_opt_in()
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", type=Path, default=ROOT / "probes/preference_seed42_batch4")
    parser.add_argument("--examples", type=int, choices=(4, 8), default=8)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise RuntimeError("Refuse to overwrite diagnostic artifacts")
    report = {"status": "starting", "pid": os.getpid(), "passes": {}, "comparisons": {},
              "coverage": {"examples_per_role": args.examples, "total_encoded_examples": 3 * args.examples,
                           "roles": ["query", "positive", "negative"],
                           "original_temporal_length": 1024, "original_text_length": 256,
                           "autocast": "bfloat16", "pin_memory": False,
                           "listwise_branch_covered": False, "optimizer_step_covered": False,
                           "checkpoint_selection_covered": False,
                           "not_an_experimental_training_result": True,
                           "rng_start_note": "Shared diagnostic start state, not recovered failing-probe RNG bytes"},
              "script_sha256": file_sha(__file__), "probe_directory": str(args.probe),
              "probe_batch_sha256": file_sha(args.probe / "batches.jsonl"),
              "probe_execution_sha256": file_sha(args.probe / "execution.json")}
    start = time.monotonic()
    event_stream = (output / "events.jsonl").open("x", buffering=1)

    def event(kind, **fields):
        data = {"event": kind, "elapsed_seconds": time.monotonic() - start, **fields}
        event_stream.write(json.dumps(data, allow_nan=False) + "\n")
        print(json.dumps(data, allow_nan=False), flush=True)

    try:
        import torch
        import transformers
        import peft
        from selection_embed.training import trainer
        from selection_embed.data.dataset import load_benchmark_datasets

        if os.environ.get("CUDA_VISIBLE_DEVICES") != "7":
            raise RuntimeError("This diagnostic is authorized only on physical GPU7")
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Exactly one visible CUDA device is required")
        execution = json.loads((args.probe / "execution.json").read_text())
        config = trainer.TrainingConfig(**execution["effective_config"])
        if not (config.use_lora and config.use_bf16 and config.max_ts_length == 1024
                and config.max_text_length == 256 and config.grad_accum_steps == 2):
            raise RuntimeError("Unexpected frozen probe configuration")
        batch_line = (args.probe / "batches.jsonl").read_text().splitlines()[0]
        stored_batch = json.loads(batch_line)
        ids = {role: stored_batch[role][:args.examples] for role in ("query", "positive", "negative")}
        if any(len(value) != args.examples for value in ids.values()):
            raise RuntimeError("Probe batch has too few examples")
        dataset_path = Path(config.data_dir) / config.datasets_file
        dataset_map = {item.dataset_id: item for item in load_benchmark_datasets(dataset_path)}
        batches = {role: [dataset_map[item] for item in group] for role, group in ids.items()}
        report.update(status="running", batch_ids=ids, effective_config=asdict(config),
                      dataset_sha256=file_sha(dataset_path),
                      frozen_source_hashes={str(path.relative_to(SOURCE)): file_sha(path)
                                            for path in sorted((SOURCE / "selection_embed").rglob("*.py"))},
                      environment={"python": platform.python_version(), "torch": torch.__version__,
                                   "transformers": transformers.__version__, "peft": peft.__version__,
                                   "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                                   "gpu_name": torch.cuda.get_device_name(0),
                                   "torch_threads": torch.get_num_threads(),
                                   "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                                   "cudnn_benchmark": torch.backends.cudnn.benchmark,
                                   "cudnn_deterministic": torch.backends.cudnn.deterministic,
                                   "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32})
        base_weight = Path(config.text_model) / "model.safetensors-00001-of-00001.safetensors"
        report["base_weight_sha256"] = file_sha(base_weight)
        save_json(output / "report.json", report)
        trainer.set_seed(config.seed)
        model = trainer.create_model(config)
        initial_trainable = {name: value.detach().cpu().clone()
                             for name, value in model.named_parameters() if value.requires_grad}
        initial_hash = named_sha(initial_trainable.items())
        report["initial_trainable_sha256"] = initial_hash
        report["initial_matches_saved_probe"] = initial_hash == execution["observer"]["initial_trainable_sha256"]
        if not report["initial_matches_saved_probe"]:
            raise RuntimeError("Initial trainable parameters differ from saved real probe")
        model.to("cuda")
        model.train()
        initial_buffers = {name: value.detach().cpu().clone() for name, value in model.named_buffers()}
        start_rng = capture_rng(torch)
        report["start_rng"] = rng_summary(start_rng)
        report["trainable_parameter_count"] = sum(item.numel() for item in initial_trainable.values())
        report["trainable_tensor_count"] = len(initial_trainable)
        torch.save({"rng_start": start_rng, "batch_ids": ids}, output / "diagnostic_inputs.pt")
        save_json(output / "report.json", report)
        event("model_ready", trainable_parameter_count=report["trainable_parameter_count"],
              initial_matches_saved_probe=True)

        def run_pass(label, offload):
            model.zero_grad(set_to_none=True)
            with torch.no_grad():
                for name, value in model.named_parameters():
                    if value.requires_grad:
                        value.copy_(initial_trainable[name])
                for name, value in model.named_buffers():
                    if name not in initial_buffers:
                        raise RuntimeError(f"Model created a new buffer: {name}")
                    value.copy_(initial_buffers[name])
            model.train()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            torch.set_rng_state(start_rng["cpu"])
            torch.cuda.set_rng_state_all(start_rng["cuda"])
            if named_sha((name, value) for name, value in model.named_parameters() if value.requires_grad) != initial_hash:
                raise RuntimeError("Per-pass model reset mismatch")
            torch.cuda.reset_peak_memory_stats()
            free_start, total = torch.cuda.mem_get_info()
            event("pass_started", label=label, offload=offload, device_free_bytes=free_start)
            pass_start = time.monotonic()
            context = torch.autograd.graph.save_on_cpu(pin_memory=False) if offload else nullcontext()
            with context:
                with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                    embeddings = {role: trainer.encode_batch(model, batches[role], config, torch.device("cuda"))
                                  for role in ("query", "positive", "negative")}
                    loss = trainer.contrastive_triplet_loss(
                        embeddings["query"], embeddings["positive"], embeddings["negative"],
                        temperature=config.contrastive_temperature)
                    scaled = loss / config.grad_accum_steps
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(f"Nonfinite loss in {label}")
                scaled.backward()
            torch.cuda.synchronize()
            rng_end = capture_rng(torch)
            gradients = {name: None if value.grad is None else value.grad.detach().cpu().clone()
                         for name, value in model.named_parameters() if value.requires_grad}
            nonfinite = [name for name, grad in gradients.items() if grad is not None and not bool(torch.isfinite(grad).all())]
            if nonfinite:
                raise FloatingPointError(f"Nonfinite gradients in {label}: {nonfinite}")
            if named_sha((name, value) for name, value in model.named_parameters() if value.requires_grad) != initial_hash:
                raise RuntimeError("Parameters changed without an optimizer step")
            result = {"label": label, "embeddings": {key: value.detach().cpu().clone() for key, value in embeddings.items()},
                      "contrastive_loss": loss.detach().cpu().clone(), "scaled_loss": scaled.detach().cpu().clone(),
                      "gradients": gradients, "rng_end": rng_end}
            metrics = {"offload_saved_tensors": offload, "pin_memory": False,
                       "seconds": time.monotonic() - pass_start,
                       "contrastive_loss": float(loss), "scaled_loss": float(scaled),
                       "all_gradients_finite": True,
                       "none_gradient_names": [name for name, value in gradients.items() if value is None],
                       "non_none_gradient_tensors": sum(value is not None for value in gradients.values()),
                       "gradient_elements": sum(value.numel() for value in gradients.values() if value is not None),
                       "gradient_sha256": named_sha((name, value) for name, value in gradients.items() if value is not None),
                       "embedding_sha256": {key: tensor_sha(value) for key, value in result["embeddings"].items()},
                       "end_rng": rng_summary(rng_end),
                       "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                       "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                       "device_total_bytes": total,
                       "host_process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
            torch.save(result, output / f"{label}.pt")
            metrics["snapshot_sha256"] = file_sha(output / f"{label}.pt")
            report["passes"][label] = metrics
            save_json(output / "report.json", report)
            event("pass_completed", label=label, **metrics)
            return result

        resident = run_pass("resident_first", False)
        offload = run_pass("cpu_saved_tensors", True)
        repeat = run_pass("resident_repeat", False)
        for label, left, right in (("resident_vs_offload", resident, offload),
                                   ("resident_vs_resident_repeat", resident, repeat),
                                   ("offload_vs_resident_repeat", offload, repeat)):
            report["comparisons"][label] = compare_passes(left, right)
        exact = all(item["all_embeddings_exact"] and item["all_losses_exact"]
                    and item["all_gradients_exact"] and item["end_rng_exact"]
                    and item["gradient_name_sets_equal"] for item in report["comparisons"].values())
        report["status"] = "exact_match" if exact else "non_exact_results"
        report["elapsed_seconds"] = time.monotonic() - start
        save_json(output / "report.json", report)
        event("diagnostic_completed", status=report["status"], output=str(output))
    except BaseException as exc:
        report.update(status="failed", exception=repr(exc), traceback=traceback.format_exc(),
                      elapsed_seconds=time.monotonic() - start)
        save_json(output / "report.json", report)
        event("diagnostic_failed", exception=repr(exc))
        raise
    finally:
        event_stream.close()


if __name__ == "__main__":
    main()
