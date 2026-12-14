#!/usr/bin/env python3
"""Run archived MARS with explicit historical FA2 and transparent observers.

This launcher uses the installed src runtime, not the archived source snapshot.
Externally supplied audit configurations are required and are checked, but this
is not restored historical evidence or a claim of bitwise equivalence. Output
observers never replace model, retrieval, prompt, parser, or final-merge logic.
"""
from __future__ import annotations
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import PROJECT_ROOT, RUNTIME_ROOT, read_audit, require_execution_opt_in, runtime_file
import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(str(PROJECT_ROOT))
SOURCE = RUNTIME_ROOT
sys.path.insert(0, str(SOURCE))
from launch_support import ATTENTION_CONFIG, make_llm_factory, observe_result_builder, sha256


def parse_with(module, arguments):
    previous = sys.argv
    try:
        sys.argv = ['archived_mars', *arguments]
        return module.parse_args()
    finally:
        sys.argv = previous


def main():
    require_execution_opt_in()
    import agentic_model_selection.evaluate_dual_encoder_actor_critic as entry
    actual = parse_with(entry, sys.argv[1:])
    plan = read_audit(ROOT / 'audit/mapped_cli_NOT_EXECUTED.json')
    expected = parse_with(entry, plan['argv_without_python_executable'][2:])
    allowed = {'output_dir', 'start', 'limit', 'progress_every'}
    changes = {key: {'expected': str(value), 'actual': str(vars(actual).get(key))}
               for key, value in vars(expected).items()
               if key not in allowed and vars(actual).get(key) != value}
    if changes:
        raise ValueError(f'Unregistered historical setting changes: {changes}')
    assert actual.start % 8 == 0 and not actual.shuffle
    output = Path(actual.output_dir).resolve()
    assert output.is_relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=True)
    marker = output / 'launch_manifest.json'
    if marker.exists():
        raise FileExistsError('Use a new attempt directory; never overwrite an earlier run')
    for item in read_audit(ROOT / 'audit/runtime_file_hashes.json'):
        assert sha256(runtime_file(item['path'])) == item['archive_blob_sha256'], item['path']
    assets = {}
    for item in read_audit(ROOT / 'audit/resource_path_mapping.json'):
        assert sha256(item['available_path']) == item['expected_sha256'], item['name']
        assets[item['name']] = item['expected_sha256']
    record = {
        'started_at': datetime.datetime.now().astimezone().isoformat(),
        'status': 'running', 'argv': sys.argv[1:], 'parsed_args': vars(actual),
        'historical_reference_commit': '6d42aa5626e924e618acf57922a4be862e2ebdb9',
        'audit_policy': 'Externally supplied hash/configuration checks; not proof of restored historical runtime', 'runtime_layout': 'installed src', 'archive_files_hash_checked': len(read_audit(ROOT / 'audit/runtime_file_hashes.json')), 'assets': assets,
        'explicit_native_vllm_attention_config': ATTENTION_CONFIG,
        'hardware_limitation': 'H20 GDN auto path retained; original GDN implementation and bitwise hardware equivalence not established',
        'observer_policy': 'Return original objects unchanged; sidecar data are not resume checkpoints; not a latency comparison',
        'environment': {key: os.environ.get(key) for key in ['CUDA_VISIBLE_DEVICES', 'CUDA_HOME', 'LD_LIBRARY_PATH', 'HF_HOME', 'HOME', 'FLASHINFER_WORKSPACE_BASE', 'VLLM_CACHE_ROOT']},
        'packages': {name: importlib.metadata.version(name) for name in ['torch', 'vllm', 'transformers', 'numpy', 'peft', 'json-repair', 'flashinfer-python']},
        'launcher_sha256': sha256(__file__), 'launch_support_sha256': sha256(Path(__file__).with_name('launch_support.py')),
        'case_observer_sha256': sha256(Path(__file__).with_name('case_observer.py')),
    }
    def save():
        marker.write_text(json.dumps(record, indent=2, default=str) + '\n')
    save()
    from agentic_model_selection.vllm_compat import apply_vllm_transformers_compat_patches
    apply_vllm_transformers_compat_patches()
    import vllm
    original_llm = vllm.LLM
    vllm.LLM = make_llm_factory(original_llm, output / 'engine_configs.jsonl')
    import agentic_model_selection.qwen_actor_critic_evaluation as loop
    original_builder = loop._build_actor_critic_eval_record
    loop._build_actor_critic_eval_record = observe_result_builder(original_builder, output / 'records.observed.jsonl', output / 'rounds.observed.jsonl')
    from case_observer import install
    handle = install(output / 'cases.observed.jsonl', metadata={
        'run_id': output.name,
        'policy': {key: getattr(actual, key) for key in ['eval_batch_size', 'actor_critic_max_rounds', 'critic_guided_retrieval', 'use_skill_reranker', 'skill_reranker_top_k', 'use_evolving_skillhub', 'use_contrastive_cases', 'qwen_max_new_tokens', 'critic_max_new_tokens']},
        **{f'{name}_sha256': assets[name] for name in ['benchmark', 'memory', 'checkpoint', 'skillhub']}})
    try:
        entry.main()
        final = [json.loads(line) for line in (output / 'records.jsonl').read_text().splitlines()]
        observed = [json.loads(line) for line in (output / 'records.observed.jsonl').read_text().splitlines()]
        assert final == observed, 'Observer sidecar differs from original writer output'
        assert len(final) == actual.limit
        record['status'] = 'completed'
        record['records'] = len(final)
        record['final_records_sha256'] = sha256(output / 'records.jsonl')
    except BaseException as exc:
        record['status'] = 'failed'
        record['error'] = f'{type(exc).__name__}: {exc}'
        record['traceback'] = traceback.format_exc()
        raise
    finally:
        handle.close()
        loop._build_actor_critic_eval_record = original_builder
        vllm.LLM = original_llm
        record['finished_at'] = datetime.datetime.now().astimezone().isoformat()
        record['observer_errors'] = handle.errors
        save()


if __name__ == '__main__':
    main()
