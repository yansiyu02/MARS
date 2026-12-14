#!/usr/bin/env python3
"""Run the frozen trainer with explicit storage adjustment and passive auditing."""
from __future__ import annotations
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import PROJECT_ROOT, RUNTIME_ROOT, read_audit, require_execution_opt_in, runtime_file
import argparse
from contextlib import nullcontext
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import traceback

ROOT = Path(__file__).resolve().parent
STRICT = PROJECT_ROOT
SOURCE = RUNTIME_ROOT
sys.path.insert(0, str(SOURCE))
from training_observer import TrainingObserver, ProfileComplete, hash_parameters


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, default=str) + '\n')
    temp.replace(path)


def check_assets(assets):
    checked = {}
    def visit(value):
        if isinstance(value, dict):
            if 'path' in value and 'sha256' in value:
                actual = digest(value['path'])
                assert actual == value['sha256'], value['path']
                checked[value['path']] = actual
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)
    visit(assets['encoder_base_model'])
    records = read_audit(STRICT / 'audit/runtime_file_hashes.json')
    for record in records:
        if record['path'].startswith('encoder_c553813/'):
            path = runtime_file(record['path'])
            actual = digest(path)
            assert actual == record['restored_sha256'], path
            checked[str(path)] = actual
    return checked


def main():
    require_execution_opt_in()
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-key', required=True)
    parser.add_argument('--probe-batches', type=int, default=0)
    parser.add_argument('--probe-output', type=Path)
    parser.add_argument('--save-tensors-on-cpu', action='store_true')
    args = parser.parse_args()
    assert (ROOT / 'PREPARED').is_file()
    manifest = json.loads((ROOT / 'preparation_manifest.json').read_text())
    entry = manifest['runs'][args.run_key]
    config_path = Path(entry['config_path'])
    assert digest(config_path) == entry['config_sha256']
    assert digest(entry['triplets_path']) == entry['triplets_sha256']
    raw = json.loads(config_path.read_text())
    assert (Path(raw['data_dir']) / raw['triplets_file']).resolve() == Path(entry['triplets_path']).resolve()
    assert Path(raw['output_dir']) == Path(entry['output_dir'])
    assert digest(Path(raw['data_dir']) / raw['datasets_file']) == manifest['original_dataset_sha256']
    assert digest(SOURCE / 'selection_embed/training/trainer.py') == manifest['source_trainer_sha256']
    assert digest(SOURCE / 'selection_embed/data/features.py') == manifest['source_features_sha256']
    if args.probe_batches:
        assert args.probe_batches > 0 and args.probe_output is not None
        output = args.probe_output.resolve()
        assert output.is_relative_to(ROOT / 'probes')
        raw['output_dir'] = str(output)
    else:
        assert args.probe_output is None
        output = Path(entry['output_dir'])
    output.mkdir(parents=True, exist_ok=True)
    assert not any(output.iterdir()), 'Refuse to overwrite or resume an existing run'
    metadata = {'run_key': args.run_key, 'status': 'preflight', 'pid': os.getpid(),
                'probe_batches': args.probe_batches, 'config_path': str(config_path),
                'config_sha256': digest(config_path), 'expected': entry['expected'],
                'execution_adjustment': {'saved_tensor_cpu_offload': args.save_tensors_on_cpu,
                                         'api': 'torch.autograd.graph.save_on_cpu', 'pin_memory': False,
                                         'no_recompute_no_graph_pruning_no_budget_change': True},
                'harness_sha256': digest(__file__), 'observer_sha256': digest(ROOT / 'training_observer.py')}
    write_json(output / 'execution.json', metadata)
    observer = None
    failure = None
    try:
        assets = read_audit(STRICT / 'audit/encoder_assets.json')
        metadata['checked_assets_and_source'] = check_assets(assets)
        local_model = assets['execution_allowlist']['encoder_base_model']
        metadata['path_mapping'] = {'text_model': {'historical': raw['text_model'], 'local': local_model}}
        raw['text_model'] = local_model
        import torch
        import transformers
        import peft
        from selection_embed.training import trainer
        assert torch.cuda.is_available(), 'No silent CPU training fallback'
        assert Path(trainer.__file__).resolve() == (SOURCE / 'selection_embed/training/trainer.py').resolve()
        config = trainer.TrainingConfig(**raw)
        metadata.update(status='running', effective_config=asdict(config), trainer_file=trainer.__file__,
                        environment={'python': platform.python_version(), 'torch': torch.__version__,
                                     'transformers': transformers.__version__, 'peft': peft.__version__,
                                     'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
                                     'torch_threads': torch.get_num_threads()})
        write_json(output / 'execution.json', metadata)
        observer = TrainingObserver(output, entry['expected'], args.probe_batches)
        observer.install(trainer)
        try:
            context = torch.autograd.graph.save_on_cpu(pin_memory=False) if args.save_tensors_on_cpu else nullcontext()
            with context:
                result = trainer.train(config)
        except ProfileComplete:
            assert args.probe_batches
            signature, _ = hash_parameters(observer.model)
            metadata.update(status='probe_completed', observer=observer.summary(),
                            probe_final_trainable_sha256=signature, final_trainable_parameters_finite=True)
        else:
            assert not args.probe_batches
            summary = observer.summary()
            expected = entry['expected']
            assert summary['global_batch_steps'] == expected['global_batch_steps_5epochs'], summary
            assert summary['optimizer_updates'] == expected['optimizer_updates_5epochs'], summary
            assert summary['epochs_started'] == 5 and len(summary['epochs']) == 5
            assert all(epoch['batches'] == expected['loader_batches_per_epoch'] for epoch in summary['epochs'])
            assert len(summary['periodic_validation_steps']) == expected['periodic_validation_count']
            assert summary['periodic_validation_steps'] == list(range(200, expected['global_batch_steps_5epochs'] + 1, 200))
            best = max(result.val_history, key=lambda row: row['ndcg_at_5'])
            assert result.best_step == best['step'] and result.best_val_ndcg_at_5 == best['ndcg_at_5']
            checkpoint = torch.load(output / 'checkpoint_best.pt', map_location='cpu', weights_only=False)
            assert checkpoint['step'] == best['step'] and checkpoint['best_metric'] == best['ndcg_at_5']
            signature, _ = hash_parameters(observer.model)
            metadata.update(status='completed', observer=summary, selected_trainable_sha256=signature,
                            final_trainable_parameters_finite=True,
                            checkpoint_best_sha256=digest(output / 'checkpoint_best.pt'), result=asdict(result))
    except BaseException as exc:
        failure = exc
        metadata.update(status='failed', exception=repr(exc), traceback=traceback.format_exc())
    finally:
        if observer is not None:
            metadata['observer'] = observer.summary()
            try:
                observer.close()
            except BaseException as exc:
                metadata['cleanup_error'] = traceback.format_exc()
                if failure is None:
                    failure = exc
                    metadata.update(status='failed', exception=repr(exc))
        write_json(output / 'execution.json', metadata)
    if failure is not None:
        raise failure
    print(json.dumps({'run_key': args.run_key, 'status': metadata['status'], 'observer': metadata.get('observer')}, indent=2))


if __name__ == '__main__':
    main()
