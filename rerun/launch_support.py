"""Transparent launch-time configuration and output observers; no model logic."""
from __future__ import annotations
import functools
import hashlib
import json
import os
from pathlib import Path

ATTENTION_CONFIG = {'backend': 'FLASH_ATTN', 'flash_attn_version': 2}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def append_json(path, item):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(item, ensure_ascii=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def make_llm_factory(original, log_path):
    @functools.wraps(original)
    def construct(*args, **kwargs):
        if 'attention_backend' in kwargs:
            raise ValueError('Use only the explicit historical attention_config')
        supplied = kwargs.get('attention_config')
        if supplied is not None and not isinstance(supplied, dict):
            raise ValueError('Unexpected attention_config type; refuse silent override')
        attention = dict(supplied or {})
        for key, value in ATTENTION_CONFIG.items():
            if key in attention and attention[key] != value:
                raise ValueError(f'Conflicting historical attention setting: {key}')
            attention[key] = value
        forwarded = dict(kwargs)
        forwarded['attention_config'] = attention
        instance = original(*args, **forwarded)
        config = instance.llm_engine.vllm_config.attention_config
        backend = getattr(config.backend, 'name', config.backend)
        assert backend == 'FLASH_ATTN' and config.flash_attn_version == 2
        append_json(log_path, {
            'model': kwargs.get('model', args[0] if args else None),
            'instance_class': f'{type(instance).__module__}.{type(instance).__qualname__}',
            'attention_config': {'backend': backend, 'flash_attn_version': config.flash_attn_version},
            'cuda_visible_devices_during_original_constructor': os.environ.get('CUDA_VISIBLE_DEVICES'),
            'source_logic_modified': False,
        })
        return instance
    return construct


def observe_result_builder(original, path, trace_path=None):
    @functools.wraps(original)
    def build(*args, **kwargs):
        result = original(*args, **kwargs)
        append_json(path, result)
        if trace_path is not None:
            append_json(trace_path, {
                'dataset_id': kwargs['query'].dataset_id,
                'query_index': kwargs['query_index'],
                'rounds': kwargs['rounds'],
                'actor_output': kwargs['actor_output'],
                'critic_output': kwargs['critic_output'],
            })
        return result
    return build
