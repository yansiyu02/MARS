"""Observe the original training loop without changing sampling or gradients."""
from __future__ import annotations
import functools
import hashlib
import json
import math
import os
import resource
from pathlib import Path
import time


class ProfileComplete(Exception):
    pass


def hash_parameters(model):
    h = hashlib.sha256()
    count = 0
    for name, value in sorted(model.named_parameters()):
        if value.requires_grad:
            h.update((name + str(tuple(value.shape)) + str(value.dtype)).encode())
            array = value.detach().cpu().contiguous().numpy()
            if not __import__('numpy').isfinite(array).all():
                raise FloatingPointError(f'Nonfinite trainable parameter: {name}')
            h.update(array.tobytes())
            count += value.numel()
    return h.hexdigest(), count


class TrainingObserver:
    def __init__(self, output, expected, profile_batches=0):
        self.output = Path(output)
        self.expected = expected
        self.profile_batches = profile_batches
        self.start = time.monotonic()
        self.batch_steps = 0
        self.optimizer_updates = 0
        self.epochs_started = 0
        self.current_batch = None
        self.model = None
        self.initial_hash = None
        self.last_components = {}
        self.epoch_hashes = []
        self.validation_seconds = 0.0
        self.periodic_validation_steps = []
        self.last_gradient_norm = None
        self.lr_hash = hashlib.sha256()
        self.restore_callbacks = []
        self.events = (self.output / 'events.jsonl').open('x', buffering=1)
        self.batches = (self.output / 'batches.jsonl').open('x', buffering=1)
        self.updates = (self.output / 'optimizer_steps.jsonl').open('x', buffering=1)

    def event(self, kind, **fields):
        self.events.write(json.dumps({'event': kind, 'elapsed_seconds': time.monotonic() - self.start, **fields}) + '\n')
        self.events.flush()

    def install(self, trainer):
        import torch
        observer = self
        original_model = trainer.create_model
        @functools.wraps(original_model)
        def create(config):
            model = original_model(config)
            observer.model = model
            signature, count = hash_parameters(model)
            assert count == 14783989, count
            observer.initial_hash = signature
            observer.event('model_initialized', trainable_parameters=count, trainable_sha256=signature,
                           cpu_rng_sha256=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest())
            return model
        trainer.create_model = create
        self.restore_callbacks.append(lambda: setattr(trainer, 'create_model', original_model))

        native_loader = trainer.DataLoader
        class ObservedLoader(native_loader):
            def __iter__(self):
                # Construct the native iterator immediately, preserving base-seed
                # RNG consumption at iter(loader), including the secondary loader.
                native = super().__iter__()
                if not isinstance(self.dataset, trainer.SelectionTripletDataset):
                    return native
                observer.epochs_started += 1
                epoch = observer.epochs_started
                hasher = hashlib.sha256()
                observer.event('epoch_started', epoch=epoch, loader_batches=len(self),
                               filtered_triplets=len(self.dataset),
                               cpu_rng_sha256=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest())
                assert len(self) == observer.expected['loader_batches_per_epoch']
                assert len(self.dataset) == observer.expected['filtered_triplets']
                class ObservedIterator:
                    def __init__(self):
                        self.index = 0
                    def __iter__(self):
                        return self
                    def __next__(self):
                        try:
                            batch = next(native)
                        except StopIteration:
                            observer.epoch_hashes.append({'epoch': epoch, 'batches': self.index, 'query_order_sha256': hasher.hexdigest()})
                            observer.event('epoch_iterator_completed', **observer.epoch_hashes[-1])
                            raise
                        ids = {key: [d.dataset_id for d in batch[key]] for key in ['query', 'positive', 'negative']}
                        hasher.update(json.dumps(ids['query'], separators=(',', ':')).encode() + b'\n')
                        row = {'epoch': epoch, 'batch_index': self.index, **ids,
                               'query_duplicates': len(ids['query']) - len(set(ids['query'])),
                               'candidate_duplicates': len(ids['positive'] + ids['negative']) - len(set(ids['positive'] + ids['negative']))}
                        observer.batches.write(json.dumps(row) + '\n')
                        observer.batches.flush()
                        observer.current_batch = row
                        self.index += 1
                        return batch
                return ObservedIterator()
        trainer.DataLoader = ObservedLoader
        self.restore_callbacks.append(lambda: setattr(trainer, 'DataLoader', native_loader))

        for loss_name in ['contrastive_triplet_loss', 'listwise_regret_loss']:
            native_loss = getattr(trainer, loss_name)
            def observed_loss(*a, _native=native_loss, _name=loss_name, **kw):
                value = _native(*a, **kw)
                scalar = float(value.detach().item())
                if not math.isfinite(scalar):
                    raise FloatingPointError(f'Nonfinite {_name}')
                observer.last_components[_name] = scalar
                return value
            setattr(trainer, loss_name, observed_loss)
            self.restore_callbacks.append(lambda name=loss_name, native=native_loss: setattr(trainer, name, native))

        native_clip = torch.nn.utils.clip_grad_norm_
        def observed_clip(*a, **kw):
            norm = native_clip(*a, **kw)
            observer.last_gradient_norm = float(norm.detach().item())
            if not math.isfinite(observer.last_gradient_norm):
                raise FloatingPointError('Nonfinite gradient norm from the original clipping call')
            return norm
        torch.nn.utils.clip_grad_norm_ = observed_clip
        self.restore_callbacks.append(lambda: setattr(torch.nn.utils, 'clip_grad_norm_', native_clip))

        native_scheduler = trainer.get_cosine_schedule_with_warmup
        @functools.wraps(native_scheduler)
        def schedule(optimizer, **kwargs):
            assert kwargs['num_training_steps'] == observer.expected['scheduler_num_training_steps']
            scheduler = native_scheduler(optimizer, **kwargs)
            observer.event('scheduler_created', **kwargs)
            def after_step(opt, args, kw):
                observer.optimizer_updates += 1
                lrs = [group['lr'] for group in opt.param_groups]
                observer.lr_hash.update(json.dumps(lrs, separators=(',', ':')).encode() + b'\n')
                row = {'optimizer_update': observer.optimizer_updates, 'lrs_used': lrs,
                       'original_unclipped_gradient_norm': observer.last_gradient_norm,
                       'batch': None if observer.current_batch is None else {k: observer.current_batch[k] for k in ['epoch', 'batch_index']}}
                observer.updates.write(json.dumps(row) + '\n')
                observer.updates.flush()
            hook = optimizer.register_step_post_hook(after_step)
            observer.restore_callbacks.append(hook.remove)
            return scheduler
        trainer.get_cosine_schedule_with_warmup = schedule
        self.restore_callbacks.append(lambda: setattr(trainer, 'get_cosine_schedule_with_warmup', native_scheduler))

        native_tqdm = trainer.tqdm
        def progress(*args, **kwargs):
            bar = native_tqdm(*args, **kwargs)
            original_setter = bar.set_postfix
            def set_postfix(*a, **kw):
                result = original_setter(*a, **kw)
                values = a[0] if a and isinstance(a[0], dict) else kw
                if 'loss' in values:
                    loss = float(values['loss'])
                    if not math.isfinite(loss):
                        raise FloatingPointError('Nonfinite training loss; no silent recovery')
                    observer.batch_steps += 1
                    if observer.batch_steps <= 10 or observer.batch_steps % 20 == 0:
                        observer.event('batch_completed', global_batch_step=observer.batch_steps,
                                       optimizer_updates=observer.optimizer_updates, display_scaled_loss=loss,
                                       unrounded_components=dict(observer.last_components),
                                       original_unclipped_gradient_norm=observer.last_gradient_norm,
                                       cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                       cpu_rng_sha256=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
                                       cuda_rng_sha256=hashlib.sha256(torch.cuda.get_rng_state().cpu().numpy().tobytes()).hexdigest())
                        observer.write_progress()
                    if observer.profile_batches and observer.batch_steps >= observer.profile_batches:
                        raise ProfileComplete('Finite smoke completed; not an experimental training result')
                return result
            bar.set_postfix = set_postfix
            return bar
        trainer.tqdm = progress
        self.restore_callbacks.append(lambda: setattr(trainer, 'tqdm', native_tqdm))

        original_validation = trainer.run_validation
        @functools.wraps(original_validation)
        def validate(model, datasets, config, device, *, prefix='val'):
            ids = [d.dataset_id for d in datasets]
            t = time.monotonic()
            observer.event('validation_started', prefix=prefix, global_batch_step=observer.batch_steps,
                           dataset_ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(), count=len(ids))
            metrics = original_validation(model, datasets, config, device, prefix=prefix)
            if not all(math.isfinite(float(value)) for value in metrics.values()):
                raise FloatingPointError('Nonfinite validation metric')
            if prefix.startswith('step-'):
                observer.periodic_validation_steps.append(observer.batch_steps)
            seconds = time.monotonic() - t
            observer.validation_seconds += seconds
            observer.event('validation_completed', prefix=prefix, global_batch_step=observer.batch_steps,
                           seconds=seconds, metrics=metrics)
            observer.write_progress()
            return metrics
        trainer.run_validation = validate
        self.restore_callbacks.append(lambda: setattr(trainer, 'run_validation', original_validation))

    def summary(self):
        return {'global_batch_steps': self.batch_steps, 'optimizer_updates': self.optimizer_updates,
                'epochs_started': self.epochs_started, 'initial_trainable_sha256': self.initial_hash,
                'lr_used_sequence_sha256': self.lr_hash.hexdigest(), 'epochs': self.epoch_hashes,
                'periodic_validation_steps': self.periodic_validation_steps,
                'process_peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                'validation_seconds': self.validation_seconds, 'elapsed_seconds': time.monotonic() - self.start}

    def write_progress(self):
        path = self.output / 'progress.json'
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.summary(), indent=2) + '\n')
        tmp.replace(path)

    def close(self):
        self.write_progress()
        for callback in reversed(self.restore_callbacks):
            callback()
        for stream in [self.events, self.batches, self.updates]:
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
