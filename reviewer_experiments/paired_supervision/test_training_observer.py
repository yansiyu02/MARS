#!/usr/bin/env python3
"""CPU toy contract for observing the unchanged original trainer.train loop.

Data/model/validation/storage are mocked. AdamW, LR scheduler, data-loader global
RNG behavior, original training loop, loss/backward and gradient accumulation are
real. This is not a real-model or real-checkpoint-storage equivalence test.
"""
from __future__ import annotations
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import ENCODER_SOURCE, RUNTIME_ROOT
import contextlib
import copy
import hashlib
import io
import json
import math
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

HERE=Path(__file__).resolve().parent
SOURCE=ENCODER_SOURCE
sys.path.insert(0,str(RUNTIME_ROOT))
import selection_embed.training.trainer as trainer
import selection_embed.data.dataset as native_data
import training_observer as production_observer

TMP=HERE/'test_training_observer_tmp'
TMP.mkdir(exist_ok=True)
NATIVE_TRAIN=trainer.train
NATIVE_SCHEDULER=trainer.get_cosine_schedule_with_warmup
NATIVE_COLLATE=trainer.collate_triplet
NATIVE_CONTRASTIVE=trainer.contrastive_triplet_loss
NATIVE_LISTWISE=trainer.listwise_regret_loss
NATIVE_HASH=production_observer.hash_parameters


def digest_bytes(value):return hashlib.sha256(value).hexdigest()
def rng_hash():return digest_bytes(torch.get_rng_state().numpy().tobytes())
def tensor_dict(model):return {n:p.detach().clone() for n,p in model.named_parameters()}
def tensors_equal(a,b):return set(a)==set(b) and all(torch.equal(a[k],b[k]) for k in a)


class TinyText(nn.Module):
    def __init__(self):
        super().__init__();self.model=nn.Linear(2,4);self.tokenizer=object()


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.temporal_encoder=nn.Linear(2,4)
        self.text_encoder=TinyText()
        self.final_projection=nn.Linear(4,4)
        self.dropout=nn.Dropout(.2)
    def forward(self,time_series,input_ids,attention_mask,meta_features):
        hidden=self.temporal_encoder(time_series[:,0,:])+self.text_encoder.model(input_ids.float()/10.)
        return F.normalize(self.final_projection(self.dropout(hidden)),dim=-1)


class ToyBar:
    def __init__(self,iterable,**kwargs):self.iterable=iterable
    def __iter__(self):return iter(self.iterable)
    def set_postfix(self,*args,**kwargs):return None


def run_trial(output,observed):
    cases=[SimpleNamespace(dataset_id=f'case{i}',number=i) for i in range(10)]
    by_id={d.dataset_id:d for d in cases}
    trace=SimpleNamespace(model=None,optimizer=None,scheduler=None,primary_batches=[],primary_cpu_rng=[],
        updates=[],validations=[],saves=[],loaded=[],initial_hash=None,contrastive_coefficients=[],listwise_coefficients=[],
        observer_summary=None,observer_events=None,observer_batches=None,observer_updates=None,secondary_iterator_collates=0)
    saved_best={};recording_hooks=[]
    class ToyTriplets(Dataset):
        def __init__(self,datasets_path,triplets_path,max_samples=None,seed=42):
            self.triplets=[{'query_id':f'case{i%6}','positive_id':f'case{(i+1)%6}','negative_id':f'case{(i+3)%6}'} for i in range(24)]
            random.Random(seed).shuffle(self.triplets)
        def __len__(self):return len(self.triplets)
        def __getitem__(self,index):
            row=self.triplets[index]
            return {'query':by_id[row['query_id']],'positive':by_id[row['positive_id']],
                    'negative':by_id[row['negative_id']],'positive_similarity':.8,'negative_similarity':.1}
    class ToyListwise(Dataset):
        def __init__(self,datasets_path,entries):self.entries=list(entries)
        def __len__(self):return len(self.entries)
        def __getitem__(self,index):
            row=self.entries[index]
            return {'query':by_id[row['query_id']], 'candidates':[by_id[x] for x in row['candidate_ids']],
                    'regrets':row['regrets'],'selection_similarities':[1-x for x in row['regrets']]}
    def lists(datasets,*,list_size,n_lists_per_query,seed):
        # Six training cases, two secondary-loader batches: primary has three
        # batches, forcing secondary StopIteration/recreation every epoch.
        n=16 if len(datasets)==6 else 8
        return [{'query_id':datasets[i%len(datasets)].dataset_id,
                 'candidate_ids':[datasets[(i+j)%len(datasets)].dataset_id for j in range(list_size)],
                 'regrets':[j/list_size for j in range(list_size)]} for i in range(n)]
    def create_model(config):
        model=TinyModel();trace.model=model;trace.initial_hash=NATIVE_HASH(model)[0]
        trace.initial_cpu_rng=rng_hash()
        return model
    def temporal(datasets,*,max_length,device):
        return torch.tensor([[[d.number/10.,(d.number+1)/10.]] for d in datasets],device=device)
    def text(datasets,tokenizer,*,max_length,device):
        ids=torch.tensor([[d.number+1,d.number+2] for d in datasets],device=device)
        return {'input_ids':ids,'attention_mask':torch.ones_like(ids)}
    def statistics(datasets,*,device):return torch.zeros(len(datasets),18,device=device)
    def collate(batch):
        value=NATIVE_COLLATE(batch)
        trace.primary_batches.append({name:[d.dataset_id for d in value[name]] for name in ['query','positive','negative']})
        trace.primary_cpu_rng.append(rng_hash())
        return value
    def loss_trace(native,coefficients):
        def compute(*args,**kwargs):
            value=native(*args,**kwargs)
            value.register_hook(lambda gradient:coefficients.append(float(gradient.detach())))
            return value
        return compute
    def schedule(optimizer,**kwargs):
        trace.optimizer=optimizer;trace.scheduler_kwargs=dict(kwargs)
        scheduler=NATIVE_SCHEDULER(optimizer,**kwargs);trace.scheduler=scheduler
        def after_step(opt,args,kw):
            trace.updates.append({'global_batch':len(trace.primary_batches),'lrs': [g['lr'] for g in opt.param_groups],
                'parameters':tensor_dict(trace.model),'cpu_rng':rng_hash(),
                'adam_steps':[int(s['step']) for s in opt.state.values() if 'step' in s]})
        recording_hooks.append(optimizer.register_step_post_hook(after_step))
        return scheduler
    values={2:.2,4:.2,6:.3,8:.3,10:.25,12:.4,14:.4}
    def validation(model,datasets,config,device,*,prefix='val'):
        model.eval()
        trace.validations.append({'prefix':prefix,'global_batch':len(trace.primary_batches),
            'pending_nonzero_gradients':any(p.grad is not None and bool(torch.count_nonzero(p.grad)) for p in model.parameters()),
            'cpu_rng':rng_hash(),'parameters':tensor_dict(model)})
        # Real tiny evaluation, no dropout and no RNG draw.
        with torch.no_grad():
            _=model(temporal(datasets,max_length=2,device=device),text(datasets,None,max_length=2,device=device)['input_ids'],
                    None,statistics(datasets,device=device))
        metric=values[int(prefix.split('-')[1])] if prefix.startswith('step-') else .9
        return {'ndcg_at_5':metric,'ndcg_at_20':metric,'recall_at_5':metric,'top_5_avg_regret_mean':1-metric}
    def save_checkpoint(model,optimizer,scheduler,epoch,step,best_metric,output_dir,*,is_best=False):
        trace.saves.append({'epoch':epoch,'step':step,'best_metric':best_metric,'is_best':is_best})
        path=Path(output_dir);path.mkdir(exist_ok=True)
        (path/'checkpoint_latest.pt').write_text('TOY in-memory checkpoint marker; not a real model artifact\n')
        if is_best:
            saved_best.clear();saved_best.update(tensor_dict(model))
            (path/'checkpoint_best.pt').write_text('TOY in-memory checkpoint marker; not a real model artifact\n')
    def load_checkpoint(model,path,*,device):
        trace.loaded.append(str(path));model.load_state_dict(saved_best,strict=True)
        return {'epoch':4,'step':12,'best_metric':.4}
    def fake_count(model):
        value,_=NATIVE_HASH(model)
        return value,14783989
    config=trainer.TrainingConfig(data_dir=str(output/'mock_data'),output_dir=str(output/'training'),
        model_type='dual',loss_type='multi_task',listwise_lambda=0.,batch_size=8,grad_accum_steps=2,
        num_epochs=5,eval_every_n_steps=2,seed=42,use_bf16=False,encode_micro_batch=8,
        list_size=8,n_lists_per_query=3,llm_lr=3e-4,encoder_lr=1e-4,warmup_steps=100,grad_clip=1.)
    observer=None
    observer_dir=output/'observed';observer_dir.mkdir()
    patches={
        'load_benchmark_datasets':lambda path:cases,
        'split_datasets':lambda datasets,**kwargs:(cases[:6],cases[6:8],cases[8:]),
        'SelectionTripletDataset':ToyTriplets,'SelectionListwiseDataset':ToyListwise,
        'build_listwise_data':lists,'create_model':create_model,'prepare_temporal_batch':temporal,
        'prepare_text_batch':text,'collate_triplet':collate,'get_cosine_schedule_with_warmup':schedule,
        'contrastive_triplet_loss':loss_trace(NATIVE_CONTRASTIVE,trace.contrastive_coefficients),
        'listwise_regret_loss':loss_trace(NATIVE_LISTWISE,trace.listwise_coefficients),
        'run_validation':validation,'save_checkpoint':save_checkpoint,'load_checkpoint':load_checkpoint,'tqdm':ToyBar}
    with contextlib.ExitStack() as stack:
        for name,value in patches.items():stack.enter_context(mock.patch.object(trainer,name,value))
        stack.enter_context(mock.patch.object(native_data,'prepare_stat_features_batch',statistics))
        stack.enter_context(mock.patch.object(torch.cuda,'is_available',return_value=False))
        stack.enter_context(mock.patch.object(torch.cuda,'manual_seed_all',return_value=None))
        stack.enter_context(mock.patch.object(torch.cuda,'max_memory_allocated',return_value=0))
        stack.enter_context(mock.patch.object(torch.cuda,'get_rng_state',side_effect=lambda:torch.tensor([1,2,3],dtype=torch.uint8)))
        # Production hard-count enforcement remains untouched outside this test.
        stack.enter_context(mock.patch.object(production_observer,'hash_parameters',side_effect=fake_count))
        try:
            if observed:
                observer=production_observer.TrainingObserver(observer_dir,{'loader_batches_per_epoch':3,
                    'filtered_triplets':24,'scheduler_num_training_steps':15})
                observer.install(trainer)
            assert trainer.train is NATIVE_TRAIN
            with contextlib.redirect_stdout(io.StringIO()):trace.result=trainer.train(config)
            trace.final_parameters=tensor_dict(trace.model)
            trace.final_cpu_rng=rng_hash()
            trace.final_optimizer_state=copy.deepcopy(trace.optimizer.state_dict())
            trace.final_scheduler_state=copy.deepcopy(trace.scheduler.state_dict())
            trace.written_results=json.loads((output/'training/results.json').read_text())
        finally:
            if observer is not None:
                observer.close();trace.observer_summary=observer.summary()
            for hook in recording_hooks:hook.remove()
    if observed:
        trace.observer_events=[json.loads(line) for line in (observer_dir/'events.jsonl').open()]
        trace.observer_batches=[json.loads(line) for line in (observer_dir/'batches.jsonl').open()]
        trace.observer_updates=[json.loads(line) for line in (observer_dir/'optimizer_steps.jsonl').open()]
    return trace


class OriginalLoopObserverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads=torch.get_num_threads();torch.set_num_threads(1)
        cls.temporary=tempfile.TemporaryDirectory(dir=TMP)
        cls.root=Path(cls.temporary.name)
        cls.observer_source_before=hashlib.sha256((HERE/'training_observer.py').read_bytes()).hexdigest()
        cls.native_loader=trainer.DataLoader;cls.native_create=trainer.create_model
        cls.native_clip=torch.nn.utils.clip_grad_norm_
        for label in ['baseline','observed']:(cls.root/label).mkdir()
        cls.baseline=run_trial(cls.root/'baseline',False)
        cls.observed=run_trial(cls.root/'observed',True)
    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup();torch.set_num_threads(cls.old_threads)
    def test_all_primary_query_orders_and_cpu_rng_match(self):
        a,b=self.baseline,self.observed
        self.assertEqual(len(a.primary_batches),15);self.assertEqual(a.primary_batches,b.primary_batches)
        self.assertEqual(a.primary_cpu_rng,b.primary_cpu_rng)
        self.assertEqual(a.initial_cpu_rng,b.initial_cpu_rng);self.assertEqual(a.final_cpu_rng,b.final_cpu_rng)
        self.assertEqual(a.initial_hash,b.initial_hash)
        self.assertEqual([row['query'] for row in b.observer_batches],[row['query'] for row in a.primary_batches])
    def test_all_optimizer_updates_lrs_parameters_match(self):
        a,b=self.baseline,self.observed
        self.assertEqual([u['global_batch'] for u in a.updates],[2,3,5,6,8,9,11,12,14,15])
        self.assertEqual(len(a.updates),10);self.assertEqual(len(b.updates),10)
        for i,(x,y) in enumerate(zip(a.updates,b.updates)):
            self.assertEqual(x['global_batch'],y['global_batch']);self.assertEqual(x['lrs'],y['lrs'])
            self.assertEqual(x['cpu_rng'],y['cpu_rng']);self.assertTrue(tensors_equal(x['parameters'],y['parameters']))
            self.assertTrue(all(step==i+1 for step in x['adam_steps']))
            for used,base in zip(x['lrs'],[3e-4,1e-4,1e-4]):self.assertAlmostEqual(used,base*i/100,places=15)
        self.assertTrue(tensors_equal(a.final_parameters,b.final_parameters))
        self.assertEqual(a.final_optimizer_state['param_groups'],b.final_optimizer_state['param_groups'])
        self.assertEqual(set(a.final_optimizer_state['state']),set(b.final_optimizer_state['state']))
        for index,state in a.final_optimizer_state['state'].items():
            other=b.final_optimizer_state['state'][index]
            self.assertEqual(set(state),set(other))
            for key,value in state.items():
                if torch.is_tensor(value):self.assertTrue(torch.equal(value,other[key]))
                else:self.assertEqual(value,other[key])
        self.assertEqual(a.final_scheduler_state,b.final_scheduler_state)
        self.assertEqual(a.scheduler_kwargs,{'num_warmup_steps':100,'num_training_steps':15})
        self.assertEqual([u['lrs'] for u in a.updates],[u['lrs_used'] for u in b.observer_updates])
        lr=hashlib.sha256()
        for u in a.updates:lr.update(json.dumps(u['lrs'],separators=(',',':')).encode()+b'\n')
        self.assertEqual(lr.hexdigest(),b.observer_summary['lr_used_sequence_sha256'])
    def test_odd_epoch_tail_gradient_scale_and_zero_lambda_backward(self):
        for trace in [self.baseline,self.observed]:
            self.assertEqual(trace.contrastive_coefficients,[.5]*15)
            self.assertEqual(trace.listwise_coefficients,[0.]*15)
            # Every third batch is a one-batch half-scaled tail, still updated.
            self.assertTrue(all(step in [u['global_batch'] for u in trace.updates] for step in [3,6,9,12,15]))
    def test_validation_best_strict_greater_with_ties_and_pending_gradients(self):
        a,b=self.baseline,self.observed
        self.assertEqual(a.saves,b.saves)
        best=[s for s in a.saves if s['is_best']]
        self.assertEqual([s['step'] for s in best],[2,6,12])
        self.assertEqual([s['epoch'] for s in best],[1,2,4])
        self.assertEqual(len(a.saves),8)
        for trace in [a,b]:
            self.assertEqual([v['prefix'] for v in trace.validations],['step-2','step-4','step-6','step-8','step-10','step-12','step-14','test'])
            self.assertEqual([v['global_batch'] for v in trace.validations if v['pending_nonzero_gradients']],[4,10])
            self.assertEqual(trace.result.best_epoch,4);self.assertEqual(trace.result.best_step,12)
            self.assertEqual(trace.result.best_val_ndcg_at_5,.4)
            self.assertEqual(trace.written_results['test_metrics']['ndcg_at_5'],.9)
            self.assertEqual(len(trace.loaded),1)
        for x,y in zip(a.validations,b.validations):
            self.assertEqual(x['cpu_rng'],y['cpu_rng']);self.assertTrue(tensors_equal(x['parameters'],y['parameters']))
    def test_observer_counts_epoch_hashes_and_restoration(self):
        trace=self.observed;summary=trace.observer_summary
        self.assertEqual(summary['global_batch_steps'],15);self.assertEqual(summary['optimizer_updates'],10)
        self.assertEqual(summary['epochs_started'],5);self.assertEqual(len(summary['epochs']),5)
        self.assertEqual(summary['periodic_validation_steps'],[2,4,6,8,10,12,14])
        for epoch in range(1,6):
            h=hashlib.sha256()
            for row in self.baseline.primary_batches[(epoch-1)*3:epoch*3]:h.update(json.dumps(row['query'],separators=(',',':')).encode()+b'\n')
            self.assertEqual(summary['epochs'][epoch-1],{'epoch':epoch,'batches':3,'query_order_sha256':h.hexdigest()})
        self.assertIs(trainer.train,NATIVE_TRAIN);self.assertIs(trainer.DataLoader,self.native_loader)
        self.assertIs(trainer.create_model,type(self).native_create);self.assertIs(torch.nn.utils.clip_grad_norm_,type(self).native_clip)
        self.assertEqual(hashlib.sha256((HERE/'training_observer.py').read_bytes()).hexdigest(),self.observer_source_before)


def main():
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(OriginalLoopObserverTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    output={'status':'passed' if result.wasSuccessful() else 'failed','tests_run':result.testsRun,
        'failures':len(result.failures),'errors':len(result.errors),'device':'cpu','real_training_loop':str(RUNTIME_ROOT / 'selection_embed/training/trainer.py'),
        'training_observer_sha256':hashlib.sha256((HERE/'training_observer.py').read_bytes()).hexdigest(),
        'test_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'toy_budget':{'epochs':5,'primary_batches_per_epoch':3,'batch_size':8,'grad_accum_steps':2,'batch_steps':15,'optimizer_updates':10,'eval_every_n_steps':2},
        'limitations':['Toy data/model/validation and in-memory checkpoint markers are mocked.',
            'Original trainer.train control flow, default CPU data-loader RNG, losses/backward, AdamW and scheduler are retained.',
            'CUDA availability/RNG/memory readers are mocked; no GPU used.',
            'Only the test substitutes the hard parameter-count result; production enforcement is unchanged.',
            'Not a real-model, GPU, numerical-kernel, or real checkpoint-storage equivalence test.']}
    if result.wasSuccessful():
        a=OriginalLoopObserverTests.baseline;b=OriginalLoopObserverTests.observed
        output['evidence']={'baseline_final_parameter_sha256':NATIVE_HASH(a.model)[0],
            'observed_final_parameter_sha256':NATIVE_HASH(b.model)[0],
            'baseline_final_cpu_rng_sha256':a.final_cpu_rng,'observed_final_cpu_rng_sha256':b.final_cpu_rng,
            'optimizer_update_global_batches':[u['global_batch'] for u in a.updates],
            'best_saved_global_batches':[s['step'] for s in a.saves if s['is_best']],
            'validation_with_pending_gradients':[v['global_batch'] for v in a.validations if v['pending_nonzero_gradients']],
            'contrastive_backward_coefficients':a.contrastive_coefficients,
            'zero_lambda_listwise_backward_coefficients':a.listwise_coefficients,
            'observer_summary_counts':{k:b.observer_summary[k] for k in ['global_batch_steps','optimizer_updates','epochs_started','periodic_validation_steps']}}
    (HERE/'toy_training_observer_validation.json').write_text(json.dumps(output,indent=2)+'\n')
    if not result.wasSuccessful():raise SystemExit(1)

if __name__=='__main__':main()
