#!/usr/bin/env python3
"""Run complete historical retrieval and deterministic selection, without LLMs."""
from __future__ import annotations
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import PROJECT_ROOT, RUNTIME_ROOT, read_audit, require_execution_opt_in, runtime_file
import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

WORK=Path(str(PROJECT_ROOT))
STRICT=PROJECT_ROOT
SOURCE=RUNTIME_ROOT
OUTPUT=Path(__file__).resolve().parent
sys.path.insert(0,str(SOURCE))
sys.path.insert(0,str(STRICT/'rerun'))

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def now():return datetime.datetime.now().astimezone().isoformat()

def main():
    require_execution_opt_in()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0':raise ValueError('This task is restricted to GPU0')
    marker=OUTPUT/'execution.json'
    if marker.exists():raise FileExistsError('Do not overwrite a previous execution')
    begin=time.monotonic()
    report={'status':'running','started_at':now(),'pid':os.getpid(),'gpu':0,
        'scope':'full historical retrieval and five CPU direct-selection baselines only',
        'actor_loaded':False,'reviewer_loaded':False,'candidate_detectors_executed':False,
        'cancelled_main_run_records_reused':False,'script':str(Path(__file__).resolve()),
        'script_sha256':sha(__file__),'output':str(OUTPUT),'events':[]}
    def save():
        tmp=marker.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(marker)
    def event(name,**fields):
        value={'event':name,'time':now(),'elapsed_seconds':time.monotonic()-begin,**fields}
        report['events'].append(value);save();print(json.dumps(value),flush=True)
    save();handle=None
    try:
        audit=read_audit(STRICT/'audit/encoder_assets.json')
        if audit['status']!='encoder_assets_verified':raise ValueError('Encoder audit failed')
        allowed=audit['execution_allowlist'];asset_hashes={}
        for name in ['benchmark','memory','checkpoint','encoder_config','skillhub']:
            value=sha(allowed[name]);expected=audit['assets'][name]['sha256']
            if value!=expected:raise ValueError('Asset changed: '+name)
            asset_hashes[name]=value
        for item in read_audit(STRICT/'audit/runtime_file_hashes.json'):
            if sha(runtime_file(item['path']))!=item['archive_blob_sha256']:raise ValueError('Historical source changed: '+item['path'])
        report['assets']=asset_hashes
        report['configuration']={'memory_rows':3453,'target_rows':1452,'candidate_count':48,'embedding_batch_size':8,
            'query_encoding_batch_size':1,'eval_batch_size':8,'dtype':'bfloat16','seed':42,'top_m':20,
            'leave_one_out':True,'curator_alpha':.3,'curator_candidate_depth':5,'use_failure_patterns':True,
            'guided_retrieval':False,'elite_mode':False,'metadata':'original unchanged','candidate_order':'original unchanged',
            'encoder_source':allowed['experiments_repo'],'checkpoint':allowed['checkpoint']}
        event('assets_verified')
        import numpy as np
        import torch
        random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
        from agentic_model_selection.data import load_benchmark
        from agentic_model_selection.embedding_memory import DualEncoderCaseMemory
        from agentic_model_selection.evolving_skillhub import EvolvingSkillHub
        from agentic_model_selection.skill_reranker import SkillReranker
        from case_observer import install
        memory_rows=load_benchmark(allowed['memory']);queries=load_benchmark(allowed['benchmark'])
        assert len(memory_rows)==3453 and len(queries)==1452
        assert all(len(q.candidate_ids())==48 for q in memory_rows+queries)
        event('data_loaded',memory_rows=len(memory_rows),queries=len(queries))
        started=time.monotonic()
        memory=DualEncoderCaseMemory(memory_rows,checkpoint_path=allowed['checkpoint'],
            experiments_repo=allowed['experiments_repo'],config_path=allowed['encoder_config'],device='cuda:0',
            batch_size=8,projection_dim=256,dtype='bfloat16',elite_mode=False)
        torch.cuda.synchronize()
        report['model_and_memory_encoding_seconds']=time.monotonic()-started
        # Observe coverage without changing the historical loader or model state.
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            checkpoint=torch.load(allowed['checkpoint'],map_location='cpu',weights_only=True,mmap=True)
        actual={n:p for n,p in memory.model.named_parameters() if p.requires_grad}
        stored=checkpoint['trainable_state_dict']
        if set(actual)!=set(stored):raise ValueError('Trainable checkpoint coverage differs')
        for name,param in actual.items():
            if param.shape!=stored[name].shape or not torch.equal(param.detach().cpu(),stored[name].to(dtype=param.dtype)):
                raise ValueError('Loaded parameter differs: '+name)
        report['checkpoint_coverage']={'tensors':len(stored),'parameters':sum(p.numel() for p in stored.values()),'strict_cast_value_match':True}
        del checkpoint
        event('memory_encoded',seconds=report['model_and_memory_encoding_seconds'],gpu_peak_bytes=torch.cuda.max_memory_allocated())
        skillhub=EvolvingSkillHub.load(allowed['skillhub'])
        assert len(skillhub.skills)==80 and len(skillhub.experiences)==3453
        memory.skill_reranker=SkillReranker(skillhub,alpha=.3,top_k_candidates=5,use_failure_patterns=True)
        cache=OUTPUT/'cases.observed.jsonl'
        handle=install(cache,memory=memory,metadata={'run_id':'reviewer_full1452_historical_retrieval_samecase',
            **{name+'_sha256':asset_hashes[name] for name in ['benchmark','memory','checkpoint','skillhub']},
            'policy':report['configuration'],'scope':'retrieval-only; no Actor/Reviewer instantiated'})
        search_begin=time.monotonic();search_seconds=0.
        for start in range(0,len(queries),8):
            batch=queries[start:start+8]
            for query in batch:
                tick=time.monotonic()
                cases=memory.search(query,top_m=20,exclude_dataset_id=query.dataset_id)
                search_seconds+=time.monotonic()-tick
                if len(cases)!=20:raise ValueError('Unexpected case count for '+query.dataset_id)
            processed=min(start+8,len(queries))
            if processed%32==0 or processed==len(queries):
                elapsed=time.monotonic()-search_begin
                event('retrieval_progress',processed=processed,total=len(queries),query_phase_seconds=elapsed,
                      estimated_query_seconds_remaining=elapsed/processed*(len(queries)-processed))
        torch.cuda.synchronize()
        report['query_retrieval_including_observer_seconds']=time.monotonic()-search_begin
        report['search_call_wall_seconds_including_observer']=search_seconds
        report['gpu_peak_allocated_bytes']=torch.cuda.max_memory_allocated()
        handle.close()
        if handle.errors:raise ValueError('Observer errors: '+str(handle.errors))
        handle=None
        if sha(allowed['skillhub'])!=asset_hashes['skillhub']:raise ValueError('SkillHub file changed')
        report['cache_sha256']=sha(cache);report['retrieved_queries']=len(queries)
        event('retrieval_complete',cache=str(cache),cache_bytes=cache.stat().st_size)
        # Release the sole encoder before CPU aggregation; no LLM is ever loaded.
        del memory;torch.cuda.empty_cache()
        score_start=time.monotonic()
        score_output=OUTPUT/'cpu_baselines'
        command=[sys.executable,str(STRICT/'rerun/score_same_cases.py'),'--cache',str(cache),'--output',str(score_output),'--require-complete']
        report['score_argv']=command;save()
        cpu_env=dict(os.environ);cpu_env['CUDA_VISIBLE_DEVICES']=''
        with (OUTPUT/'cpu_score.log').open('w') as stream:
            result=subprocess.run(command,env=cpu_env,stdout=stream,stderr=subprocess.STDOUT)
        report['cpu_scoring_seconds']=time.monotonic()-score_start
        if result.returncode:raise RuntimeError(f'CPU scoring failed with exit {result.returncode}; see cpu_score.log')
        scores=json.loads((score_output/'report.json').read_text())
        if scores['status']!='complete':raise ValueError('CPU report is incomplete')
        report['baseline_macro_results']={name:info['macro'] for name,info in scores['methods'].items()}
        report['baseline_defined_counts']={name:info['defined'] for name,info in scores['methods'].items()}
        report['status']='completed';report['finished_at']=now();report['total_seconds']=time.monotonic()-begin
        report['limitations']=['Cases are recomputed by the exact historical retrieval policy for all1452 targets; no completed full LLM control is claimed.',
            'Original metadata may contain anomaly_rate/type_value; no new label-free claim.',
            'Observer serialization and hashing overhead is included in wall-clock timing; this is not a paper latency benchmark.',
            'Statistical/random/pure-semantic retrieval alternatives were not executed.']
        save();(OUTPUT/'COMPLETE').write_text('1452 original queries; historical retrieval; five CPU baselines complete\n')
        print(json.dumps({'event':'all_complete','total_seconds':report['total_seconds'],'results':report['baseline_macro_results']}),flush=True)
    except BaseException as exc:
        report['status']='failed';report['error']=f'{type(exc).__name__}: {exc}';report['traceback']=traceback.format_exc()
        report['finished_at']=now();report['total_seconds']=time.monotonic()-begin;save();raise
    finally:
        if handle is not None:handle.close()

if __name__=='__main__':main()
