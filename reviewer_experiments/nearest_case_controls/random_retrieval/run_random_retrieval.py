#!/usr/bin/env python3
"""Ten-seed uniform random-case retrieval, scored only after all draws are fixed."""
from __future__ import annotations
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import PROJECT_ROOT, RUNTIME_ROOT, require_execution_opt_in
import collections
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import mean
import sys
import time
import traceback
import numpy as np

WORK=Path(str(PROJECT_ROOT))
STRICT=PROJECT_ROOT;OUT=Path(__file__).resolve().parent
SEEDS=list(range(42,52));GROUPS=['KDD21','N-MSL','N-SMP','SMD']
GROUP_MAP={'KDD21':'KDD21','NASA-MSL-new':'N-MSL','NASA-SMAP-new':'N-SMP','SMD':'SMD'}
METRICS=['predicted_top1_vus_pr','oracle_top1_vus_pr','top1_vus_pr_regret','top1_accuracy','hit_at_k','overlap_at_k','jaccard_at_k','ndcg_at_k','mrr']


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()


def json_hash(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def write_json(path,value):
    temporary=path.with_name(path.name+'.tmp');temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n');temporary.replace(path)


def ids_only(path):
    ids=[]
    with Path(path).open() as f:
        for line in f:
            if not line.strip():continue
            row=json.loads(line)
            # No metadata, signal, rank or candidate performance is consulted.
            raw=str(row.get('sample_id') or row['file_name'])
            ids.append(re.sub(r'[^0-9A-Za-z_.-]+','_',raw))
    return np.asarray(ids,dtype=str)


def summarize(rows,metrics):
    groups={g:{'n':sum(r['group']==g for r in rows),**{m:mean(r[m] for r in rows if r['group']==g) for m in metrics}} for g in GROUPS}
    return {'groups':groups,'macro':{m:mean(groups[g][m] for g in GROUPS) for m in metrics},
            'weighted_diagnostic':{m:mean(r[m] for r in rows) for m in metrics}}


def main():
    require_execution_opt_in()
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'execution.json').exists():raise FileExistsError('Never overwrite an existing experiment')
    start=time.monotonic();execution={'status':'running','pid':os.getpid(),'started_at':datetime.datetime.now().astimezone().isoformat(),
        'gpu_used':False,'encoder_called':False,'llm_called':False,'training_started':False,'script_sha256':sha(__file__),'events':[]}
    def event(name,**fields):
        item={'event':name,'elapsed_seconds':time.monotonic()-start,**fields};execution['events'].append(item)
        write_json(OUT/'execution.json',execution);print(json.dumps(item),flush=True)
    event('started')
    try:
        audit_path=STRICT/'audit/encoder_assets.json';audit=read_audit(audit_path)
        assert audit['status']=='encoder_assets_verified'
        memory_path=Path(audit['execution_allowlist']['memory']);target_path=Path(audit['execution_allowlist']['benchmark'])
        for name,path in [('memory',memory_path),('benchmark',target_path)]:
            if sha(path)!=audit['assets'][name]['sha256']:raise ValueError('Historical data changed: '+name)
        memory_ids=ids_only(memory_path);target_ids=ids_only(target_path)
        assert len(memory_ids)==len(set(memory_ids))==3453 and len(target_ids)==len(set(target_ids))==1452
        phase=time.monotonic();sample_manifests={}
        for seed in SEEDS:
            rng=np.random.default_rng(seed);initial=json_hash(rng.bit_generator.state)
            path=OUT/f'samples_seed{seed}.jsonl'
            with path.open('w') as f:
                for i,query_id in enumerate(target_ids):
                    eligible=np.flatnonzero(memory_ids!=query_id)
                    selected=rng.choice(eligible,size=20,replace=False)
                    indices=[int(x) for x in selected];sampled=[str(memory_ids[x]) for x in selected]
                    row={'seed':seed,'query_index':i,'dataset_id':str(query_id),'top20_memory_indices':indices,
                        'top20_ids':sampled,'first_memory_index':indices[0],'first_case_id':sampled[0],
                        'eligible_memory_count':len(eligible),'same_dataset_id_exclusions':3453-len(eligible)}
                    f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
            sample_manifests[str(seed)]={'file':str(path),'sha256':sha(path),'rng_initial_state_sha256':initial,
                'rng_final_state_sha256':json_hash(rng.bit_generator.state),'targets':1452}
        execution['sampling_seconds']=time.monotonic()-phase
        write_json(OUT/'sampling_manifest.json',{'status':'all_draws_fixed','seeds':SEEDS,'samples':sample_manifests,
            'memory_sha256':sha(memory_path),'target_sha256':sha(target_path),'numpy_version':np.__version__,
            'rng':'independent np.random.default_rng(seed) per seed, sequential original target order',
            'choice':'rng.choice(eligible_original_memory_indices,size=20,replace=False); output order unchanged',
            'sampling_read_candidate_performance':False,'sampling_read_metadata':False})
        event('all_samples_fixed_before_performance_loading',queries=14520,seconds=execution['sampling_seconds'])
        # Only now read performance records; no draw can depend on these values.
        runtime=RUNTIME_ROOT;sys.path.insert(0,str(runtime))
        from agentic_model_selection.data import load_benchmark
        from agentic_model_selection.evaluate import evaluate_one_result
        phase=time.monotonic();memory=load_benchmark(memory_path);targets=load_benchmark(target_path)
        reference=set(targets[0].candidate_ids())
        assert len(reference)==48
        assert all(len(row.candidate_ids())==48 and set(row.candidate_ids())==reference for row in memory+targets)
        memory_top5=[[c.candidate_id for c in case.ranked_candidates()[:5]] for case in memory]
        assert all(len(x)==5 for x in memory_top5)
        per_seed={};scored_hashes={}
        for seed in SEEDS:
            scored=[]
            with (OUT/f'samples_seed{seed}.jsonl').open() as f:
                for query,sample_line in zip(targets,f,strict=True):
                    sample=json.loads(sample_line);index=sample['first_memory_index']
                    assert sample['dataset_id']==query.dataset_id and sample['first_case_id']==memory[index].dataset_id
                    ranking=memory_top5[index]
                    metrics=evaluate_one_result(query,{'top_k':[{'candidate_id':c} for c in ranking]},top_k=5)
                    scored.append({**sample,'first_case_file_name':memory[index].file_name,
                        'selected_top1_configuration':ranking[0],'first_case_top5':ranking,
                        'group':GROUP_MAP[query.meta_features['dataset_name']],'status':'ok',**metrics})
            assert len(scored)==1452
            path=OUT/f'scored_seed{seed}.jsonl'
            with path.open('w') as f:
                for row in scored:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
            scored_hashes[str(seed)]=sha(path)
            per_seed[str(seed)]={**summarize(scored,METRICS),'targets':1452,'defined':1452,'undefined':0,
                'distinct_first_cases':len({r['first_case_id'] for r in scored})}
        execution['sampled_scoring_seconds']=time.monotonic()-phase
        event('sampled_scores_complete',seeds=SEEDS,target_scores=14520,seconds=execution['sampled_scoring_seconds'])
        phase=time.monotonic()
        first_counts=collections.Counter(ranking[0] for ranking in memory_top5)
        write_json(OUT/'memory_first_configuration_frequency.json',{'memory_cases':3453,'counts':dict(first_counts),
            'interpretation':'Each memory case has equal weight; configurations are weighted by case frequency, not uniformly.'})
        expectation=[]
        for i,query in enumerate(targets):
            counts=first_counts.copy()
            # Same exclusion rule as sampling, applied to the configuration counts.
            excluded_indices=np.flatnonzero(memory_ids==query.dataset_id)
            for index in excluded_indices:counts[memory_top5[int(index)][0]]-=1
            denominator=3453-len(excluded_indices)
            values={c.candidate_id:float(c.metrics.get('vus_pr',0.)) for c in query.ranked_candidates()}
            oracle=float(query.ranked_candidates()[0].metrics.get('vus_pr',0.))
            expected_vus=sum(count*values[c] for c,count in counts.items())/denominator
            expected_regret=sum(count*max(0.,oracle-values[c]) for c,count in counts.items())/denominator
            expectation.append({'query_index':i,'dataset_id':query.dataset_id,'group':GROUP_MAP[query.meta_features['dataset_name']],
                'eligible_memory_cases':denominator,'excluded_same_dataset_ids':[str(memory_ids[j]) for j in excluded_indices],
                'expected_top1_vus_pr':expected_vus,'expected_absolute_regret':expected_regret,'oracle_top1_vus_pr':oracle})
        with (OUT/'exact_expectation_per_target.jsonl').open('w') as f:
            for row in expectation:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
        exact=summarize(expectation,['expected_top1_vus_pr','expected_absolute_regret','oracle_top1_vus_pr'])
        execution['exact_expectation_seconds']=time.monotonic()-phase
        across={'seed_order':SEEDS,'macro':{},'groups':{g:{} for g in GROUPS}}
        for metric in METRICS:
            values=[per_seed[str(seed)]['macro'][metric] for seed in SEEDS]
            across['macro'][metric]={'mean':mean(values),'sample_sd_ddof1':float(np.std(values,ddof=1)),'values':values}
            for group in GROUPS:
                grouped=[per_seed[str(seed)]['groups'][group][metric] for seed in SEEDS]
                across['groups'][group][metric]={'mean':mean(grouped),'sample_sd_ddof1':float(np.std(grouped,ddof=1)),'values':grouped}
        report={'status':'complete','method':'uniform_random_case_first_retrieved_case_best','seeds':SEEDS,
            'memory_cases':3453,'targets_per_seed':1452,'sampled_target_scores':14520,'candidate_pool':48,
            'per_seed':per_seed,'across_seeds':across,'exact_uniform_case_expectation':exact,
            'sampling_manifest_sha256':sha(OUT/'sampling_manifest.json'),'scored_file_sha256':scored_hashes,
            'exact_expectation_sha256':sha(OUT/'exact_expectation_per_target.jsonl'),
            'first_configuration_frequency_sha256':sha(OUT/'memory_first_configuration_frequency.json'),
            'input_hashes':{'memory':sha(memory_path),'benchmark':sha(target_path),'asset_audit':sha(audit_path)},
            'configuration':{'draw_size':20,'replace':False,'use':'first item in unsorted draw order','exclude':'same dataset_id only',
                'candidate_selection':'original first_case.ranked_candidates()[:5]','score':'original evaluate_one_result(top_k=5)',
                'macro':'unweighted average of KDD21,N-MSL,N-SMP,SMD','sd':'sample SD over10 seeds, ddof1'},
            'expectation_definition':'Uniform random eligible MEMORY CASE, then its best configuration; not uniform random configuration.',
            'scope':{'gpu_used':False,'encoder_called':False,'llm_called':False,'training_started':False,'sampling_uses_performance_or_metadata':False},
            'script_sha256':sha(__file__),'notes':['All draws were saved before historical candidate performance was loaded.',
                'Drawing20 uniformly without replacement and taking its first element has the same marginal distribution as one uniform eligible-case draw.',
                'Absolute regret is max(0,original oracle VUS-selected VUS), not normalized regret.',
                'The exact expectation has no sampling noise; the10-seed result remains the prescribed sampled experiment.']}
        write_json(OUT/'report.json',report)
        execution.update(status='completed',finished_at=datetime.datetime.now().astimezone().isoformat(),total_seconds=time.monotonic()-start)
        write_json(OUT/'execution.json',execution)
        print(json.dumps({'event':'complete','total_seconds':execution['total_seconds'],
            'vus_pr':across['macro']['predicted_top1_vus_pr'],'regret':across['macro']['top1_vus_pr_regret'],'exact':exact['macro']}),flush=True)
    except BaseException as exc:
        execution.update(status='failed',error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc(),total_seconds=time.monotonic()-start)
        write_json(OUT/'execution.json',execution);raise

if __name__=='__main__':main()
