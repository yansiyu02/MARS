#!/usr/bin/env python3
"""Full-memory statistical nearest-case baseline, using no model or GPU."""
from __future__ import annotations
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import PROJECT_ROOT, RUNTIME_ROOT, read_audit, require_execution_opt_in
import collections
import datetime
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import traceback
import numpy as np

WORK=Path(str(PROJECT_ROOT))
STRICT=PROJECT_ROOT
OUT=Path(__file__).resolve().parent
GROUP_MAP={'KDD21':'KDD21','NASA-MSL-new':'N-MSL','NASA-SMAP-new':'N-SMP','SMD':'SMD'}
GROUPS=['KDD21','N-MSL','N-SMP','SMD']


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()


def write_json(path,value):
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n');temporary.replace(path)


def read_signal_only(path,feature_module):
    ids=[];files=[];values=[]
    with Path(path).open() as f:
        for line in f:
            if not line.strip():continue
            record=json.loads(line)
            # These are the only input fields accessed in retrieval preparation.
            # Candidate tables, ranks and meta_features are not consulted.
            file_name=str(record['file_name']);raw_id=str(record.get('sample_id') or file_name)
            ids.append(re.sub(r'[^0-9A-Za-z_.-]+','_',raw_id));files.append(file_name)
            observed=record.get('time_series',record.get('input',{}).get('time_series'))
            features=feature_module.extract_statistical_features(observed)
            values.append([features[k] for k in feature_module.STAT_FEATURE_KEYS])
    return np.asarray(ids,dtype=str),np.asarray(files,dtype=str),np.asarray(values,dtype=np.float64)


def transform(raw,keys):
    output=raw.copy()
    for name in ['length','dominant_period']:
        col=keys.index(name)
        if np.any(output[:,col]<0):raise ValueError('Invalid negative feature for log1p')
        output[:,col]=np.log1p(output[:,col])
    if not np.isfinite(output).all():raise ValueError('Nonfinite signal feature; no clipping/imputation permitted')
    return output


def nearest_rows(memory_ids,target_ids,memory_features,target_features):
    output=[]
    for i,query in enumerate(target_features):
        squared=np.sum((memory_features-query)**2,axis=1)
        excluded=memory_ids==target_ids[i]
        squared[excluded]=np.inf
        j=int(np.argmin(squared))  # First index preserves the ORIGINAL memory order.
        if not math.isfinite(float(squared[j])):raise ValueError('No eligible memory case')
        output.append({'query_index':i,'dataset_id':str(target_ids[i]),'nearest_memory_index':j,
            'nearest_dataset_id':str(memory_ids[j]),'distance':float(np.sqrt(squared[j])),
            'minimum_distance_tie_count':int(np.sum(squared==squared[j])),
            'same_dataset_id_exclusions':int(np.sum(excluded))})
    return output


def main():
    require_execution_opt_in()
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'execution.json').exists():raise FileExistsError('Use a fresh experiment directory; do not overwrite')
    begin=time.monotonic();execution={'status':'running','pid':os.getpid(),'started_at':datetime.datetime.now().astimezone().isoformat(),
        'device':'cpu','gpu_used':False,'encoder_called':False,'llm_called':False,'training_started':False,
        'script_sha256':sha(__file__),'events':[]}
    def event(name,**fields):
        item={'event':name,'elapsed_seconds':time.monotonic()-begin,**fields};execution['events'].append(item)
        write_json(OUT/'execution.json',execution);print(json.dumps(item),flush=True)
    event('started')
    try:
        audit_path=STRICT/'audit/encoder_assets.json';audit=read_audit(audit_path)
        if audit['status']!='encoder_assets_verified':raise ValueError('Historical assets are not verified')
        memory_path=Path(audit['execution_allowlist']['memory']);target_path=Path(audit['execution_allowlist']['benchmark'])
        for key,path in [('memory',memory_path),('benchmark',target_path)]:
            if sha(path)!=audit['assets'][key]['sha256']:raise ValueError('Historical input changed: '+key)
        encoder_source=Path(audit['execution_allowlist']['experiments_repo'])
        feature_path=encoder_source/'src/selection_embed/data/features.py'
        anchor=next(x for x in audit['encoder_source']['files'] if x['relative_path']=='src/selection_embed/data/features.py')
        if sha(feature_path)!=anchor['archive_sha256']:raise ValueError('Frozen feature implementation changed')
        spec=importlib.util.spec_from_file_location('frozen_raw_signal_features',feature_path)
        feature_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(feature_module)
        keys=list(feature_module.STAT_FEATURE_KEYS)
        phase=time.monotonic()
        memory_ids,memory_files,raw_memory=read_signal_only(memory_path,feature_module)
        target_ids,target_files,raw_target=read_signal_only(target_path,feature_module)
        if len(memory_ids)!=3453 or len(target_ids)!=1452 or len(set(memory_ids))!=3453 or len(set(target_ids))!=1452:
            raise ValueError('Wrong original dataset sizes or duplicate IDs')
        transformed_memory=transform(raw_memory,keys);transformed_target=transform(raw_target,keys)
        mean=transformed_memory.mean(axis=0);std=transformed_memory.std(axis=0,ddof=0)
        zero=(np.ptp(transformed_memory,axis=0)==0)|(std==0)
        divisor=np.where(zero,1.,std)
        standardized_memory=(transformed_memory-mean)/divisor
        standardized_target=(transformed_target-mean)/divisor
        standardized_memory[:,zero]=0.;standardized_target[:,zero]=0.
        assert np.isfinite(standardized_memory).all() and np.isfinite(standardized_target).all()
        np.savez_compressed(OUT/'features.npz',feature_keys=np.asarray(keys,dtype=str),memory_ids=memory_ids,target_ids=target_ids,
            memory_file_names=memory_files,target_file_names=target_files,raw_memory_features=raw_memory,raw_target_features=raw_target,
            transformed_memory_features=transformed_memory,transformed_target_features=transformed_target,
            standardized_memory_features=standardized_memory,standardized_target_features=standardized_target)
        scaler={'feature_keys':keys,'log1p_columns':['length','dominant_period'],'mean':mean.tolist(),'std_ddof0':std.tolist(),
            'zero_variance_columns':zero.tolist(),'zero_variance_output':0.,'fit_records':3453,'fit_scope':'all original memory records in original order',
            'clip':None,'distance':'Euclidean','fit_memory_sha256':sha(memory_path),'feature_source':str(feature_path),'feature_source_sha256':sha(feature_path)}
        write_json(OUT/'scaler.json',scaler)
        execution['feature_preparation_seconds']=time.monotonic()-phase
        event('features_ready',memory_records=3453,target_records=1452,seconds=execution['feature_preparation_seconds'])
        phase=time.monotonic();nearest=nearest_rows(memory_ids,target_ids,standardized_memory,standardized_target)
        with (OUT/'nearest_retrieval_only.jsonl').open('w') as f:
            for row in nearest:f.write(json.dumps(row,allow_nan=False)+'\n')
        execution['nearest_search_seconds']=time.monotonic()-phase
        event('nearest_fixed_before_performance_loading',targets=len(nearest),seconds=execution['nearest_search_seconds'])
        # Historical performance and metadata are loaded only AFTER all nearest IDs
        # are fixed. They select the nearest case's original top5 and score targets.
        runtime=RUNTIME_ROOT;sys.path.insert(0,str(runtime))
        from agentic_model_selection.data import load_benchmark
        from agentic_model_selection.evaluate import evaluate_one_result
        phase=time.monotonic();memory=load_benchmark(memory_path);targets=load_benchmark(target_path)
        scored=[]
        for row,query in zip(nearest,targets,strict=True):
            assert query.dataset_id==row['dataset_id']
            case=memory[row['nearest_memory_index']]
            assert case.dataset_id==row['nearest_dataset_id']
            catalog=query.candidate_ids()
            if len(catalog)!=48 or len(set(catalog))!=48 or set(case.candidate_ids())!=set(catalog):
                raise ValueError('Original full48 candidate coverage differs')
            ranking=[x.candidate_id for x in case.ranked_candidates()[:5]]
            if len(ranking)!=5:raise ValueError('Nearest case has fewer than five configurations')
            result={'top_k':[{'candidate_id':x} for x in ranking]}
            metrics=evaluate_one_result(query,result,top_k=5)
            group=GROUP_MAP[query.meta_features['dataset_name']]
            scored.append({**row,'file_name':query.file_name,'nearest_file_name':case.file_name,
                'group':group,'selected_top1_configuration':ranking[0],'nearest_case_top5':ranking,'status':'ok',**metrics})
        with (OUT/'nearest_scored.jsonl').open('w') as f:
            for row in scored:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
        execution['historical_top5_selection_and_scoring_seconds']=time.monotonic()-phase
        fields=['predicted_top1_vus_pr','oracle_top1_vus_pr','top1_vus_pr_regret','top1_accuracy','hit_at_k','overlap_at_k','jaccard_at_k','ndcg_at_k','mrr']
        grouped={g:{'n':sum(r['group']==g for r in scored),**{key:float(np.mean([r[key] for r in scored if r['group']==g])) for key in fields}} for g in GROUPS}
        report={'status':'complete','method':'data_similarity_nearest_case_best','memory_records':3453,'targets':1452,'defined':1452,'undefined':0,'candidate_pool':48,
            'groups':grouped,'macro':{key:float(np.mean([grouped[g][key] for g in GROUPS])) for key in fields},
            'weighted_diagnostic':{key:float(np.mean([r[key] for r in scored])) for key in fields},
            'tie_queries':sum(r['minimum_distance_tie_count']>1 for r in nearest),
            'distance_zero_queries':sum(r['distance']==0 for r in nearest),
            'query_dataset_id_exclusions':sum(r['same_dataset_id_exclusions'] for r in nearest),
            'configuration':{'feature_keys':keys,'log1p':['length','dominant_period'],'fit':'all3453 memory mean/std ddof0; constant columns zero','clip':None,
                'distance':'Euclidean','exclusion':'same dataset_id only','ties':'first case in original memory order',
                'selection':'original nearest_case.ranked_candidates()[:5]','scorer':'original evaluate_one_result(top_k=5)'},
            'input_hashes':{'memory':sha(memory_path),'benchmark':sha(target_path),'asset_audit':sha(audit_path)},
            'artifacts_sha256':{name:sha(OUT/name) for name in ['features.npz','scaler.json','nearest_retrieval_only.jsonl','nearest_scored.jsonl']},
            'feature_source_sha256':sha(feature_path),'script_sha256':sha(__file__),
            'retrieval_read_candidate_performance':False,'retrieval_read_ranks':False,'retrieval_read_metadata':False,
            'metadata_read_for_grouping_after_retrieval':True,'gpu_used':False,'llm_called':False,'encoder_called':False,
            'notes':['Original raw statistics are used, not the encoder gate fixed-range transform.',
                'The memory is all3453 original records, not an internal2412 training split.',
                'Top1 regret is the original absolute difference max(0,oracle-selected), not normalized regret.',
                'Only identical dataset IDs are excluded; no file/source/constant-window filtering.',
                'No Curator or historical LLM predictions participate in this standalone nearest-case baseline.']}
        write_json(OUT/'report.json',report)
        execution.update(status='completed',finished_at=datetime.datetime.now().astimezone().isoformat(),total_seconds=time.monotonic()-begin)
        write_json(OUT/'execution.json',execution)
        print(json.dumps({'event':'complete','seconds':execution['total_seconds'],'macro':report['macro']}),flush=True)
    except BaseException as exc:
        execution.update(status='failed',error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc(),total_seconds=time.monotonic()-begin)
        write_json(OUT/'execution.json',execution);raise

if __name__=='__main__':main()
