#!/usr/bin/env python3
"""CPU-only deterministic selection from the main run's exact observed cases."""
from __future__ import annotations
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import PROJECT_ROOT, RUNTIME_ROOT, read_audit
import argparse
import collections
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
from statistics import mean
from case_observer import _hash

WORK=PROJECT_ROOT
RUNTIME=RUNTIME_ROOT
METHODS=['curated_first_case_best','same20_mean_vus_pr','same20_weighted_vus_pr',
         'same20_original_aggregate_prior','same20_actor_visible_prior']
GROUPS=['KDD21','N-MSL','N-SMP','SMD']
GROUP_MAP={'KDD21':'KDD21','NASA-MSL-new':'N-MSL','NASA-SMAP-new':'N-SMP','SMD':'SMD'}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda:f.read(2**20),b''):h.update(data)
    return h.hexdigest()


def runtime_modules(root):
    sys.path.insert(0,str(root))
    result={}
    for name in ['data','evaluate','memory','embedding_memory','prompts']:
        module=importlib.import_module('agentic_model_selection.'+name)
        if not Path(module.__file__).resolve().is_relative_to(root.resolve()):
            raise ValueError('Wrong imported historical runtime: '+str(module.__file__))
        result[name]=module
    return result


def invalid_all(reason):
    return {method:{'status':'undefined','reason':reason,'ranking':[]} for method in METHODS}


def choose(row,modules):
    """Accept only observer data, never a target BenchmarkDataset or gold map."""
    if row.get('status')!='ok':return invalid_all('observer_status_not_ok')
    if not row.get('query_observable_unchanged') or not row.get('observation_left_cases_unchanged'):
        return invalid_all('observer_detected_mutation_or_unavailable_hash')
    if row.get('cases_sha256')!=_hash(row.get('cases')):return invalid_all('case_cache_hash_mismatch')
    catalog=row.get('candidate_ids',[]);cases=row.get('cases',[])
    if len(catalog)!=48 or len(set(catalog))!=48:return invalid_all('candidate_catalog_not_unique_48')
    if len(cases)!=20 or len({c['dataset_id'] for c in cases})!=20:return invalid_all('case_count_not_unique_20')
    params=row.get('parameters',{})
    if params.get('top_m')!=20 or params.get('exclude_dataset_id')!=row['query_id']:
        return invalid_all('search_parameters_not_historical_top20_leave_one_out')
    if row.get('memory_size')!=3453 or row.get('embedding_batch_size')!=8 or row.get('embedding_dtype')!='bfloat16':
        return invalid_all('memory_or_embedding_configuration_mismatch')
    if row.get('reranker_alpha')!=.3:return invalid_all('historical_curator_alpha_mismatch')
    index={candidate:i for i,candidate in enumerate(catalog)}
    observed=[];matrix=[];weights=[]
    # Uniform strict missing-value policy across all five methods: no imputation,
    # case dropping, per-candidate renormalization, or target-informed fallback.
    for case in cases:
        ranked=case.get('ranked_candidates',[])
        if len(ranked)!=48 or len({r['candidate_id'] for r in ranked})!=48 or {r['candidate_id'] for r in ranked}!=set(catalog):
            return invalid_all('historical_case_missing_or_duplicate_candidate')
        by_id={r['candidate_id']:r for r in ranked};values=[]
        for cid in catalog:
            entry=by_id[cid];metric=entry.get('metrics',{}).get('vus_pr');rank=entry.get('local_rank')
            if not isinstance(metric,(int,float)) or not math.isfinite(metric):return invalid_all('historical_vus_pr_missing_or_nonfinite')
            if not isinstance(rank,(int,float)) or not math.isfinite(rank) or rank<1:return invalid_all('historical_local_rank_missing_or_nonfinite')
            values.append(float(metric))
        weight=case.get('retrieval_score')
        if not isinstance(weight,(int,float)) or not math.isfinite(weight):return invalid_all('retrieval_score_missing_or_nonfinite')
        matrix.append(values);weights.append(max(float(weight),0.))
        historical=[modules['data'].CandidatePerformance(r['candidate_id'],r['model_name'],r['config'],r['metrics'],r['local_rank']) for r in ranked]
        observed.append(modules['memory'].RetrievedCase(case['dataset_id'],case['file_name'],case['retrieval_score'],case['top_candidates'],historical,case['meta_features']))
    average={cid:mean(line[index[cid]] for line in matrix) for cid in catalog}
    total_weight=sum(weights)
    weighted=average if total_weight<=1e-12 else {cid:sum(w*line[index[cid]] for w,line in zip(weights,matrix))/total_weight for cid in catalog}
    prior=modules['embedding_memory'].DualEncoderCaseMemory.aggregate_model_prior(None,observed,candidate_ids=set(catalog))
    def rank_scores(scores):
        return sorted(catalog,key=lambda cid:(-scores[cid],index[cid]))[:5]
    output={
        'curated_first_case_best':{'status':'ok','ranking':[r['candidate_id'] for r in cases[0]['ranked_candidates'][:5]],'score_field':'original first case local_rank order'},
        'same20_mean_vus_pr':{'status':'ok','ranking':rank_scores(average),'candidate_scores':average,'score_field':'mean historical metrics.vus_pr'},
        'same20_weighted_vus_pr':{'status':'ok','ranking':rank_scores(weighted),'candidate_scores':weighted,'zero_weight_mean_fallback':total_weight<=1e-12,'score_field':'weighted historical metrics.vus_pr'},
        'same20_original_aggregate_prior':{'status':'ok','ranking':rank_scores(prior),'candidate_scores':prior,'score_field':'original aggregate_model_prior rank/vus utility'}}
    rates=row.get('base_rates')
    if rates is None:
        output['same20_actor_visible_prior']={'status':'undefined','ranking':[],'reason':'original_memory_base_rates_missing'}
    elif not isinstance(rates,dict) or not isinstance(rates.get('candidate'),dict) or not isinstance(rates.get('family'),dict) or any(
        not isinstance(v,(int,float)) or not math.isfinite(v)
        for v in [rates.get('global_mean'),*rates.get('candidate',{}).values(),*rates.get('family',{}).values()]):
        output['same20_actor_visible_prior']={'status':'undefined','ranking':[],'reason':'original_memory_base_rates_nonfinite_or_malformed'}
    else:
        base_rates=modules['memory'].BaseRates(rates['candidate'],rates['family'],rates['global_mean'])
        visible=modules['prompts']._model_prior_payload(catalog,observed,base_rates)
        if not visible:
            output['same20_actor_visible_prior']={'status':'undefined','ranking':[],'reason':'no_supported_visible_prior'}
        else:
            ordered=[r['candidate_id'] for r in visible]
            fallback=len(ordered)<5
            ordered+= [cid for cid in catalog if cid not in ordered]
            output['same20_actor_visible_prior']={'status':'ok','ranking':ordered[:5],'visible_prior_payload':visible,
                'original_order_fill_to_five':fallback,'score_field':'original rounded prior_lift composite ordering'}
    return output


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--assets',type=Path,default=PROJECT_ROOT/'audit/encoder_assets.json')
    p.add_argument('--runtime-root',type=Path,default=RUNTIME)
    p.add_argument('--require-complete',action='store_true')
    args=p.parse_args()
    assets=read_audit(args.assets)
    if assets['status']!='encoder_assets_verified':raise ValueError('Encoder asset audit is not verified')
    benchmark=Path(assets['execution_allowlist']['benchmark'])
    if sha(benchmark)!=assets['assets']['benchmark']['sha256']:raise ValueError('Benchmark bytes changed')
    expected_meta={name+'_sha256':assets['assets'][name]['sha256'] for name in ['benchmark','memory','checkpoint','skillhub']}
    rows=collections.defaultdict(list)
    with args.cache.open() as f:
        for line in f:
            if line.strip():
                row=json.loads(line);rows[row.get('query_id')].append(row)
    modules=runtime_modules(args.runtime_root)
    # Choose from cache first. Target performance is loaded only after rankings exist.
    choices={};cache_issues={}
    for query_id,found in rows.items():
        if len(found)!=1:
            choices[query_id]=invalid_all('duplicate_search_observations');continue
        row=found[0];metadata=row.get('run_metadata',{})
        bad=[key for key,value in expected_meta.items() if metadata.get(key)!=value]
        if bad:
            choices[query_id]=invalid_all('asset_provenance_missing_or_mismatched:'+','.join(bad));continue
        try:
            choices[query_id]=choose(row,modules)
        except (KeyError,TypeError,ValueError) as exc:
            choices[query_id]=invalid_all('invalid_cache_structure:'+type(exc).__name__+':'+str(exc))
    queries=modules['data'].load_benchmark(benchmark)
    if len(queries)!=1452 or len({q.dataset_id for q in queries})!=1452:raise ValueError('Expected complete 1452-query benchmark')
    target_ids={q.dataset_id for q in queries};unknown_ids=sorted(str(x) for x in set(rows)-target_ids)
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'report.json').exists():raise ValueError('Refusing to overwrite existing baseline report')
    scored=[]
    for query in queries:
        selected=choices.get(query.dataset_id,invalid_all('missing_search_observation'))
        original_catalog=query.candidate_ids()
        if query.dataset_id in rows and len(rows[query.dataset_id])==1 and rows[query.dataset_id][0].get('candidate_ids')!=original_catalog:
            selected=invalid_all('observed_catalog_differs_from_original_query_order')
        group=GROUP_MAP.get(query.meta_features.get('dataset_name'),'UNKNOWN')
        for method,choice in selected.items():
            record={'dataset_id':query.dataset_id,'file_name':query.file_name,'method':method,'group':group,
                    'status':choice['status'],'selection':choice}
            if choice['status']=='ok':
                result={'top_k':[{'candidate_id':cid} for cid in choice['ranking']]}
                record.update(modules['evaluate'].evaluate_one_result(query,result,top_k=5))
            else:record['reason']=choice['reason']
            scored.append(record)
    with (args.output/'scored.jsonl').open('w') as f:
        for row in scored:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    metrics=['predicted_top1_vus_pr','oracle_top1_vus_pr','top1_vus_pr_regret','top1_accuracy','hit_at_k','overlap_at_k','jaccard_at_k','ndcg_at_k','mrr']
    reports={}
    for method in METHODS:
        chosen=[r for r in scored if r['method']==method];valid=[r for r in chosen if r['status']=='ok']
        groups={}
        for group in GROUPS:
            required=[r for r in chosen if r['group']==group];defined=[r for r in required if r['status']=='ok']
            complete=len(defined)==len(required) and bool(required)
            groups[group]={'total':len(required),'defined':len(defined),'undefined':len(required)-len(defined),
                'metrics':{key:mean(r[key] for r in defined) if complete else None for key in metrics},
                'defined_only_diagnostic':{key:mean(r[key] for r in defined) if defined else None for key in metrics}}
        full=len(valid)==1452 and all(r['group'] in GROUPS for r in chosen)
        reports[method]={'total':1452,'defined':len(valid),'undefined':1452-len(valid),
            'undefined_reasons':dict(collections.Counter(r.get('reason') for r in chosen if r['status']!='ok')),
            'groups':groups,'macro':{key:mean(groups[g]['metrics'][key] for g in GROUPS) if full else None for key in metrics},
            'weighted_diagnostic':{key:mean(r[key] for r in valid) if full else None for key in metrics},
            'zero_weight_fallbacks':sum(bool(r['selection'].get('zero_weight_mean_fallback')) for r in valid),
            'visible_prior_fill_to_five':sum(bool(r['selection'].get('original_order_fill_to_five')) for r in valid)}
    summary_path=args.cache.with_name(args.cache.name+'.summary.json')
    observation_summary=json.loads(summary_path.read_text()) if summary_path.is_file() else None
    full=all(r['defined']==1452 for r in reports.values()) and not unknown_ids and observation_summary is not None and observation_summary.get('complete_observation',False)
    report={'schema':'strict-history-same-case-baselines-v1','status':'complete' if full else 'incomplete_or_undefined',
        'methods':reports,'unknown_observed_query_ids':unknown_ids,'observer_summary':observation_summary,
        'cache_sha256':sha(args.cache),'asset_audit_sha256':sha(args.assets),'runtime_root':str(args.runtime_root),
        'runtime_source_sha256':{name:sha(module.__file__) for name,module in modules.items()},
        'missing_value_policy':'Strict full48×20 finite historical metric/rank coverage for all methods; no case skipping or per-candidate imputation. Undefined results counted on full1452 denominator.',
        'zero_weight_policy':'Weighted VUS falls back to arithmetic mean; original aggregate_prior keeps original zero-weight behavior.',
        'score_definition':'Original evaluate_one_result; top1_vus_pr_regret is max(0,oracle_top1_vus_pr-predicted_top1_vus_pr), not normalized regret.',
        'same_case_scope':'Exact20 objects returned to the main Actor, not equality of all LLM information; numeric performance baselines may use more values than the case prompt.',
        'main_mean':'Unweighted average of KDD21,N-MSL,N-SMP,SMD; weighted mean diagnostic only.',
        'no_llm_called':True,'no_encoder_called':True,'query_candidate_scores_read_during_selection':False}
    (args.output/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print(json.dumps({'status':report['status'],'defined':{k:v['defined'] for k,v in reports.items()},'output':str(args.output)}))
    if args.require_complete and not full:raise SystemExit(2)

if __name__=='__main__':main()
