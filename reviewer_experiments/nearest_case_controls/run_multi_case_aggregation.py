#!/usr/bin/env python3
"""CPU-only aggregation of the saved raw selection-retrieval top20 cases."""
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import PROJECT_ROOT, RUNTIME_ROOT, read_audit, require_execution_opt_in, runtime_file
import hashlib,json,math,os,sys,time,traceback
from pathlib import Path
from statistics import mean
import numpy as np
ROOT=Path(__file__).resolve().parent
STRICT=PROJECT_ROOT
SOURCE=RUNTIME_ROOT
sys.path.insert(0,str(SOURCE))
OUT=ROOT/'multi_case_aggregation'
GROUP_MAP={'KDD21':'KDD21','NASA-MSL-new':'N-MSL','NASA-SMAP-new':'N-SMP','SMD':'SMD'}

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()

def save(name,data):
 path=OUT/name;tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def main():
 require_execution_opt_in()
 OUT.mkdir(parents=True,exist_ok=True)
 assert not (OUT/'execution.json').exists(),'Do not overwrite'
 start=time.monotonic();execution={'status':'running','gpu_used':False,'encoder_called':False,'actor_called':False,'reviewer_called':False,'training':False,'script_sha256':sha(__file__)}
 save('execution.json',execution)
 execution['cpu_thread_environment']={k:os.environ.get(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']}
 try:
  assets=read_audit(STRICT/'audit/encoder_assets.json');allowed=assets['execution_allowlist']
  for k in ['memory','benchmark']:assert sha(allowed[k])==assets['assets'][k]['sha256']
  for rec in read_audit(STRICT/'audit/runtime_file_hashes.json'):assert sha(runtime_file(rec['path']))==rec['archive_blob_sha256']
  base=ROOT/'selection_similarity';assert json.loads((base/'parent_validation.json').read_text())['status']=='passed'
  assert sha(base/'report.json')==json.loads((base/'execution.json').read_text())['report_sha256']
  from agentic_model_selection.data import load_benchmark
  from agentic_model_selection.evaluate import evaluate_one_result
  memory=load_benchmark(allowed['memory']);queries=load_benchmark(allowed['benchmark']);lookup={d.dataset_id:d for d in memory}
  cache=[json.loads(s) for s in (base/'decisions.jsonl').read_text().splitlines()]
  assert len(cache)==len(queries)==1452 and len(memory)==3453
  emb=np.load(base/'embeddings.npz');assert list(emb['query_ids'])==[q.dataset_id for q in queries]
  memory_embeddings=emb['memory'];query_embeddings=emb['queries'];memory_ids=emb['memory_ids']
  memory_index={str(cid):j for j,cid in enumerate(memory_ids)}
  all_choices=[];fallbacks=0;smallest_weight=float('inf');near_ties=0;max_score_check_error=0.
  with (OUT/'choices_before_target_scoring.jsonl').open('x') as f:
   for i,(row,query) in enumerate(zip(cache,queries)):
    assert row['query_id']==query.dataset_id
    similarities=memory_embeddings@query_embeddings[i]
    indices=[memory_index[cid] for cid in row['top20_ids']]
    assert len(set(indices))==20 and query.dataset_id not in row['top20_ids']
    # Check scores without replacing the original cache with BLAS-roundoff variants.
    error=float(np.max(np.abs(np.asarray(row['top20_raw_scores'])-similarities[indices])))
    max_score_check_error=max(max_score_check_error,error)
    np.testing.assert_allclose(row['top20_raw_scores'],similarities[indices],rtol=0,atol=2e-7)
    outside=np.ones(len(memory_ids),dtype=bool);outside[indices]=False;outside[memory_ids==query.dataset_id]=False
    assert float(np.max(similarities[outside]))<=float(np.min(similarities[indices]))+2e-7
    catalog=query.candidate_ids();assert len(catalog)==len(set(catalog))==48
    cases=[lookup[cid] for cid in row['top20_ids']];assert all(set(c.candidate_ids())==set(catalog) for c in cases)
    matrix=[[float(case.candidates[cid].metrics['vus_pr']) for cid in catalog] for case in cases]
    weights=[max(float(s),0) for s in row['top20_raw_scores']]
    assert np.isfinite(matrix).all() and np.isfinite(weights).all()
    total=sum(weights);smallest_weight=min(smallest_weight,min(weights));fallbacks+=int(total<=1e-12)
    average=[mean(values[j] for values in matrix) for j in range(48)]
    weighted=average if total<=1e-12 else [sum(w*values[j] for w,values in zip(weights,matrix))/total for j in range(48)]
    # Independently recompute all 96 candidate estimates with NumPy reductions.
    np.testing.assert_allclose(average,np.asarray(matrix).mean(axis=0),rtol=0,atol=1e-12)
    np.testing.assert_allclose(weighted,np.average(matrix,axis=0,weights=weights) if total>1e-12 else np.asarray(matrix).mean(axis=0),rtol=0,atol=1e-12)
    methods={}
    for name,values in [('mean_historical_vus_pr',average),('raw_similarity_weighted_vus_pr',weighted)]:
     indices=sorted(range(48),key=lambda j:(-values[j],j))
     near_ties+=int(abs(values[indices[0]]-values[indices[1]])<1e-12)
     methods[name]={'ranking':[catalog[j] for j in indices[:5]],'candidate_scores':dict(zip(catalog,values))}
    choice={'query_id':query.dataset_id,'case_ids':row['top20_ids'],'raw_weights':weights,'methods':methods}
    all_choices.append(choice);f.write(json.dumps(choice)+'\n')
    if (i+1)%128==0:
     execution.update(aggregated_queries=i+1,elapsed_seconds=time.monotonic()-start);save('execution.json',execution);print('aggregated',i+1,flush=True)
  # No target candidate performance is consulted until all choices are saved.
  scored=[]
  with (OUT/'per_target.jsonl').open('x') as f:
   for query,choice in zip(queries,all_choices):
    for name,method in choice['methods'].items():
     metrics=evaluate_one_result(query,{'top_k':[{'candidate_id':c} for c in method['ranking']]},top_k=5)
     selected=float(query.candidates[method['ranking'][0]].metrics['vus_pr']);oracle=max(float(c.metrics['vus_pr']) for c in query.candidates.values())
     assert abs(selected-metrics['predicted_top1_vus_pr'])<1e-12 and abs(oracle-selected-metrics['top1_vus_pr_regret'])<1e-12
     record={'query_id':query.dataset_id,'file_name':query.file_name,'group':GROUP_MAP[query.meta_features['dataset_name']],'method':name,'ranking':method['ranking'],**metrics}
     scored.append(record);f.write(json.dumps(record)+'\n')
  fields=['predicted_top1_vus_pr','oracle_top1_vus_pr','top1_vus_pr_regret','top1_accuracy','ndcg_at_k']
  methods={}
  for name in all_choices[0]['methods']:
   records=[r for r in scored if r['method']==name];assert len(records)==1452
   groups={g:{'n':sum(r['group']==g for r in records),**{k:mean(r[k] for r in records if r['group']==g) for k in fields}} for g in GROUP_MAP.values()}
   methods[name]={'groups':groups,'macro':{k:mean(g[k] for g in groups.values()) for k in fields}}
  old=json.loads((STRICT/'reviewer_experiments/retrieval_samecase/cpu_baselines/report.json').read_text())['methods']['same20_mean_vus_pr']['macro']
  assert abs(old['predicted_top1_vus_pr']-methods['mean_historical_vus_pr']['macro']['predicted_top1_vus_pr'])<1e-12
  report={'status':'completed_and_verified','targets':1452,'memory_rows':3453,'cases_per_target':20,'candidate_count':48,'methods':methods,'zero_weight_mean_fallbacks':fallbacks,'minimum_case_weight':smallest_weight,'top1_top2_score_gap_under_1e_minus12_count':near_ties,'verification':{'cached_raw_top20_scores_and_cutoff_checked':1452,'score_check_atol':2e-7,'maximum_score_recalculation_error':max_score_check_error,'original_cached_weights_used_unchanged':True,'candidate_estimates_recomputed_with_numpy':1452*48*2,'target_scores_and_regrets_recomputed':2904,'mean_matches_previous_E2':True},'timing_seconds':time.monotonic()-start,'weights':'max(original encoder similarity,0); no Curator fusion or min-max score rescaling','tie_breaking':'Original target candidate order','mean_formula':'sum_i P_i(a)/20','weighted_formula':'sum_i max(s_i,0)*P_i(a)/sum_i max(s_i,0); ordinary mean if sum<=1e-12','inputs_sha256':{'memory':sha(allowed['memory']),'benchmark':sha(allowed['benchmark']),'raw_case_cache':sha(base/'decisions.jsonl'),'cached_embeddings':sha(base/'embeddings.npz')},'limitations':['No new retrieval, training, Actor or Reviewer execution.','Candidate performance is read from historical memory for aggregation; target performance only after choices are fixed.','Numeric aggregation accesses the complete 20x48 historical VUS-PR table, not an identical information presentation to an Actor prompt.','Other experiments remain paused.']}
  save('report.json',report);execution.update(status='completed',seconds=time.monotonic()-start,report_sha256=sha(OUT/'report.json'));save('execution.json',execution)
  print(json.dumps(report,indent=2))
 except BaseException:
  execution.update(status='failed',traceback=traceback.format_exc());save('execution.json',execution);raise

if __name__=='__main__':main()
