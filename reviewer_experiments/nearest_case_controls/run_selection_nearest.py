#!/usr/bin/env python3
"""Original selection-aware nearest case, with no Curator or generative LLM."""
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import PROJECT_ROOT, RUNTIME_ROOT, read_audit, require_execution_opt_in, runtime_file
import hashlib,json,os,random,sys,time,traceback
from pathlib import Path
from statistics import mean
ROOT=Path(__file__).resolve().parent
STRICT=PROJECT_ROOT
SOURCE=RUNTIME_ROOT
sys.path.insert(0,str(SOURCE))
OUT=ROOT/'selection_similarity'
GROUPS={'KDD21':'KDD21','NASA-MSL-new':'N-MSL','NASA-SMAP-new':'N-SMP','SMD':'SMD'}

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()

def save(name,data):
 p=OUT/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');t.replace(p)

def main():
 require_execution_opt_in()
 assert os.environ.get('CUDA_VISIBLE_DEVICES') in ['6','7']
 OUT.mkdir(parents=True,exist_ok=True)
 assert not (OUT/'execution.json').exists(),'No overwrite or resume'
 start=time.monotonic();state={'status':'running','pid':os.getpid(),'gpu':os.environ['CUDA_VISIBLE_DEVICES'],'script_sha256':sha(__file__),'scope':'Only newly authorized nearest-case control; all other experiment pauses remain in place'}
 save('execution.json',state)
 try:
  audit=read_audit(STRICT/'audit/encoder_assets.json');allowed=audit['execution_allowlist']
  for key in ['benchmark','memory','checkpoint','encoder_config']:
   assert sha(allowed[key])==audit['assets'][key]['sha256'],key
  for record in read_audit(STRICT/'audit/runtime_file_hashes.json'):
   assert sha(runtime_file(record['path']))==record['archive_blob_sha256'],record['path']
  import numpy as np
  import torch
  from agentic_model_selection.data import load_benchmark
  from agentic_model_selection.embedding_memory import DualEncoderCaseMemory
  from agentic_model_selection.evaluate import evaluate_one_result
  random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
  rows=load_benchmark(allowed['memory']);queries=load_benchmark(allowed['benchmark'])
  assert len(rows)==3453 and len(queries)==1452
  memory=DualEncoderCaseMemory(rows,checkpoint_path=allowed['checkpoint'],experiments_repo=allowed['experiments_repo'],config_path=allowed['encoder_config'],device='cuda:0',batch_size=8,projection_dim=256,dtype='bfloat16',elite_mode=False,skill_reranker=None)
  assert memory.skill_reranker is None
  with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
   checkpoint=torch.load(allowed['checkpoint'],map_location='cpu',weights_only=True,mmap=True)
  actual={n:p for n,p in memory.model.named_parameters() if p.requires_grad};stored=checkpoint['trainable_state_dict']
  assert set(actual)==set(stored) and len(stored)==268
  assert all(torch.equal(p.detach().cpu(),stored[n].to(p.dtype)) for n,p in actual.items())
  del checkpoint
  state['model_and_memory_seconds']=time.monotonic()-start;save('execution.json',state)
  encoded=[];native=memory._encode_datasets
  def capture(datasets):
   result=native(datasets)
   assert len(datasets)==1
   encoded.append(result[0].copy())
   return result
  memory._encode_datasets=capture
  decisions=[]
  with (OUT/'decisions.jsonl').open('x') as f:
   for i,query in enumerate(queries):
    cases=memory.search(query,top_m=20,exclude_dataset_id=query.dataset_id)
    assert len(cases)==20 and all(c.dataset_id!=query.dataset_id for c in cases)
    choice=cases[0]
    row={'query_id':query.dataset_id,'nearest_id':choice.dataset_id,'raw_similarity':choice.retrieval_score,'top20_ids':[c.dataset_id for c in cases],'top20_raw_scores':[c.retrieval_score for c in cases],'ranking':[c.candidate_id for c in choice.ranked_candidates[:5]]}
    assert len(query.candidate_ids())==48 and all(c in query.candidate_ids() for c in row['ranking'])
    decisions.append(row);f.write(json.dumps(row)+'\n');f.flush()
    if (i+1)%64==0:
     state.update(processed=i+1,elapsed_seconds=time.monotonic()-start);save('execution.json',state);print('retrieved',i+1,flush=True)
  np.savez(OUT/'embeddings.npz',memory=memory.embeddings,queries=np.stack(encoded),memory_ids=np.array([d.dataset_id for d in rows]),query_ids=np.array([d.dataset_id for d in queries]))
  state['retrieval_completed_seconds']=time.monotonic()-start
  state['peak_cuda_allocated_bytes']=torch.cuda.max_memory_allocated()
  # Rankings have all been persisted before target performance is used here.
  scored=[]
  with (OUT/'per_target.jsonl').open('x') as f:
   for query,choice in zip(queries,decisions):
    result=evaluate_one_result(query,{'top_k':[{'candidate_id':c} for c in choice['ranking']]},top_k=5)
    record={**choice,'file_name':query.file_name,'group':GROUPS[query.meta_features['dataset_name']],**result}
    scored.append(record);f.write(json.dumps(record)+'\n')
  fields=['predicted_top1_vus_pr','oracle_top1_vus_pr','top1_vus_pr_regret','top1_accuracy','ndcg_at_k']
  groups={g:{'n':sum(r['group']==g for r in scored),**{k:mean(r[k] for r in scored if r['group']==g) for k in fields}} for g in GROUPS.values()}
  old={}
  with (STRICT/'reviewer_experiments/retrieval_samecase/cases.observed.jsonl').open() as f:
   for line in f:
    x=json.loads(line);old[x['query_id']]=x['ordered_case_ids']
  changed=[x['query_id'] for x in decisions if set(x['top20_ids'])!=set(old[x['query_id']])]
  first_changed=sum(x['nearest_id']!=old[x['query_id']][0] for x in decisions)
  report={'status':'completed','method':'selection_similarity_raw_nearest_case_best','n_targets':1452,'memory_rows':3453,'curator':False,'actor':False,'reviewer':False,'detectors_executed':False,'trained':False,'groups':groups,'macro':{k:mean(groups[g][k] for g in groups) for k in fields},'old_e2_top20_set_mismatch_count':len(changed),'old_e2_top20_set_mismatch_ids':changed,'nearest_case_differs_from_curator_first_count':first_changed,'selection_ties':'Original np.argsort default behavior preserved','metadata':'Original historical metadata retained; no new label-free claim','checkpoint_sha256':audit['assets']['checkpoint']['sha256'],'elapsed_seconds':time.monotonic()-start}
  save('report.json',report)
  state.update(status='completed',processed=1452,elapsed_seconds=time.monotonic()-start,report_sha256=sha(OUT/'report.json'));save('execution.json',state)
  print(json.dumps(report,indent=2),flush=True)
 except BaseException:
  state.update(status='failed',traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-start);save('execution.json',state);raise

if __name__=='__main__':main()
