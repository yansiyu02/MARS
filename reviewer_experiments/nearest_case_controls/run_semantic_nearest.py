#!/usr/bin/env python3
"""Pure-text, task-unadapted pretrained-model nearest-case control."""
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import PROJECT_ROOT, RUNTIME_ROOT, read_audit, require_execution_opt_in, runtime_file
import hashlib,json,os,random,sys,time,traceback
from pathlib import Path
from statistics import mean
ROOT=Path(__file__).resolve().parent;STRICT=PROJECT_ROOT
SOURCE=RUNTIME_ROOT
sys.path.insert(0,str(SOURCE));sys.path.insert(0,str(RUNTIME_ROOT))
OUT=ROOT/'semantic_retrieval'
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
 OUT.mkdir(parents=True,exist_ok=True);assert not (OUT/'execution.json').exists(),'No overwrite'
 start=time.monotonic();execution={'status':'running','pid':os.getpid(),'gpu':os.environ['CUDA_VISIBLE_DEVICES'],'script_sha256':sha(__file__),'scope':'Only semantic nearest-case control; other experiments remain paused'};save('execution.json',execution)
 try:
  audit=read_audit(STRICT/'audit/encoder_assets.json');allowed=audit['execution_allowlist'];checked={}
  for name in ['memory','benchmark']:
   value=sha(allowed[name]);assert value==audit['assets'][name]['sha256'];checked[allowed[name]]=value
  def check(value):
   if isinstance(value,dict):
    if 'path' in value and 'sha256' in value:
     actual=sha(value['path']);assert actual==value['sha256'];checked[value['path']]=actual
    for v in value.values():check(v)
   elif isinstance(value,list):
    for v in value:check(v)
  check(audit['encoder_base_model'])
  for r in read_audit(STRICT/'audit/runtime_file_hashes.json'):assert sha(runtime_file(r['path']))==r['archive_blob_sha256']
  import numpy as np
  import torch
  import torch.nn.functional as F
  import transformers
  from transformers import AutoTokenizer,AutoModelForCausalLM
  from agentic_model_selection.data import load_benchmark
  from agentic_model_selection.evaluate import evaluate_one_result
  from selection_embed.data.features import format_text_description
  assert torch.cuda.is_available()
  free,total=torch.cuda.mem_get_info();execution['initial_free_gpu_bytes']=free
  assert free>=int(3.5*2**30),'Insufficient currently free GPU memory; do not alter another process'
  random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
  memory=load_benchmark(allowed['memory']);queries=load_benchmark(allowed['benchmark'])
  assert len(memory)==3453 and len(queries)==1452
  texts_memory=[format_text_description(d.meta_features) for d in memory];texts_queries=[format_text_description(d.meta_features) for d in queries]
  with (OUT/'texts.jsonl').open('x') as f:
   for split,items,texts in [('memory',memory,texts_memory),('target',queries,texts_queries)]:
    for i,(d,text) in enumerate(zip(items,texts)):f.write(json.dumps({'split':split,'index':i,'dataset_id':d.dataset_id,'text':text})+'\n')
  model_path=allowed['encoder_base_model']
  tokenizer=AutoTokenizer.from_pretrained(model_path,trust_remote_code=True,use_fast=False)
  if tokenizer.pad_token is None:tokenizer.pad_token=tokenizer.eos_token;tokenizer.pad_token_id=tokenizer.eos_token_id
  assert tokenizer.padding_side=='right','Last-valid-token pooling requires the audited right-padding behavior'
  model=AutoModelForCausalLM.from_pretrained(model_path,trust_remote_code=True,torch_dtype=torch.float32)
  assert not any('lora_' in name for name,_ in model.named_parameters())
  model.requires_grad_(False);model.eval();model.to(device='cuda:0',dtype=torch.bfloat16)
  assert not any(p.requires_grad for p in model.parameters())
  execution.update(model_class=type(model).__name__,torch_version=torch.__version__,transformers_version=transformers.__version__,padding_side=tokenizer.padding_side,model_path=model_path,checked_inputs=checked);save('execution.json',execution)
  def encode(texts,batch_size,split):
   blocks=[]
   with torch.no_grad():
    for begin in range(0,len(texts),batch_size):
     batch=tokenizer(texts[begin:begin+batch_size],max_length=256,padding='max_length',truncation=True,return_tensors='pt')
     batch={k:v.to('cuda:0') for k,v in batch.items()}
     result=model(input_ids=batch['input_ids'],attention_mask=batch['attention_mask'],output_hidden_states=True,return_dict=True)
     hidden=result.hidden_states[-1];last=(batch['attention_mask'].sum(dim=1)-1).long()
     pooled=hidden[torch.arange(hidden.shape[0],device=hidden.device),last].float()
     assert torch.isfinite(pooled).all() and (pooled.norm(dim=1)>0).all()
     blocks.append(F.normalize(pooled,p=2,dim=1).cpu().numpy())
     del result,hidden,pooled
     done=min(begin+batch_size,len(texts))
     if done%128==0 or done==len(texts):
      execution.update(phase=split,processed=done,elapsed_seconds=time.monotonic()-start);save('execution.json',execution);print(split,done,flush=True)
   return np.concatenate(blocks,axis=0)
  m=encode(texts_memory,8,'memory_encoding');q=encode(texts_queries,1,'query_encoding')
  assert m.shape==(3453,1024) and q.shape==(1452,1024)
  np.savez(OUT/'embeddings.npz',memory=m,queries=q,memory_ids=np.asarray([d.dataset_id for d in memory]),query_ids=np.asarray([d.dataset_id for d in queries]))
  execution['encoding_seconds']=time.monotonic()-start;execution['peak_cuda_allocated_bytes']=torch.cuda.max_memory_allocated()
  del model;torch.cuda.empty_cache()
  mids=np.asarray([d.dataset_id for d in memory]);choices=[];ties=0
  with (OUT/'choices_before_target_scoring.jsonl').open('x') as f:
   for i,query in enumerate(queries):
    scores=m@q[i];eligible=np.flatnonzero(mids!=query.dataset_id);order=eligible[np.argsort(-scores[eligible],kind='stable')][:20]
    j=int(order[0]);ties+=int(scores[order[0]]==scores[order[1]])
    case=memory[j];ranking=[c.candidate_id for c in case.ranked_candidates()[:5]]
    assert len(query.candidate_ids())==48 and set(case.candidate_ids())==set(query.candidate_ids())
    choice={'query_id':query.dataset_id,'nearest_id':case.dataset_id,'similarity':float(scores[j]),'top20_ids':[str(mids[k]) for k in order],'top20_scores':[float(scores[k]) for k in order],'ranking':ranking}
    choices.append(choice);f.write(json.dumps(choice)+'\n')
  scored=[]
  with (OUT/'per_target.jsonl').open('x') as f:
   for query,choice in zip(queries,choices):
    metrics=evaluate_one_result(query,{'top_k':[{'candidate_id':cid} for cid in choice['ranking']]},top_k=5)
    row={**choice,'file_name':query.file_name,'group':GROUPS[query.meta_features['dataset_name']],**metrics};scored.append(row);f.write(json.dumps(row)+'\n')
  fields=['predicted_top1_vus_pr','oracle_top1_vus_pr','top1_vus_pr_regret','top1_accuracy','ndcg_at_k']
  groups={g:{'n':sum(r['group']==g for r in scored),**{k:mean(r[k] for r in scored if r['group']==g) for k in fields}} for g in GROUPS.values()}
  report={'status':'completed','method':'pure_text_pretrained_qwen_nearest_case_best','targets':1452,'memory_records':3453,'candidates':48,'groups':groups,'macro':{k:mean(g[k] for g in groups.values()) for k in fields},'top1_similarity_ties':ties,'configuration':{'base_model':model_path,'task_adaptation':False,'lora':False,'learned_projection':False,'temporal_branch':False,'statistical_branch':False,'curator':False,'actor':False,'reviewer':False,'formatter':'Original format_text_description; no field sanitization','max_tokens':256,'padding':'max_length; right','pooling':'last valid token, before any projection','normalization':'L2 in float32','forward_dtype':'bfloat16','embedding_dim':1024,'memory_batch':8,'query_batch':1,'distance':'cosine similarity','ties':'original memory order','exclusion':'identical dataset_id only'},'timing_seconds':time.monotonic()-start,'inputs_sha256':checked,'texts_sha256':sha(OUT/'texts.jsonl'),'embeddings_sha256':sha(OUT/'embeddings.npz'),'script_sha256':sha(__file__),'limitations':['This is one pure-text baseline using the available task-unadapted Qwen base, not a dedicated sentence-embedding model.','Original metadata can include anomaly_rate/type_value; no newly verified label-free protocol is claimed.','No target performance is used to retrieve cases; target scores are evaluated only after choices are fixed.','No training or generative Actor/Reviewer run was performed.']}
  save('report.json',report);execution.update(status='completed',elapsed_seconds=time.monotonic()-start,report_sha256=sha(OUT/'report.json'));save('execution.json',execution);print(json.dumps(report,indent=2),flush=True)
 except BaseException:
  execution.update(status='failed',traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-start);save('execution.json',execution);raise

if __name__=='__main__':main()
