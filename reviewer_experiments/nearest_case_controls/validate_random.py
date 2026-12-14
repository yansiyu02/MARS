"""Parent-side independent replay and manual scoring of random retrieval."""
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import PROJECT_ROOT, RUNTIME_ROOT, read_audit
import json,sys
from pathlib import Path
from statistics import mean,stdev
import numpy as np
ROOT=Path(__file__).resolve().parent;STRICT=PROJECT_ROOT
sys.path.insert(0,str(RUNTIME_ROOT))
from agentic_model_selection.data import load_benchmark

def main():
 out=ROOT/'random_retrieval';report=json.loads((out/'report.json').read_text());assert report['status']=='complete'
 allowed=read_audit(STRICT/'audit/encoder_assets.json')['execution_allowlist']
 memory=load_benchmark(allowed['memory']);queries=load_benchmark(allowed['benchmark']);ids=np.asarray([d.dataset_id for d in memory])
 top5=[[p.candidate_id for p in sorted(d.candidates.values(),key=lambda p:(p.local_rank,-float(p.metrics['vus_pr'])))[:5]] for d in memory]
 seed_means=[];seed_regrets=[];total=0
 for seed in range(42,52):
  rng=np.random.default_rng(seed);rows=[json.loads(s) for s in (out/f'scored_seed{seed}.jsonl').read_text().splitlines()];assert len(rows)==1452
  manual=[]
  for row,query in zip(rows,queries):
   indices=rng.choice(np.flatnonzero(ids!=query.dataset_id),size=20,replace=False)
   assert row['top20_memory_indices']==indices.tolist() and row['top20_ids']==[str(ids[j]) for j in indices]
   assert row['dataset_id']==query.dataset_id and row['first_case_id']==str(ids[indices[0]])
   assert row['first_case_top5']==top5[indices[0]]
   pred=float(query.candidates[top5[indices[0]][0]].metrics['vus_pr']);oracle=max(float(p.metrics['vus_pr']) for p in query.candidates.values());regret=oracle-pred
   assert abs(pred-row['predicted_top1_vus_pr'])<1e-12 and abs(regret-row['top1_vus_pr_regret'])<1e-12
   manual.append((row['group'],pred,regret));total+=1
  groups=report['per_seed'][str(seed)]['groups'];vm=mean(mean(r[1] for r in manual if r[0]==g) for g in groups);rm=mean(mean(r[2] for r in manual if r[0]==g) for g in groups)
  assert abs(vm-report['per_seed'][str(seed)]['macro']['predicted_top1_vus_pr'])<1e-12
  assert abs(rm-report['per_seed'][str(seed)]['macro']['top1_vus_pr_regret'])<1e-12
  seed_means.append(vm);seed_regrets.append(rm)
 for values,key in [(seed_means,'predicted_top1_vus_pr'),(seed_regrets,'top1_vus_pr_regret')]:
  expected=report['across_seeds']['macro'][key];assert abs(mean(values)-expected['mean'])<1e-12 and abs(stdev(values)-expected['sample_sd_ddof1'])<1e-12
 exact=[json.loads(s) for s in (out/'exact_expectation_per_target.jsonl').read_text().splitlines()];assert len(exact)==1452
 for row,query in zip(exact,queries):
  eligible=np.flatnonzero(ids!=query.dataset_id)
  expected=mean(float(query.candidates[top5[j][0]].metrics['vus_pr']) for j in eligible)
  regret=max(p.metrics['vus_pr'] for p in query.candidates.values())-expected
  assert abs(expected-row['expected_top1_vus_pr'])<1e-12 and abs(regret-row['expected_absolute_regret'])<1e-12
 check={'status':'passed','random_top20_draws_replayed':total,'target_scores_and_regrets_recomputed':total,'seeds':list(range(42,52)),'mean_vus_pr':mean(seed_means),'sample_sd_vus_pr':stdev(seed_means),'mean_regret':mean(seed_regrets),'sample_sd_regret':stdev(seed_regrets),'exact_expectation_targets_verified':1452}
 (out/'parent_validation.json').write_text(json.dumps(check,indent=2)+'\n');print(json.dumps(check,indent=2))
if __name__=='__main__':main()
