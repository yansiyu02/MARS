"""Independent CPU verification of original selection-aware nearest-case outputs."""
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import PROJECT_ROOT, RUNTIME_ROOT, read_audit
import json,sys
from pathlib import Path
from statistics import mean
import numpy as np
ROOT=Path(__file__).resolve().parent
STRICT=PROJECT_ROOT
sys.path.insert(0,str(RUNTIME_ROOT))
from agentic_model_selection.data import load_benchmark

def main():
 out=ROOT/'selection_similarity'; report=json.loads((out/'report.json').read_text())
 assert report['status']=='completed'
 assets=read_audit(STRICT/'audit/encoder_assets.json')['execution_allowlist']
 memory=load_benchmark(assets['memory']);queries=load_benchmark(assets['benchmark'])
 mem={d.dataset_id:d for d in memory}
 a=np.load(out/'embeddings.npz');m=a['memory'];q=a['queries'];mids=a['memory_ids'];qids=a['query_ids']
 assert list(mids)==[d.dataset_id for d in memory] and list(qids)==[d.dataset_id for d in queries]
 assert m.shape==(3453,256) and q.shape==(1452,256) and np.isfinite(m).all() and np.isfinite(q).all()
 records=[json.loads(line) for line in (out/'per_target.jsonl').read_text().splitlines()]
 assert len(records)==1452
 manual=[];ties=0;historical_rank_vs_vus_disagreements=0
 for i,(row,query) in enumerate(zip(records,queries)):
  assert row['query_id']==query.dataset_id
  scores=m@q[i];order=np.argsort(-scores)
  eligible=[j for j in order if mids[j]!=query.dataset_id]
  expected=[str(mids[j]) for j in eligible[:20]]
  assert row['top20_ids']==expected
  assert row['nearest_id']==expected[0] and row['raw_similarity']==float(scores[eligible[0]])
  assert scores[eligible[0]]==max(scores[j] for j in eligible)
  ties+=int(scores[eligible[0]]==scores[eligible[1]])
  nearest=mem[row['nearest_id']]
  ranked=sorted(nearest.candidates.values(),key=lambda p:(p.local_rank,-float(p.metrics['vus_pr'])))
  assert row['ranking']==[p.candidate_id for p in ranked[:5]]
  historical_rank_vs_vus_disagreements+=int(ranked[0].metrics['vus_pr']!=max(p.metrics['vus_pr'] for p in ranked))
  predicted=float(query.candidates[row['ranking'][0]].metrics['vus_pr'])
  oracle=max(float(p.metrics['vus_pr']) for p in query.candidates.values())
  regret=max(0,oracle-predicted)
  assert abs(predicted-row['predicted_top1_vus_pr'])<1e-12
  assert abs(oracle-row['oracle_top1_vus_pr'])<1e-12
  assert abs(regret-row['top1_vus_pr_regret'])<1e-12
  manual.append({'group':row['group'],'vus_pr':predicted,'regret':regret})
 groups={g:{'n':sum(r['group']==g for r in manual),'vus_pr':mean(r['vus_pr'] for r in manual if r['group']==g),'regret':mean(r['regret'] for r in manual if r['group']==g)} for g in report['groups']}
 macro={k:mean(g[k] for g in groups.values()) for k in ['vus_pr','regret']}
 assert abs(macro['vus_pr']-report['macro']['predicted_top1_vus_pr'])<1e-12
 assert abs(macro['regret']-report['macro']['top1_vus_pr_regret'])<1e-12
 result={'status':'passed','all_nearest_and_top20_recomputed':1452,'all_target_scores_and_regrets_recomputed':1452,'top1_similarity_ties':ties,'historical_rank_top1_not_max_vus_count':historical_rank_vs_vus_disagreements,'groups':groups,'macro':macro}
 (out/'parent_validation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
