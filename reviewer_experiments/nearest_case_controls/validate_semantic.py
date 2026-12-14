"""Independent CPU checks of semantic embeddings, rankings, and downstream scores."""
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import PROJECT_ROOT, RUNTIME_ROOT, read_audit
import json,sys
from pathlib import Path
from statistics import mean
import numpy as np
ROOT=Path(__file__).resolve().parent;STRICT=PROJECT_ROOT;SOURCE=RUNTIME_ROOT
sys.path.insert(0,str(SOURCE));sys.path.insert(0,str(RUNTIME_ROOT))
from agentic_model_selection.data import load_benchmark
from selection_embed.data.features import format_text_description

def main():
 out=ROOT/'semantic_retrieval';report=json.loads((out/'report.json').read_text());assert report['status']=='completed'
 allowed=read_audit(STRICT/'audit/encoder_assets.json')['execution_allowlist']
 memory=load_benchmark(allowed['memory']);queries=load_benchmark(allowed['benchmark']);lookup={d.dataset_id:d for d in memory}
 texts=[json.loads(s) for s in (out/'texts.jsonl').read_text().splitlines()];assert len(texts)==4905
 for saved,d in zip(texts,memory+queries):assert saved['dataset_id']==d.dataset_id and saved['text']==format_text_description(d.meta_features)
 data=np.load(out/'embeddings.npz');m=data['memory'];q=data['queries'];ids=data['memory_ids']
 assert list(ids)==[d.dataset_id for d in memory] and list(data['query_ids'])==[d.dataset_id for d in queries]
 assert m.shape==(3453,1024) and q.shape==(1452,1024) and np.isfinite(m).all() and np.isfinite(q).all()
 np.testing.assert_allclose(np.linalg.norm(m,axis=1),1,rtol=0,atol=3e-7);np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,rtol=0,atol=3e-7)
 scored=[json.loads(s) for s in (out/'per_target.jsonl').read_text().splitlines()];assert len(scored)==1452
 checked=[];ties=0;rank_mismatch=0
 for i,(row,query) in enumerate(zip(scored,queries)):
  assert row['query_id']==query.dataset_id
  similarities=m@q[i];eligible=np.flatnonzero(ids!=query.dataset_id);order=eligible[np.argsort(-similarities[eligible],kind='stable')][:20]
  assert row['top20_ids']==[str(ids[j]) for j in order]
  assert row['nearest_id']==str(ids[order[0]]) and row['similarity']==float(similarities[order[0]])
  ties+=int(similarities[order[0]]==similarities[order[1]])
  case=lookup[row['nearest_id']];ranked=sorted(case.candidates.values(),key=lambda p:(p.local_rank,-float(p.metrics['vus_pr'])))
  assert row['ranking']==[c.candidate_id for c in ranked[:5]]
  rank_mismatch+=int(ranked[0].metrics['vus_pr']!=max(c.metrics['vus_pr'] for c in ranked))
  score=float(query.candidates[row['ranking'][0]].metrics['vus_pr']);oracle=max(float(c.metrics['vus_pr']) for c in query.candidates.values());regret=oracle-score
  assert abs(score-row['predicted_top1_vus_pr'])<1e-12 and abs(regret-row['top1_vus_pr_regret'])<1e-12
  checked.append({'group':row['group'],'vus_pr':score,'regret':regret})
 groups={g:{'n':sum(r['group']==g for r in checked),'vus_pr':mean(r['vus_pr'] for r in checked if r['group']==g),'regret':mean(r['regret'] for r in checked if r['group']==g)} for g in report['groups']}
 macro={k:mean(g[k] for g in groups.values()) for k in ['vus_pr','regret']}
 assert abs(macro['vus_pr']-report['macro']['predicted_top1_vus_pr'])<1e-12 and abs(macro['regret']-report['macro']['top1_vus_pr_regret'])<1e-12
 assert ties==report['top1_similarity_ties']
 result={'status':'passed','original_texts_checked':4905,'all_top20_and_nearest_cases_checked':1452,'all_target_scores_and_regrets_checked':1452,'top1_tie_queries':ties,'historical_rank_top1_not_max_vus_count':rank_mismatch,'groups':groups,'macro':macro}
 (out/'parent_validation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
