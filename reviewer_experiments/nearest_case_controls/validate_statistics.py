"""Parent-side re-extraction and direct checks, independent of baseline code."""
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import PROJECT_ROOT, RUNTIME_ROOT, read_audit
import json,sys
from pathlib import Path
from statistics import mean
import numpy as np
ROOT=Path(__file__).resolve().parent;STRICT=PROJECT_ROOT
sys.path.insert(0,str(RUNTIME_ROOT))
sys.path.insert(0,str(RUNTIME_ROOT))
from agentic_model_selection.data import load_benchmark
from selection_embed.data.features import extract_statistical_features,STAT_FEATURE_KEYS

def main():
 out=ROOT/'data_similarity';assets=read_audit(STRICT/'audit/encoder_assets.json')['execution_allowlist']
 memory=load_benchmark(assets['memory']);queries=load_benchmark(assets['benchmark'])
 report=json.loads((out/'report.json').read_text());assert report['status']=='complete'
 a=np.load(out/'features.npz');raw=[]
 assert list(a['memory_ids'])==[d.dataset_id for d in memory] and list(a['target_ids'])==[d.dataset_id for d in queries]
 for d in memory+queries:
  f=extract_statistical_features(d.time_series);raw.append([f[k] for k in STAT_FEATURE_KEYS])
 raw=np.asarray(raw,dtype=np.float64)
 np.testing.assert_array_equal(raw[:3453],a['raw_memory_features']);np.testing.assert_array_equal(raw[3453:],a['raw_target_features'])
 for key in ['length','dominant_period']:raw[:,list(STAT_FEATURE_KEYS).index(key)]=np.log1p(raw[:,list(STAT_FEATURE_KEYS).index(key)])
 mu=raw[:3453].mean(axis=0);sd=raw[:3453].std(axis=0);constant=(np.ptp(raw[:3453],axis=0)==0)|(sd==0)
 scaled=(raw-mu)/np.where(constant,1,sd);scaled[:,constant]=0
 np.testing.assert_array_equal(scaled[:3453],a['standardized_memory_features']);np.testing.assert_array_equal(scaled[3453:],a['standardized_target_features'])
 records=[json.loads(s) for s in (out/'nearest_scored.jsonl').read_text().splitlines()];assert len(records)==1452
 manual=[];rank_mismatch=0
 for i,(row,query) in enumerate(zip(records,queries)):
  difference=scaled[:3453]-scaled[3453+i];distance2=(difference*difference).sum(axis=1)
  distance2[a['memory_ids']==query.dataset_id]=np.inf
  j=int(np.argmin(distance2));assert row['nearest_memory_index']==j and row['nearest_dataset_id']==memory[j].dataset_id
  assert abs(row['distance']-float(np.sqrt(distance2[j])))<1e-12
  ranked=sorted(memory[j].candidates.values(),key=lambda p:(p.local_rank,-float(p.metrics['vus_pr'])))
  assert row['nearest_case_top5']==[p.candidate_id for p in ranked[:5]]
  rank_mismatch+=int(ranked[0].metrics['vus_pr']!=max(p.metrics['vus_pr'] for p in ranked))
  score=float(query.candidates[row['selected_top1_configuration']].metrics['vus_pr']);oracle=max(float(p.metrics['vus_pr']) for p in query.candidates.values());regret=oracle-score
  assert abs(score-row['predicted_top1_vus_pr'])<1e-12 and abs(regret-row['top1_vus_pr_regret'])<1e-12
  manual.append({'group':row['group'],'vus_pr':score,'regret':regret})
 groups={g:{'n':sum(r['group']==g for r in manual),'vus_pr':mean(r['vus_pr'] for r in manual if r['group']==g),'regret':mean(r['regret'] for r in manual if r['group']==g)} for g in report['groups']}
 macro={k:mean(g[k] for g in groups.values()) for k in ['vus_pr','regret']}
 assert abs(macro['vus_pr']-report['macro']['predicted_top1_vus_pr'])<1e-12 and abs(macro['regret']-report['macro']['top1_vus_pr_regret'])<1e-12
 result={'status':'passed','raw_feature_rows_recomputed':4905,'nearest_cases_and_target_scores_checked':1452,'historical_rank_top1_not_max_vus_count':rank_mismatch,'groups':groups,'macro':macro}
 (out/'parent_validation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
