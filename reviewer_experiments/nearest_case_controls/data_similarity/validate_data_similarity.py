#!/usr/bin/env python3
"""Independently verify all statistical nearest neighbors and Top1 scores on CPU."""
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import PROJECT_ROOT, read_audit
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
from statistics import mean
import time
import numpy as np
from scipy.spatial.distance import cdist

OUT=Path(__file__).resolve().parent
STRICT=Path(str(PROJECT_ROOT))
GROUP_MAP={'KDD21':'KDD21','NASA-MSL-new':'N-MSL','NASA-SMAP-new':'N-SMP','SMD':'SMD'}
GROUPS=['KDD21','N-MSL','N-SMP','SMD']

def identity(row):return re.sub(r'[^0-9A-Za-z_.-]+','_',str(row.get('sample_id') or row['file_name']))
def read(path):return [json.loads(line) for line in Path(path).open() if line.strip()]
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    start=time.monotonic();report=json.loads((OUT/'report.json').read_text());audit=read_audit(STRICT/'audit/encoder_assets.json')
    assert report['status']=='complete'
    memory=read(audit['execution_allowlist']['memory']);targets=read(audit['execution_allowlist']['benchmark'])
    matrices=np.load(OUT/'features.npz',allow_pickle=False);scaler=json.loads((OUT/'scaler.json').read_text())
    keys=scaler['feature_keys'];feature_path=Path(scaler['feature_source'])
    assert sha(feature_path)==scaler['feature_source_sha256']
    spec=importlib.util.spec_from_file_location('frozen_verification_features',feature_path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    assert keys==list(module.STAT_FEATURE_KEYS)
    transformed={};raw_checks=0
    for name,rows in [('memory',memory),('target',targets)]:
        raw=[]
        for row in rows:
            value=module.extract_statistical_features(row['time_series']);raw.append([value[k] for k in keys])
        raw=np.asarray(raw,dtype=np.float64)
        np.testing.assert_array_equal(raw,matrices[f'raw_{name}_features']);raw_checks+=len(rows)
        changed=raw.copy()
        changed[:,keys.index('length')]=np.log1p(changed[:,keys.index('length')])
        changed[:,keys.index('dominant_period')]=np.log1p(changed[:,keys.index('dominant_period')])
        np.testing.assert_array_equal(changed,matrices[f'transformed_{name}_features']);transformed[name]=changed
    mean_fit=np.mean(transformed['memory'],axis=0);std_fit=np.std(transformed['memory'],axis=0,ddof=0)
    zero=(np.ptp(transformed['memory'],axis=0)==0)|(std_fit==0)
    np.testing.assert_array_equal(mean_fit,scaler['mean']);np.testing.assert_array_equal(std_fit,scaler['std_ddof0'])
    np.testing.assert_array_equal(zero,scaler['zero_variance_columns'])
    standardized={}
    for name in ['memory','target']:
        standardized[name]=(transformed[name]-mean_fit)/np.where(zero,1.,std_fit)
        standardized[name][:,zero]=0.
        np.testing.assert_array_equal(standardized[name],matrices[f'standardized_{name}_features'])
    memory_ids=np.asarray([identity(r) for r in memory]);target_ids=np.asarray([identity(r) for r in targets])
    np.testing.assert_array_equal(memory_ids,matrices['memory_ids']);np.testing.assert_array_equal(target_ids,matrices['target_ids'])
    # Independent C implementation checks the complete 1452 x 3453 matrix.
    distances=cdist(standardized['target'],standardized['memory'],metric='euclidean')
    distances[target_ids[:,None]==memory_ids[None,:]]=np.inf
    expected_indices=distances.argmin(axis=1)
    nearest=read(OUT/'nearest_retrieval_only.jsonl');scored=read(OUT/'nearest_scored.jsonl')
    assert len(nearest)==len(scored)==len(targets)==1452 and len(memory)==3453
    by_group={g:[] for g in GROUPS}
    for i,(nr,sr,target) in enumerate(zip(nearest,scored,targets,strict=True)):
        j=int(expected_indices[i]);case=memory[j]
        assert nr['query_index']==i and nr['dataset_id']==identity(target)
        assert nr['nearest_memory_index']==j and nr['nearest_dataset_id']==identity(case)
        assert math.isclose(nr['distance'],float(distances[i,j]),rel_tol=1e-12,abs_tol=1e-12)
        assert nr['minimum_distance_tie_count']==int(np.sum(distances[i]==distances[i,j]))
        expected_top5=sorted(case['candidates'],key=lambda c:(case['candidate_ranks'][c],-case['candidate_vus_pr'][c]))[:5]
        assert sr['nearest_case_top5']==expected_top5 and sr['predicted_top_k']==expected_top5
        assert sr['selected_top1_configuration']==expected_top5[0]
        expected_value=float(target['candidate_vus_pr'][expected_top5[0]])
        oracle_id=min(target['candidates'],key=lambda c:(target['candidate_ranks'][c],-target['candidate_vus_pr'][c]))
        oracle=float(target['candidate_vus_pr'][oracle_id]);regret=max(0.,oracle-expected_value)
        assert abs(expected_value-sr['predicted_top1_vus_pr'])<1e-12
        assert abs(oracle-sr['oracle_top1_vus_pr'])<1e-12
        assert abs(regret-sr['top1_vus_pr_regret'])<1e-12
        group=GROUP_MAP[target['meta_features']['dataset_name']];assert sr['group']==group
        by_group[group].append((expected_value,regret))
    independent={g:{'n':len(values),'vus_pr':mean(v for v,r in values),'regret':mean(r for v,r in values)} for g,values in by_group.items()}
    macro=mean(x['vus_pr'] for x in independent.values());macro_regret=mean(x['regret'] for x in independent.values())
    assert abs(macro-report['macro']['predicted_top1_vus_pr'])<1e-12
    assert abs(macro_regret-report['macro']['top1_vus_pr_regret'])<1e-12
    validation={'status':'passed','cpu_seconds':time.monotonic()-start,'raw_feature_rows_recomputed':raw_checks,
        'complete_distance_matrix_shape':list(distances.shape),'nearest_neighbors_verified':1452,
        'tie_breaks_verified':'first original-memory index among equal distances',
        'top5_rankings_verified':1452,'target_top1_scores_verified':1452,'groups':independent,
        'macro_vus_pr':macro,'macro_absolute_regret':macro_regret,'report_sha256':sha(OUT/'report.json'),
        'validator_sha256':sha(__file__),'gpu_used':False}
    (OUT/'independent_validation.json').write_text(json.dumps(validation,indent=2)+'\n')
    execution=json.loads((OUT/'execution.json').read_text())
    lines=['# 数据相似性最近邻的最优配置','',
        '使用全部3453条原记忆拟合统计尺度，对1452条目标逐条寻找欧氏距离最近的案例，再取该案例原历史排名Top5。未调用编码器、LLM、GPU或训练。','',
        '| 数据组 | 样本数 | Top1 VUS-PR | 绝对regret |','|---|---:|---:|---:|']
    for group,values in independent.items():lines.append(f"| {group} | {values['n']} | {values['vus_pr']:.6f} | {values['regret']:.6f} |")
    lines.append(f'| 四组等权宏平均 | 1452 | {macro:.6f} | {macro_regret:.6f} |')
    lines+=['',f"主运行耗时{execution['total_seconds']:.2f}秒；独立验证耗时{validation['cpu_seconds']:.2f}秒。",'',
        f"完整验证了{raw_checks}条原统计特征、1452×3453距离矩阵、1452个最近邻及其Top5和目标Top1评分。",'',
        '尺度只在3453条记忆上拟合，不是内部2412训练划分。检索只排除相同dataset_id；同距离保留原记忆顺序。检索不读取候选表现、排名或meta，历史配置排名及目标表现只在最近邻确定后用于选择和评分。']
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    (OUT/'COMPLETE').write_text('CPU nearest-case baseline and independent full validation passed\n')
    print(json.dumps(validation,indent=2))
if __name__=='__main__':main()
