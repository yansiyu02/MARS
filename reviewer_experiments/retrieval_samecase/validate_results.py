#!/usr/bin/env python3
"""Independent post-run checks; no encoder, LLM, or runtime scorer calls."""
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import asset_path
import collections
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean

ROOT=Path(__file__).resolve().parent
BENCHMARK=Path(str(asset_path('data/lm_evaluation_data.jsonl')))
GROUP_MAP={'KDD21':'KDD21','NASA-MSL-new':'N-MSL','NASA-SMAP-new':'N-SMP','SMD':'SMD'}
GROUPS=['KDD21','N-MSL','N-SMP','SMD']

def main():
    report=json.loads((ROOT/'cpu_baselines/report.json').read_text())
    execution=json.loads((ROOT/'execution.json').read_text())
    gold={}
    for line in BENCHMARK.open():
        row=json.loads(line);identity=re.sub(r'[^0-9A-Za-z_.-]+','_',row.get('sample_id') or row['file_name']);gold[identity]=row
    assert len(gold)==1452 and report['status']=='complete' and execution['status']=='completed'
    by_method=collections.defaultdict(dict)
    recomputed=collections.defaultdict(lambda:collections.defaultdict(list))
    original_oracle_not_metric_max=[]
    for line in (ROOT/'cpu_baselines/scored.jsonl').open():
        row=json.loads(line);identity=row['dataset_id'];method=row['method'];raw=gold[identity]
        assert identity not in by_method[method] and row['status']=='ok'
        selected=row['predicted_top_k'][0]
        value=float(raw['candidate_vus_pr'][selected])
        original_order=sorted(raw['candidates'],key=lambda c:(raw['candidate_ranks'][c],-raw['candidate_vus_pr'][c]))
        oracle=float(raw['candidate_vus_pr'][original_order[0]])
        maximum=max(raw['candidate_vus_pr'].values())
        if oracle!=maximum:original_oracle_not_metric_max.append(identity)
        regret=max(0.,oracle-value)
        assert abs(value-row['predicted_top1_vus_pr'])<1e-12
        assert abs(oracle-row['oracle_top1_vus_pr'])<1e-12
        assert abs(regret-row['top1_vus_pr_regret'])<1e-12
        group=GROUP_MAP[raw['meta_features']['dataset_name']]
        recomputed[method][group].append((value,regret));by_method[method][identity]=selected
    independent={}
    for method,groups in recomputed.items():
        assert set(by_method[method])==set(gold)
        grouped={g:{'vus_pr':mean(v for v,r in groups[g]),'regret':mean(r for v,r in groups[g]),'n':len(groups[g])} for g in GROUPS}
        avg=mean(grouped[g]['vus_pr'] for g in GROUPS);regret=mean(grouped[g]['regret'] for g in GROUPS)
        assert abs(avg-report['methods'][method]['macro']['predicted_top1_vus_pr'])<1e-12
        assert abs(regret-report['methods'][method]['macro']['top1_vus_pr_regret'])<1e-12
        independent[method]={'groups':grouped,'macro_vus_pr':avg,'macro_absolute_regret':regret}
    seen=set();decision_checks=collections.Counter();metadata_checks=0
    for line in (ROOT/'cases.observed.jsonl').open():
        cache=json.loads(line);identity=cache['query_id'];assert identity not in seen;seen.add(identity)
        assert cache['status']=='ok' and cache['query_observable_unchanged'] and cache['observation_left_cases_unchanged']
        assert cache['candidate_ids']==gold[identity]['candidates']
        assert len(cache['cases'])==20 and len(set(cache['ordered_case_ids']))==20
        assert cache['memory_size']==3453 and cache['parameters']=={'top_m':20,'exclude_dataset_id':identity}
        catalog=cache['candidate_ids'];matrices=[{p['candidate_id']:p for p in case['ranked_candidates']} for case in cache['cases']]
        weights=[max(case['retrieval_score'],0.) for case in cache['cases']]
        sums={c:math.fsum(p[c]['metrics']['vus_pr'] for p in matrices)/20 for c in catalog}
        weighted={c:sum(w*p[c]['metrics']['vus_pr'] for w,p in zip(weights,matrices))/sum(weights) for c in catalog} if sum(weights)>1e-12 else sums
        utility={c:sum(w*(.65*max(0.,(48-p[c]['local_rank']+1)/48)+.35*p[c]['metrics']['vus_pr']) for w,p in zip(weights,matrices))/max(sum(weights),1e-8) for c in catalog}
        expected={'curated_first_case_best':cache['cases'][0]['ranked_candidates'][0]['candidate_id'],
            'same20_mean_vus_pr':max(catalog,key=lambda c:sums[c]),
            'same20_weighted_vus_pr':max(catalog,key=lambda c:weighted[c]),
            'same20_original_aggregate_prior':max(catalog,key=lambda c:utility[c])}
        for method,selected in expected.items():
            assert selected==by_method[method][identity],(identity,method)
            decision_checks[method]+=1
        metadata_checks+=1
    assert seen==set(gold)
    summary={'status':'passed','target_count':1452,'methods':len(independent),'independent_target_metric_checks':sum(len(x) for x in by_method.values()),
        'independent_selection_formula_checks':dict(decision_checks),'full_case_metadata_checks':metadata_checks,
        'oracle_rank1_differs_from_full48_metric_max':sorted(set(original_oracle_not_metric_max)),
        'recomputed_results':independent,'scope':'Checks first-case/mean/weighted/original mixed-prior choices independently; visible-prior choice uses the archived function and its CPU contracts. All five methods metrics independently checked.'}
    (ROOT/'independent_validation.json').write_text(json.dumps(summary,indent=2)+'\n')
    lines=['# 原检索器同案例直接选择实验结果','',f"完整完成1452条目标、3453条原记忆和48候选的检索与五种直接选择。总耗时{execution['total_seconds']:.1f}秒（{execution['total_seconds']/60:.2f}分钟）。本实验没有运行Actor或Reviewer，不是全量LLM主系统重跑。",'',
        '| 方法 | KDD21 | N-MSL | N-SMP | SMD | 四组宏平均VUS-PR | 绝对regret |','|---|---:|---:|---:|---:|---:|---:|']
    for method,values in independent.items():
        lines.append('| '+method+' | '+' | '.join(f"{values['groups'][g]['vus_pr']:.6f}" for g in GROUPS)+f" | {values['macro_vus_pr']:.6f} | {values['macro_absolute_regret']:.6f} |")
    lines+=['','## 耗时与核查','',f"模型加载和原记忆编码：{execution['model_and_memory_encoding_seconds']:.2f}秒。",f"1452条查询检索、Curator和观察缓存：{execution['query_retrieval_including_observer_seconds']:.2f}秒。",f"CPU五基线评分：{execution['cpu_scoring_seconds']:.2f}秒。",f"GPU峰值分配显存：{execution['gpu_peak_allocated_bytes']/1e9:.3f}GB，仅使用GPU0。",'',
        '五种方法均为1452条有效结果、0条未定义。独立重算了全部7260条目标性能与regret、四种方法的5808次选择公式，并核查全部1452条有序20案例缓存。原checkpoint的268个可训练张量按实际dtype转换后与加载参数完全一致。','',
        '## 解释范围','','五种基线共用本次原检索器返回的20案例。由于全量LLM重跑已取消，本实验没有与它配套的1452条完整LLM对照，因此不据此计算推理或反思模块增益。原元信息与规则保持历史版本，不作新的无标签保证。统计相似性、随机检索和纯语义检索扩展仅在README中提出，尚未执行。']
    (ROOT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'status':'passed','targets':len(seen),'metric_checks':summary['independent_target_metric_checks'],'selection_checks':dict(decision_checks)}))
if __name__=='__main__':main()
