#!/usr/bin/env python3
"""Replay all random draws and independently recompute every stored metric."""
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import PROJECT_ROOT, read_audit
import collections
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean,stdev
import time
import numpy as np

OUT=Path(__file__).resolve().parent
STRICT=Path(str(PROJECT_ROOT))
SEEDS=list(range(42,52));GROUPS=['KDD21','N-MSL','N-SMP','SMD']
GM={'KDD21':'KDD21','NASA-MSL-new':'N-MSL','NASA-SMAP-new':'N-SMP','SMD':'SMD'}

def read(path):return [json.loads(line) for line in Path(path).open() if line.strip()]
def identity(row):return re.sub(r'[^0-9A-Za-z_.-]+','_',str(row.get('sample_id') or row['file_name']))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def state_sha(state):return hashlib.sha256(json.dumps(state,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def ranked(row):return sorted(row['candidates'],key=lambda c:(row['candidate_ranks'][c],-row['candidate_vus_pr'][c]))

def independent_metrics(query,predicted):
    order=ranked(query);relevant=set(order[:5]);overlap=len(set(predicted)&relevant)
    selected=query['candidate_vus_pr'][predicted[0]];oracle=query['candidate_vus_pr'][order[0]]
    gain={cid:1/math.log2(query['candidate_ranks'][cid]+1) for cid in query['candidates']}
    dcg=sum(gain[c]/math.log2(i+2) for i,c in enumerate(predicted))
    ideal=sum(g/math.log2(i+2) for i,g in enumerate(sorted(gain.values(),reverse=True)[:5]))
    return {'predicted_top1_vus_pr':selected,'oracle_top1_vus_pr':oracle,'top1_vus_pr_regret':max(0.,oracle-selected),
        'top1_accuracy':float(predicted[0]==order[0]),'hit_at_k':float(overlap>0),'overlap_at_k':overlap/5,
        'jaccard_at_k':overlap/len(set(predicted)|relevant),'ndcg_at_k':dcg/ideal,
        'mrr':next((1/(i+1) for i,c in enumerate(predicted) if c in relevant),0.)}


def main():
    start=time.monotonic();audit=read_audit(STRICT/'audit/encoder_assets.json')
    report=json.loads((OUT/'report.json').read_text());sampling=json.loads((OUT/'sampling_manifest.json').read_text())
    assert report['status']=='complete' and report['seeds']==SEEDS
    memory=read(audit['execution_allowlist']['memory']);targets=read(audit['execution_allowlist']['benchmark'])
    memory_ids=np.asarray([identity(r) for r in memory]);target_ids=[identity(r) for r in targets]
    assert len(memory)==3453 and len(targets)==1452 and len(set(memory_ids))==3453
    memory_top5=[ranked(case)[:5] for case in memory];first=[x[0] for x in memory_top5]
    seen_scores=0;seen_draws=0;independent={}
    for seed in SEEDS:
        samples=read(OUT/f'samples_seed{seed}.jsonl');scores=read(OUT/f'scored_seed{seed}.jsonl')
        assert len(samples)==len(scores)==1452
        assert sha(OUT/f'samples_seed{seed}.jsonl')==sampling['samples'][str(seed)]['sha256']
        assert sha(OUT/f'scored_seed{seed}.jsonl')==report['scored_file_sha256'][str(seed)]
        rng=np.random.default_rng(seed);assert state_sha(rng.bit_generator.state)==sampling['samples'][str(seed)]['rng_initial_state_sha256']
        grouped={g:[] for g in GROUPS}
        for i,(sample,score,query) in enumerate(zip(samples,scores,targets,strict=True)):
            eligible=np.flatnonzero(memory_ids!=target_ids[i])
            indices=[int(x) for x in rng.choice(eligible,size=20,replace=False)]
            ids=[str(memory_ids[x]) for x in indices]
            assert sample['seed']==seed and sample['query_index']==i and sample['dataset_id']==target_ids[i]
            assert sample['top20_memory_indices']==indices and sample['top20_ids']==ids and len(set(ids))==20
            assert target_ids[i] not in ids and sample['first_case_id']==ids[0] and sample['first_memory_index']==indices[0]
            assert score['top20_ids']==ids and score['top20_memory_indices']==indices
            expected_top5=memory_top5[indices[0]]
            assert score['first_case_top5']==expected_top5 and score['predicted_top_k']==expected_top5
            assert score['selected_top1_configuration']==expected_top5[0] and score['status']=='ok'
            assert score['oracle_top_k']==ranked(query)[:5]
            assert score['predicted_top1_oracle_rank']==query['candidate_ranks'][expected_top5[0]]
            expected=independent_metrics(query,expected_top5)
            for key,value in expected.items():assert math.isclose(value,score[key],rel_tol=1e-12,abs_tol=1e-12),(seed,i,key)
            group=GM[query['meta_features']['dataset_name']];assert score['group']==group;grouped[group].append(expected)
            seen_draws+=1;seen_scores+=1
        assert state_sha(rng.bit_generator.state)==sampling['samples'][str(seed)]['rng_final_state_sha256']
        metrics=list(grouped[GROUPS[0]][0])
        groups={g:{m:mean(r[m] for r in grouped[g]) for m in metrics} for g in GROUPS}
        macro={m:mean(groups[g][m] for g in GROUPS) for m in metrics}
        for g in GROUPS:
            assert report['per_seed'][str(seed)]['groups'][g]['n']==len(grouped[g])
            for m in metrics:assert abs(groups[g][m]-report['per_seed'][str(seed)]['groups'][g][m])<1e-12
        for m in metrics:assert abs(macro[m]-report['per_seed'][str(seed)]['macro'][m])<1e-12
        independent[str(seed)]={'groups':groups,'macro':macro}
    for metric,claimed in report['across_seeds']['macro'].items():
        values=[independent[str(seed)]['macro'][metric] for seed in SEEDS]
        assert abs(mean(values)-claimed['mean'])<1e-12
        assert abs(stdev(values)-claimed['sample_sd_ddof1'])<1e-12
    for group in GROUPS:
        for metric,claimed in report['across_seeds']['groups'][group].items():
            values=[independent[str(seed)]['groups'][group][metric] for seed in SEEDS]
            assert abs(mean(values)-claimed['mean'])<1e-12 and abs(stdev(values)-claimed['sample_sd_ddof1'])<1e-12
    frequency=json.loads((OUT/'memory_first_configuration_frequency.json').read_text())
    assert frequency['counts']==dict(collections.Counter(first)) and sum(frequency['counts'].values())==3453
    expected_rows=read(OUT/'exact_expectation_per_target.jsonl');groups={g:[] for g in GROUPS}
    for i,(query,stored) in enumerate(zip(targets,expected_rows,strict=True)):
        eligible=[j for j in range(3453) if memory_ids[j]!=target_ids[i]]
        # Direct case-by-case sum, independent of the frequency-weighted code.
        values=[query['candidate_vus_pr'][first[j]] for j in eligible]
        oracle=query['candidate_vus_pr'][ranked(query)[0]]
        expected_vus=mean(values);expected_regret=mean(max(0.,oracle-v) for v in values)
        assert stored['dataset_id']==target_ids[i] and stored['eligible_memory_cases']==len(eligible)
        assert math.isclose(expected_vus,stored['expected_top1_vus_pr'],rel_tol=1e-12,abs_tol=1e-12)
        assert math.isclose(expected_regret,stored['expected_absolute_regret'],rel_tol=1e-12,abs_tol=1e-12)
        groups[GM[query['meta_features']['dataset_name']]].append((expected_vus,expected_regret))
    expected_group={g:{'expected_top1_vus_pr':mean(v for v,r in rows),'expected_absolute_regret':mean(r for v,r in rows)} for g,rows in groups.items()}
    expected_macro={key:mean(expected_group[g][key] for g in GROUPS) for key in ['expected_top1_vus_pr','expected_absolute_regret']}
    for key,value in expected_macro.items():assert abs(value-report['exact_uniform_case_expectation']['macro'][key])<1e-12
    validation={'status':'passed','cpu_seconds':time.monotonic()-start,'random_draws_replayed':seen_draws,
        'sampled_target_metrics_independently_verified':seen_scores,'metrics_per_score':9,
        'all_seed_group_macro_means_and_sample_sd_verified':True,'exact_expectation_targets_verified_by_casewise_sum':1452,
        'exact_uniform_case_expectation':expected_macro,'report_sha256':sha(OUT/'report.json'),
        'validator_sha256':sha(__file__),'gpu_used':False}
    (OUT/'independent_validation.json').write_text(json.dumps(validation,indent=2)+'\n')
    execution=json.loads((OUT/'execution.json').read_text())
    vu=report['across_seeds']['macro']['predicted_top1_vus_pr'];rg=report['across_seeds']['macro']['top1_vus_pr_regret']
    lines=['# 均匀随机检索案例的首选配置','',
        '原3453条记忆、1452条目标和48候选。seed42–51各自使用default_rng，逐目标无放回抽20例，选择抽样顺序第一例的原历史排名Top5。所有抽样先保存，之后才读取候选绩效评分。','',
        '| seed | KDD21 VUS-PR | N-MSL VUS-PR | N-SMP VUS-PR | SMD VUS-PR | 宏平均VUS-PR | 绝对regret |','|---|---:|---:|---:|---:|---:|---:|']
    for seed in SEEDS:
        r=independent[str(seed)]
        lines.append(f'| {seed} | '+' | '.join(f"{r['groups'][g]['predicted_top1_vus_pr']:.6f}" for g in GROUPS)+f" | {r['macro']['predicted_top1_vus_pr']:.6f} | {r['macro']['top1_vus_pr_regret']:.6f} |")
    lines+=['',f"10seed宏平均：VUS-PR={vu['mean']:.6f} ± {vu['sample_sd_ddof1']:.6f}；绝对regret={rg['mean']:.6f} ± {rg['sample_sd_ddof1']:.6f}。标准差为seed间样本标准差（ddof=1）。",'',
        f"同方法的精确期望：VUS-PR={expected_macro['expected_top1_vus_pr']:.6f}，绝对regret={expected_macro['expected_absolute_regret']:.6f}。",'',
        '精确期望对3453个记忆案例均匀加权，再取各案例的首选配置；不同配置因其案例出现次数而权重不同。这不是均匀随机选择48个候选配置，也不是另外一项随机配置实验。','',
        f"主运行耗时{execution['total_seconds']:.2f}秒，独立验证耗时{validation['cpu_seconds']:.2f}秒。完整重放14520次有序抽样，独立核验14520条评分的9个指标、各seed分组/宏平均和ddof1标准差，并以逐案例求和核验1452条精确期望。全程CPU，不调用编码器、LLM或训练。"]
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    (OUT/'COMPLETE').write_text('10-seed random-case baseline and independent full validation passed\n')
    print(json.dumps(validation,indent=2))
if __name__=='__main__':main()
