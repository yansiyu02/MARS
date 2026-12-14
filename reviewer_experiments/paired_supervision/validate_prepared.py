#!/usr/bin/env python3
"""Independent CPU verification of the frozen paired-supervision preparation."""
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import ENCODER_SOURCE, RUNTIME_ROOT, asset_path
import collections
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parent
SOURCE=ENCODER_SOURCE
ORIGINAL=Path(str(asset_path('selection_embedding_data')))
CONFIG=Path(str(asset_path('selection_embedding_experiments/checkpoints/dual_gate_loss_lambda_0/config.json')))

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()

def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def main():
    started=time.monotonic();manifest=json.loads((ROOT/'preparation_manifest.json').read_text())
    assert manifest['status']=='prepared_cpu_only' and (ROOT/'PREPARED').exists()
    assert sha(ROOT/'prepare_data.py')==manifest['script_sha256']
    original_lines=(ORIGINAL/'triplets.jsonl').read_text().splitlines(keepends=True)
    original=[json.loads(line) for line in original_lines]
    rows=[json.loads(line) for line in (ORIGINAL/'datasets.jsonl').open()]
    ids=[r['dataset_id'] for r in rows];index={identity:i for i,identity in enumerate(ids)}
    files=[r['file_name'] for r in rows];features=np.load(ROOT/'data/statistical_transformed_features.npy')
    assert sha(ROOT/'data/datasets.jsonl')==sha(ORIGINAL/'datasets.jsonl')==manifest['original_dataset_sha256']
    assert sha(ROOT/'data/triplets_preference.jsonl')==sha(ORIGINAL/'triplets.jsonl')==manifest['original_triplets_sha256']
    sys.path.insert(0,str(RUNTIME_ROOT))
    from selection_embed.data.dataset import load_benchmark_datasets,split_datasets
    objects=load_benchmark_datasets(ORIGINAL/'datasets.jsonl');original_cfg=json.loads(CONFIG.read_text())
    checks=[]
    for seed in [42,43,44]:
        split=json.loads((ROOT/f'splits/seed{seed}.json').read_text())
        actual=split_datasets(objects,train_frac=.7,val_frac=.15,seed=seed)
        for label,items in zip(['train','validation','internal_test'],actual):
            assert split[label]==[x.dataset_id for x in items]
            assert split['ordered_id_sha256'][label]==digest(split[label])
        train_ids=set(split['train']);train_indices=np.asarray([index[x] for x in split['train']])
        fit=features[train_indices];mean=fit.mean(axis=0);std=fit.std(axis=0,ddof=0);zero=(np.ptp(fit,axis=0)==0)|(std==0)
        scaler=json.loads((ROOT/f'scalers/seed{seed}.json').read_text())
        np.testing.assert_array_equal(mean,scaler['train_mean']);np.testing.assert_array_equal(std,scaler['train_std_ddof0'])
        np.testing.assert_array_equal(zero,scaler['zero_variance_columns'])
        normalized=(features-mean)/np.where(zero,1.,std);normalized[:,zero]=0
        stat_path=ROOT/f'data/triplets_statistical_seed{seed}.jsonl'
        stat_lines=stat_path.read_text().splitlines(keepends=True);stat=[json.loads(line) for line in stat_lines]
        assert len(stat)==len(original)==110496
        active=[];by_query=collections.defaultdict(list);freq=collections.Counter()
        for i,(a,b) in enumerate(zip(original,stat)):
            enabled=all(a[k] in train_ids for k in ['query_id','positive_id','negative_id'])
            assert enabled==all(b[k] in train_ids for k in ['query_id','positive_id','negative_id'])
            assert a['query_id']==b['query_id']
            if not enabled:assert stat_lines[i]==original_lines[i]
            else:
                active.append(i);by_query[a['query_id']].append(i);freq[a['query_id']]+=1
                assert b['supervision']=='statistical_similarity' and b['original_row_index']==i
                assert not any('selection_similarity' in k or 'profile_similarity' in k or k=='negative_kind' for k in b)
        pool_checks=0;relation_checks=0
        for q,positions in by_query.items():
            qi=index[q]
            eligible=np.asarray([i for i in train_indices if files[i]!=files[qi]])
            distances=np.linalg.norm(normalized[eligible]-normalized[qi],axis=1)
            ordered=sorted(zip(eligible,distances),key=lambda pair:(pair[1],ids[pair[0]]))
            count=len(ordered);positive=ordered[:math.ceil(count*.1)];negative=ordered[-math.ceil(count*.5):]
            if positive[-1][1]>=negative[0][1]:
                minimum=ordered[0][1];maximum=ordered[-1][1];assert minimum<maximum
                positive=[x for x in ordered if x[1]==minimum];negative=[x for x in ordered if x[1]==maximum]
            positive_ids={ids[x] for x,d in positive};negative_ids={ids[x] for x,d in negative}
            for position in positions:
                item=stat[position];p=item['positive_id'];n=item['negative_id']
                assert p in positive_ids and n in negative_ids and p!=n
                dp=float(np.linalg.norm(normalized[index[p]]-normalized[qi]));dn=float(np.linalg.norm(normalized[index[n]]-normalized[qi]))
                assert dp<dn
                assert math.isclose(dp,item['positive_statistical_distance'],rel_tol=1e-12,abs_tol=1e-12)
                assert math.isclose(dn,item['negative_statistical_distance'],rel_tol=1e-12,abs_tol=1e-12)
                # Full row-local RNG replay with the prescribed seed and position.
                rng=np.random.default_rng(np.random.SeedSequence([seed,position]))
                expected_p=ids[positive[int(rng.choice(len(positive)))][0]]
                expected_n=ids[negative[int(rng.choice(len(negative)))][0]]
                assert (p,n)==(expected_p,expected_n)
                relation_checks+=1
            pool_checks+=1
        replay=json.loads((ROOT/f'diagnostics/seed{seed}_cpu_loader_replay.json').read_text())
        assert replay['preference']['filtered_row_indices_before_loader']==replay['statistical']['filtered_row_indices_before_loader']
        assert replay['preference']['first_epoch_original_row_indices']==replay['statistical']['first_epoch_original_row_indices']
        for condition,triplets in [('preference',original),('statistical',stat)]:
            order=replay[condition]['first_epoch_original_row_indices'];exposed=collections.Counter(triplets[i]['query_id'] for i in order)
            assert dict(exposed)==replay[condition]['first_epoch_query_frequencies']
            config_path=ROOT/f'configs/{condition}_seed{seed}/config.json';cfg=json.loads(config_path.read_text())
            differences={k for k in cfg if cfg[k]!=original_cfg[k]}
            assert differences<={'seed','data_dir','triplets_file','output_dir'}
            expected=manifest['runs'][f'{condition}_seed{seed}']
            assert sha(config_path)==expected['config_sha256'];assert sha(Path(cfg['data_dir'])/cfg['triplets_file'])==expected['triplets_sha256']
            assert cfg['batch_size']==8 and cfg['grad_accum_steps']==2 and cfg['num_epochs']==5 and cfg['eval_every_n_steps']==200
            assert cfg['loss_type']=='multi_task' and cfg['listwise_lambda']==0
            assert expected['expected']['filtered_triplets']==len(active)
            assert expected['expected']['scheduler_num_training_steps']==62500
        checks.append({'seed':seed,'active_relations_independently_checked':relation_checks,'query_pools_independently_checked':pool_checks,
            'effective_query_frequency_sha256':digest(dict(freq)),'statistical_triplets_sha256':sha(stat_path),
            'all_masks_line_positions_and_inactive_bytes_match':True,'scaler_train_only_math_verified':True,'full_row_local_rng_replay_matches':True})
    result={'status':'passed','cpu_seconds':time.monotonic()-started,'checks':checks,
        'total_active_relations_checked':sum(x['active_relations_independently_checked'] for x in checks),
        'total_query_pools_checked':sum(x['query_pools_independently_checked'] for x in checks),
        'numpy_version':np.__version__,'preparation_manifest_sha256':sha(ROOT/'preparation_manifest.json'),
        'validator_sha256':sha(__file__),'training_or_gpu_executed':False,
        'rng_scope_clarification':'Original text padding is fixed to256. Actual training sequence equality or difference is not predicted; preserve original global RNG and verify via parent observations.'}
    (ROOT/'independent_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
