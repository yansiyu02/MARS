#!/usr/bin/env python3
"""Prepare train-only statistical triplets while preserving the original loader contract."""
from __future__ import annotations
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import ENCODER_SOURCE, PROJECT_ROOT, RUNTIME_ROOT, asset_path, require_file
import argparse
import collections
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import sys
import time
import numpy as np

WORK=Path(str(PROJECT_ROOT))
ROOT=PROJECT_ROOT/'reviewer_experiments/paired_supervision'
SOURCE=ENCODER_SOURCE
ORIGINAL=Path(str(asset_path('selection_embedding_data')))
ORIGINAL_CONFIG=Path(str(asset_path('selection_embedding_experiments/checkpoints/dual_gate_loss_lambda_0/config.json')))
ROLE_KEYS=('query_id','positive_id','negative_id')


def sha_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()


def json_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n');temp.replace(path)


def load_feature_module():
    path=RUNTIME_ROOT / 'selection_embed/data/features.py'
    spec=importlib.util.spec_from_file_location('historical_signal_features',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def observed_features(records,module):
    # Intentionally access only the observed signal. Neither metadata nor
    # candidate performance enters this function.
    extracted=[module.extract_statistical_features(r['time_series']) for r in records]
    values=np.asarray([[features[key] for key in module.STAT_FEATURE_KEYS]
                        for features in extracted],dtype=np.float64)
    for key in ('length','dominant_period'):
        col=module.STAT_FEATURE_KEYS.index(key)
        if np.any(values[:,col]<0):raise ValueError('Negative value before log1p: '+key)
        values[:,col]=np.log1p(values[:,col])
    if not np.isfinite(values).all():raise ValueError('Nonfinite original signal features: no imputation permitted')
    return values


class StatisticalSampler:
    def __init__(self,ids,file_names,features,train_ids,seed):
        self.ids=list(ids);self.files=list(file_names);self.seed=seed
        self.index={name:i for i,name in enumerate(ids)}
        if len(self.index)!=len(ids):raise ValueError('Duplicate dataset IDs')
        self.train_ids=list(train_ids);self.train_indices=np.asarray([self.index[name] for name in train_ids])
        train=features[self.train_indices]
        self.mean=train.mean(axis=0);self.std=train.std(axis=0,ddof=0)
        self.zero=(np.ptp(train,axis=0)==0)|(self.std==0)
        denominator=np.where(self.zero,1.,self.std)
        self.normalized=(features-self.mean)/denominator
        self.normalized[:,self.zero]=0.
        if not np.isfinite(self.normalized).all():raise ValueError('Nonfinite standardized features')
        self.pools={};self.pool_records=[]
        lexical=np.asarray(self.ids,dtype=str)
        for query_id in train_ids:
            qi=self.index[query_id]
            eligible=np.asarray([i for i in self.train_indices if self.files[i]!=self.files[qi]],dtype=np.int64)
            if len(eligible)<2:raise ValueError('Fewer than two different-file training candidates for '+query_id)
            distance=np.sqrt(np.sum((self.normalized[eligible]-self.normalized[qi])**2,axis=1))
            order=np.lexsort((lexical[eligible],distance));eligible=eligible[order];distance=distance[order]
            n=len(eligible);npool=max(1,math.ceil(.1*n));nnegative=max(1,math.ceil(.5*n))
            positive=eligible[:npool];negative=eligible[-nnegative:]
            pd=distance[:npool];nd=distance[-nnegative:]
            fallback=False
            if float(pd[-1])>=float(nd[0]):
                fallback=True
                if not float(distance[0])<float(distance[-1]):
                    raise ValueError('All eligible distances equal for '+query_id+'; stop both conditions')
                positive=eligible[distance==distance[0]];negative=eligible[distance==distance[-1]]
                pd=distance[distance==distance[0]];nd=distance[distance==distance[-1]]
            assert float(pd[-1])<float(nd[0])
            self.pools[query_id]=(positive,negative,pd,nd)
            self.pool_records.append({'query_id':query_id,'eligible_count':n,
                'positive_pool_size':len(positive),'negative_pool_size':len(negative),
                'positive_distance_min':float(pd[0]),'positive_distance_max':float(pd[-1]),
                'negative_distance_min':float(nd[0]),'negative_distance_max':float(nd[-1]),
                'minimum_strict_gap':float(nd[0]-pd[-1]),'extreme_pool_fallback':fallback,
                'positive_pool_ids_sha256':json_sha([self.ids[i] for i in positive]),
                'negative_pool_ids_sha256':json_sha([self.ids[i] for i in negative])})
    def sample(self,query_id,original_row_index):
        # A local stream depends only on split seed and original row position.
        rng=np.random.default_rng(np.random.SeedSequence([self.seed,original_row_index]))
        positive,negative,pd,nd=self.pools[query_id]
        pi=int(rng.integers(len(positive)));ni=int(rng.integers(len(negative)))
        p=self.ids[int(positive[pi])];n=self.ids[int(negative[ni])]
        p_dist=float(pd[pi]);n_dist=float(nd[ni])
        assert p!=n and p_dist<n_dist
        return p,n,p_dist,n_dist


def active_mask(triplets,train_ids):
    allowed=set(train_ids)
    return [all(t[k] in allowed for k in ROLE_KEYS) for t in triplets]


def statistical_row(original,sampler,row_index):
    p,n,dp,dn=sampler.sample(original['query_id'],row_index)
    result={k:v for k,v in original.items() if 'selection_similarity' not in k and 'profile_similarity' not in k and k!='negative_kind'}
    result.update(positive_id=p,negative_id=n,supervision='statistical_similarity',
                  positive_statistical_distance=dp,negative_statistical_distance=dn,
                  statistical_distance_gap=dn-dp,original_row_index=row_index)
    return result


def loader_order_and_collisions(triplets,mask,seed,file_by_id):
    import torch
    from torch.utils.data import DataLoader
    shuffled=list(range(len(triplets)));random.Random(seed).shuffle(shuffled)
    filtered=[i for i in shuffled if mask[i]]
    # Diagnostic only: preserve DataLoader's default GLOBAL CPU Torch RNG path.
    # No generator or padding is passed. This state is not claimed to equal the
    # actual training state after model initialization; the launcher observes it.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        loader=DataLoader(filtered,batch_size=8,shuffle=True,drop_last=True)
        batches=[batch.tolist() for batch in loader]
    exposures=collections.Counter();candidate_duplicate_slots=0;positive_collisions=0
    query_self_candidates=0;query_duplicate_slots=0;batches_candidate_duplicates=0
    flat=[]
    for batch in batches:
        triples=[triplets[i] for i in batch]
        queries=[t['query_id'] for t in triples]
        positives=[t['positive_id'] for t in triples]
        negatives=[t['negative_id'] for t in triples]
        candidates=positives+negatives;count=collections.Counter(candidates)
        duplicates=len(candidates)-len(count)
        candidate_duplicate_slots+=duplicates;batches_candidate_duplicates+=int(duplicates>0)
        positive_collisions+=sum(count[p]>1 for p in positives)
        query_self_candidates+=sum(q in count for q in queries)
        query_duplicate_slots+=len(queries)-len(set(queries));exposures.update(queries);flat.extend(batch)
    anchors=8*len(batches);candidate_slots=16*len(batches)
    return {'filtered_row_indices_before_loader':filtered,'first_epoch_original_row_indices':flat,
        'filtered_query_sequence_sha256':json_sha([triplets[i]['query_id'] for i in filtered]),
        'first_epoch_query_sequence_sha256':json_sha([triplets[i]['query_id'] for i in flat]),
        'first_epoch_query_frequencies':dict(sorted(exposures.items())),
        'diagnostics':{'mode':'CPU replay with default DataLoader global RNG manually seeded before iteration; not actual model-training exposure',
            'global_cpu_seed':seed,'generator_argument':None,'padding':False,'batch_size':8,'batches':len(batches),'anchors':anchors,
            'dropped_rows':len(filtered)-len(flat),'dropped_original_row_indices':sorted(set(filtered)-set(flat)),
            'candidate_duplicate_slots':candidate_duplicate_slots,'candidate_duplicate_slot_rate':candidate_duplicate_slots/candidate_slots,
            'batches_with_candidate_duplicates':batches_candidate_duplicates,
            'anchors_whose_positive_id_occurs_elsewhere_in_infonce_pool':positive_collisions,
            'positive_id_false_negative_collision_rate':positive_collisions/anchors,
            'anchors_with_own_query_id_in_candidate_pool':query_self_candidates,
            'query_self_candidate_rate':query_self_candidates/anchors,
            'query_duplicate_slots':query_duplicate_slots,'query_duplicate_slot_rate':query_duplicate_slots/anchors}}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output-root',type=Path,default=ROOT);args=parser.parse_args()
    output=args.output_root.resolve()
    if output!=ROOT:raise ValueError('Output must stay in the approved paired_supervision directory')
    if (output/'PREPARED').exists():raise ValueError('Refusing to overwrite frozen prepared data')
    require_file(ORIGINAL / 'datasets.jsonl', 'paired-supervision source datasets')
    require_file(ORIGINAL / 'triplets.jsonl', 'paired-supervision source triplets')
    require_file(ORIGINAL_CONFIG, 'explicit original encoder configuration')
    output.mkdir(parents=True,exist_ok=True);(output/'data').mkdir(exist_ok=True)
    began=time.monotonic();events=[]
    def progress(event,**fields):
        entry={'event':event,'elapsed_cpu_seconds':time.monotonic()-began,**fields};events.append(entry)
        write_json(output/'preparation_progress.json',{'events':events});print(json.dumps(entry),flush=True)
    original_dataset=ORIGINAL/'datasets.jsonl';original_triplets=ORIGINAL/'triplets.jsonl'
    dataset_bytes_sha=sha_file(original_dataset);triplet_bytes_sha=sha_file(original_triplets)
    raw_lines=original_triplets.read_text().splitlines(keepends=True)
    trips=[json.loads(line) for line in raw_lines]
    records=[json.loads(line) for line in original_dataset.open()]
    assert len(records)==3453 and len(trips)==110496
    sys.path.insert(0,str(RUNTIME_ROOT))
    from selection_embed.data.dataset import load_benchmark_datasets,split_datasets
    dataset_objects=load_benchmark_datasets(original_dataset)
    module=load_feature_module();features=observed_features(records,module)
    ids=[r['dataset_id'] for r in records];files=[r['file_name'] for r in records];file_by_id=dict(zip(ids,files))
    assert len(set(ids))==3453
    np.save(output/'data/statistical_transformed_features.npy',features)
    for name,target in [('datasets.jsonl',original_dataset),('triplets_preference.jsonl',original_triplets)]:
        link=output/'data'/name
        if link.is_symlink():
            if link.resolve()!=target:raise ValueError('Wrong existing link '+str(link))
        elif link.exists():raise FileExistsError(link)
        else:link.symlink_to(target)
    original_cfg=json.loads(ORIGINAL_CONFIG.read_text())
    perturbed=[]
    for record in records:
        item=dict(record)
        item['ranked_candidates']=[{'candidate_id':'perturbed_label','metrics':{'vus_pr':-999.},'local_rank':-7}]
        item['top_candidates']=['perturbed_label']
        item['meta_features']=dict(record.get('meta_features',{}),anomaly_rate=12345.,type_value='PERTURBED',
            anomaly_ratio_proxy=-999.,trend='PERTURBED',seasonal='PERTURBED',stationary='PERTURBED')
        perturbed.append(item)
    perturbed_features=observed_features(perturbed,module)
    if not np.array_equal(features,perturbed_features):raise ValueError('Feature extraction accessed candidate/anomaly labels')
    progress('features_and_label_perturbation_checked',records=3453,keys=module.STAT_FEATURE_KEYS)
    summaries=[]
    for seed in [42,43,44]:
        train,val,test=split_datasets(dataset_objects,train_frac=.7,val_frac=.15,seed=seed)
        split={'seed':seed,'train':[r.dataset_id for r in train],'validation':[r.dataset_id for r in val],'internal_test':[r.dataset_id for r in test]}
        split['ordered_id_sha256']={name:json_sha(split[name]) for name in ['train','validation','internal_test']}
        write_json(output/f'splits/seed{seed}.json',split)
        mask=active_mask(trips,split['train']);sampler=StatisticalSampler(ids,files,features,split['train'],seed)
        scaler={'seed':seed,'keys':module.STAT_FEATURE_KEYS,'fixed_log1p_columns':['length','dominant_period'],
            'train_mean':sampler.mean.tolist(),'train_std_ddof0':sampler.std.tolist(),
            'zero_variance_columns':sampler.zero.tolist(),'zero_variance_output':0.,'fit_order_sha256':split['ordered_id_sha256']['train'],
            'metric':'Euclidean after train-only mean/std standardization','no_clipping':True}
        write_json(output/f'scalers/seed{seed}.json',scaler)
        ppath=output/f'diagnostics/seed{seed}_pools.jsonl';ppath.parent.mkdir(parents=True,exist_ok=True)
        with ppath.open('w') as f:
            for row in sampler.pool_records:f.write(json.dumps(row,allow_nan=False)+'\n')
        stat=list(trips);active_relations=[];gaps=[]
        for i,enabled in enumerate(mask):
            if enabled:
                stat[i]=statistical_row(trips[i],sampler,i)
                p,n,dp,dn=sampler.sample(trips[i]['query_id'],i)
                # Independently perturb all old triplet similarity/kind metadata.
                altered=dict(trips[i],positive_selection_similarity=-999.,negative_selection_similarity=999.,
                    negative_profile_similarity=1e30,negative_kind='PERTURBED')
                check=statistical_row(altered,sampler,i)
                assert (p,n,dp,dn)==(check['positive_id'],check['negative_id'],check['positive_statistical_distance'],check['negative_statistical_distance'])
                assert not any('selection_similarity' in k or 'profile_similarity' in k or k=='negative_kind' for k in stat[i])
                active_relations.append((trips[i]['query_id'],p,n));gaps.append(dn-dp)
        statmask=active_mask(stat,split['train']);assert mask==statmask
        assert [t['query_id'] for t in trips]==[t['query_id'] for t in stat]
        stat_path=output/f'data/triplets_statistical_seed{seed}.jsonl'
        with stat_path.open('w') as f:
            for i,row in enumerate(stat):
                f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n' if mask[i] else raw_lines[i])
        saved_lines=stat_path.read_text().splitlines(keepends=True)
        assert len(saved_lines)==len(raw_lines)
        assert all(saved_lines[i]==raw_lines[i] for i in range(len(mask)) if not mask[i])
        pref_freq=collections.Counter(t['query_id'] for t,m in zip(trips,mask) if m)
        stat_freq=collections.Counter(t['query_id'] for t,m in zip(stat,mask) if m)
        assert pref_freq==stat_freq
        write_json(output/f'diagnostics/seed{seed}_query_frequencies.json',{'seed':seed,'preference':dict(sorted(pref_freq.items())),
            'statistical':dict(sorted(stat_freq.items())),'sha256':json_sha(dict(pref_freq))})
        pref_order=loader_order_and_collisions(trips,mask,seed,file_by_id)
        stat_order=loader_order_and_collisions(stat,statmask,seed,file_by_id)
        assert pref_order['filtered_row_indices_before_loader']==stat_order['filtered_row_indices_before_loader']
        assert pref_order['filtered_query_sequence_sha256']==stat_order['filtered_query_sequence_sha256']
        assert pref_order['first_epoch_query_sequence_sha256']==stat_order['first_epoch_query_sequence_sha256']
        assert pref_order['first_epoch_query_frequencies']==stat_order['first_epoch_query_frequencies']
        write_json(output/f'diagnostics/seed{seed}_cpu_loader_replay.json',{'preference':pref_order,'statistical':stat_order,
            'scope':'Fixed CPU global-RNG diagnostic only; actual training five-epoch batch exposure is observed by parent launcher, not forced to match.'})
        n=sum(mask);batches=n//8
        config_paths={}
        for condition,triplet_file in [('preference','triplets_preference.jsonl'),('statistical',stat_path.name)]:
            cfg=dict(original_cfg,seed=seed,data_dir=str(output/'data'),triplets_file=triplet_file,
                     output_dir=str(output/f'runs/{condition}_seed{seed}'))
            differences={k:{'original':original_cfg.get(k),'prepared':v} for k,v in cfg.items() if original_cfg.get(k)!=v}
            assert set(differences)<= {'seed','data_dir','triplets_file','output_dir'}
            path=output/f'configs/{condition}_seed{seed}/config.json';write_json(path,cfg)
            write_json(path.with_name('config_diff.json'),differences);config_paths[condition]=str(path)
        duplicates=len(active_relations)-len(set(active_relations))
        positive_counts=collections.Counter((q,p) for q,p,n in active_relations)
        negative_counts=collections.Counter((q,n) for q,p,n in active_relations)
        summary={'seed':seed,'split_counts':[len(train),len(val),len(test)],'full_triplet_rows':len(trips),
            'filtered_triplets':n,'query_count':len(pref_freq),'query_frequency_min':min(pref_freq.values()),'query_frequency_max':max(pref_freq.values()),
            'query_frequency_sha256':json_sha(dict(pref_freq)),'filtered_query_sequence_sha256':pref_order['filtered_query_sequence_sha256'],
            'filter_mask_sha256':json_sha(mask),'scheduler_num_training_steps':min(len(trips),100000)//8*5,
            'loader_batches_per_epoch':batches,'global_batch_steps_5epochs':batches*5,'optimizer_updates_5epochs':math.ceil(batches/2)*5,
            'optimizer_updates_per_epoch':math.ceil(batches/2),'periodic_validation_count':batches*5//200,
            'batch_size':8,'grad_accum_steps':2,'epochs':5,'eval_every_n_steps':200,
            'triplets_dropped_per_epoch':n%8,'config_paths':config_paths,
            'statistical_data_path':str(stat_path),'statistical_data_sha256':sha_file(stat_path),
            'pool_fallback_query_count':sum(r['extreme_pool_fallback'] for r in sampler.pool_records),
            'positive_pool_sizes':{'min':min(r['positive_pool_size'] for r in sampler.pool_records),'max':max(r['positive_pool_size'] for r in sampler.pool_records)},
            'negative_pool_sizes':{'min':min(r['negative_pool_size'] for r in sampler.pool_records),'max':max(r['negative_pool_size'] for r in sampler.pool_records)},
            'distance_gap_quantiles':dict(zip(['min','p01','median','p99','max'],np.quantile(gaps,[0,.01,.5,.99,1]).tolist())),
            'duplicate_statistical_triplets':duplicates,'duplicate_statistical_triplet_fraction':duplicates/n,
            'repeated_query_positive_fraction':(n-len(positive_counts))/n,'repeated_query_negative_fraction':(n-len(negative_counts))/n,
            'positive_negative_same_id_count':sum(p==neg for q,p,neg in active_relations),
            'same_file_query_positive_count':sum(file_by_id[q]==file_by_id[p] for q,p,n in active_relations),
            'same_file_query_negative_count':sum(file_by_id[q]==file_by_id[n] for q,p,n in active_relations),
            'active_relation_sha256':json_sha(active_relations),
            'label_perturbation_test':{'original_and_perturbed_signal_features_bitwise_equal':True,'candidate_and_anomaly_records_perturbed':3453,
                'old_triplet_similarity_and_kind_perturbation_relations_checked':n,'sampler_input_scope':'IDs, exact file_name, transformed signal features, train IDs, seed and raw row position only'},
            'cpu_loader_collisions':{'preference':pref_order['diagnostics'],'statistical':stat_order['diagnostics']}}
        summaries.append(summary);write_json(output/f'diagnostics/seed{seed}_summary.json',summary)
        progress('seed_prepared',seed=seed,filtered_triplets=n,pool_fallback_queries=summary['pool_fallback_query_count'])
    assert sha_file(output/'data/datasets.jsonl')==dataset_bytes_sha
    assert sha_file(output/'data/triplets_preference.jsonl')==triplet_bytes_sha
    run_lookup={}
    budget_keys=['filtered_triplets','full_triplet_rows','loader_batches_per_epoch','global_batch_steps_5epochs',
                 'optimizer_updates_per_epoch','optimizer_updates_5epochs','scheduler_num_training_steps',
                 'periodic_validation_count','batch_size','grad_accum_steps','epochs','eval_every_n_steps',
                 'triplets_dropped_per_epoch','query_frequency_sha256','filtered_query_sequence_sha256','filter_mask_sha256']
    for summary in summaries:
        for condition in ['preference','statistical']:
            key=f"{condition}_seed{summary['seed']}"
            cfg_path=Path(summary['config_paths'][condition]);cfg=json.loads(cfg_path.read_text())
            run_lookup[key]={'condition':condition,'seed':summary['seed'],'config_path':str(cfg_path),
                'config_sha256':sha_file(cfg_path),'output_dir':cfg['output_dir'],
                'triplets_path':str(Path(cfg['data_dir'])/cfg['triplets_file']),
                'triplets_sha256':triplet_bytes_sha if condition=='preference' else summary['statistical_data_sha256'],
                'expected':{field:summary[field] for field in budget_keys}}
    report={'status':'prepared_cpu_only','configuration_origin':'newly_generated_not_historical_evidence','runs':run_lookup,'source':str(RUNTIME_ROOT),'source_features_sha256':sha_file(RUNTIME_ROOT / 'selection_embed/data/features.py'),
        'source_trainer_sha256':sha_file(RUNTIME_ROOT / 'selection_embed/training/trainer.py'),'source_config_sha256':sha_file(ORIGINAL_CONFIG),
        'original_dataset_sha256':dataset_bytes_sha,'original_triplets_sha256':triplet_bytes_sha,
        'script_sha256':sha_file(__file__),'seeds':summaries,
        'statistical_rule':{'feature_keys':module.STAT_FEATURE_KEYS,'log1p':['length','dominant_period'],'fit':'internal train only, mean/std ddof0',
            'zero_variance':'constant columns explicitly set to zero','distance':'Euclidean','candidate_scope':'internal train and exact file_name differs from query',
            'positive_pool':'nearest ceil(10% * eligible_count)','negative_pool':'farthest ceil(50% * eligible_count)',
            'ties':'ascending dataset ID within equal distance','fallback':'if max positive >= min negative, global minimum/maximum distance pools; all equal blocks both conditions',
            'rng':'numpy.default_rng(SeedSequence([training_seed, original_zero_based_row_index]))','strict_pair':'positive_id != negative_id and d_positive < d_negative'},
        'invariants':{'original_dataset_bytes_preserved':True,'full110496_rows_preserved':True,'inactive_rows_byte_identical':True,
            'filter_masks_and_effective_query_sequences_equal_within_seed':True,'original_scheduler_estimate62500_preserved':True,
            'old_statistical_metadata_removed_from_active_rows':True,'config_changes_only':['seed','data_dir','triplets_file','output_dir'],
            'actual_training_batch_order_not_forced':True,'no_custom_training_generator_or_padding':True},
        'training_not_started':True,'gpu_used':False,'elapsed_cpu_seconds':time.monotonic()-began,
        'limitations':['Original 70/15/15 is record-level, not source-level separation. Original metadata and constant windows are preserved.',
            'Original multi_task lambda0 still computes listwise graph and backward; original best selection uses validation preference NDCG@5 for both conditions.',
            'Default global Torch RNG may produce different later-epoch data exposure across conditions; actual training exposure and collisions require parent observation.']}
    write_json(output/'preparation_manifest.json',report)
    (output/'PREPARED').write_text('CPU preparation and invariance checks completed; no training started\n')
    progress('all_prepared',seeds=[42,43,44])

if __name__=='__main__':main()
