"""Transparent observation of the restored historical memory.search call.

Install after the launcher selects the historical runtime on sys.path, before
constructing its memory. No model is loaded and no target candidate-performance
table is read here. Original query metadata is observed for equality checks; it
may contain historical anomaly_rate/type_value fields and is not label-free.
"""
from __future__ import annotations
import functools
import hashlib
import inspect
import json
import math
from pathlib import Path
import threading
import time
from typing import Any


def _plain(value):
    if value is None or isinstance(value,(str,bool,int)):
        return value
    if isinstance(value,float):
        return value if math.isfinite(value) else None
    if isinstance(value,dict):
        return {str(k):_plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [_plain(v) for v in value]
    if hasattr(value,'tolist'):
        return _plain(value.tolist())
    if hasattr(value,'item'):
        return _plain(value.item())
    raise TypeError(f'Unsupported observation value {type(value).__name__}')


def _hash(value):
    data=json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def _query_observable(query):
    # Do not inspect query.candidates values, ranked_candidates(), or any gold field.
    return {'dataset_id':query.dataset_id,'file_name':query.file_name,
            'candidate_ids':list(query.candidate_ids()),
            'time_series':_plain(query.time_series),'meta_features':_plain(query.meta_features)}


def _case(case):
    return {'dataset_id':case.dataset_id,'file_name':case.file_name,
            'retrieval_score':_plain(case.retrieval_score),
            'top_candidates':list(case.top_candidates),
            'meta_features':_plain(case.meta_features),
            'ranked_candidates':[{'candidate_id':p.candidate_id,'model_name':p.model_name,
                'config':_plain(p.config),'metrics':_plain(p.metrics),'local_rank':_plain(p.local_rank)}
                for p in case.ranked_candidates]}


class ObservationHandle:
    def __init__(self,path,metadata):
        self.path=Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        # Never overwrite or append to an earlier run by accident.
        self.file=self.path.open('x',encoding='utf-8',buffering=1)
        self.metadata=_plain(metadata or {})
        self.lock=threading.Lock()
        self.calls=0;self.errors=[];self.closed=False
        self.restore=None

    def write(self,value):
        try:
            line=json.dumps(_plain(value),ensure_ascii=False,allow_nan=False,separators=(',',':'))
            with self.lock:
                self.file.write(line+'\n');self.file.flush()
        except Exception as exc:
            # Observation failure must not change the original call's behavior.
            with self.lock:
                self.errors.append({'type':type(exc).__name__,'message':str(exc)})

    def close(self):
        if self.closed:return
        if self.restore is not None:self.restore()
        self.file.close();self.closed=True
        summary={'schema':'strict-history-case-observer-summary-v1','calls':self.calls,
                 'observation_errors':self.errors,'complete_observation':not self.errors,
                 'metadata':self.metadata,'cache_path':str(self.path)}
        self.path.with_name(self.path.name+'.summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')

    def __enter__(self):return self
    def __exit__(self,*_):self.close()


def install(output_path,*,memory_class=None,memory=None,metadata=None):
    """Wrap only historical DualEncoderCaseMemory.search and return a handle.

    Default: import its actual class from the runtime already selected by the
    launcher and wrap the class method, covering instances created later.
    For tests or an already-created memory, pass exactly one of memory_class or
    memory. The wrapped method receives the unchanged argument objects, and its
    exact result object is returned. Call handle.close() in the launcher's finally.
    """
    if memory is not None and memory_class is not None:
        raise ValueError('Pass memory or memory_class, not both')
    if memory is None and memory_class is None:
        from agentic_model_selection.embedding_memory import DualEncoderCaseMemory
        memory_class=DualEncoderCaseMemory
    target=memory if memory is not None else memory_class
    original=target.search
    if getattr(original,'_strict_case_observer',False):
        raise ValueError('search is already observed')
    handle=ObservationHandle(output_path,metadata)
    signature=inspect.signature(original)
    handle.metadata.update({'wrapped_module':original.__module__,
        'wrapped_qualname':original.__qualname__,
        'wrapped_source_file':inspect.getsourcefile(original),
        'score_semantics':'Exact search return score: Curator-fused when rules match; original cosine on no-match passthrough.',
        'query_candidate_scores_read':False,
        'original_query_metadata_observed':True,
        'metadata_caveat':'Original metadata may include anomaly_rate/type_value; this is not a label-free claim.'})

    def invoke(instance,query,args,kwargs,call_original):
        with handle.lock:
            call_index=handle.calls;handle.calls+=1
        before=None;observation_error=None
        try:
            before=_query_observable(query)
            before_hash=_hash(before)
        except Exception as exc:
            before_hash=None;observation_error=f'{type(exc).__name__}: {exc}'
        # Signature binding is observational only. Never rewrite the original args.
        try:
            bound=signature.bind(*((query,*args) if memory is not None else (instance,query,*args)),**kwargs)
            bound.apply_defaults()
            parameters={k:_plain(v) for k,v in bound.arguments.items() if k not in {'self','query'}}
        except Exception:
            try:
                parameters={'args':_plain(args),'kwargs':_plain(kwargs)}
            except Exception:
                parameters={'unserializable_parameters':True}
        started=time.monotonic()
        try:
            result=call_original()
        except BaseException as exc:
            handle.write({'schema':'strict-history-case-observer-v1','call_index':call_index,
                'query_id':getattr(query,'dataset_id',None),'status':'search_error',
                'error_type':type(exc).__name__,'error_message':str(exc),
                'parameters':parameters,'query_observable_sha256_before':before_hash,
                'search_seconds':time.monotonic()-started})
            raise
        search_seconds=time.monotonic()-started
        try:
            after=_query_observable(query)
            after_hash=_hash(after)
            cases=[_case(c) for c in result]
            cases_hash=_hash(cases)
            post_serialization_hash=_hash([_case(c) for c in result])
            rates=getattr(instance,'base_rates',None)
            base_rates=None if rates is None else {
                'candidate':_plain(rates.candidate),'family':_plain(rates.family),
                'global_mean':_plain(rates.global_mean)}
            reranker=getattr(instance,'skill_reranker',None)
            record={'schema':'strict-history-case-observer-v1','call_index':call_index,
                'status':'ok','query_id':query.dataset_id,'file_name':query.file_name,
                'candidate_ids':after['candidate_ids'],'parameters':parameters,
                'memory_size':len(instance.datasets) if hasattr(instance,'datasets') else None,
                'embedding_batch_size':getattr(instance,'batch_size',None),
                'embedding_dtype':getattr(instance,'dtype',None),
                'reranker_class':None if reranker is None else type(reranker).__name__,
                'reranker_alpha':None if reranker is None else getattr(reranker,'alpha',None),
                'query_observable_sha256_before':before_hash,
                'query_observable_sha256_after':after_hash,
                'query_observable_unchanged':before_hash==after_hash,
                'result_python_id':id(result),'case_object_ids':[id(c) for c in result],
                'ordered_case_ids':[c['dataset_id'] for c in cases],
                'cases_sha256':cases_hash,'cases_sha256_after_serialization':post_serialization_hash,
                'observation_left_cases_unchanged':cases_hash==post_serialization_hash,
                'cases':cases,'base_rates':base_rates,
                'search_seconds':search_seconds,'observation_error':observation_error,
                'run_metadata':handle.metadata}
            if observation_error:
                handle.errors.append({'call_index':call_index,'message':observation_error})
            handle.write(record)
        except Exception as exc:
            handle.errors.append({'call_index':call_index,'type':type(exc).__name__,'message':str(exc)})
            handle.write({'schema':'strict-history-case-observer-v1','call_index':call_index,
                'query_id':getattr(query,'dataset_id',None),'status':'observation_error',
                'error_type':type(exc).__name__,'error_message':str(exc),'search_seconds':search_seconds})
        return result

    if memory is not None:
        had_instance_attribute='search' in getattr(memory,'__dict__',{})
        @functools.wraps(original)
        def wrapped(query,*args,**kwargs):
            return invoke(memory,query,args,kwargs,lambda:original(query,*args,**kwargs))
        def restore():
            if getattr(memory,'search',None) is wrapped:
                if had_instance_attribute:memory.search=original
                else:delattr(memory,'search')
    else:
        @functools.wraps(original)
        def wrapped(self,query,*args,**kwargs):
            return invoke(self,query,args,kwargs,lambda:original(self,query,*args,**kwargs))
        def restore():
            if getattr(memory_class,'search',None) is wrapped:memory_class.search=original
    wrapped._strict_case_observer=True
    target.search=wrapped
    handle.restore=restore
    return handle
