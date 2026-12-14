"""CPU contracts: transparent observation without target performance-table reads."""
from dataclasses import dataclass
import json
from pathlib import Path
import random
import tempfile
import unittest
from case_observer import install

TEST_TMP=Path(__file__).parent/'test_tmp'
TEST_TMP.mkdir(exist_ok=True)

@dataclass
class Candidate:
    candidate_id:str
    model_name:str
    config:dict
    metrics:dict
    local_rank:float

@dataclass
class Case:
    dataset_id:str
    file_name:str
    retrieval_score:float
    top_candidates:list
    ranked_candidates:list
    meta_features:dict

class Query:
    dataset_id='target_0';file_name='target.csv'
    def __init__(self):
        self.time_series=[1.,2.,3.];self.meta_features={'dataset_name':'fixture'}
        self.candidate_order=[f'c{i}' for i in range(48)]
    def candidate_ids(self):return list(self.candidate_order)
    @property
    def candidates(self):raise AssertionError('Target candidate performance must not be read')
    def ranked_candidates(self):raise AssertionError('Target rankings must not be read')

class Memory:
    def __init__(self):
        self.datasets=list(range(3453));self.batch_size=8;self.dtype='bfloat16'
        self.skill_reranker=None;self.base_rates=None;self.seen=[]
        ranked=[Candidate(f'c{i}','fixture',{}, {'vus_pr':(48-i)/48},i+1) for i in range(48)]
        self.result=[Case(f'm{i}',f'm{i}.csv',1-i/40,[f'c{j}' for j in range(5)],ranked,{'source':'memory'}) for i in range(20)]
    def search(self,query,*,top_m=20,exclude_dataset_id=None):
        self.seen.append((query,top_m,exclude_dataset_id))
        return self.result

class ObserverTests(unittest.TestCase):
    def test_instance_return_identity_and_no_mutation_or_rng_change(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as directory:
            path=Path(directory)/'cases.jsonl';memory=Memory();query=Query()
            before=(list(query.time_series),dict(query.meta_features),list(query.candidate_order));rng=random.getstate()
            with install(path,memory=memory,metadata={'fixture':True}) as handle:
                result=memory.search(query,top_m=20,exclude_dataset_id=query.dataset_id)
                self.assertIs(result,memory.result);self.assertIs(memory.seen[0][0],query)
                self.assertEqual(memory.seen[0][1:],(20,query.dataset_id))
                self.assertEqual(before,(query.time_series,query.meta_features,query.candidate_order))
                self.assertEqual(rng,random.getstate());self.assertEqual(handle.errors,[])
            row=json.loads(path.read_text());self.assertEqual(len(row['cases']),20)
            self.assertTrue(row['query_observable_unchanged']);self.assertTrue(row['observation_left_cases_unchanged'])
            self.assertEqual(len(row['cases'][0]['ranked_candidates']),48)
            self.assertEqual(row['parameters'],{'top_m':20,'exclude_dataset_id':'target_0'})
            self.assertNotIn('search',memory.__dict__)
    def test_class_wrapper_covers_later_instances_and_restores(self):
        original=Memory.search
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as directory:
            with install(Path(directory)/'cases.jsonl',memory_class=Memory):
                memory=Memory();self.assertIs(memory.search(Query()),memory.result)
        self.assertIs(Memory.search,original)
    def test_original_exception_identity_preserved(self):
        error=RuntimeError('original failure')
        class Failed(Memory):
            def search(self,query,*,top_m=20,exclude_dataset_id=None):raise error
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as directory:
            path=Path(directory)/'failed.jsonl';memory=Failed()
            with install(path,memory=memory):
                with self.assertRaises(RuntimeError) as cm:memory.search(Query())
                self.assertIs(cm.exception,error)
            self.assertEqual(json.loads(path.read_text())['status'],'search_error')
    def test_observation_failure_does_not_replace_search_return(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as directory:
            memory=Memory();memory.result[0].ranked_candidates[0].config={'unsupported':object()}
            with install(Path(directory)/'cases.jsonl',memory=memory) as handle:
                self.assertIs(memory.search(Query()),memory.result)
                self.assertTrue(handle.errors)
    def test_existing_cache_is_not_overwritten(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as directory:
            path=Path(directory)/'cases.jsonl';path.write_text('keep')
            with self.assertRaises(FileExistsError):install(path,memory=Memory())
            self.assertEqual(path.read_text(),'keep')

if __name__=='__main__':unittest.main()
