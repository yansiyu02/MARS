"""CPU checks of strict full-48 historical aggregation and undefined handling."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from case_observer import install,_hash
from test_case_observer import Memory,Query
from score_same_cases import choose,runtime_modules,RUNTIME,METHODS

TEST_TMP=Path(__file__).parent/'test_tmp'
TEST_TMP.mkdir(exist_ok=True)

class SelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.modules=runtime_modules(RUNTIME)
    def row(self):
        memory=Memory();memory.skill_reranker=SimpleNamespace(alpha=.3)
        memory.base_rates=self.modules['memory'].BaseRates({f'c{i}':.2 for i in range(48)},{'fixture':.2},.2)
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as directory:
            path=Path(directory)/'cases.jsonl'
            with install(path,memory=memory):memory.search(Query(),top_m=20,exclude_dataset_id='target_0')
            return json.loads(path.read_text())
    def test_expected_rankings_and_exact_original_prior(self):
        row=self.row();result=choose(row,self.modules)
        self.assertEqual(set(result),set(METHODS))
        for value in result.values():
            self.assertEqual(value['status'],'ok')
            self.assertEqual(value['ranking'][0],'c0')
        score=result['same20_mean_vus_pr']['candidate_scores']['c0']
        self.assertEqual(score,1.)
        self.assertAlmostEqual(result['same20_original_aggregate_prior']['candidate_scores']['c0'],1.)
    def test_uniform_missing_metric_policy(self):
        row=self.row();row['cases'][10]['ranked_candidates'][30]['metrics']['vus_pr']=None
        row['cases_sha256']=_hash(row['cases']);result=choose(row,self.modules)
        self.assertTrue(all(r['status']=='undefined' for r in result.values()))
        self.assertTrue(all(r['reason']=='historical_vus_pr_missing_or_nonfinite' for r in result.values()))
    def test_zero_weight_fallback_and_original_prior_zero_semantics(self):
        row=self.row()
        for case in row['cases']:case['retrieval_score']=0.
        row['cases_sha256']=_hash(row['cases']);result=choose(row,self.modules)
        self.assertTrue(result['same20_weighted_vus_pr']['zero_weight_mean_fallback'])
        self.assertEqual(result['same20_weighted_vus_pr']['candidate_scores'],result['same20_mean_vus_pr']['candidate_scores'])
        self.assertTrue(all(v==0 for v in result['same20_original_aggregate_prior']['candidate_scores'].values()))
    def test_ties_keep_original_candidate_order_not_lexicographic(self):
        row=self.row();row['candidate_ids']=['c9','c2','c11','c0','c1']+[f'c{i}' for i in range(48) if i not in [9,2,11,0,1]]
        for case in row['cases']:
            for candidate in case['ranked_candidates']:candidate['metrics']['vus_pr']=.5
        row['cases_sha256']=_hash(row['cases']);result=choose(row,self.modules)
        self.assertEqual(result['same20_mean_vus_pr']['ranking'],row['candidate_ids'][:5])
    def test_cache_and_configuration_gates(self):
        row=self.row();row['cases'][0]['retrieval_score']=.123
        self.assertTrue(all(r['reason']=='case_cache_hash_mismatch' for r in choose(row,self.modules).values()))
        row=self.row();row['memory_size']=3375
        self.assertTrue(all(r['status']=='undefined' for r in choose(row,self.modules).values()))
    def test_missing_base_rates_is_explicit_for_visible_prior(self):
        row=self.row();row['base_rates']=None;result=choose(row,self.modules)
        self.assertEqual(result['same20_actor_visible_prior']['reason'],'original_memory_base_rates_missing')
        self.assertEqual(result['same20_mean_vus_pr']['status'],'ok')

if __name__=='__main__':unittest.main()
