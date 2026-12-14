"""CPU contracts for matched statistical pairing and original-loader preparation."""
import random
import unittest
import numpy as np
from prepare_data import StatisticalSampler,statistical_row,observed_features,active_mask,loader_order_and_collisions

class RuleTests(unittest.TestCase):
    def sampler(self):
        ids=[f'id{i:02}' for i in range(30)];files=[f'file{i//2}' for i in range(30)]
        features=np.asarray([[i,i*i,7.] for i in range(30)],dtype=float)
        return StatisticalSampler(ids,files,features,ids[:24],42),ids,files,features
    def test_train_only_scaler_and_zero_variance(self):
        a,ids,files,features=self.sampler();changed=features.copy();changed[24:]=1e12
        b=StatisticalSampler(ids,files,changed,ids[:24],42)
        np.testing.assert_array_equal(a.mean,b.mean);np.testing.assert_array_equal(a.std,b.std)
        self.assertTrue(a.zero[2]);self.assertTrue(np.all(a.normalized[:,2]==0))
        for q in ids[:24]:self.assertEqual(a.sample(q,25),b.sample(q,25))
    def test_exact_file_exclusion_and_local_rng(self):
        sampler,ids,files,_=self.sampler();state=random.getstate()
        for row in range(40):
            p,n,dp,dn=sampler.sample('id00',row)
            self.assertNotEqual(p,n);self.assertLess(dp,dn)
            self.assertNotEqual(files[ids.index(p)],files[0]);self.assertNotEqual(files[ids.index(n)],files[0])
        expected=sampler.sample('id00',17);sampler.sample('id03',10000)
        self.assertEqual(expected,sampler.sample('id00',17));self.assertEqual(state,random.getstate())
    def test_extreme_fallback_and_all_equal_block(self):
        ids=[str(i) for i in range(9)];features=np.asarray([[0.]]+[[1.]]*7+[[2.]])
        sampler=StatisticalSampler(ids,ids,features,ids,42)
        self.assertTrue(sampler.pool_records[0]['extreme_pool_fallback'])
        self.assertEqual(sampler.pool_records[0]['positive_pool_size'],7)
        self.assertEqual(sampler.pool_records[0]['negative_pool_size'],1)
        for i in range(20):self.assertLess(sampler.sample('0',i)[2],sampler.sample('0',i)[3])
        with self.assertRaisesRegex(ValueError,'All eligible distances equal'):
            StatisticalSampler(ids,ids,np.ones((9,2)),ids,42)
    def test_old_supervision_metadata_is_not_used(self):
        sampler,*_=self.sampler()
        original={'query_id':'id00','positive_id':'id02','negative_id':'id03','positive_selection_similarity':.9,
            'negative_selection_similarity':.1,'negative_profile_similarity':.9,'negative_kind':'hard'}
        modified=dict(original,positive_selection_similarity=-1000,negative_profile_similarity=-10,negative_kind={'unrelated':'object'})
        a=statistical_row(original,sampler,7);b=statistical_row(modified,sampler,7)
        self.assertEqual(a,b)
        self.assertFalse(any('selection_similarity' in k or 'profile_similarity' in k or k=='negative_kind' for k in a))
    def test_feature_labels_do_not_enter_log_transforms(self):
        class Features:
            STAT_FEATURE_KEYS=['length','dominant_period','x']
            @staticmethod
            def extract_statistical_features(ts):return dict(length=ts[0],dominant_period=ts[1],x=ts[2])
        a={'time_series':[9.,3.,-2.],'ranked_candidates':[{'metric':.99}],'meta_features':{'anomaly_rate':1.}}
        b=dict(a,ranked_candidates=[{'metric':-1e6}],meta_features={'anomaly_rate':-100.})
        actual=observed_features([a,b],Features)
        np.testing.assert_array_equal(actual[0],actual[1]);np.testing.assert_allclose(actual[0],[np.log1p(9),np.log1p(3),-2.])
    def test_cpu_global_rng_replay_and_collisions(self):
        import torch
        rows=[{'query_id':'q','positive_id':'p','negative_id':'n'} for _ in range(19)]
        state=torch.get_rng_state().clone()
        result=loader_order_and_collisions(rows,[True]*19,42,{'q':'q','p':'p','n':'n'})
        self.assertTrue(torch.equal(state,torch.get_rng_state()))
        self.assertEqual(result['diagnostics']['batches'],2)
        self.assertEqual(result['diagnostics']['dropped_rows'],3)
        self.assertEqual(result['diagnostics']['positive_id_false_negative_collision_rate'],1.)
        self.assertEqual(result['diagnostics']['generator_argument'],None)

if __name__=='__main__':unittest.main()
