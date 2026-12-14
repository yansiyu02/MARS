import inspect
import math
import statistics
import unittest
import run_reference_scale as r


class ReferenceContracts(unittest.TestCase):
    def test_global_choice_uses_only_training_mean(self):
        training = [{'candidate_vus_pr': {'a': .9, 'b': .2}}, {'candidate_vus_pr': {'a': .7, 'b': .4}}]
        selected, means = r.training_choice(training)
        self.assertEqual(selected, 'a'); self.assertAlmostEqual(means['a'], .8)
        self.assertEqual(list(inspect.signature(r.training_choice).parameters), ['training_rows'])
    def test_global_ties_are_lexicographic(self):
        selected, _ = r.training_choice([{'candidate_vus_pr': {'z': .4, 'a': .4}}])
        self.assertEqual(selected, 'a')
    def test_training_pool_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            r.training_choice([{'candidate_vus_pr': {'a': .3}}, {'candidate_vus_pr': {'b': .5}}])
    def test_normalized_regret_formula(self):
        result = r.reference_metrics(.3, .1, .9)
        self.assertAlmostEqual(result['raw_regret'], .6)
        self.assertAlmostEqual(result['normalized_regret'], .75)
        self.assertEqual(r.reference_metrics(.1, .1, .9)['normalized_regret'], 1)
        self.assertEqual(r.reference_metrics(.9, .1, .9)['normalized_regret'], 0)
    def test_zero_and_positive_tiny_ranges(self):
        zero = r.reference_metrics(.4, .4, .4)
        self.assertEqual(zero['raw_regret'], 0); self.assertEqual(zero['normalized_regret'], 0)
        self.assertTrue(zero['degenerate_candidate_range'])
        tiny = r.reference_metrics(.4, .4, .4 + 1e-13)
        self.assertFalse(tiny['degenerate_candidate_range']); self.assertEqual(tiny['normalized_regret'], 1)
    def test_random_expectation_equals_mean_regret(self):
        values = [.1, .2, .9]
        expectation = r.reference_metrics(math.fsum(values) / len(values), min(values), max(values))
        individual = [r.reference_metrics(v, min(values), max(values)) for v in values]
        self.assertAlmostEqual(expectation['raw_regret'], statistics.fmean(x['raw_regret'] for x in individual))
        self.assertAlmostEqual(expectation['normalized_regret'], statistics.fmean(x['normalized_regret'] for x in individual))
    def test_four_group_macro_is_not_target_micro(self):
        rows = []
        for method in r.METHODS:
            for group in r.GROUPS:
                for _ in range(9 if group == 'KDD21' else 1):
                    value = .1 if group == 'KDD21' else .9
                    rows.append({'method': method, 'group': group, **r.reference_metrics(value, 0, 1)})
        report = r.aggregate(rows)['historical_mars']
        self.assertAlmostEqual(report['macro_equal_four_groups']['vus_pr'], .7)
        self.assertAlmostEqual(report['micro_equal_targets_diagnostic']['vus_pr'], .3)
    def test_cancelled_partial_run_is_rejected(self):
        with self.assertRaises(ValueError): r.score_all([{}] * 232, [{}] * 232, 'a', {'a'})
    def test_nonfinite_performance_is_rejected(self):
        with self.assertRaises(ValueError): r.values({'candidate_vus_pr': {'a': float('nan')}})


if __name__ == '__main__':
    unittest.main()
