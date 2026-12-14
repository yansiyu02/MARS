"""Contracts for original flat traces, coverage, missingness, and process repeats."""
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import DATA_DIR, RESULTS_DIR, RUNTIME_ROOT
import ast
import copy
import math
import unittest
from pathlib import Path
from typing import Any

import analyze_rounds as a

POLICY = {'top_k': 2, 'critic_accepts_ranking': True, 'critic_accept_confidence_threshold': 0.0,
          'critic_rerank_within_actor_top_k': 0}


def fixture():
    rows = [{'sample_id': 'x@1_sample_0', 'file_name': 'x@1', 'candidate_vus_pr': {'a': .2, 'b': .8, 'c': .5},
             'meta_features': {'dataset_name': 'KDD21'}},
            {'sample_id': 'y_sample_0', 'file_name': 'y', 'candidate_vus_pr': {'a': .3, 'b': .7, 'c': .4},
             'meta_features': {'dataset_name': 'SMD'}}]
    gold = a.benchmark_index(rows, expected_count=2)
    records = [{'dataset_id': key, 'file_name': value['file_name'], 'query_index': value['query_index'],
                'predicted_top_k': ['a', 'b'], 'num_actor_critic_rounds': 1, 'final_source': 'critic'}
               for key, value in gold.items()]
    return gold, records


class RoundContracts(unittest.TestCase):
    def test_original_flat_sidecar_first_stages(self):
        gold, records = fixture(); record = records[0]; record['predicted_top_k'] = ['b', 'a']
        trace = {'dataset_id': record['dataset_id'], 'query_index': 0,
                 'rounds': [{'round': 1, 'actor_top_k': [{'candidate_id': 'a'}, {'candidate_id': 'b'}],
                             'critic_accepted_top_k': [{'candidate_id': 'b'}], 'critic_confidence': .8,
                             'actor_parse_error': None, 'critic_parse_error': None}],
                 'actor_output': {'top_k': ['unused_last_output']}, 'critic_output': {'unused': True}}
        traces = a.join_traces([trace], gold)
        row = a.analyze_target(record, gold[record['dataset_id']], POLICY, traces[record['dataset_id']])
        self.assertEqual(row['stages']['actor_first']['vus_pr'], .2)
        self.assertEqual(row['stages']['reviewer_first_effective']['vus_pr'], .8)
        self.assertEqual(row['stages']['final']['raw_regret'], 0)
        self.assertEqual(row['rounds'][0]['merge_status'], 'accepted_ranking_used')
        self.assertTrue(row['last_merge_matches_logged_final'])
    def test_no_trace_is_missing_not_zero_fallback(self):
        gold, records = fixture(); record = records[0]
        row = a.analyze_target(record, gold[record['dataset_id']], POLICY)
        report = a.summarize_run([row])
        self.assertIsNone(report['macro']['actor_first']['macro_vus_pr'])
        self.assertEqual(report['fallback_summary']['targets_without_observed_rounds'], 1)
        self.assertEqual(report['fallback_summary']['unobserved_rounds_from_known_recorded_counts'], 1)
        self.assertEqual(report['fallback_summary']['fallback_true'], 0)
        self.assertEqual(row['logged_final_source'], 'critic')
        self.assertEqual(row['trace_status'], 'missing_original_record_drops_rounds')
    def test_missing_accepted_is_not_explicit_empty(self):
        gold, records = fixture(); g = gold[records[0]['dataset_id']]
        actor = a.rank_info(['a', 'b'], g['values'], 2)
        _, reason = a.merge_review(actor, a.rank_info(a.MISSING, g['values'], 2), .8, POLICY)
        self.assertTrue(reason.startswith('unknown_'))
        merged, reason = a.merge_review(actor, a.rank_info([], g['values'], 2), a.MISSING, POLICY)
        self.assertEqual(merged, ['a', 'b']); self.assertEqual(reason, 'empty_accepted_fallback')
    def test_missing_confidence_not_imputed(self):
        gold, records = fixture(); g = gold[records[0]['dataset_id']]
        merged, reason = a.merge_review(a.rank_info(['a', 'b'], g['values'], 2), a.rank_info(['b'], g['values'], 2), a.MISSING, POLICY)
        self.assertIsNone(merged); self.assertEqual(reason, 'unknown_critic_confidence')
    def test_complete_coverage_duplicate_and_index_checks(self):
        gold, records = fixture()
        self.assertEqual(len(a.join_complete(records, gold)), 2)
        with self.assertRaises(ValueError): a.join_complete(records[:1], gold)
        with self.assertRaises(ValueError): a.join_complete(records + records[:1], gold)
        bad = copy.deepcopy(records); bad[0]['query_index'] = 1
        with self.assertRaises(ValueError): a.join_complete(bad, gold)
    def test_trace_conflict_count_and_final_consistency(self):
        gold, records = fixture(); rec = records[0]; g = gold[rec['dataset_id']]
        rr = [{'round': 1, 'actor_top_k': ['a', 'b'], 'critic_accepted_top_k': ['b'], 'critic_confidence': .9}]
        with self.assertRaises(ValueError): a.analyze_target(rec, g, POLICY, rr)
        bad = copy.deepcopy(rec); bad['predicted_top_k'] = ['b', 'a']; bad['num_actor_critic_rounds'] = 2
        with self.assertRaises(ValueError): a.analyze_target(bad, g, POLICY, rr)
        bad['num_actor_critic_rounds'] = 1; bad['rounds'] = rr
        with self.assertRaises(ValueError): a.analyze_target(bad, g, POLICY, [])
    def test_original_merge_candidate_id_contract(self):
        path = RUNTIME_ROOT / 'agentic_model_selection/qwen_actor_critic_evaluation.py'
        tree = ast.parse(path.read_text())
        fn = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == '_final_top_k')
        namespace = {'Any': Any}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), '<original_pure_merge_only>', 'exec'), namespace)
        original = namespace['_final_top_k']
        candidates = {'a', 'b', 'c'}
        for accepted_ids, restrict, enabled, confidence in [([], 0, True, .8), (['b', 'b', 'c'], 0, True, .8),
                                                          (['c'], 1, True, .8), (['b'], 0, False, .8), (['b'], 0, True, .1)]:
            actor = [{'candidate_id': c, 'rank': i + 1, 'confidence': .5} for i, c in enumerate(['a', 'b'])]
            accepted = [{'candidate_id': c, 'rank': i + 1, 'confidence': .6} for i, c in enumerate(accepted_ids)]
            policy = {**POLICY, 'critic_rerank_within_actor_top_k': restrict, 'critic_accepts_ranking': enabled,
                      'critic_accept_confidence_threshold': .5}
            expected = original(actor_output={'top_k': actor}, critic_output={'accepted_top_k': accepted}, top_k=2,
                                use_critic=enabled and confidence >= .5, rerank_within_actor_top_k=restrict)
            actual, _ = a.merge_review(a.rank_info(actor, candidates, 2), a.rank_info(accepted, candidates, 2), confidence, policy)
            self.assertEqual(actual, [x['candidate_id'] for x in expected])
    def test_repeats_are_same_targets_not_extra_samples(self):
        gold, records = fixture()
        first = [a.analyze_target(rec, gold[rec['dataset_id']], POLICY) for rec in records]
        second = copy.deepcopy(first); second[0]['stages']['final'] = {'status': 'complete_valid', 'candidate_id': 'b',
                            'vus_pr': .8, 'raw_regret': 0, 'ranking': ['b', 'a']}
        result = a.compare_runs({'run1': first, 'run2': second, 'run3': first})
        self.assertEqual(result['all_runs']['final']['required_targets'], 2)
        self.assertEqual(result['all_runs']['final']['comparable_targets'], 2)
        self.assertEqual(result['all_runs']['final']['distinct_top1_choices_per_target_histogram'], {2: 1, 1: 1})
        self.assertIsNone(result['pairwise']['run1__vs__run2']['stages']['actor_first']['top1_agreement_rate'])
    def test_partial_stage_has_no_full_population_macro(self):
        gold, records = fixture(); rows = [a.analyze_target(rec, gold[rec['dataset_id']], POLICY) for rec in records]
        rows[0]['stages']['actor_first'] = rows[0]['stages']['final']
        summary = a.summarize_run(rows)
        self.assertFalse(summary['macro']['actor_first']['complete'])
        self.assertIsNone(summary['macro']['actor_first']['macro_vus_pr'])
    @unittest.skipUnless(__import__('os').environ.get('MARS_TEST_EXTERNAL_ASSETS') == '1',
                         'Requires explicitly supplied historical benchmark/results; set MARS_TEST_EXTERNAL_ASSETS=1')
    def test_actual_1452_historical_records(self):
        gold = a.benchmark_index(a.load_jsonl(DATA_DIR / 'lm_evaluation_data.jsonl'))
        records = a.join_complete(a.load_jsonl(RESULTS_DIR / 'ablation_lambda_0_fixed_critic/records.jsonl'), gold)
        policy = {**POLICY, 'top_k': 5}
        rows = [a.analyze_target(records[key], g, policy) for key, g in gold.items()]
        summary = a.summarize_run(rows)
        self.assertEqual(summary['n_targets'], 1452)
        self.assertAlmostEqual(summary['macro']['final']['macro_vus_pr'], .3912822610331218, places=12)
        self.assertIsNone(summary['macro']['actor_first']['macro_vus_pr'])
        self.assertEqual(summary['fallback_summary']['targets_without_observed_rounds'], 1452)


if __name__ == '__main__':
    unittest.main()
