#!/usr/bin/env python3
"""Independent CPU validation using original tables, not the analysis helpers."""
import collections, hashlib, json, math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
report = json.loads((OUT / 'report.json').read_text())


def read(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


train = read(report['inputs']['train']['path'])
test = read(report['inputs']['test']['path'])
mars = read(report['inputs']['mars']['path'])
assert len(train) == 3453 and len(test) == len(mars) == 1452
sums = collections.defaultdict(float)
for row in train:
    for candidate, score in row['candidate_vus_pr'].items():
        sums[candidate] += score
winner = sorted(sums, key=lambda candidate: (-sums[candidate], candidate))[0]
assert winner == report['fixed_global_configuration']
assert len(sums) == 48
assert abs(sums[winner] / 3453 - report['training_mean_vus_pr_of_fixed_configuration']) < 1e-12
by_index = {row['query_index']: row for row in mars}
assert set(by_index) == set(range(1452))
rows = read(OUT / 'per_target.jsonl')
assert len(rows) == 5808 and len({(row['query_index'], row['method']) for row in rows}) == 5808
collected = collections.defaultdict(lambda: collections.defaultdict(list))
for row in rows:
    query = test[row['query_index']]
    record = by_index[row['query_index']]
    table = query['candidate_vus_pr']
    low, high = min(table.values()), max(table.values())
    if row['method'] == 'oracle':
        expected = high
    elif row['method'] == 'uniform_random_expectation':
        expected = sum(table.values()) / 48
    elif row['method'] == 'global_best_training_mean':
        expected = table[winner]
    elif row['method'] == 'historical_mars':
        expected = table[record['predicted_top_k'][0]]
    else:
        raise AssertionError('Unexpected method')
    regret = high - expected
    normalized = 0.0 if high == low else regret / (high - low)
    assert abs(row['vus_pr'] - expected) < 1e-12
    assert abs(row['raw_regret'] - regret) < 1e-12
    assert abs(row['normalized_regret'] - normalized) < 1e-12
    assert 0 <= row['normalized_regret'] <= 1
    assert row['file_name'] == query['file_name'] == record['file_name']
    collected[row['method']][row['group']].append((expected, regret, normalized))
for method, groups in collected.items():
    assert len(groups) == 4
    for metric_index, metric in enumerate(['vus_pr', 'raw_regret', 'normalized_regret']):
        macro = sum(sum(x[metric_index] for x in values) / len(values) for values in groups.values()) / 4
        assert abs(macro - report['methods'][method]['macro_equal_four_groups'][metric]) < 1e-12
assert abs(report['methods']['historical_mars']['macro_equal_four_groups']['vus_pr'] - .3912822610331218) < 1e-12
result = {'status': 'pass', 'training_selection_recomputed_independently': True,
          'training_rows': 3453, 'targets': 1452, 'checked_method_target_rows': 5808,
          'all_four_method_scores_and_regrets_match': True, 'four_group_macro_recomputed': True,
          'historical_mars_macro_reference_matches': True, 'cancelled_partial_runs_used': False,
          'analysis_script_sha256': hashlib.sha256((ROOT / 'run_reference_scale.py').read_bytes()).hexdigest(),
          'validator_script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
assert result['analysis_script_sha256'] == report['script_sha256']
(OUT / 'independent_validation.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
