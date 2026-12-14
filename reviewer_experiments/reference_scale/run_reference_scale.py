#!/usr/bin/env python3
"""CPU-only reference-scale analysis; select the fixed configuration on training only."""
from __future__ import annotations
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import asset_path
import argparse, collections, csv, hashlib, json, math, re, statistics, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = Path(str(asset_path('data')))
MARS_PATH = Path(str(asset_path('AgenticSelection/outputs/ablation_lambda_0_fixed_critic/records.jsonl')))
GROUPS = ('KDD21', 'N-MSL', 'N-SMP', 'SMD')
ALIASES = {'NASA-MSL-new': 'N-MSL', 'NASA-SMAP-new': 'N-SMP'}
METHODS = ('oracle', 'uniform_random_expectation', 'global_best_training_mean', 'historical_mars')
EXPECTED_HASHES = {
    'train': 'b5fdc6f604106323d1d652882a02b6d5b8cbee0f3eb0144c5cbe2c5aa085729c',
    'test': '2105fcb7daac7e253c12e5a585e64953f48cd43bd42c8a19e5fb9f9646c23cbd',
    'mars': '2383bd3e69b7280e0f0c24977ed01d98e41fed01d75c003d2cf83d0e79283a13',
}
EXPECTED_MARS_MACRO = 0.3912822610331218


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    with Path(path).open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def values(row):
    table = row.get('candidate_vus_pr')
    if not isinstance(table, dict) or not table:
        raise ValueError('Missing candidate_vus_pr')
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in table.values()):
        raise ValueError('Candidate performance must be numeric')
    result = {str(k): float(v) for k, v in table.items()}
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in result.values()):
        raise ValueError('Nonfinite/out-of-range VUS-PR')
    return result


def training_choice(training_rows):
    """This function accepts only training rows: no test values or selections."""
    tables = [values(row) for row in training_rows]
    if not tables:
        raise ValueError('No training rows')
    candidates = set(tables[0])
    if any(set(table) != candidates for table in tables):
        raise ValueError('Training candidate pools differ')
    means = {candidate: math.fsum(table[candidate] for table in tables) / len(tables)
             for candidate in sorted(candidates)}
    ordered = sorted(candidates, key=lambda candidate: (-means[candidate], candidate))
    return ordered[0], means


def reference_metrics(performance, minimum, maximum):
    if minimum > maximum or not minimum - 1e-14 <= performance <= maximum + 1e-14:
        raise ValueError('Reference performance outside candidate range')
    span = maximum - minimum
    raw = 0.0 if span == 0.0 else max(0.0, maximum - performance)
    # Zero span means every candidate attains the same score; define normalized regret as zero.
    normalized = 0.0 if span == 0.0 else min(1.0, max(0.0, raw / span))
    return {'vus_pr': performance, 'raw_regret': raw, 'normalized_regret': normalized,
            'degenerate_candidate_range': span == 0.0}


def score_all(test_rows, mars_records, fixed_candidate, training_candidates):
    if len(test_rows) != 1452 or len(mars_records) != 1452:
        raise ValueError('Require the complete 1452-target benchmark and MARS records')
    by_id = {}
    for record in mars_records:
        key = record.get('dataset_id')
        if key in by_id:
            raise ValueError('Duplicate historical MARS ID')
        by_id[key] = record
    output = []; seen = set()
    for index, row in enumerate(test_rows):
        key = re.sub(r'[^0-9A-Za-z_.-]+', '_', row['sample_id'])
        if key in seen or key not in by_id:
            raise ValueError('Duplicate, normalized-ID collision, or missing MARS target')
        seen.add(key); record = by_id[key]
        if record.get('query_index') != index or record.get('file_name') != row['file_name']:
            raise ValueError('MARS target/index/file mismatch')
        table = values(row)
        if len(table) != 48 or set(table) != training_candidates:
            raise ValueError('All test rows must share the same 48-candidate training pool')
        ranking = record.get('predicted_top_k')
        if not isinstance(ranking, list) or not ranking or ranking[0] not in table:
            raise ValueError('Missing/invalid historical MARS choice; never silently impute')
        group = ALIASES.get(row['meta_features']['dataset_name'], row['meta_features']['dataset_name'])
        if group not in GROUPS:
            raise ValueError('Unknown original benchmark group')
        low, high = min(table.values()), max(table.values())
        oracle_id = min(candidate for candidate, value in table.items() if value == high)
        choices = {'oracle': (oracle_id, high),
                   'uniform_random_expectation': (None, math.fsum(table.values()) / len(table)),
                   'global_best_training_mean': (fixed_candidate, table[fixed_candidate]),
                   'historical_mars': (ranking[0], table[ranking[0]])}
        for method, (candidate_id, performance) in choices.items():
            output.append({'dataset_id': key, 'query_index': index, 'file_name': row['file_name'], 'group': group,
              'method': method, 'selected_candidate_id': candidate_id, 'candidate_count': len(table),
              'candidate_min_vus_pr': low, 'candidate_max_vus_pr': high, 'candidate_range': high - low,
              **reference_metrics(performance, low, high)})
        if 'predicted_top1_vus_pr' in record and abs(table[ranking[0]] - record['predicted_top1_vus_pr']) > 1e-12:
            raise ValueError('Historical cached MARS score disagrees with independent rescoring')
    if seen != set(by_id):
        raise ValueError('Extra/unmatched historical MARS records')
    return output


def aggregate(rows):
    report = {}
    for method in METHODS:
        selected = [row for row in rows if row['method'] == method]
        groups = {}
        for group in GROUPS:
            current = [row for row in selected if row['group'] == group]
            if not current:
                raise ValueError('Missing benchmark group')
            groups[group] = {'n_targets': len(current), 'degenerate_range_targets': sum(row['degenerate_candidate_range'] for row in current),
                             **{metric: statistics.fmean(row[metric] for row in current)
                                for metric in ('vus_pr', 'raw_regret', 'normalized_regret')}}
        report[method] = {'groups': groups,
             'macro_equal_four_groups': {metric: statistics.fmean(groups[group][metric] for group in GROUPS)
                                        for metric in ('vus_pr', 'raw_regret', 'normalized_regret')},
             'micro_equal_targets_diagnostic': {metric: statistics.fmean(row[metric] for row in selected)
                                               for metric in ('vus_pr', 'raw_regret', 'normalized_regret')}}
    return report


def run(output):
    started = time.perf_counter()
    if not output.resolve().is_relative_to(HERE):
        raise ValueError('Outputs must remain inside reference_scale')
    paths = {'train': DATA / 'lm_training_data.jsonl', 'test': DATA / 'lm_evaluation_data.jsonl', 'mars': MARS_PATH}
    inputs = {name: {'path': str(path), 'sha256': sha(path), 'expected_sha256': EXPECTED_HASHES[name]}
              for name, path in paths.items()}
    if any(value['sha256'] != value['expected_sha256'] for value in inputs.values()):
        raise ValueError('Original frozen input SHA mismatch')
    train_started = time.perf_counter(); training = load(paths['train'])
    if len(training) != 3453:
        raise ValueError('Require all original 3453 training memory rows')
    fixed, train_means = training_choice(training)
    if len(train_means) != 48:
        raise ValueError('Require all original 48 training candidates')
    training_seconds = time.perf_counter() - train_started
    # The global choice is finalized before test performance tables are parsed.
    del training
    scoring_started = time.perf_counter()
    tests = load(paths['test']); mars = load(paths['mars'])
    rows = score_all(tests, mars, fixed, set(train_means)); methods = aggregate(rows)
    actual = methods['historical_mars']['macro_equal_four_groups']['vus_pr']
    if abs(actual - EXPECTED_MARS_MACRO) > 1e-12:
        raise ValueError('Historical MARS macro regression check failed')
    scoring_seconds = time.perf_counter() - scoring_started
    report = {'schema': 'original-reference-scale-v1', 'status': 'complete',
      'training_rows': 3453, 'test_targets': 1452, 'candidates_per_target': 48, 'per_target_method_rows': len(rows),
      'fixed_global_configuration': fixed, 'training_mean_vus_pr_of_fixed_configuration': train_means[fixed],
      'training_selection': 'Maximize arithmetic mean VUS-PR over all 3453 original training rows, equal row weights; exact ties broken lexicographically by candidate ID. Test values never enter this selection.',
      'definitions': {'candidate_performance': 'p(t,c) is the frozen target VUS-PR of candidate c; C contains all 48 candidates.',
        'oracle': 'U_t=max_c p(t,c); choose the lexicographically first maximizing candidate only for a reproducible displayed ID.',
        'uniform_random_expectation': 'E[p(t,c)]=sum_c p(t,c)/48 under a uniform choice. Computed exactly, no random draws.',
        'global_best': 'c*=argmax_c (1/3453)*sum_train p(s,c), selected from training only; target score p(t,c*).',
        'historical_mars': 'Target score of the top-1 candidate in the original complete hash-verified saved historical MARS records; not a new MARS rerun.',
        'raw_regret': 'R_t=U_t-p_t.',
        'normalized_regret': 'NR_t=(U_t-p_t)/(U_t-L_t), L_t=min_c p(t,c), when U_t>L_t; NR_t=0 when U_t=L_t.',
        'degenerate_range': 'Exact zero candidate range, no epsilon threshold. All candidates are equivalent and both raw/normalized regret are zero. Positive ranges use the exact denominator. [0,1] clipping only guards floating-point rounding.',
        'random_regret_expectation': 'The denominator depends only on the target; normalized regret of the uniform expected score equals the mean normalized regret of uniform candidate choices.',
        'macro': 'Compute the arithmetic target mean within each of KDD21,N-MSL,N-SMP,SMD, then average those four group means with weight 1/4. Normalize per target before averaging; never normalize aggregate means.'},
      'methods': methods, 'inputs': inputs, 'script_sha256': sha(__file__),
      'verification': {'historical_mars_expected_macro': EXPECTED_MARS_MACRO, 'historical_mars_actual_macro': actual,
                       'absolute_difference': abs(actual - EXPECTED_MARS_MACRO), 'all_targets_joined_once': True,
                       'all_candidate_pools_identical': True, 'historical_cached_top1_scores_match': True},
      'timing_seconds': {'train_loading_and_selection': training_seconds, 'test_loading_scoring_aggregation': scoring_seconds,
                         'total_through_analysis': time.perf_counter() - started},
      'limitations': ['Uses original frozen historical data and saved MARS decisions; does not resolve prior historical input-protocol concerns.',
                     'No cancelled 232-row partial rerun is used.', 'No GPU, new LLM call, detector execution, or training.',
                     'Global-best averages training rows, not training sources or dataset groups. This is an explicitly defined simple reference.',
                     'Results are descriptive attainable-scale references, not significance tests or independent repeated-run evidence.']}
    output.mkdir(parents=True, exist_ok=True)
    (output / 'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    with (output / 'per_target.jsonl').open('w') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    with (output / 'per_target.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (output / 'training_candidate_means.json').write_text(json.dumps(train_means, indent=2, ensure_ascii=False) + '\n')
    lines = ['# 原始候选池的参照尺度实验', '',
      '使用原3453条训练记忆、1452条目标和每条目标全部48个候选。global-best仅根据训练行的平均VUS-PR选择；MARS使用完整历史保存记录，不使用取消复跑的232条中间结果。', '',
      '## 四组等权宏平均', '', '| 方法 | VUS-PR | 原始遗憾 | 归一化遗憾 |', '|---|---:|---:|---:|']
    for method in METHODS:
        m = methods[method]['macro_equal_four_groups']
        lines.append(f"| {method} | {m['vus_pr']:.9f} | {m['raw_regret']:.9f} | {m['normalized_regret']:.9f} |")
    lines += ['', '## 逐组结果', '', '| 数据组 | 方法 | 目标数 | VUS-PR | 原始遗憾 | 归一化遗憾 | 零范围目标数 |', '|---|---|---:|---:|---:|---:|---:|']
    for group in GROUPS:
        for method in METHODS:
            m = methods[method]['groups'][group]
            lines.append(f"| {group} | {method} | {m['n_targets']} | {m['vus_pr']:.9f} | {m['raw_regret']:.9f} | {m['normalized_regret']:.9f} | {m['degenerate_range_targets']} |")
    lines += ['', '## 方法与范围说明', '',
      f'训练固定最佳配置：`{fixed}`。训练行平均VUS-PR为{train_means[fixed]:.9f}。训练平均按3453行等权，不按来源或数据组等权。',
      '记候选最高性能为U、最低性能为L、当前方法性能为p。原始遗憾为U−p；归一化遗憾为(U−p)/(U−L)。当U=L时，所有候选等价，将归一化遗憾定义为0。没有用epsilon将正范围改成零范围。',
      '先逐目标计算归一化遗憾，再在每个数据组内平均，最后四组等权平均。不能将总体平均分数代入归一化公式。',
      '均匀随机方法报告48个候选上的精确期望，不进行抽样。其原始及归一化遗憾也是对应的精确期望。',
      f'历史MARS宏平均独立复核为{actual:.16f}，与要求的0.3912822610331218差值为{abs(actual-EXPECTED_MARS_MACRO):.3g}。',
      f"本次分析耗时{report['timing_seconds']['total_through_analysis']:.3f}秒，未运行GPU、LLM、检测器或训练。",
      '历史MARS沿用当时记录，当前实验仅补充选择质量的参照，不解决旧输入协议问题，也不构成新的端到端复现。',
      '输入SHA、完整公式和耗时见report.json；逐目标数据见per_target.jsonl/CSV；48个训练候选均值见training_candidate_means.json。']
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'results')
    args = parser.parse_args()
    result = run(args.output)
    print(json.dumps({'status': result['status'], 'output': str(args.output),
                      'fixed_global_configuration': result['fixed_global_configuration'],
                      'macro': {k: v['macro_equal_four_groups'] for k, v in result['methods'].items()},
                      'timing_seconds': result['timing_seconds']}, indent=2, ensure_ascii=False))
