#!/usr/bin/env python3
"""CPU-only analysis of strict historical records and optional original-format traces.

All requested runs must cover the complete 1452-row benchmark before statistics
are produced. Repeated greedy processes are not training seeds or independent
samples. Missing trace fields remain missing; final_source is never a fallback
proxy. No model modules, CUDA, or pickle are imported.
"""
from __future__ import annotations
import argparse, collections, hashlib, itertools, json, math, re, statistics, sys
from pathlib import Path

MISSING = object()
GROUPS = ('KDD21', 'N-MSL', 'N-SMP', 'SMD')
ALIASES = {'NASA-MSL-new': 'N-MSL', 'NASA-SMAP-new': 'N-SMP'}
MAIN_STAGES = ('actor_first', 'reviewer_first_effective', 'final')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_jsonl(path):
    with Path(path).open(encoding='utf-8') as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f'{path}:{number}: expected object')
            yield value


def safe_id(value):
    return re.sub(r'[^0-9A-Za-z_.-]+', '_', value)


def benchmark_index(rows, expected_count=1452):
    rows = list(rows)
    if len(rows) != expected_count:
        raise ValueError(f'Benchmark must contain {expected_count} rows, got {len(rows)}')
    result = {}
    for index, row in enumerate(rows):
        key = safe_id(str(row['sample_id']))
        if key in result:
            raise ValueError(f'Duplicate/normalized-ID collision: {key}')
        values = row.get('candidate_vus_pr')
        if not isinstance(values, dict) or not values:
            raise ValueError(f'{key}: missing candidate_vus_pr table')
        values = {str(candidate): float(value) for candidate, value in values.items()}
        if any(not math.isfinite(x) or x < 0 or x > 1 for x in values.values()):
            raise ValueError(f'{key}: invalid VUS-PR')
        group = row['meta_features']['dataset_name']
        group = ALIASES.get(group, group)
        result[key] = {'dataset_id': key, 'file_name': row['file_name'], 'query_index': index,
                       'group': group, 'values': values, 'oracle_vus_pr': max(values.values())}
    return result


def join_complete(records, benchmark):
    joined = {}
    for record in records:
        key = record.get('dataset_id')
        if key not in benchmark:
            raise ValueError(f'Unknown dataset_id: {key!r}')
        if key in joined:
            raise ValueError(f'Duplicate prediction across shards: {key}')
        gold = benchmark[key]
        if record.get('query_index') != gold['query_index']:
            raise ValueError(f'{key}: query_index mismatch/missing')
        if record.get('file_name') != gold['file_name']:
            raise ValueError(f'{key}: file_name mismatch/missing')
        if 'predicted_top_k' not in record:
            raise ValueError(f'{key}: original predicted_top_k field is missing')
        joined[key] = record
    missing = set(benchmark) - set(joined)
    if missing:
        raise ValueError(f'Incomplete run: {len(missing)} benchmark targets missing')
    return joined


def join_traces(records, benchmark):
    joined = {}
    for row in records:
        key = row.get('dataset_id')
        if key not in benchmark or key in joined:
            raise ValueError(f'Unknown or duplicate trace target: {key!r}')
        for field in ('query_index', 'file_name'):
            if field in row and row[field] != benchmark[key][field]:
                raise ValueError(f'{key}: trace {field} mismatch')
        if 'rounds' not in row:
            raise ValueError(f'{key}: sidecar lacks rounds')
        joined[key] = row['rounds']
    return joined


def rank_info(value, candidates, top_k):
    if value is MISSING:
        return {'status': 'missing', 'ids': None, 'top1_valid': None, 'complete_valid': None}
    if not isinstance(value, list):
        return {'status': 'malformed', 'ids': None, 'top1_valid': False, 'complete_valid': False}
    ids = []
    malformed = False
    for item in value:
        candidate = item.get('candidate_id') if isinstance(item, dict) else item
        if not isinstance(candidate, str):
            malformed = True
        ids.append(candidate)
    if malformed:
        status = 'malformed'
    elif not ids:
        status = 'empty'
    elif any(x not in candidates for x in ids):
        status = 'unknown_candidate'
    elif len(ids) != len(set(ids)):
        status = 'duplicate'
    elif len(ids) < top_k:
        status = 'partial_valid'
    elif len(ids) > top_k:
        status = 'overlong_valid'
    else:
        status = 'complete_valid'
    return {'status': status, 'ids': ids, 'top1_valid': bool(ids and isinstance(ids[0], str) and ids[0] in candidates),
            'complete_valid': status == 'complete_valid'}


def score_rank(info, gold, *, empty_zero=False):
    ids = info['ids']
    if info['status'] == 'missing':
        return {'status': 'missing', 'candidate_id': None, 'vus_pr': None, 'raw_regret': None, 'ranking': None}
    if info['top1_valid']:
        value = gold['values'][ids[0]]
        return {'status': info['status'], 'candidate_id': ids[0], 'vus_pr': value,
                'raw_regret': gold['oracle_vus_pr'] - value, 'ranking': ids}
    if info['status'] == 'empty' and empty_zero:
        # This reproduces explicit empty-selection handling, not a missing-field imputation.
        return {'status': 'explicit_empty_selection', 'candidate_id': None, 'vus_pr': 0.0,
                'raw_regret': gold['oracle_vus_pr'], 'ranking': []}
    return {'status': info['status'], 'candidate_id': None, 'vus_pr': None, 'raw_regret': None, 'ranking': ids}


def merge_review(actor, accepted, confidence, policy):
    """Candidate-ID behavior of archived _final_top_k, with explicit known policy.

    Unknown/malformed fields are not silently converted to empty rankings.
    """
    top_k = policy['top_k']
    if actor['status'] in {'missing', 'malformed', 'unknown_candidate'}:
        return None, 'unknown_actor_ranking'
    actor_ids = actor['ids'][:top_k]
    if not policy['critic_accepts_ranking']:
        return actor_ids, 'critic_disabled'
    if accepted['status'] == 'missing':
        return None, 'unknown_missing_accepted_ranking'
    if accepted['status'] in {'malformed', 'unknown_candidate'}:
        return None, 'unknown_invalid_accepted_ranking'
    if accepted['status'] == 'empty':
        return actor_ids, 'empty_accepted_fallback'
    if confidence is MISSING or confidence is None or isinstance(confidence, bool):
        return None, 'unknown_critic_confidence'
    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        return None, 'unknown_critic_confidence'
    if not math.isfinite(confidence):
        return None, 'unknown_critic_confidence'
    if confidence < policy['critic_accept_confidence_threshold']:
        return actor_ids, 'confidence_threshold_fallback'
    accepted_ids = accepted['ids'][:top_k]
    restrict = policy['critic_rerank_within_actor_top_k']
    if restrict > 0:
        allowed = set(actor['ids'][:restrict])
        accepted_ids = [x for x in accepted_ids if x in allowed]
        if not accepted_ids:
            return actor_ids, 'restriction_filtered_all_fallback'
    final = []
    for candidate in accepted_ids:
        if candidate not in final:
            final.append(candidate)
    for candidate in actor_ids:
        if len(final) >= top_k:
            break
        if candidate not in final:
            final.append(candidate)
    return final[:top_k], 'accepted_ranking_used'


def transition(before, after):
    if before['vus_pr'] is None or after['vus_pr'] is None:
        return None
    delta = after['vus_pr'] - before['vus_pr']
    return {'delta_vus_pr': delta, 'top1_changed': before['candidate_id'] != after['candidate_id'],
            'ranking_changed': before['ranking'] != after['ranking'],
            'outcome': 'improve' if delta > 1e-12 else 'decline' if delta < -1e-12 else 'unchanged'}


def parse_error_state(row, field):
    if field not in row:
        return 'missing'
    return 'error' if bool(row[field]) else 'no_error_recorded'


def analyze_target(record, gold, policy, sidecar=MISSING):
    reported_count = record.get('num_actor_critic_rounds')
    if reported_count is not None and (isinstance(reported_count, bool) or not isinstance(reported_count, int) or reported_count < 0):
        raise ValueError(f"{gold['dataset_id']}: invalid recorded round count")
    top_k = policy['top_k']
    final_info = rank_info(record['predicted_top_k'], gold['values'], top_k)
    final = score_rank(final_info, gold, empty_zero=True)
    embedded = record.get('rounds', MISSING)
    if embedded is not MISSING and sidecar is not MISSING and embedded != sidecar:
        raise ValueError(f"{gold['dataset_id']}: embedded and sidecar traces conflict")
    trace = embedded if embedded is not MISSING else sidecar
    result = {k: gold[k] for k in ('dataset_id', 'file_name', 'query_index', 'group')}
    result.update({'stages': {'final': final}, 'final_ranking_validity': final_info['status'],
                   'reported_round_count': record.get('num_actor_critic_rounds'), 'rounds': [],
                   'last_recorded_actor_parse_state': parse_error_state(record, 'actor_parse_error'),
                   'last_recorded_critic_parse_state': parse_error_state(record, 'critic_parse_error'),
                   'logged_final_source': record.get('final_source'),
                   'final_source_is_not_fallback_indicator': True})
    if trace is MISSING:
        result['trace_status'] = 'missing_original_record_drops_rounds'
        return result
    if not isinstance(trace, list):
        raise ValueError(f"{gold['dataset_id']}: rounds must be an explicit list")
    if not trace:
        result['trace_status'] = 'explicit_empty_trace'
        return result
    if record.get('num_actor_critic_rounds') is not None and len(trace) != record['num_actor_critic_rounds']:
        raise ValueError(f"{gold['dataset_id']}: trace count differs from recorded rounds")
    result['trace_status'] = 'available'
    previous_review = None
    for number, rr in enumerate(trace, 1):
        if not isinstance(rr, dict) or rr.get('round') != number:
            raise ValueError(f"{gold['dataset_id']}: original non-guided trace requires sequential round numbers starting at 1")
        actor = rank_info(rr.get('actor_top_k', MISSING), gold['values'], top_k)
        accepted = rank_info(rr.get('critic_accepted_top_k', MISSING), gold['values'], top_k)
        actor_score = score_rank(actor, gold, empty_zero=True)
        accepted_score = score_rank(accepted, gold, empty_zero=False)
        merged, reason = merge_review(actor, accepted, rr.get('critic_confidence', MISSING), policy)
        effective_info = rank_info(MISSING if merged is None else merged, gold['values'], top_k)
        effective = score_rank(effective_info, gold, empty_zero=True)
        round_row = {'round': number, 'actor_ranking_status': actor['status'], 'critic_ranking_status': accepted['status'],
                     'actor': actor_score, 'reviewer_proposal': accepted_score, 'reviewer_effective': effective,
                     'merge_status': reason,
                     'fallback': None if reason.startswith('unknown_') else reason != 'accepted_ranking_used',
                     'actor_parse_state': parse_error_state(rr, 'actor_parse_error'),
                     'critic_parse_state': parse_error_state(rr, 'critic_parse_error'),
                     'actor_to_review': transition(actor_score, effective),
                     'previous_review_to_next_actor': None if previous_review is None else transition(previous_review, actor_score)}
        result['rounds'].append(round_row)
        if number == 1:
            result['stages']['actor_first'] = actor_score
            result['stages']['reviewer_first_proposal'] = accepted_score
            result['stages']['reviewer_first_effective'] = effective
        previous_review = effective
    result['first_actor_to_final'] = transition(result['stages']['actor_first'], final)
    result['first_review_to_final'] = transition(result['stages']['reviewer_first_effective'], final)
    if previous_review['ranking'] is not None:
        result['last_merge_matches_logged_final'] = previous_review['ranking'] == final['ranking']
        if not result['last_merge_matches_logged_final']:
            raise ValueError(f"{gold['dataset_id']}: explicit merge policy/trace does not reproduce logged final ranking")
    else:
        result['last_merge_matches_logged_final'] = None
    return result


def summarize_transitions(items):
    known = [x for x in items if x is not None]
    counts = collections.Counter(x['outcome'] for x in known)
    return {'comparisons': len(items), 'known_comparisons': len(known), 'unknown_comparisons': len(items) - len(known),
            'improve': counts['improve'], 'decline': counts['decline'], 'unchanged': counts['unchanged'],
            'mean_delta_vus_pr': statistics.fmean(x['delta_vus_pr'] for x in known) if known else None,
            'top1_change_count': sum(x['top1_changed'] for x in known),
            'ranking_change_count': sum(x['ranking_changed'] for x in known)}


def stage_summary(rows, stage):
    available = [r['stages'][stage] for r in rows if stage in r['stages'] and r['stages'][stage]['vus_pr'] is not None]
    complete = len(available) == len(rows)
    return {'required_targets': len(rows), 'scored_targets': len(available), 'complete': complete,
            'mean_vus_pr': statistics.fmean(x['vus_pr'] for x in available) if complete and available else None,
            'mean_raw_regret': statistics.fmean(x['raw_regret'] for x in available) if complete and available else None,
            'missing_or_unscorable_targets': len(rows) - len(available)}


def summarize_run(rows):
    grouped = collections.defaultdict(list)
    for row in rows:
        grouped[row['group']].append(row)
    groups = {group: {'n': len(rs), 'stages': {stage: stage_summary(rs, stage) for stage in MAIN_STAGES}}
              for group, rs in grouped.items()}
    macro = {}
    for stage in MAIN_STAGES:
        complete = all(g['stages'][stage]['complete'] for g in groups.values())
        macro[stage] = {'complete': complete, 'scored_targets': sum(g['stages'][stage]['scored_targets'] for g in groups.values()),
                        'macro_vus_pr': statistics.fmean(g['stages'][stage]['mean_vus_pr'] for g in groups.values()) if complete else None,
                        'macro_raw_regret': statistics.fmean(g['stages'][stage]['mean_raw_regret'] for g in groups.values()) if complete else None}
    by_round = collections.defaultdict(list)
    for row in rows:
        for rr in row['rounds']:
            by_round[rr['round']].append(rr)
    round_summary = {}
    for number, rr in sorted(by_round.items()):
        round_summary[str(number)] = {'observed_targets': len(rr),
          'actor_ranking_status': dict(collections.Counter(x['actor_ranking_status'] for x in rr)),
          'reviewer_ranking_status': dict(collections.Counter(x['critic_ranking_status'] for x in rr)),
          'actor_parse_state': dict(collections.Counter(x['actor_parse_state'] for x in rr)),
          'reviewer_parse_state': dict(collections.Counter(x['critic_parse_state'] for x in rr)),
          'fallback_true': sum(x['fallback'] is True for x in rr), 'fallback_false': sum(x['fallback'] is False for x in rr),
          'fallback_unknown': sum(x['fallback'] is None for x in rr),
          'merge_status': dict(collections.Counter(x['merge_status'] for x in rr)),
          'actor_to_review': summarize_transitions([x['actor_to_review'] for x in rr]),
          'previous_review_to_next_actor': summarize_transitions([x['previous_review_to_next_actor'] for x in rr]) if number > 1 else None}
    known_counts = [r['reported_round_count'] for r in rows if isinstance(r['reported_round_count'], int)]
    observed_rounds = [rr for row in rows for rr in row['rounds']]
    missing_trace_targets = [row for row in rows if not row['rounds']]
    fallback_summary = {
       'observed_rounds': len(observed_rounds),
       'fallback_true': sum(rr['fallback'] is True for rr in observed_rounds),
       'fallback_false': sum(rr['fallback'] is False for rr in observed_rounds),
       'fallback_unknown_within_observed_rounds': sum(rr['fallback'] is None for rr in observed_rounds),
       'targets_without_observed_rounds': len(missing_trace_targets),
       'unobserved_rounds_from_known_recorded_counts': sum(row['reported_round_count'] for row in missing_trace_targets if isinstance(row['reported_round_count'], int)),
       'targets_missing_both_trace_and_round_count': sum(row['reported_round_count'] is None for row in missing_trace_targets),
       'warning': 'Unobserved rounds are not zero fallbacks; their fallback status is unavailable.'}
    return {'n_targets': len(rows), 'groups': groups, 'macro': macro,
       'fallback_summary': fallback_summary,
       'trace_status': dict(collections.Counter(r['trace_status'] for r in rows)),
       'round_count_distribution': dict(collections.Counter(known_counts)), 'round_count_missing_targets': len(rows) - len(known_counts),
       'last_recorded_actor_parse_state': dict(collections.Counter(r['last_recorded_actor_parse_state'] for r in rows)),
       'last_recorded_critic_parse_state': dict(collections.Counter(r['last_recorded_critic_parse_state'] for r in rows)),
       'final_ranking_status': dict(collections.Counter(r['final_ranking_validity'] for r in rows)), 'per_round': round_summary,
       'first_actor_to_final': summarize_transitions([r.get('first_actor_to_final') for r in rows]),
       'first_review_to_final': summarize_transitions([r.get('first_review_to_final') for r in rows]),
       'raw_json_validity': 'unavailable: original flat trace has normalized rankings, not complete raw generation text',
       'causal_interpretation': 'Descriptive stage changes only; no causal claim.'}


def compare_runs(runs):
    comparisons = {}
    for left, right in itertools.combinations(runs, 2):
        a = {r['dataset_id']: r for r in runs[left]}; b = {r['dataset_id']: r for r in runs[right]}
        if set(a) != set(b):
            raise ValueError('Repeat target coverage differs')
        stages = {}
        for stage in MAIN_STAGES:
            pairs = [(a[k]['stages'][stage], b[k]['stages'][stage]) for k in a
                     if stage in a[k]['stages'] and stage in b[k]['stages']
                     and a[k]['stages'][stage]['vus_pr'] is not None and b[k]['stages'][stage]['vus_pr'] is not None]
            n = len(pairs)
            top1_same = sum(x['candidate_id'] == y['candidate_id'] for x, y in pairs)
            ranking_same = sum(x['ranking'] == y['ranking'] for x, y in pairs)
            stages[stage] = {'required_targets': len(a), 'comparable_targets': n, 'complete': n == len(a),
                             'top1_same_count': top1_same, 'full_ranking_same_count': ranking_same,
                             'top1_agreement_rate': top1_same / n if n else None,
                             'full_ranking_agreement_rate': ranking_same / n if n else None,
                             'max_abs_vus_pr_delta': max((abs(x['vus_pr'] - y['vus_pr']) for x, y in pairs), default=None)}
        counts = [(a[k]['reported_round_count'], b[k]['reported_round_count']) for k in a
                  if a[k]['reported_round_count'] is not None and b[k]['reported_round_count'] is not None]
        comparisons[left + '__vs__' + right] = {'stages': stages, 'round_count_comparable_targets': len(counts),
                                             'round_count_same_count': sum(x == y for x, y in counts)}
    all_runs = {}
    if runs:
        index = {name: {r['dataset_id']: r for r in rows} for name, rows in runs.items()}
        targets = next(iter(index.values()))
        for stage in MAIN_STAGES:
            histogram = collections.Counter(); comparable = 0
            for key in targets:
                entries = [data[key]['stages'].get(stage) for data in index.values()]
                if all(x is not None and x['vus_pr'] is not None for x in entries):
                    comparable += 1; histogram[len({x['candidate_id'] for x in entries})] += 1
            all_runs[stage] = {'required_targets': len(targets), 'comparable_targets': comparable,
                              'distinct_top1_choices_per_target_histogram': dict(histogram)}
    return {'pairwise': comparisons, 'all_runs': all_runs,
            'replication_type': 'Independent-process greedy reruns with fixed original checkpoint/seed; NOT training seeds.',
            'independence_warning': 'A target appearing in three runs is still one target. No confidence interval or significance test uses repeated processes as independent samples.'}


def parse_group_args(groups, label):
    result = {}
    for group in groups or []:
        if len(group) < 2 or group[0] in result:
            raise ValueError(f'{label}: expected unique RUN_NAME followed by one or more files')
        result[group[0]] = [Path(p) for p in group[1:]]
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', type=Path, required=True)
    parser.add_argument('--run', action='append', nargs='+', required=True, metavar='NAME_OR_FILE')
    parser.add_argument('--trace', action='append', nargs='+', metavar='NAME_OR_FILE')
    parser.add_argument('--top-k', type=int, required=True)
    parser.add_argument('--critic-accepts-ranking', action=argparse.BooleanOptionalAction, required=True)
    parser.add_argument('--critic-accept-confidence-threshold', type=float, required=True)
    parser.add_argument('--critic-rerank-within-actor-top-k', type=int, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--per-target', type=Path)
    args = parser.parse_args(argv)
    policy = {'top_k': args.top_k, 'critic_accepts_ranking': args.critic_accepts_ranking,
              'critic_accept_confidence_threshold': args.critic_accept_confidence_threshold,
              'critic_rerank_within_actor_top_k': args.critic_rerank_within_actor_top_k}
    if policy['top_k'] <= 0 or policy['critic_rerank_within_actor_top_k'] < 0 or not math.isfinite(policy['critic_accept_confidence_threshold']):
        raise ValueError('Invalid explicit merge policy')
    run_paths = parse_group_args(args.run, '--run'); trace_paths = parse_group_args(args.trace, '--trace')
    if not set(trace_paths) <= set(run_paths):
        raise ValueError('Trace supplied for an unknown run')
    benchmark = benchmark_index(load_jsonl(args.benchmark), expected_count=1452)
    if set(x['group'] for x in benchmark.values()) != set(GROUPS):
        raise ValueError('Expected the four original univariate benchmark groups')
    if any(len(x['values']) != 48 for x in benchmark.values()):
        raise ValueError('Expected all 48 original candidate performances per target')
    # Validate EVERY requested run's complete coverage before producing any aggregate.
    joined = {name: join_complete(itertools.chain.from_iterable(load_jsonl(p) for p in paths), benchmark)
              for name, paths in run_paths.items()}
    traces = {name: join_traces(itertools.chain.from_iterable(load_jsonl(p) for p in paths), benchmark)
              for name, paths in trace_paths.items()}
    analyzed = {}
    for name, records in joined.items():
        analyzed[name] = [analyze_target(records[key], gold, policy, traces.get(name, {}).get(key, MISSING))
                          for key, gold in benchmark.items()]
    inputs = [args.benchmark] + [p for paths in run_paths.values() for p in paths] + [p for paths in trace_paths.values() for p in paths]
    report = {'schema': 'strict-history-round-analysis-v1', 'status': 'complete_coverage_verified',
              'benchmark_targets': 1452, 'explicit_merge_policy': policy,
              'merge_policy_warning': 'Caller must pass the effective recorded historical settings; no absent policy fields are guessed.',
              'inputs_sha256': {str(path): sha(path) for path in inputs},
              'runs': {name: summarize_run(rows) for name, rows in analyzed.items()},
              'repeat_consistency': compare_runs(analyzed),
              'known_original_logging_limitation': '6d42 constructs rounds transiently but evaluate_one_result drops them. --save_raw_actor_text does not restore them to final records. Sidecars must be actual observed original-format traces, not reconstructed choices.',
              'fallback_warning': 'final_source compares full ranking dictionaries and is not an indicator of successful review or fallback. Missing traces leave fallback unknown.'}
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True); args.output.write_text(text)
    else:
        print(text, end='')
    if args.per_target:
        args.per_target.parent.mkdir(parents=True, exist_ok=True)
        with args.per_target.open('w') as handle:
            for name, rows in analyzed.items():
                for row in rows:
                    handle.write(json.dumps({'run': name, **row}, ensure_ascii=False, allow_nan=False) + '\n')
    return report


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, TypeError) as exc:
        print(f'ANALYSIS_FAILED: {exc}', file=sys.stderr)
        raise SystemExit(2)
