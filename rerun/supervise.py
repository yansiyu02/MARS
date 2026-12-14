#!/usr/bin/env python3
"""Bounded historical rerun queue: three full greedy repeats on fixed shards."""
from __future__ import annotations
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import PROJECT_ROOT, require_execution_opt_in
import concurrent.futures
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

ROOT = Path(str(PROJECT_ROOT))
RUNS = ROOT / 'runs/greedy_full_v1'
SHARDS = [(0, 488, '0,1'), (488, 488, '4,5'), (976, 476, '6,7')]
LOCK = threading.RLock()
STOP = threading.Event()
STATE = {'status': 'starting', 'jobs': {}, 'repeats': {}}


def stamp():
    return datetime.datetime.now().astimezone().isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()


def save():
    with LOCK:
        STATE['updated_at'] = stamp()
        p = RUNS / 'status.json'
        tmp = p.with_suffix('.tmp')
        tmp.write_text(json.dumps(STATE, indent=2) + '\n')
        tmp.replace(p)


def read_rows(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_rows(path, rows):
    with Path(path).open('x') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def cpu_command(command, log):
    with log.open('w') as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
    if result.returncode:
        raise RuntimeError(f'CPU postprocessing failed ({result.returncode}): {log}')


def merge_and_score(repeat):
    directories = [RUNS / f'repeat{repeat}_shard{i}' for i in range(3)]
    records = []; cases = []; traces = []; summaries = []
    for i, directory in enumerate(directories):
        job = json.loads((directory / 'job.json').read_text())
        launch = json.loads((directory / 'launch_manifest.json').read_text())
        assert job['status'] == launch['status'] == 'completed'
        assert not launch['observer_errors']
        part = read_rows(directory / 'records.jsonl')
        start, count, _ = SHARDS[i]
        assert sorted(x['query_index'] for x in part) == list(range(start, start + count))
        assert part == read_rows(directory / 'records.observed.jsonl')
        records.extend(part)
        cases.extend(read_rows(directory / 'cases.observed.jsonl'))
        traces.extend(read_rows(directory / 'rounds.observed.jsonl'))
        summary = json.loads((directory / 'cases.observed.jsonl.summary.json').read_text())
        assert summary['complete_observation'] and summary['calls'] == count
        summaries.append(summary)
    records.sort(key=lambda x: x['query_index'])
    assert len(records) == 1452 and [x['query_index'] for x in records] == list(range(1452))
    ids = [x['dataset_id'] for x in records]
    assert len(set(ids)) == 1452
    by_id = {name: i for i, name in enumerate(ids)}
    assert len(cases) == 1452 and {x['query_id'] for x in cases} == set(ids)
    assert len(traces) == 1452 and {x['dataset_id'] for x in traces} == set(ids)
    cases.sort(key=lambda x: by_id[x['query_id']])
    traces.sort(key=lambda x: by_id[x['dataset_id']])
    merged = RUNS / f'repeat{repeat}_merged'
    merged.mkdir(exist_ok=False)
    write_rows(merged / 'records.jsonl', records)
    write_rows(merged / 'cases.observed.jsonl', cases)
    write_rows(merged / 'rounds.observed.jsonl', traces)
    (merged / 'cases.observed.jsonl.summary.json').write_text(json.dumps({
        'complete_observation': True, 'calls': 1452, 'observation_errors': [],
        'source_summaries': summaries}, indent=2) + '\n')
    (merged / 'merge_manifest.json').write_text(json.dumps({
        'repeat': repeat, 'target_count': 1452, 'batch_boundaries_preserved': True,
        'source_directories': list(map(str, directories)),
        'hashes': {name: sha(merged / name) for name in ['records.jsonl', 'cases.observed.jsonl', 'rounds.observed.jsonl']}}, indent=2) + '\n')
    cpu_command([sys.executable, str(ROOT / 'rerun/score_same_cases.py'), '--cache', str(merged / 'cases.observed.jsonl'),
                 '--output', str(merged / 'same_case_baselines'), '--require-complete'], merged / 'score_same_cases.log')
    cpu_command([sys.executable, str(ROOT / 'rerun/analyze_rounds.py'), '--run', f'repeat{repeat}', str(merged / 'records.jsonl'),
                 '--trace', f'repeat{repeat}', str(merged / 'rounds.observed.jsonl'), '--top-k', '5', '--critic-accepts-ranking',
                 '--critic-accept-confidence-threshold', '0', '--critic-rerank-within-actor-top-k', '0',
                 '--output', str(merged / 'round_analysis.json'), '--per-target', str(merged / 'round_analysis.jsonl')], merged / 'analyze_rounds.log')
    return merged


def run_repeat(repeat):
    def launch(index, shard):
        start, count, gpus = shard
        name = f'repeat{repeat}_shard{index}'
        output = RUNS / name
        command = [sys.executable, str(ROOT / 'rerun/run_job.py'), '--start', str(start), '--limit', str(count),
                   '--gpus', gpus, '--output', str(output)]
        with LOCK:
            STATE['jobs'][name] = {'status': 'running', 'gpu_pair': gpus, 'start': start, 'limit': count, 'started_at': stamp()}
            save()
        with (RUNS / f'{name}.supervisor.log').open('w') as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            with LOCK:
                STATE['jobs'][name]['supervisor_child_pid'] = process.pid
                save()
            code = process.wait()
        with LOCK:
            STATE['jobs'][name].update(status='completed' if code == 0 else 'failed', return_code=code, finished_at=stamp())
            if code:
                STOP.set()
            save()
        return code
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(launch, i, shard) for i, shard in enumerate(SHARDS)]
        codes = [future.result() for future in futures]
    if any(codes):
        raise RuntimeError(f'Repeat {repeat} has a failed shard; no retries or new repeats started')
    return merge_and_score(repeat)


def main():
    require_execution_opt_in()
    RUNS.mkdir(parents=True, exist_ok=True)
    lockfile = (RUNS / 'supervisor.lock').open('w')
    fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (RUNS / 'status.json').exists():
        raise FileExistsError('Existing queue state must be inspected; automatic restart is prohibited')
    gate = ROOT / 'validation/fa2_batch8_attempt2'
    validation = json.loads((gate / 'launch_manifest.json').read_text())
    assert validation['status'] == 'completed' and validation['records'] == 8
    assert not validation['observer_errors']
    assert len(read_rows(gate / 'engine_configs.jsonl')) == 2
    STATE.update(status='running', supervisor_pid=os.getpid(), started_at=stamp(),
                 scope='Three full greedy process repeats at fixed original checkpoint; not three training seeds',
                 historical_reference_commit='6d42aa5626e924e618acf57922a4be862e2ebdb9',
                 planned_repeats=3, targets_per_repeat=1452, planned_gpu_jobs=9,
                 GPU_policy='pairs 0/1,4/5,6/7; GPUs2,3 unused',
                 failure_policy='no automatic retry or skip; finish already-running shards, stop remaining queue')
    save()
    completed = []
    try:
        for repeat in range(1, 4):
            if STOP.is_set():
                break
            merged = run_repeat(repeat)
            completed.append(merged)
            STATE['repeats'][str(repeat)] = {'status': 'completed', 'merged': str(merged)}
            save()
        assert len(completed) == 3
        command = [sys.executable, str(ROOT / 'rerun/analyze_rounds.py')]
        for i, path in enumerate(completed, 1):
            command += ['--run', f'repeat{i}', str(path / 'records.jsonl'), '--trace', f'repeat{i}', str(path / 'rounds.observed.jsonl')]
        command += ['--top-k', '5', '--critic-accepts-ranking', '--critic-accept-confidence-threshold', '0',
                    '--critic-rerank-within-actor-top-k', '0', '--output', str(RUNS / 'repeat_comparison.json')]
        cpu_command(command, RUNS / 'repeat_comparison.log')
        STATE['status'] = 'completed'
    except Exception as exc:
        STATE.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        STATE['finished_at'] = stamp()
        save()
        print(json.dumps(STATE, indent=2), flush=True)
        lockfile.close()


if __name__ == '__main__':
    main()
