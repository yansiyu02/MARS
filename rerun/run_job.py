#!/usr/bin/env python3
"""Execute one historical shard in its own process group and attempt directory."""
from __future__ import annotations
# Support direct script execution without requiring an editable install.
import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / 'project_paths.py').is_file())))
from project_paths import PROJECT_ROOT, read_audit, require_execution_opt_in
import argparse
import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(str(PROJECT_ROOT))


def main():
    require_execution_opt_in()
    parser = argparse.ArgumentParser()
    parser.add_argument('--start', type=int, required=True)
    parser.add_argument('--limit', type=int, required=True)
    parser.add_argument('--gpus', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--timeout', type=int, default=43200)
    args = parser.parse_args()
    assert args.start % 8 == 0 and args.limit > 0 and args.start + args.limit <= 1452
    devices = [int(x) for x in args.gpus.split(',')]
    assert len(devices) == 2 and len(set(devices)) == 2 and 3 not in devices
    output = args.output.resolve()
    assert output.is_relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    plan = read_audit(ROOT / 'audit/mapped_cli_NOT_EXECUTED.json')
    argv = list(plan['argv_without_python_executable'][2:])
    argv[argv.index('--output_dir') + 1] = str(output)
    argv[argv.index('--progress_every') + 1] = '8'
    argv += ['--start', str(args.start), '--limit', str(args.limit)]
    command = ['bash', str(ROOT / 'env/run.sh'), '-u', str(ROOT / 'rerun/historical_launcher.py'), *argv]
    env = dict(os.environ, MARS_CUDA_VISIBLE_DEVICES=args.gpus)
    record = {'status': 'starting', 'start': args.start, 'limit': args.limit,
              'gpu_pair': devices, 'command': command,
              'started_at': datetime.datetime.now().astimezone().isoformat()}
    path = output / 'job.json'
    def save():
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(record, indent=2) + '\n')
        temporary.replace(path)
    save()
    state = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'], text=True)
    memory = {int(row.split(',')[0]): int(row.split(',')[1]) for row in state.splitlines()}
    if any(memory[gpu] > 1024 for gpu in devices):
        record.update(status='blocked_gpu_busy', memory_mib=memory)
        save()
        return 2
    started = time.monotonic()
    with (output / 'run.log').open('w') as log:
        process = subprocess.Popen(command, cwd=plan['cwd'], env=env, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        record.update(status='running', pid=process.pid, process_group=process.pid)
        save()
        try:
            code = process.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            record['timed_out'] = True
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            code = 124
    record.update(return_code=code, status='completed' if code == 0 else 'failed',
                  finished_at=datetime.datetime.now().astimezone().isoformat(),
                  elapsed_seconds=time.monotonic() - started)
    save()
    print(json.dumps(record, indent=2), flush=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
