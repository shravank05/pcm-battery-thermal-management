#!/usr/bin/env python3
"""Run the named studies from the configuration files, one MPI job at a time."""
import argparse
from copy import deepcopy
import csv
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import yaml

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / 'cases/reference.yaml'


def merge(base, overrides):
    """Apply study overrides; a different load law replaces the entire load record."""
    result = deepcopy(base)
    for key, value in overrides.items():
        if key != 'load' and isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def load(path):
    return yaml.safe_load(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def complete(directory, duration):
    """A completion marker alone is not sufficient: check the accepted history."""
    try:
        summary = json.loads((directory / 'summary.json').read_text())
        with (directory / 'history.csv').open(newline='') as stream:
            times = [float(row['time_s']) for row in csv.DictReader(stream)]
        return (summary['status'] == 'complete' and len(times) == summary['accepted_steps'] + 1
                and bool(times) and times[0] == 0 and abs(times[-1] - duration) < 1e-7
                and abs(summary['final_time_s'] - duration) < 1e-7
                and all(a < b for a, b in zip(times, times[1:]))
                and all((directory / f).stat().st_size > 0 for f in ('mesh.msh', 'fields.xdmf', 'fields.h5')))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', default='all', help='Study group, case name, or all (battery studies only)')
    parser.add_argument('--ranks', type=int, default=8)
    parser.add_argument('--mpi', default='mpirun', help='MPI launcher, including any platform-specific flags')
    parser.add_argument('--output', type=Path, default=ROOT / 'runs')
    parser.add_argument('--list', action='store_true', help='List available studies without running anything')
    args = parser.parse_args()
    if args.ranks < 1:
        parser.error('MPI ranks must be positive')
    base = load(REFERENCE)
    jobs = load(ROOT / 'cases/studies.yaml')
    benchmarks = load(ROOT / 'cases/benchmarks.yaml')
    if args.list:
        for name, job in jobs.items():
            print(f"{name:44s} {job['study']}")
        for name, job in benchmarks.items():
            print(f"{name:44s} {'validation' if job['kind'] == 'faden' else 'verification'}")
        return 0
    if args.study in benchmarks or args.study in ('verification', 'validation'):
        selected = [(name, job, True) for name, job in benchmarks.items()
                    if name == args.study or (args.study == 'verification' and job['kind'] != 'faden')
                    or (args.study == 'validation' and job['kind'] == 'faden')]
    else:
        selected = [(name, job, False) for name, job in jobs.items()
                    if name == args.study or job['study'] == args.study
                    or (args.study == 'all' and job['study'] != 'limitations')]
    if not selected:
        parser.error('Unknown study; use --list')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    configs = output / 'configurations'
    configs.mkdir(exist_ok=True)
    env = os.environ.copy()
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        env[key] = '1'
    launcher = [*shlex.split(args.mpi), '-np', str(args.ranks), sys.executable, '-u']
    failed = False
    for name, job, benchmark in selected:
        directory = output / name
        if benchmark:
            duration = job['duration']
            expected = dict(job, case=str(REFERENCE), out=str(directory))
            matches = False
            if (directory / 'benchmark_config.json').is_file():
                matches = json.loads((directory / 'benchmark_config.json').read_text()) == expected
            command = [*launcher, str(ROOT / 'verify.py'), '--case', str(REFERENCE), '--out', str(directory)]
            for key, value in job.items():
                command += [f'--{key}', str(value)]
        else:
            config = merge(base, job['overrides'])
            duration = config['simulation']['duration_s']
            mesh = ROOT / job['mesh']
            case = configs / f'{name}.yaml'
            case.write_text(yaml.safe_dump(config, sort_keys=False))
            matches = ((directory / 'case.yaml').is_file() and load(directory / 'case.yaml') == config
                       and (directory / 'mesh.msh').is_file() and sha(directory / 'mesh.msh') == sha(mesh))
            command = [*launcher, str(ROOT / 'run.py'), str(case), '--mesh', str(mesh), '--output', str(directory)]
        if directory.exists():
            if matches and complete(directory, duration):
                print(f'SKIP {name}: complete', flush=True)
            else:
                print(f'SKIP {name}: existing incomplete or different run; use a new output directory', flush=True)
                failed = True
            continue
        print(f'START {name}', flush=True)
        with (output / f'{name}.log').open('w') as log:
            status = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        ok = status == 0 and complete(directory, duration)
        print(f'{"DONE" if ok else "FAILED"} {name}', flush=True)
        failed |= not ok
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
