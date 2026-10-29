'''
replay_liquid_dump.py
=====================
Check that the fast path of a liquid scheme gives the same results as the
reference path, bit for bit, on calls saved from real runs.

A dump is a pickle of the model state before one call of the scheme, as written
by a state-dump hook in time_evolve(). It has the keys 'state' (the model
__dict__), 'kind' (the scheme), 'step', 'replay_step' (the index of the step in
the saved time window), 'modeltime', and optionally 'outputs' (the return values
of the call in the run).

Usage, from CFM_main:

    python replay_liquid_dump.py record <dump folder> <baseline file> [--only a,b]
    python replay_liquid_dump.py compare <dump folder> <baseline file>
                                 [--quick] [--warmup] [--only a,b]

- record: run the reference path on each dump. Write the return values, the
  model state after the call, the wall time, and the machine data to the
  baseline file. The file is written again after each dump. record also says if
  the replay equals the outputs saved in the dump by the run (information only:
  the run can be on another machine).
- compare: run the fast path on each dump and compare it with the baseline. The
  return values and every item of the model __dict__ after the call must be
  equal: the same type, dtype and shape, and np.array_equal with equal_nan.
  The exit status is 1 if any dump differs.
    --quick   only the dumps with a reference time below QUICK_LIMIT_S.
    --warmup  run the fast path once, untimed, on the fastest dump first (for
              code that compiles at the first call).
    --only    only the dumps whose names contain one of these strings.

A baseline is valid only on the machine that made it, for the reference code
that made it. compare warns if the reference source files changed since.
'''

import argparse
import copy
import glob
import hashlib
import importlib
import os
import pickle
import platform
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd

from firn_density_nospin import FirnDensityNoSpin

QUICK_LIMIT_S = 30.

RESINGLEDOMAIN_OUTPUTS = ('rho', 'age', 'dz', 'Tz', 'z', 'mass', 'dzn', 'LWC', 'PLWC_mem', 'r2',
                          'refrozen', 'Trunoff', 'dh_melt')

# For each dump kind: the reference function, the fast function (module, name),
# the names of the return values, and the reference source files.
SCHEMES = {
    'resingledomain': {
        'reference': ('re_snowpack', 'resingledomain'),
        'fast': ('re_snowpack_fast', 'resingledomain'),
        'outputs': RESINGLEDOMAIN_OUTPUTS,
        'sources': ('re_snowpack.py', 'fcts_snowpackflow.py'),
    },
}

# Attributes of the dump that are not part of the model state of this branch
# (counters of older instrumented runs).
DROP = ('r1m_year', 'r1m_year_totals', 'r1m_geometry_rows')


def get_function(module_and_name):
    module, name = module_and_name
    return getattr(importlib.import_module(module), name)


def load_model(dump, out_folder):
    '''Return a FirnDensityNoSpin with a copy of the saved state, without __init__.'''
    model = FirnDensityNoSpin.__new__(FirnDensityNoSpin)
    model.__dict__.update(copy.deepcopy(dump['state']))
    model.c['resultsFolder'] = out_folder
    for name in DROP:
        model.__dict__.pop(name, None)
    return model


def run_call(dump, path):
    '''
    Run one call of the dump with the reference or the fast path ('reference' or
    'fast'). Return the outputs, the model state after the call, and the wall time.
    '''
    function = get_function(SCHEMES[dump['kind']][path])
    with tempfile.TemporaryDirectory() as out_folder:
        model = load_model(dump, out_folder)
        start = time.perf_counter()
        outputs = function(model, dump['replay_step'])
        wall_time = time.perf_counter() - start
        model.c['resultsFolder'] = None  # the folder name differs from call to call
    return outputs, model.__dict__, wall_time


def differences(a, b, name=''):
    '''Return the names of the items where a and b are not equal bit for bit.'''
    if type(a) is not type(b):
        return [f'{name} (type {type(a).__name__} != {type(b).__name__})']
    if isinstance(a, np.ndarray):
        if a.dtype != b.dtype or a.shape != b.shape:
            return [f'{name} (dtype or shape)']
        equal_nan = a.dtype.kind in 'fc'
        return [] if np.array_equal(a, b, equal_nan=equal_nan) else [name]
    if isinstance(a, pd.Index):
        return [] if a.equals(b) and a.dtype == b.dtype else [name]
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return [f'{name} (keys)']
        return [d for key in a for d in differences(a[key], b[key], f'{name}[{key!r}]')]
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return [f'{name} (length)']
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in differences(x, y, f'{name}[{i}]')]
    if isinstance(a, (float, np.floating)) and np.isnan(a) and np.isnan(b):
        return []
    return [] if a == b else [name]


def compare_call(outputs, state, reference):
    '''Return the names of the outputs and state items that differ from the reference.'''
    names = SCHEMES[reference['kind']]['outputs']
    found = []
    for name, value, ref_value in zip(names, outputs, reference['outputs']):
        found += differences(ref_value, value, f'out.{name}')
    if state.keys() != reference['state'].keys():
        found.append('state (keys: ' + repr(sorted(set(state) ^ set(reference['state']))) + ')')
    for key in state.keys() & reference['state'].keys():
        found += differences(reference['state'][key], state[key], f'self.{key}')
    return found


def source_hashes(kind):
    '''sha256 of each reference source file of the scheme.'''
    here = os.path.dirname(os.path.abspath(__file__))
    hashes = {}
    for name in SCHEMES[kind]['sources']:
        with open(os.path.join(here, name), 'rb') as f:
            hashes[name] = hashlib.sha256(f.read()).hexdigest()
    return hashes


def git_commit():
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        return subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=here, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return 'unknown'


def machine_data():
    try:
        cpu = subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], capture_output=True,
                             text=True).stdout.strip()
    except OSError:
        cpu = ''
    return {'node': platform.node(), 'platform': platform.platform(), 'machine': platform.machine(),
            'cpu': cpu or platform.processor(), 'python': platform.python_version(),
            'numpy': np.__version__}


def dump_paths(folder, only=None):
    paths = sorted(glob.glob(os.path.join(folder, '*.pkl')))
    if only:
        paths = [p for p in paths if any(s in os.path.basename(p) for s in only)]
    return paths


def load_dump(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def dump_name(path):
    return os.path.splitext(os.path.basename(path))[0]


def record(args):
    baseline = {'machine': machine_data(), 'reference_commit': git_commit(), 'sources': {}, 'calls': {}}
    print(f"machine {baseline['machine']}")
    print(f"{'dump':32s} {'ref s':>9s}  run outputs")
    for path in dump_paths(args.dump_folder, args.only):
        dump = load_dump(path)
        baseline['sources'][dump['kind']] = source_hashes(dump['kind'])
        outputs, state, wall_time = run_call(dump, 'reference')
        entry = {'kind': dump['kind'], 'step': dump['step'], 'modeltime': dump['modeltime'],
                 'outputs': outputs, 'state': state, 'wall_time_s': wall_time}
        if 'outputs' in dump:
            names = SCHEMES[dump['kind']]['outputs']
            differ = [d for n, x, y in zip(names, dump['outputs'], outputs) for d in differences(x, y, n)]
            entry['equal_to_run'] = not differ
            run_note = 'equal' if not differ else 'differ: ' + ', '.join(differ)
        else:
            run_note = 'not in the dump'
        baseline['calls'][dump_name(path)] = entry
        with open(args.baseline, 'wb') as f:
            pickle.dump(baseline, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f'{dump_name(path):32s} {wall_time:9.2f}  {run_note}', flush=True)
    print(f'baseline written to {args.baseline}')


def compare(args):
    with open(args.baseline, 'rb') as f:
        baseline = pickle.load(f)
    print(f"baseline: commit {baseline['reference_commit']}, {baseline['machine']}")
    if baseline['machine']['node'] != platform.node() or baseline['machine']['numpy'] != np.__version__:
        print(f'WARNING: baseline from another machine or NumPy version: {machine_data()}')
    for kind, hashes in baseline['sources'].items():
        if source_hashes(kind) != hashes:
            print(f'WARNING: the reference source files of {kind} changed since the baseline')

    paths = [p for p in dump_paths(args.dump_folder, args.only) if dump_name(p) in baseline['calls']]
    if args.quick:
        paths = [p for p in paths if baseline['calls'][dump_name(p)]['wall_time_s'] < QUICK_LIMIT_S]
    if not paths:
        sys.exit('no dumps to compare')
    if args.warmup:
        fastest = min(paths, key=lambda p: baseline['calls'][dump_name(p)]['wall_time_s'])
        run_call(load_dump(fastest), 'fast')

    print(f"{'dump':32s} {'ref s':>9s} {'fast s':>9s} {'speed-up':>8s}  result")
    total_ref = total_fast = 0.
    failed = []
    for path in paths:
        name = dump_name(path)
        reference = baseline['calls'][name]
        outputs, state, wall_time = run_call(load_dump(path), 'fast')
        differ = compare_call(outputs, state, reference)
        total_ref += reference['wall_time_s']
        total_fast += wall_time
        result = 'equal' if not differ else 'DIFFER: ' + ', '.join(differ)
        if differ:
            failed.append(name)
        print(f"{name:32s} {reference['wall_time_s']:9.2f} {wall_time:9.2f} "
              f"{reference['wall_time_s'] / wall_time:8.2f}  {result}", flush=True)
    print(f"{'total':32s} {total_ref:9.2f} {total_fast:9.2f} {total_ref / total_fast:8.2f}")
    print(f'{len(paths) - len(failed)} of {len(paths)} dumps equal')
    if failed:
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('record', 'compare'):
        p = sub.add_parser(command)
        p.add_argument('dump_folder')
        p.add_argument('baseline')
        p.add_argument('--only', type=lambda s: s.split(','), default=None)
        if command == 'compare':
            p.add_argument('--quick', action='store_true')
            p.add_argument('--warmup', action='store_true')
    args = parser.parse_args()
    record(args) if args.command == 'record' else compare(args)


if __name__ == '__main__':
    main()
