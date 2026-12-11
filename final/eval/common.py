"""Shared parts of the evaluation: paths, per-map constants and criteria (fixed in the design review, 2026-11-11),
one run of planner/run.py, result files.

Every evaluation script runs planner/run.py as a separate process per scenario (own numba JIT, own gym), parses its
summary and appends one JSON line per run to results/<eval>_<map>.jsonl. Runs already in the file are skipped, so an
interrupted evaluation continues where it stopped; delete the file to run it again.
"""
import ast
import csv
import json
import math
import os
import platform
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))            # final/eval
FINAL = os.path.dirname(HERE)                               # final/
RUN = os.path.join(FINAL, 'planner', 'run.py')
DATA = os.path.join(FINAL, 'data')
OUT = os.environ.get('FINAL_OUT', os.path.join(FINAL, 'out'))  # run.py logs (out/log/out_log_<tag>.npy), not in git
sys.path.insert(0, os.path.join(FINAL, 'planner'))

MAPS = ('busan', 'berlin', 'long')
# what one control cycle's computation time covers (written into every result row):
# distance field update + mode selection (static mode, opponent prediction, overtake / follow decision) + planning call
TIMER = 'edt+mode+plan_call'
# standing-start minimum lap time [s] of the empty track (CasADi / IPOPT, same vehicle model, limits and 5 cm wall
# clearance) = denominator of the lap-time ratio; time limit = centre-line length / 2 m/s (design document)
OCP_LAP = dict(busan=7.06, berlin=9.31, long=17.36)
T_LIMIT = dict(busan=23.2, berlin=35.4, long=81.8)
# overtake run limit: 30 s on every map (design document 1.3 ③)
T_LIMIT_OVERTAKE = dict(busan=30.0, berlin=30.0, long=30.0)
CRITERIA = dict(                                             # targets per map (design document, never averaged)
    free=dict(completion_min=1.00, ratio_max=1.3),
    static=dict(collision_max=0.05, ratio_max=1.4),
    overtake=dict(success_min=0.80, collision_max=0.10),
    timing=dict(over_25ms_max=0.01),
)
N_FREE = 100            # MPPI seeds 0-99
N_STATIC = 100          # layouts (first 100 rows of the map's layout file), MPPI seed 0
N_OT_LAYOUTS, N_OT_STARTS = 5, 10


def layouts(map_name):
    """[(layout id, [(s, d), ...]), ...] from data/layouts/<map>/layouts.csv (box (s, d) on the map's waypoint.csv)."""
    with open(os.path.join(DATA, 'layouts', map_name, 'layouts.csv')) as f:
        rows = list(csv.DictReader(f))
    return [(r['layout'], [tuple(b[:2]) for b in ast.literal_eval(r['obstacles_config'])], r) for r in rows]


def wilson(k, n, z=1.96):
    """Wilson 95 % interval of k / n."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def run(map_name, tag, obstacles=(), seed=0, s0=None, opponent=None, sim_time=None, stop_after_lap=0.05,
        config=None, gif=None, gif_args=()):
    """one planner/run.py process -> summary dict (parsed from its printout); 'error' on a crash."""
    cmd = [sys.executable, RUN, '--map', map_name, '--seed', str(seed), '--no-plot', '--tag', tag]
    if obstacles:
        cmd += ['--obstacles', ';'.join(f'{s},{d}' for s, d in obstacles)]
    if s0 is not None:
        cmd += ['--s0', str(s0)]
    if opponent:
        cmd += ['--opponent', opponent]
    if sim_time:
        cmd += ['--sim-time', str(sim_time)]
    if stop_after_lap is not None:
        cmd += ['--stop-after-lap', str(stop_after_lap)]
    if config:
        cmd += ['--config', config]
    cmd += ['--gif', gif, '--no-hold', *gif_args] if gif else ['--no-render']
    log_path = os.path.join(OUT, 'log', f'out_log_{tag}.npy')
    if os.path.exists(log_path):
        os.remove(log_path)                     # never read cycle times of an older run with the same tag
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=FINAL)
    o = p.stdout
    g = re.search(r'sim ([\d.]+)s .*gym collision=(\w+), done=(\w+)', o)
    if not g:
        return dict(error=(p.stderr or o)[-800:])
    r = dict(t=float(g.group(1)), collision=g.group(2) == 'True')
    g = re.search(r'first lap ([\d.]+) s', o)
    r['lap1'] = float(g.group(1)) if g else None
    g = re.search(r'true min clearance body<->walls/obstacles ([-\d.]+) m', o)
    r['min_clear'] = float(g.group(1)) if g else None
    g = re.search(r'distance driven along the raceline ([\d.]+) m, obstacles passed (\d+)/(\d+)', o)
    if g:
        r.update(dist=float(g.group(1)), passed=int(g.group(2)))
    g = re.search(r'output (\{[^}]*\})', o)
    r['status'] = ast.literal_eval(g.group(1)) if g else {}
    g = re.search(r'speed mean ([\d.]+) m/s, max ([\d.]+)', o)
    if g:
        r.update(v_mean=float(g.group(1)), v_max=float(g.group(2)))
    g = re.search(r'per control cycle \(distance field \+ mode \+ planning\): mean ([\d.]+)\s+median ([\d.]+)\s+p95 '
                  r'([\d.]+)\s+max ([\d.]+) ms; within 25 ms: ([\d.]+) %', o)
    if g:
        r['cycle_ms'] = dict(zip(('mean', 'median', 'p95', 'max', 'within25_pct'), map(float, g.groups())))
    r['log'] = log_path
    if os.path.exists(r['log']):
        r['cycles'] = cycles(r['log'])         # computation time of every control cycle (design document 1.4)
    r['machine'] = machine()
    r['timer'] = TIMER
    return r


def cycles(log_path):
    """time per control cycle [ms] = distance field update + mode selection (static mode, opponent prediction,
    overtake / follow decision) + planning call (design document 1.4; perception not counted); first cycle excluded."""
    log = list(np.load(log_path, allow_pickle=True))[1:]
    return [round(r['cycle_ms'], 2) for r in log]


def machine():
    cpu = platform.processor()
    try:
        if platform.system() == 'Windows':
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0')
            cpu = winreg.QueryValueEx(k, 'ProcessorNameString')[0].strip()
        else:
            cpu = next((ln.split(':', 1)[1].strip() for ln in open('/proc/cpuinfo') if ln.startswith('model name')), cpu)
    except Exception:
        pass
    return dict(system=f'{platform.system()} {platform.release()}', cpu=cpu, logical_cpus=os.cpu_count(),
                python=platform.python_version())


def load(path):
    """result file -> {key: row}"""
    out = {}
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            for line in f:
                d = json.loads(line)
                out[d['key']] = d
    return out


def run_all(jobs, path, workers):
    """jobs = [(key, callable -> dict)], results appended to path as soon as each run ends; returns {key: row}."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    done = load(path)
    todo = [(k, f) for k, f in jobs if k not in done]
    print(f'{os.path.basename(path)}: {len(jobs) - len(todo)} runs already there, {len(todo)} to run '
          f'({workers} parallel)', flush=True)
    with ThreadPoolExecutor(max(1, workers)) as ex:
        futs = {ex.submit(f): k for k, f in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            k = futs[fut]
            row = dict(key=k, workers=max(1, workers), **fut.result())
            done[k] = row
            with open(path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(row) + '\n')
            brief = 'ERROR ' + row['error'][-200:] if 'error' in row else ', '.join(
                f'{q}={row[q]}' for q in ('collision', 'lap1', 'success', 't_success') if q in row)
            print(f'  [{i}/{len(todo)}] {k}: {brief}', flush=True)
    return done


def base_args(description):
    import argparse
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument('--maps', nargs='*', default=list(MAPS), choices=MAPS)
    ap.add_argument('--workers', type=int, default=1,
                    help='parallel run.py processes (default 1: computation time is only judged on one-at-a-time runs)')
    ap.add_argument('--results', default=os.path.join(FINAL, 'results'), help='folder of the result files')
    ap.add_argument('--n', type=int, default=None, help='only the first n runs per map (quick check)')
    return ap
