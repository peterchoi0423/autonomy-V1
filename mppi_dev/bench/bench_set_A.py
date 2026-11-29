#!/usr/bin/env python3
"""Busan set A benchmark for mppi_dev (layouts/busan/set_A_layouts.csv): one run.py process per layout
(config.yaml of mppi_dev, maps/busan, MPPI seed 0, 2 laps or collision, sim time limit 50 s), variant = extra run.py
arguments (VARIANTS below).

Results are appended to mppi_dev/out/bench/setA_<variant>.jsonl as soon as each run ends; layouts already in that
file are skipped (re-running continues an interrupted benchmark).

    cd mppi_dev/bench
    python bench_set_A.py --variant ocp_x08 --start 0 --count 100 --workers 4
    python bench_set_A.py --variant v2 --layouts 16 38
    python bench_set_A.py --variant ocp_x08 --summary
"""
import argparse
import ast
import csv
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
DEV = os.path.dirname(HERE)                                       # mppi_dev/
CSV = os.path.join(os.path.dirname(DEV), 'layouts', 'busan', 'set_A_layouts.csv')

# set A boxes are (s, d) on maps/busan/waypoint.csv (FMTC raceline); variants with another reference line keep the
# boxes there with --obstacle-frame waypoint.csv
_OCP = ['--waypoint', 'waypoint_ocp.csv', '--obstacle-frame', 'waypoint.csv']
VARIANTS = {
    'v2':         [],                                                     # = mppi_v2 (FMTC line, speed clip on)
    'ocp_base':   _OCP,                                                   # optimal OCP line for everything, clip on
    'ocp_noclip': _OCP + ['--no-speed-clip'],                             # ... clip off
    'ocp_x08':    _OCP + ['--no-speed-clip', '--nominal', 'waypoint_nominal_x08.csv'],   # nominal = conservative x0.8
    'ocp_m1':     _OCP + ['--no-speed-clip', '--nominal', 'waypoint_nominal_m1.csv'],    # nominal = conservative -1 m/s
    # step 0: the split alone on the v2 line (cost / bound = FMTC line, nominal = FMTC path x0.8)
    'fmtc_x08':   ['--no-speed-clip', '--nominal', 'waypoint_nominal_fmtc_x08.csv'],
    # ocp_x08 + side locked once the obstacle face and both side walls are seen
    'ocp_x08_lock': _OCP + ['--no-speed-clip', '--nominal', 'waypoint_nominal_x08.csv', '--lock-side'],
    # ocp_x08 + teammate's TwoScale MPPI (twoscale_nom.py)
    'ts_x08':     _OCP + ['--no-speed-clip', '--nominal', 'waypoint_nominal_x08.csv', '--twoscale'],
    # ocp_x08 + the simulator's 10 ms steering delay modelled in the rollouts
    'x08_sd':     _OCP + ['--no-speed-clip', '--nominal', 'waypoint_nominal_x08.csv', '--steer-delay', '0.01'],
    # ocp_x08 + pass-and-keep warm start (passwarm.py): best setting so far
    'pw5s_x08':   _OCP + ['--no-speed-clip', '--nominal', 'waypoint_nominal_x08.csv', '--pass-warm', '--pw-clear', '0.05',
                          '--pw-tail', 'coast', '--pw-noise', '0.5', '--pw-sd', '0.05'],
    'pw5s_ns_x08': _OCP + ['--no-speed-clip', '--nominal', 'waypoint_nominal_x08.csv', '--pass-warm',
                           '--pw-clear', '0.05', '--pw-tail', 'coast', '--pw-noise', '0.5', '--pw-sd', '0.05',
                           '--pw-no-slow'],
}


def run_case(L, obstacles, variant, seed, sim_time, config, map_name='busan'):
    """one layout -> dict(t, collision, done, status, min_clear, dist, passed, lap1, samples, v_mean) or dict(error)."""
    obs = ';'.join(f'{o[0]},{o[1]}' for o in obstacles)
    cmd = [sys.executable, os.path.join(DEV, 'run.py'), '--config', config, '--map', map_name,
           '--obstacles', obs, '--seed', str(seed), '--no-plot', '--no-render', '--sim-time', str(sim_time),
           '--tag', f'{variant}_L{L}'] + VARIANTS[variant]
    p = subprocess.run(cmd, capture_output=True, text=True)
    out = p.stdout
    m = re.search(r'sim ([\d.]+)s .*gym collision=(\w+), done=(\w+)', out)
    if not m:
        return dict(error=p.stderr[-800:])
    r = dict(t=float(m.group(1)), collision=m.group(2) == 'True', done=m.group(3) == 'True')
    m = re.search(r'output (\{[^}]*\})', out)
    r['status'] = ast.literal_eval(m.group(1)) if m else {}
    m = re.search(r'true min clearance body<->walls/obstacles ([-\d.]+) m', out)
    r['min_clear'] = float(m.group(1)) if m else None
    m = re.search(r'distance driven along the raceline ([\d.]+) m, obstacles passed (\d+)/(\d+)', out)
    if m:
        r.update(dist=float(m.group(1)), passed=int(m.group(2)))
    m = re.search(r'first lap ([\d.]+) s', out)
    r['lap1'] = float(m.group(1)) if m else None
    m = re.search(r'samples per plan \(mean %\): feasible ([\d.]+), speed-bound violated ([\d.]+), wall/obstacle violated '
                  r'([\d.]+), speed-clipped ([\d.]+), input-bound clipped ([\d.]+)', out)
    if m:
        r['samples'] = dict(zip(('feasible', 'v_viol', 'wall_viol', 'v_clip', 'in_clip'), map(float, m.groups())))
    m = re.search(r'speed mean ([\d.]+) m/s', out)
    r['v_mean'] = float(m.group(1)) if m else None
    return r


def verdict(r):
    if 'error' in r:
        return 'ERROR'
    if r['collision']:
        return 'COLLISION'
    return 'done' if r['done'] else 'stall/time'


def summary(res):
    cnt = {}
    for r in res.values():
        cnt[verdict(r)] = cnt.get(verdict(r), 0) + 1
    laps = [r['lap1'] for r in res.values() if verdict(r) == 'done' and r.get('lap1')]
    print(f'--- {len(res)} layouts: {cnt};  mean lap 1 (done) '
          f'{sum(laps) / len(laps) if laps else float("nan"):.2f} s', flush=True)
    for k in ('feasible', 'v_viol', 'wall_viol', 'v_clip', 'in_clip'):
        q = [r['samples'][k] for r in res.values() if r.get('samples')]
        if q:
            print(f'    samples {k:9s} mean {sum(q) / len(q):5.1f} %')
    bad = sorted(int(k) for k, r in res.items() if verdict(r) != 'done')
    if bad:
        print(f'    not done: {bad}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', default='ocp_x08', choices=list(VARIANTS))
    ap.add_argument('--csv', default=CSV, help='layout csv (default: layouts/busan/set_A_layouts.csv of the repo)')
    ap.add_argument('--map', default='busan', help='map folder in maps/ the layouts belong to')
    ap.add_argument('--config', default=os.path.join(DEV, 'config.yaml'))
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--count', type=int, default=10)
    ap.add_argument('--layouts', nargs='*', help='only these layout ids (instead of --start / --count)')
    ap.add_argument('--seed', type=int, default=0, help='MPPI noise seed')
    ap.add_argument('--workers', type=int, default=3, help='parallel run.py processes')
    ap.add_argument('--sim-time', type=float, default=50.0,
                    help='sim time limit [s] (2 clean laps take ~20 s; a stall ends at this limit)')
    ap.add_argument('--summary', action='store_true')
    a = ap.parse_args()
    with open(a.csv) as f:
        rows_all = list(csv.DictReader(f))
    rows = [r for r in rows_all if r['layout'] in a.layouts] if a.layouts else rows_all[a.start:a.start + a.count]
    out = os.path.join(DEV, 'out', 'bench', f'setA_{a.variant}.jsonl')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    res = {}
    if os.path.exists(out):
        for line in open(out):
            d = json.loads(line)
            res[d['layout']] = d['r']
    if not a.summary:
        todo = [r for r in rows if r['layout'] not in res]

        def job(r):
            obs = ast.literal_eval(r['obstacles_config'])
            return r, run_case(int(r['layout']), obs, a.variant, a.seed, a.sim_time, a.config, a.map)
        with ThreadPoolExecutor(a.workers) as ex:
            for fut in as_completed([ex.submit(job, r) for r in todo]):
                r, rr = fut.result()
                res[r['layout']] = rr
                with open(out, 'a') as f:
                    f.write(json.dumps(dict(layout=r['layout'], r=rr)) + '\n')
                if 'error' in rr:
                    print(f"L{int(r['layout']):3d} ERROR {rr['error'][-300:]}", flush=True)
                    continue
                sm = rr.get('samples') or {}
                print(f"L{int(r['layout']):3d} {verdict(rr):10s} t {rr['t']:6.2f}  passed {rr.get('passed')}/3  "
                      f"lap1 {rr['lap1']}  min clear {rr['min_clear']:.3f}  fallback {rr['status'].get('prev_plan', 0)}"
                      f" / infeasible {rr['status'].get('infeasible', 0)}  feasible samples {sm.get('feasible', '-')} %",
                      flush=True)
    sel = {r['layout'] for r in rows}
    summary(res if a.summary else {k: v for k, v in res.items() if k in sel})


if __name__ == '__main__':
    main()
