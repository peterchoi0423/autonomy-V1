#!/usr/bin/env python3
"""Busan set A benchmark for MPPI v2 (layouts/busan/set_A_layouts.csv): one run.py process per layout (config.yaml of
mppi_v2 as is, maps/busan (map.yaml, waypoint.csv), MPPI seed 0, 2 laps or collision, sim time limit 50 s).

Results are appended to mppi_v2/out/bench/setA_<tag>.jsonl as soon as each run ends; layouts already in that file
are skipped (re-running continues an interrupted benchmark).

    cd mppi_v2/bench
    python bench_set_A.py --start 0 --count 10          # csv rows 0..9
    python bench_set_A.py --start 0 --count 100 --workers 4
    python bench_set_A.py --layouts 16 38               # only these layout ids
    python bench_set_A.py --summary                     # totals of the jsonl so far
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
V2 = os.path.dirname(HERE)                                        # mppi_v2/
CSV = os.path.join(os.path.dirname(V2), 'layouts', 'busan', 'set_A_layouts.csv')


def run_case(L, obstacles, seed, sim_time, config, tag, map_name='busan'):
    """one layout -> dict(t, collision, done, status, min_clear, dist, passed, lap1, v_mean) or dict(error)."""
    obs = ';'.join(f'{o[0]},{o[1]}' for o in obstacles)
    cmd = [sys.executable, os.path.join(V2, 'run.py'), '--config', config, '--map', map_name,
           '--obstacles', obs, '--seed', str(seed), '--no-plot',
           '--no-render', '--sim-time', str(sim_time), '--tag', f'{tag}_L{L}']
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
    m = re.search(r'speed mean ([\d.]+) m/s', out)
    r['v_mean'] = float(m.group(1)) if m else None
    return r


def verdict(r):
    if 'error' in r:
        return 'ERROR'
    if r['collision']:
        return 'COLLISION'
    return 'done' if r['done'] else 'stall/time'


def summary(rows_csv, res):
    cnt = {}
    for r in res.values():
        cnt[verdict(r)] = cnt.get(verdict(r), 0) + 1
    laps = [r['lap1'] for r in res.values() if verdict(r) == 'done' and r.get('lap1')]
    v1 = {r['layout']: r for r in rows_csv}
    v1_ok = sum(1 for k in res if v1[k]['v1_completed'] == 'True' and v1[k]['v1_collision'] == 'False')
    print(f'--- {len(res)} layouts: {cnt};  mean lap 1 (done) '
          f'{sum(laps) / len(laps) if laps else float("nan"):.2f} s;  v1 clean {v1_ok}/{len(res)}', flush=True)
    bad = sorted((int(k) for k, r in res.items() if verdict(r) != 'done'))
    if bad:
        print(f'    not done: {bad}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', default=CSV, help='layout csv (default: layouts/busan/set_A_layouts.csv of the repo)')
    ap.add_argument('--map', default='busan', help='map folder in maps/ the layouts belong to')
    ap.add_argument('--config', default=os.path.join(V2, 'config.yaml'))
    ap.add_argument('--tag', default='v2', help='result file setA_<tag>.jsonl and log name prefix')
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
    out = os.path.join(V2, 'out', 'bench', f'setA_{a.tag}.jsonl')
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
            return r, run_case(int(r['layout']), obs, a.seed, a.sim_time, a.config, a.tag, a.map)
        with ThreadPoolExecutor(a.workers) as ex:
            for fut in as_completed([ex.submit(job, r) for r in todo]):
                r, rr = fut.result()
                res[r['layout']] = rr
                with open(out, 'a') as f:
                    f.write(json.dumps(dict(layout=r['layout'], r=rr)) + '\n')
                if 'error' in rr:
                    print(f"L{int(r['layout']):3d} ERROR {rr['error'][-300:]}", flush=True)
                    continue
                v1 = ('v1 COLLISION' if r['v1_collision'] == 'True' else
                      ('v1 done' if r['v1_completed'] == 'True' else 'v1 not done'))
                print(f"L{int(r['layout']):3d} {verdict(rr):10s} t {rr['t']:6.2f}  passed {rr.get('passed')}/3  "
                      f"lap1 {rr['lap1']}  min clear {rr['min_clear']:.3f}  fallback {rr['status'].get('prev_plan', 0)}"
                      f" / infeasible {rr['status'].get('infeasible', 0)}   | {v1} (lap {r['v1_lap_time'] or '-'})",
                      flush=True)
    summary(rows_all, {k: v for k, v in res.items() if k in {r['layout'] for r in rows} or a.summary})


if __name__ == '__main__':
    main()
