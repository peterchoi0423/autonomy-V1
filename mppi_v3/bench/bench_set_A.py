#!/usr/bin/env python3
"""Busan set A benchmark (layouts/busan/set_A_layouts.csv, 100 layouts x 3 boxes 0.5 x 0.5 on the FMTC raceline).

Each layout = one run.py process (config.yaml + the variant, maps/busan, MPPI seed 0 like the v1
benchmark, 2 laps or collision), variant from variants.VARIANTS. Results are appended to mppi_v3/out/bench/setA_<variant>.jsonl; rows already there are
skipped (delete the file to run again).

    cd mppi_v3/bench
    python bench_set_A.py --variant x08_wpsfg2vw4wacA --start 0 --count 100 --workers 8
    python bench_set_A.py --variant x08_wpsfg2vw4wacA --layouts 1 171      # only these layout ids
    python bench_set_A.py --variant x08_wpsfg2vw4wacA --summary            # totals of the jsonl so far
"""
import argparse
import ast
import csv
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from variants import run_case  # noqa: E402

CSV = os.path.join(os.path.dirname(SO), 'layouts', 'busan', 'set_A_layouts.csv')


def load(path=CSV):
    with open(path) as f:
        return [r for r in csv.DictReader(f)]


def verdict(r):
    if 'error' in r:
        return 'ERROR'
    if r['collision']:
        return 'COLLISION'
    return 'done' if r['done'] else 'stall/time'


def summary(rows_csv, res):
    n = len(res)
    cnt = {}
    for k, r in res.items():
        cnt[verdict(r)] = cnt.get(verdict(r), 0) + 1
    v1 = {r['layout']: r for r in rows_csv}
    v1_ok = sum(1 for k in res if v1[k]['v1_completed'] == 'True' and v1[k]['v1_collision'] == 'False')
    fixed = [k for k, r in res.items() if verdict(r) == 'done' and v1[k]['v1_collision'] == 'True']
    broke = [k for k, r in res.items() if verdict(r) != 'done' and v1[k]['v1_collision'] == 'False'
             and v1[k]['v1_completed'] == 'True']
    print(f'--- {n} layouts: {cnt};  v1 clean {v1_ok}/{n};  v1 collision -> now done: {fixed};  '
          f'v1 clean -> now not done: {broke}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--count', type=int, default=10)
    ap.add_argument('--variant', default='x08_wpsfg2vw4wacA')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--sim-time', type=float, default=50.0,
                    help='sim time limit [s] (2 clean laps take ~20 s; a stall then ends at this limit)')
    ap.add_argument('--summary', action='store_true')
    ap.add_argument('--layouts', nargs='*', help='only these layout ids (instead of --start / --count)')
    a = ap.parse_args()
    rows = load()
    if a.layouts:
        sel = [r for r in rows if r['layout'] in a.layouts]
        a.start, a.count = 0, len(sel)
        rows_all, rows = rows, sel
    else:
        rows_all = rows
    out = os.path.join(SO, 'out', 'bench', f'setA_{a.variant}.jsonl')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    res = {}
    if os.path.exists(out):
        for line in open(out):
            d = json.loads(line)
            res[d['layout']] = d['r']
    if not a.summary:
        todo = [r for r in rows[a.start:a.start + a.count] if r['layout'] not in res]

        def job(r):
            obs = [(o[0], o[1], None) for o in ast.literal_eval(r['obstacles_config'])]
            return r, run_case(int(r['layout']), obs, a.variant, a.seed, sim_time=a.sim_time)
        with ThreadPoolExecutor(a.workers) as ex:
            for fut in as_completed([ex.submit(job, r) for r in todo]):      # saved as soon as each one ends
                r, rr = fut.result()
                res[r['layout']] = rr
                with open(out, 'a') as f:
                    f.write(json.dumps(dict(layout=r['layout'], r=rr)) + '\n')
        for r in rows[a.start:a.start + a.count]:
            rr = res[r['layout']]
            v1 = ('v1 COLLISION' if r['v1_collision'] == 'True' else
                   ('v1 done' if r['v1_completed'] == 'True' else 'v1 not done'))
            if 'error' in rr:
                print(f"L{int(r['layout']):3d} ERROR {rr['error'][-300:]}")
                continue
            print(f"L{int(r['layout']):3d} {verdict(rr):10s} t {rr['t']:6.2f}  passed {rr.get('passed')}/3  lap1 {rr['lap1']}  "
                  f"min clear {rr['min_clear']:.3f}  fallback {rr['status'].get('prev_plan', 0)} / infeasible "
                  f"{rr['status'].get('infeasible', 0)}   | {v1} (lap {r['v1_lap_time'] or '-'}, clear {r['v1_min_clearance']})",
                  flush=True)
    summary(rows_all, res)


if __name__ == '__main__':
    main()
