#!/usr/bin/env python3
"""Random static-obstacle layouts on every map (not only the IFAC set A): generality check of a planner variant.

Layout k of map M is drawn from seed (map index, k): 2-4 boxes, length / width 0.3-0.6 m, s in [4, L - 2] on the map's
waypoint.csv line, 30 % of the boxes placed 1.2-2.0 m after the previous one (consecutive boxes), lateral position
uniform inside the track; the only rule is that each box leaves one side gap >= 0.6 m (car 0.31 + 2 x 0.05 + 0.19).
Each run = run.py with the v2 planner settings (fallback_prev, side_rule ego; config.yaml otherwise), MPPI seed 0,
2 laps or collision, time limit 2 x profile lap x 1.8 + 8 s.  Results: out/analysis/maps_<variant>.jsonl.

    python bench_maps.py --variant base --maps example_map berlin ifac_2026 --count 20
    python bench_maps.py --variant wpp --summary
variants: base = v2 settings; wpp = base + --wp-path
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.dirname(HERE)
sys.path.insert(0, SO)
from reference_line import ReferenceLine  # noqa: E402
import wp_quality  # noqa: E402

MAPS = os.path.join(os.path.dirname(SO), 'map')
MAP_IDS = {'example_map': 0, 'berlin': 1, 'ifac_2026': 2}
VARIANTS = {'base': [], 'wpp': ['--wp-path']}
SETA = []


def layouts(name, count):
    ref = ReferenceLine(os.path.join(MAPS, name, 'waypoint.csv'), os.path.join(MAPS, name, 'map'))
    out = []
    for k in range(count):
        rng = np.random.default_rng([MAP_IDS[name], k])
        n = int(rng.integers(2, 5))
        boxes = []
        tries = 0
        while len(boxes) < n and tries < 500:
            tries += 1
            ln, wd = float(rng.uniform(0.3, 0.6)), float(rng.uniform(0.3, 0.6))
            if boxes and rng.random() < 0.3:
                s = boxes[-1][0] + float(rng.uniform(1.2, 2.0))
            else:
                s = float(rng.uniform(4.0, ref.length - 2.0))
            if s > ref.length - 2.0 or any(abs(ref.ds_wrap(s, b[0])) < 1.2 for b in boxes):
                continue
            wr, wl = (float(v) for v in ref.d_bounds(s))
            lo, hi = wr + wd / 2 + 0.05, wl - wd / 2 - 0.05
            if hi <= lo:
                continue
            d = float(rng.uniform(lo, hi))
            if max(wl - (d + wd / 2), (d - wd / 2) - wr) < 0.6:
                continue
            boxes.append((round(s, 3), round(d, 3), round(ln, 3), round(wd, 3)))
        boxes.sort()
        out.append(boxes)
    return out, ref


def lap_time(name):
    d = np.loadtxt(os.path.join(MAPS, name, 'waypoint.csv'), delimiter=';', comments='#')
    return float(np.sum(np.diff(d[:, 0]) / np.maximum(d[:-1, 5], 0.1)))


def run_one(name, k, boxes, variant, sim_time, waypoint='waypoint.csv'):
    with open(os.path.join(SO, 'config.yaml'), encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    cfg['sampling']['fallback_prev'] = True
    cfg['mode']['side_rule'] = 'ego'
    tmp = os.path.join(tempfile.gettempdir(), f'cfg_maps_{variant}_{name}_{k}.yaml')
    with open(tmp, 'w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f)
    obs = ';'.join(','.join(str(v) for v in b) for b in boxes)
    cmd = [sys.executable, os.path.join(SO, 'run.py'), '--config', tmp, '--map', name, '--waypoint', waypoint,
           '--obstacles', obs, '--seed', '0', '--no-plot', '--no-render', '--sim-time', f'{sim_time:.1f}',
           '--tag', f'maps_{variant}_{name}_{k}'] + VARIANTS[variant]
    env = dict(os.environ)
    dump = os.path.join(tempfile.gettempdir(), f'wpp_dump_{variant}_{name}_{k}.npy')
    if '--wp-path' in VARIANTS[variant]:
        env['WPP_DUMP'] = dump
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    out = p.stdout
    m = re.search(r'sim ([\d.]+)s .*gym collision=(\w+), done=(\w+)', out)
    if not m:
        return dict(error=p.stderr[-800:])
    r = dict(t=float(m.group(1)), collision=m.group(2) == 'True', done=m.group(3) == 'True')
    m = re.search(r'true min clearance body<->walls/obstacles ([-\d.]+) m', out)
    r['min_clear'] = float(m.group(1)) if m else None
    m = re.search(r'distance driven along the raceline ([\d.]+) m, obstacles passed (\d+)/(\d+)', out)
    if m:
        r.update(dist=float(m.group(1)), passed=int(m.group(2)), n_obs=int(m.group(3)))
    m = re.search(r'first lap ([\d.]+) s', out)
    r['lap1'] = float(m.group(1)) if m else None
    m = re.search(r'plan time ms: mean ([\d.]+)', out)
    r['plan_ms'] = float(m.group(1)) if m else None
    m = re.search(r'wp path: used in (\d+) avoid plans \(nominal feasible in (\d+)\), blocked (\d+), mean ([\d.]+) ms', out)
    if m:
        r['wpp'] = dict(used=int(m.group(1)), nom_feasible=int(m.group(2)), blocked=int(m.group(3)), ms=float(m.group(4)))
    if os.path.exists(dump):
        try:
            r['quality'] = wp_quality.evaluate(dump, name, waypoint, boxes)
        except Exception as ex:      # noqa: BLE001
            r['quality'] = dict(error=repr(ex))
        os.remove(dump)
    return r


def verdict(r):
    if 'error' in r:
        return 'ERROR'
    if r['collision']:
        return 'COLLISION'
    return 'done' if r['done'] else 'stall/time'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', default='base', choices=list(VARIANTS))
    ap.add_argument('--maps', nargs='*', default=list(MAP_IDS))
    ap.add_argument('--count', type=int, default=20)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--summary', action='store_true')
    ap.add_argument('--show', action='store_true', help='print the layouts and exit')
    ap.add_argument('--setA', action='store_true', help='IFAC set A layouts (ifac_2026, FMTC raceline frame) instead')
    ap.add_argument('--start', type=int, default=0)
    a = ap.parse_args()
    path = os.path.join(SO, 'out', 'analysis', f"{'setA' if a.setA else 'maps'}q_{a.variant}.jsonl")
    if a.setA:
        import ast
        import csv
        rows = list(csv.DictReader(open(os.path.join(os.path.dirname(SO), 'others', 'docs', 'ifac_set_A_layouts.csv'))))
        a.maps = ['ifac_2026']
        SETA[:] = [ast.literal_eval(r['obstacles_config']) for r in rows][a.start:a.start + a.count]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    res = {}
    if os.path.exists(path):
        for line in open(path):
            q = json.loads(line)
            res[(q['map'], q['k'])] = q
    jobs = []
    for name in a.maps:
        lays = SETA if a.setA else layouts(name, a.count)[0]
        if a.show:
            for k, b in enumerate(lays):
                print(name, k, b)
            continue
        T = 50.0 if a.setA else 2 * lap_time(name) * 1.8 + 8.0
        k0 = a.start if a.setA else 0
        jobs += [(name, k0 + k, b, T) for k, b in enumerate(lays) if (name, k0 + k) not in res]
    if a.show:
        return
    if not a.summary and jobs:
        with ThreadPoolExecutor(a.workers) as ex:
            wp = 'waypoint_raceline.csv' if a.setA else 'waypoint.csv'
            futs = {ex.submit(run_one, n, k, b, a.variant, T, wp): (n, k, b) for n, k, b, T in jobs}
            for fut in as_completed(futs):
                n, k, b = futs[fut]
                r = fut.result()
                q = dict(map=n, k=k, boxes=b, r=r)
                res[(n, k)] = q
                with open(path, 'a') as f:
                    f.write(json.dumps(q) + '\n')
                qq = r.get('quality', {})
                print(f"{n:12s} {k:3d} {verdict(r):10s} t {r.get('t', 0):6.2f} passed {r.get('passed')}/{r.get('n_obs')} "
                      f"lap1 {r.get('lap1')} min clear {r.get('min_clear')} | paths {qq.get('n')} true clear>=0.05 "
                      f"{qq.get('frac_clear05')} >=0 {qq.get('frac_clear0')} kappa ok {qq.get('frac_kappa_ok')} "
                      f"flips {qq.get('flips')} blocked {qq.get('blocked')}", flush=True)
    for name in a.maps:
        rows = [q for (n, k), q in res.items() if n == name]
        cnt = {}
        for q in rows:
            cnt[verdict(q['r'])] = cnt.get(verdict(q['r']), 0) + 1
        laps = [q['r']['lap1'] for q in rows if q['r'].get('lap1')]
        bad = sorted(k for (n, k), q in res.items() if n == name and verdict(q['r']) != 'done')
        print(f'{a.variant} {name}: {len(rows)} layouts {cnt}; lap1 mean {np.mean(laps) if laps else float("nan"):.2f}; '
              f'not done {bad}')
        Q = [q['r']['quality'] for q in rows if q['r'].get('quality', {}).get('n')]
        if Q:
            n = sum(x['n'] for x in Q)
            f05 = sum(x['frac_clear05'] * x['n'] for x in Q) / n
            f0 = sum(x['frac_clear0'] * x['n'] for x in Q) / n
            fk = sum(x['frac_kappa_ok'] * x['n'] for x in Q) / n
            print(f'   paths {n}: true clearance >= 0.05 {100 * f05:.1f} %, >= 0 {100 * f0:.1f} %, curvature ok '
                  f'{100 * fk:.1f} %, blocked {sum(x["blocked"] for x in Q)}, side flips {sum(x["flips"] for x in Q)} '
                  f'(layouts with flips {sum(1 for x in Q if x["flips"])}), worst clearance '
                  f'{min(x["clear_min"] for x in Q):.3f}')


if __name__ == '__main__':
    main()
