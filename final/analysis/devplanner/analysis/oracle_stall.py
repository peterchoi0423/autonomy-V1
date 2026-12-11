#!/usr/bin/env python3
"""Stall cases of the IFAC set A benchmark (closer + fallback_prev): can the oracle pass where the planner stopped?

For each stalled layout the run is reproduced exactly (Driver.step, config.yaml, seed 0, fallback_prev on) until,
in the lap of the stall, the box ahead of / beside the stopping point is seen within the detect range; from then
on oracle_drive.drive picks every cycle the best of mppi500 / big 20000 / wide 20000 / avoid_L / avoid_R / normal
10000 / brake candidates (see oracle_drive.py). 'passed' = 1 m beyond the last box within 3 m after the stop.
The stalled run (out/log/out_log_fb_prev_L<n>.npy from bench_set_A.py) is drawn as the ghost.

    cd sampling_obstacle/analysis
    python oracle_stall.py                          # layouts 0 16 69 73 94 172
    python oracle_stall.py --layouts 16 --reuse     # redraw the gif only
"""
import argparse
import ast
import csv
import json
import math
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.dirname(HERE)
ROOT = os.path.dirname(SO)
OUT, OUTA = os.path.join(SO, 'out'), os.path.join(SO, 'out', 'analysis')
CSV = os.path.join(ROOT, 'others', 'docs', 'ifac_set_A_layouts.csv')
GHOST_NEW = '#ff6a00'   # closer + fallback_prev: orange, full saturation
GHOST_OLD = '#bfa48f'   # wider, no fallback_prev: same hue, low saturation
sys.path.insert(0, SO)
sys.path.insert(0, HERE)


def setup(L):
    """obstacles (s, d, hit-flag on the first target box), take-over time, s of the last target box."""
    import numpy as np
    from reference_line import ReferenceLine
    rows = {int(r['layout']): r for r in csv.DictReader(open(CSV))}
    boxes = [(o[0], o[1]) for o in ast.literal_eval(rows[L]['obstacles_config'])]
    mdir = os.path.join(ROOT, 'map', 'ifac_2026')
    ref = ReferenceLine(os.path.join(mdir, 'waypoint_raceline.csv'), os.path.join(mdir, 'map'))
    R = np.load(os.path.join(OUT, 'log', f'out_log_fb_prev_L{L}.npy'), allow_pickle=True)
    v, t = np.array([r['v'] for r in R]), np.array([r['t'] for r in R])
    k = int(np.nonzero((v < 0.05) & (t > 1.0))[0][0])                      # first standstill
    s_st = R[k]['s']
    tgt = sorted([b for b in boxes if -1.0 < float(ref.ds_wrap(b[0], s_st)) < 3.0],
                 key=lambda b: float(ref.ds_wrap(b[0], s_st)))
    first = tgt[0]
    j = k                                       # back to where the first target box entered the 10 m range
    while j > 0 and -1.0 < float(ref.ds_wrap(first[0], R[j - 1]['s'])) < 10.0:
        j -= 1
    obstacles = [(b[0], b[1], b == first) for b in boxes]
    return obstacles, float(R[j]['t']) - 0.05, tgt[-1][0], R, k


def ghost_from_log(R, t_end):
    """stalled run as ghost records (heading from the motion; kept while standing)."""
    recs, psi = [], 0.0
    for i, r in enumerate(R):
        if r['t'] > t_end:
            break
        if i + 1 < len(R) and math.hypot(R[i + 1]['x'] - r['x'], R[i + 1]['y'] - r['y']) > 1e-3:
            psi = math.atan2(R[i + 1]['y'] - r['y'], R[i + 1]['x'] - r['x'])
        recs.append(dict(t=r['t'], x=r['x'], y=r['y'], psi=psi, v=r['v']))
    return dict(recs=recs, summ=dict(collision=False, t_end=recs[-1]['t']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layouts', type=int, nargs='*', default=[0, 16, 69, 73, 94, 172])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-big', type=int, default=20000)
    ap.add_argument('--n-alt', type=int, default=10000)
    ap.add_argument('--fps', type=float, default=20.0)
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--one', type=int, help=argparse.SUPPRESS)
    ap.add_argument('--reuse', action='store_true')
    a = ap.parse_args()
    if a.one is not None:
        from oracle_drive import drive
        obstacles, t_from, s_last, _, _ = setup(a.one)
        drive(a.one, obstacles, a.seed, a.n_big, a.n_alt, os.path.join(OUTA, f'oracle_stall_L{a.one}.npy'),
              t_from=t_from, fallback_prev=True, s_last=s_last)
        return
    import numpy as np
    from oracle_drive import make_gif

    from compare_fallback import run_case

    def job_wider(L):              # previous planner: side_rule wider, no fallback_prev (same layout, seed, 50 s)
        js = os.path.join(OUTA, f'stall_wider_L{L}.json')
        if not os.path.exists(js) or not os.path.exists(os.path.join(OUT, 'log', f'out_log_fb_base_wider_L{L}.npy')):
            obstacles = setup(L)[0]
            r = run_case(L, obstacles, 'base_wider', a.seed, sim_time=50.0)
            with open(js, 'w') as f:
                json.dump(r, f)
        return L

    def job(L):
        if a.reuse:
            return L, None
        p = subprocess.run([sys.executable, os.path.abspath(__file__), '--one', str(L), '--seed', str(a.seed),
                            '--n-big', str(a.n_big), '--n-alt', str(a.n_alt)], capture_output=True, text=True)
        return L, (p.stderr[-1500:] if p.returncode != 0 else None)
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(job_wider, a.layouts))
        done = list(ex.map(job, a.layouts))
    for L, err in done:
        if err:
            print(f'L{L}: oracle run failed\n{err}', flush=True)
            continue
        O = np.load(os.path.join(OUTA, f'oracle_stall_L{L}.npy'), allow_pickle=True).item()
        _, t_from, s_last, R, k = setup(L)
        F = ghost_from_log(R, O['recs'][-1]['t'] + 1.0)
        F['color'] = GHOST_NEW
        wr = json.load(open(os.path.join(OUTA, f'stall_wider_L{L}.json')))
        Rw = np.load(os.path.join(OUT, 'log', f'out_log_fb_base_wider_L{L}.npy'), allow_pickle=True)
        Fw = ghost_from_log(Rw, O['recs'][-1]['t'] + 1.0)
        Fw['summ']['collision'] = bool(wr.get('collision')) and Fw['recs'][-1]['t'] >= Rw[-1]['t'] - 1e-9
        w_res = 'COLLISION' if wr.get('collision') else ('2 laps done' if wr.get('done') else 'stall/time')
        ro = [r for r in O['recs'] if O['t_det'] is not None and r['t'] >= O['t_det'] - 1e-9]
        same = max(abs(r['x'] - q['x']) + abs(r['y'] - q['y'])
                   for r, q in zip(O['recs'], R) if O['t_det'] is None or r['t'] < O['t_det'] - 1e-9)
        if O['t_det'] is None:
            print(f'L{L}: the oracle never took over (box not seen after t {t_from:.2f})', flush=True)
            continue
        gif = os.path.join(OUTA, f'oracle_stall_L{L}.gif')
        n = make_gif(L, O, F, gif, a.fps, ghost_label='ghost: closer + fallback_prev (stalled)',
                     extra=[(Fw, f'ghost: wider, no fallback_prev ({w_res})', GHOST_OLD)])
        use = Counter(r['choice'] for r in ro)
        res = ('COLLISION' if O['collision'] else
               (f"PASSED at t {O['t_pass']:.2f} (min v after take-over {min(r['v'] for r in ro):.2f} m/s)"
                if O['t_pass'] is not None else 'not passed within 8 s (stalled too)'))
        print(f"L{L:3d} take-over t {O['t_det']:.2f} (stall run stopped at t {R[k]['t']:.2f}, s {R[k]['s']:.2f}): {res}; "
              f"min true clearance {min(r['clear_true'] for r in ro):.3f} m; plans used {dict(use)}; cycles with no "
              f"feasible option {sum(1 for r in ro if r['n_ok'] == 0)}; replay before take-over max |dx|+|dy| "
              f"{same:.2e} m | wider/no-fallback run: {w_res} t {wr.get('t')} lap1 {wr.get('lap1')} min clear "
              f"{wr.get('min_clear')} | gif {n} frames", flush=True)
    print(f'-> {OUTA}', flush=True)


if __name__ == '__main__':
    main()
