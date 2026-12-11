#!/usr/bin/env python3
"""Every failed run (standstill / collision) of a benchmark variant -> one panel figure each (plot_wpnom.py) around the
failure, plus a text summary from the benchmark log (out/log/out_log_fb_<variant>_L<n>.npy).
  standstill (v < 0.2 m/s for >= 1 s, the first one): panels at t0 - 1.2, - 0.8, - 0.4, t0, + 0.5, + 1.5
  collision (end of the log):                         panels at te - 1.0, - 0.6, - 0.3, - 0.15, - 0.075, te - 0.025

    cd sampling_obstacle/analysis
    python failure_panels.py --variant pw5s_wp2                  # all failures in out/analysis/setA_<variant>.jsonl
    python failure_panels.py --variant pw5s_wp2 --layouts 33 45
-> out/analysis/wpnom_<variant>_L<n>.png, summary printed
"""
import argparse
import collections
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.dirname(HERE)


def verdict(r):
    if 'error' in r:
        return 'ERR'
    if r['collision']:
        return 'COLL'
    if not r['done']:
        return 'STALL'
    return 'done' if (r.get('dist') or 0) >= 80 else 'CUT'


def first_stop(d):
    v = np.array([r['v'] for r in d])
    t = np.array([r['t'] for r in d])
    i = 0
    while i < len(d):
        if v[i] < 0.2 and t[i] > 1:
            j = i
            while j < len(d) and v[j] < 0.5:
                j += 1
            if (j - i) * 0.025 >= 1.0:
                return i, j
            i = j
        else:
            i += 1
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', required=True)
    ap.add_argument('--layouts', type=int, nargs='*')
    ap.add_argument('--no-plot', action='store_true')
    a = ap.parse_args()
    res = {}
    for line in open(os.path.join(SO, 'out', 'analysis', f'setA_{a.variant}.jsonl')):
        j = json.loads(line)
        res[int(j['layout'])] = j['r']
    todo = a.layouts or sorted(L for L, r in res.items() if verdict(r) in ('STALL', 'COLL'))
    for L in todo:
        d = np.load(os.path.join(SO, 'out', 'log', f'out_log_fb_{a.variant}_L{L}.npy'), allow_pickle=True)
        vd = verdict(res[L])
        if vd == 'COLL':
            te = float(d[-1]['t'])
            times = [te - 1.0, te - 0.6, te - 0.3, te - 0.15, te - 0.075, te - 0.025]
            k0, k1 = max(0, len(d) - 40), len(d)
            ev = f'collision at t {te:.2f} s, s {d[-1]["s"]:.2f}, v {d[-1]["v"]:.2f}'
        else:
            st = first_stop(d)
            if st is None:
                print(f'L{L}: {vd} but no standstill found')
                continue
            i, j = st
            t0 = float(d[i]['t'])
            times = [t0 - 1.2, t0 - 0.8, t0 - 0.4, t0, t0 + 0.5, t0 + 1.5]
            k0, k1 = max(0, i - 48), min(len(d), i + 60)
            ev = (f'standstill from t {t0:.2f} s for {(j - i) * 0.025:.1f} s, s {d[i]["s"]:.2f} '
                  f'(lap {1 if t0 < 10.5 else 2})')
        seg = d[k0:k1]
        stc = collections.Counter(r['status'] for r in seg).most_common(4)
        feas = [r['n_feasible'] for r in seg]
        sides = collections.Counter(r['mode_info'].split(' gap')[0] for r in seg if r['mode'] == 'avoid')
        print(f'L{L} {vd}: {ev}')
        print(f'    window statuses {stc}; feasible samples min {min(feas)} median {int(np.median(feas))}; '
              f'avoid sides {dict(sides)}')
        print(f'    mode at the event: {d[min(k1, len(d)) - 1]["mode_info"][:90]}')
        if not a.no_plot:
            cmd = [sys.executable, os.path.join(HERE, 'plot_wpnom.py'), '--variant', a.variant, '--layout', str(L),
                   '--times'] + [f'{x:.3f}' for x in times]
            p = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, NUMBA_NUM_THREADS='1'))
            for line in p.stdout.splitlines():
                if line.startswith(('saved', 't ', '      car')):
                    print('    ' + line.strip()[:200])
            if p.returncode:
                print(p.stderr[-600:])


if __name__ == '__main__':
    main()
