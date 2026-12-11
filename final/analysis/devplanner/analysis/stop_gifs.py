#!/usr/bin/env python3
"""GIFs of the standstills of a benchmark variant: re-runs the layout exactly like compare_fallback.run_case (same
config / variant arguments, seed 0) with the gym window, records t0..t1 (run.py --gif-t0, --sim-time) and checks
that the standstill in the new log starts where the benchmark log had it.

    cd sampling_obstacle/analysis
    python stop_gifs.py --variant pw5s_ns_x08 --layout 180 --t0 16 --t1 20 --name ns_L180_stop
-> out/analysis/gifs/<name>.gif
"""
import argparse
import ast
import os
import subprocess
import sys
import tempfile

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from compare_fallback import VARIANTS  # noqa: E402


def stops(log, t_min=1.0, v_stop=0.2, v_go=0.5, dur=1.0):
    d = np.load(log, allow_pickle=True)
    v = np.array([r['v'] for r in d])
    t = np.array([r['t'] for r in d])
    out, i = [], 0
    while i < len(d):
        if v[i] < v_stop and t[i] > t_min:
            j = i
            while j < len(d) and v[j] < v_go:
                j += 1
            if (j - i) * 0.025 >= dur:
                out.append((round(float(t[i]), 2), round(float(d[i]['s']), 2), round((j - i) * 0.025, 1)))
            i = j
        else:
            i += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', required=True)
    ap.add_argument('--layout', type=int, required=True)
    ap.add_argument('--t0', type=float, required=True)
    ap.add_argument('--t1', type=float, required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--view', type=float, default=150.0, help='run.py --view: half window height (50 = 1 m)')
    ap.add_argument('--slow', type=float, default=1.0, help='slow-motion factor (2 = every control cycle, half speed)')
    a = ap.parse_args()
    import csv
    rows = {int(r['layout']): r for r in csv.DictReader(open(os.path.join(os.path.dirname(SO), 'others', 'docs',
                                                                           'ifac_set_A_layouts.csv')))}
    obstacles = ast.literal_eval(rows[a.layout]['obstacles_config'])
    with open(os.path.join(SO, 'config.yaml'), encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    upd = dict(VARIANTS[a.variant])
    cfg['mode'].update(upd.pop('_mode', {}))
    waypoint = upd.pop('_waypoint', 'waypoint_raceline.csv')
    extra = list(upd.pop('_args', []))
    cfg['sampling'].update(upd)
    tmp = os.path.join(tempfile.gettempdir(), f'cfg_gif_{a.variant}_L{a.layout}.yaml')
    with open(tmp, 'w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f)
    obs = ';'.join(f'{o[0]},{o[1]}' for o in obstacles)
    gdir = os.path.join(SO, 'out', 'analysis', 'gifs')
    os.makedirs(gdir, exist_ok=True)
    gif = os.path.join(gdir, a.name + '.gif')
    tag = f'gif_{a.variant}_L{a.layout}'
    cmd = [sys.executable, os.path.join(SO, 'run.py'), '--config', tmp, '--map', 'ifac_2026', '--waypoint', waypoint,
           '--obstacles', obs, '--seed', '0', '--no-plot', '--tag', tag] + extra + \
          ['--gif', gif, '--gif-t0', str(a.t0), '--sim-time', str(a.t1), '--no-hold', '--view', str(a.view)]
    if a.slow != 1.0:                                     # record every control cycle, play back slower
        cmd += ['--gif-fps', '40']
    p = subprocess.run(cmd, capture_output=True, text=True)
    if not os.path.exists(gif):
        raise SystemExit(p.stdout[-1500:] + p.stderr[-1500:])
    if a.slow != 1.0:
        from PIL import Image, ImageSequence
        im = Image.open(gif)
        frames = [f.copy() for f in ImageSequence.Iterator(im)]
        frames[0].save(gif, save_all=True, append_images=frames[1:], duration=int(1000 / 40 * a.slow), loop=0)
    bench = os.path.join(SO, 'out', 'log', f'out_log_fb_{a.variant}_L{a.layout}.npy')
    new = os.path.join(SO, 'out', 'log', f'out_log_{tag}.npy')
    sb = [s for s in stops(bench) if s[0] <= a.t1] if os.path.exists(bench) else None
    sn = stops(new)
    print(f'{a.name}: {gif} ({os.path.getsize(gif) / 1e6:.1f} MB)')
    print(f'   standstills <= t1: benchmark log {sb}, this run {sn} -> {"same start" if sb is not None and [x[:2] for x in sb] == [x[:2] for x in sn] else "CHECK"}')


if __name__ == '__main__':
    main()
