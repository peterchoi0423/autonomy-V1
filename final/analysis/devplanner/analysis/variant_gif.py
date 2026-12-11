#!/usr/bin/env python3
"""One set A layout, several benchmark variants driven side by side (from their logs) -> gif.

Cars are drawn from out/log/out_log_fb_<variant>_L<n>.npy (bench_set_A.py / compare_fallback.py runs); heading from the
motion. The window follows all cars (fixed size for the gif). Boxes: the layout's (s, d) on the FMTC raceline.

    cd sampling_obstacle/analysis
    python variant_gif.py --layout 38 --variants ocp_base ocp_x08 ocp_m1 --t0 3 --t1 8
"""
import argparse
import ast
import csv
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.dirname(HERE)
ROOT = os.path.dirname(SO)
OUT, OUTA = os.path.join(SO, 'out'), os.path.join(SO, 'out', 'analysis')
MDIR = os.path.join(ROOT, 'map', 'ifac_2026')
CSV = os.path.join(ROOT, 'others', 'docs', 'ifac_set_A_layouts.csv')
sys.path.insert(0, SO)
COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#6a4ce2']   # fixed categorical order
GHOST_ALPHA = 0.45                                                                 # runs after the first: ghosts
LABELS = {'ocp_base': 'nominal = optimal OCP, speed clip ON', 'ocp_noclip': 'nominal = optimal OCP, clip OFF',
          'ocp_x08': 'nominal = conservative x0.8, clip OFF', 'ocp_m1': 'nominal = conservative -1 m/s, clip OFF',
          'prev_ego': 'v2 (FMTC line, clip ON)',
          'pw_x08': 'x0.8 nominal + pass-and-keep warm start',
          'pw5s_x08': 'x0.8 + pass-warm (steer noise 0.05)'}


def car_poly(x, y, psi, Lc=0.29, Wc=0.155):
    import numpy as np
    c, s = math.cos(psi), math.sin(psi)
    loc = np.array([[Lc, Wc], [Lc, -Wc], [-Lc, -Wc], [-Lc, Wc]])
    return np.column_stack([x + loc[:, 0] * c - loc[:, 1] * s, y + loc[:, 0] * s + loc[:, 1] * c])


def headings(R):
    psi, out = 0.0, []
    for i, r in enumerate(R):
        if i + 1 < len(R) and math.hypot(R[i + 1]['x'] - r['x'], R[i + 1]['y'] - r['y']) > 1e-3:
            psi = math.atan2(R[i + 1]['y'] - r['y'], R[i + 1]['x'] - r['x'])
        out.append(psi)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layout', type=int, required=True)
    ap.add_argument('--variants', nargs='+', required=True)
    ap.add_argument('--t0', type=float, default=0.0)
    ap.add_argument('--t1', type=float, default=None)
    ap.add_argument('--fps', type=float, default=20.0, help='1 frame = 1 control cycle (25 ms) -> 20 fps = half speed')
    ap.add_argument('--out', default=None)
    ap.add_argument('--title', default='')
    ap.add_argument('--align', action='store_true',
                    help='shift the other runs in time so that at t0 they are where the first run is (else same time)')
    a = ap.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    import numpy as np
    from PIL import Image
    import yaml
    from reference_line import ReferenceLine

    rows = {int(r['layout']): r for r in csv.DictReader(open(CSV))}
    boxes = [(o[0], o[1]) for o in ast.literal_eval(rows[a.layout]['obstacles_config'])]
    fr = ReferenceLine(os.path.join(MDIR, 'waypoint_raceline.csv'))
    meta = yaml.safe_load(open(os.path.join(MDIR, 'map.yaml')))
    img = np.array(Image.open(os.path.join(MDIR, 'map.png')).convert('L'))
    res, ox, oy = meta['resolution'], meta['origin'][0], meta['origin'][1]
    H, W = img.shape
    import json
    coll = {}
    for v in a.variants:                  # collision flags from the benchmark results
        js = os.path.join(OUTA, f'setA_{v}.jsonl')
        if os.path.exists(js):
            for line in open(js):
                q = json.loads(line)
                if int(q['layout']) == a.layout:
                    coll[v] = bool(q['r'].get('collision'))
    runs = []
    for v in a.variants:
        R = np.load(os.path.join(OUT, 'log', f'out_log_fb_{v}_L{a.layout}.npy'), allow_pickle=True)
        runs.append([v, R, np.array([r['t'] for r in R]), headings(R), 0.0])
    if a.align:          # time offset of the other runs: they pass the first run's t0 position at t0
        R0, t0_ = runs[0][1], runs[0][2]
        p0 = R0[min(int(np.searchsorted(t0_, a.t0)), len(R0) - 1)]
        for run in runs[1:]:
            R, tt = run[1], run[2]
            dd = np.array([math.hypot(r['x'] - p0['x'], r['y'] - p0['y']) for r in R])
            near = np.nonzero(dd < dd.min() + 0.3)[0]               # the passes near that point (any lap)
            k = int(near[np.argmin(np.abs(tt[near] - a.t0))])        # the pass closest in time
            run[4] = float(tt[k] - a.t0)
    t_end = max(rr[2][-1] - rr[4] for rr in runs)
    t1 = min(a.t1 if a.t1 is not None else t_end, t_end)
    ts = np.arange(a.t0, t1 + 1e-9, 0.025)

    def at(run, t):
        _, R, tt, ps, off = run
        k = min(int(np.searchsorted(tt, t + off - 1e-9)), len(R) - 1)
        return R[k], ps[k], k, t + off > tt[-1] + 1e-9

    half = 4.0
    for t in ts:
        xs = [at(r, t)[0]['x'] for r in runs]
        ys = [at(r, t)[0]['y'] for r in runs]
        half = max(half, 0.5 * max(max(xs) - min(xs), max(ys) - min(ys)) + 2.0)
    fig, ax = plt.subplots(figsize=(7.6, 8.2))
    frames = []
    for t in ts:
        ax.clear()
        ax.imshow(np.where(img[::-1] <= 128, 0.3, 1.0), cmap='gray', vmin=0, vmax=1, origin='lower',
                  extent=[ox, ox + W * res, oy, oy + H * res], interpolation='nearest')
        for s, d in boxes:
            cx, cy = (float(q) for q in fr.to_cartesian(s, d))
            ax.add_patch(Polygon(car_poly(cx, cy, float(fr.yaw(s)), 0.25, 0.25), closed=True, fc='#555555', ec='k'))
        xs, ys, info = [], [], []
        for i, run in enumerate(runs):
            r, psi, k, ended = at(run, t)
            R, tt = run[1], run[2]
            k0 = int(np.searchsorted(tt, a.t0 + run[4]))
            ax.plot([q['x'] for q in R[k0:k + 1]], [q['y'] for q in R[k0:k + 1]], '-', color=COLORS[i], lw=1.4)
            ax.add_patch(Polygon(car_poly(r['x'], r['y'], psi), closed=True, fc=COLORS[i], ec='k',
                                 alpha=0.9 if i == 0 else GHOST_ALPHA,
                                 label=LABELS.get(run[0], run[0]) + ('' if i == 0 else ' (ghost)')))
            if ended and k == len(R) - 1 and coll.get(run[0]):
                ax.plot(r['x'], r['y'], 'x', color='red', ms=14, mew=3)
            xs.append(r['x'])
            ys.append(r['y'])
            sh = f' (t{run[4]:+.2f})' if run[4] else ''
            info.append(f"{LABELS.get(run[0], run[0])[:42]:42s}{sh} v {r['v']:4.2f}  {r['status'][:11]}")
        cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy - half, cy + half)
        ax.set_aspect('equal')
        ax.set_xticks([]); ax.set_yticks([])
        ax.legend(loc='lower left', fontsize=7)
        ax.set_title(f"layout {a.layout}  t = {t:.2f} s   {a.title}\n" + '\n'.join(info), fontsize=7.5,
                     family='monospace', loc='left')
        fig.canvas.draw()
        im = Image.frombuffer('RGBA', fig.canvas.get_width_height(), fig.canvas.buffer_rgba(), 'raw', 'RGBA', 0, 1)
        frames.append(im.convert('RGB').convert('P', palette=Image.ADAPTIVE, colors=96))
    plt.close(fig)
    gif = a.out or os.path.join(OUTA, f'variants_L{a.layout}.gif')
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=int(1000 / a.fps), loop=0, optimize=True)
    print(f'{gif}: {len(frames)} frames, {os.path.getsize(gif) / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
