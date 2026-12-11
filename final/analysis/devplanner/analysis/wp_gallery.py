#!/usr/bin/env python3
"""Waypoint gallery: run set A layouts with --wp-path (v2 settings, 1 lap), keep every generated avoid path
(WPP_DUMP) and draw, per layout, one panel per obstacle with the paths made while approaching and passing it
(colour = time, first sighting -> passing), the true boxes, the observed cells and the car pose at each path, plus the
true-map quality numbers of wp_quality.py.  -> out/analysis/wp_gallery/L<k>.png + summary.txt

    python wp_gallery.py --layouts 0 1 2 3 4 5 6 7 8 9
"""
import argparse
import ast
import csv
import math
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.dirname(HERE)
sys.path.insert(0, SO)
sys.path.insert(0, HERE)
import wp_quality  # noqa: E402
from reference_line import ReferenceLine  # noqa: E402

ROOT = os.path.dirname(SO)
OUT = os.path.join(SO, 'out', 'analysis', 'wp_gallery')
FLAG = '--wp-path'
FRAME = 'waypoint_raceline.csv'


def run(L, boxes, sim_time):
    with open(os.path.join(SO, 'config.yaml'), encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    cfg['sampling']['fallback_prev'] = True
    cfg['mode']['side_rule'] = 'ego'
    tmp = os.path.join(tempfile.gettempdir(), f'cfg_gallery_{L}.yaml')
    with open(tmp, 'w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f)
    dump = os.path.join(OUT, f'dump_L{L}.npy')
    env = dict(os.environ, WPP_DUMP=dump)
    obs = ';'.join(f'{b[0]},{b[1]}' for b in boxes)
    cmd = [sys.executable, os.path.join(SO, 'run.py'), '--config', tmp, '--map', 'ifac_2026', '--waypoint', FRAME,
           '--obstacles', obs, '--seed', '0', '--no-plot', '--no-render', '--sim-time', str(sim_time),
           '--tag', f'gallery_L{L}', FLAG]
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    tail = [ln for ln in p.stdout.splitlines() if 'collision=' in ln or 'obstacles passed' in ln or 'wp path:' in ln]
    return dump, tail


def draw(L, boxes, dump, tail, q):
    mdir = os.path.join(ROOT, 'map', 'ifac_2026')
    meta = yaml.safe_load(open(os.path.join(mdir, 'map.yaml')))
    img = np.array(Image.open(os.path.join(mdir, meta['image'])).convert('L'))
    res, ox, oy = meta['resolution'], meta['origin'][0], meta['origin'][1]
    H, W = img.shape
    ext = [ox, ox + W * res, oy, oy + H * res]
    ref = ReferenceLine(os.path.join(mdir, FRAME))
    D = list(np.load(dump, allow_pickle=True))
    pts_at = []
    last = None
    for e in D:
        if e.get('pts') is not None:
            last = e['pts']
        pts_at.append(last)
    nb = len(boxes)
    fig, axs = plt.subplots(1, nb + 1, figsize=(5.2 * (nb + 1), 5.6))
    # overview
    ax = axs[0]
    ax.imshow(img, cmap='gray', extent=ext, origin='upper')
    car = np.array([e['x0'][:2] for e in D]) if D else np.zeros((0, 2))
    ax.plot(car[:, 0], car[:, 1], 'r.', ms=1, label='car during avoid mode')
    for bi, b in enumerate(boxes):
        cx, cy = ref.to_cartesian(b[0], b[1])
        ax.plot(cx, cy, 's', color='k', ms=6)
        ax.annotate(str(bi + 1), (cx, cy), color='b', fontsize=12, xytext=(4, 4), textcoords='offset points')
    ax.set_title(f'L{L} overview\n' + ' | '.join(t.strip()[:60] for t in tail[:2]), fontsize=7)
    ax.set_xticks([])
    ax.set_yticks([])
    cm = plt.get_cmap('plasma')
    for bi, b in enumerate(boxes):
        ax = axs[bi + 1]
        cx, cy = (float(v) for v in ref.to_cartesian(b[0], b[1]))
        th = float(ref.yaw(b[0]))
        ax.imshow(img, cmap='gray', extent=ext, origin='upper')
        # paths made while this box was between 6 m ahead and 0.5 m behind the car (along the frame line)
        sel = []
        for k, e in enumerate(D):
            s_car = float(e['s_car'])
            rel = float(ref.ds_wrap(b[0], s_car))
            if -0.5 < rel < 6.0 and np.min(np.hypot(e['wx'] - cx, e['wy'] - cy)) < 2.0:
                sel.append(k)
        # keep at most 12 evenly spaced paths
        if len(sel) > 12:
            sel = [sel[int(i)] for i in np.linspace(0, len(sel) - 1, 12)]
        for n_, k in enumerate(sel):
            e = D[k]
            col = cm(n_ / max(len(sel) - 1, 1) * 0.9)
            ax.plot(e['wx'], e['wy'], '-', color=col, lw=1.2)
            x0 = e['x0']
            ax.plot(x0[0], x0[1], 'o', color=col, ms=3)
            ax.arrow(x0[0], x0[1], 0.25 * math.cos(x0[2]), 0.25 * math.sin(x0[2]), color=col, width=0.01)
        if sel and pts_at[sel[-1]] is not None and len(pts_at[sel[-1]]):
            P = pts_at[sel[-1]]
            ax.plot(P[:, 0], P[:, 1], 's', color='orange', ms=1.5, label='observed cells')
        for b2 in boxes:                                    # true boxes
            x2, y2 = (float(v) for v in ref.to_cartesian(b2[0], b2[1]))
            t2 = float(ref.yaw(b2[0]))
            c = np.array([[-.25, -.25], [.25, -.25], [.25, .25], [-.25, .25], [-.25, -.25]])
            R = np.array([[math.cos(t2), -math.sin(t2)], [math.sin(t2), math.cos(t2)]])
            qq = c @ R.T + [x2, y2]
            ax.plot(qq[:, 0], qq[:, 1], 'k-', lw=1.5)
        ax.set_xlim(cx - 2.5, cx + 2.5)
        ax.set_ylim(cy - 2.5, cy + 2.5)
        sd = q.get('sides', {}).get(bi, q.get('sides', {}).get(str(bi), ''))
        ax.set_title(f'box {bi + 1} (s {b[0]:.1f}, d {b[1]:+.2f}): {len(sel)} paths shown\n'
                     f'sides passed (L/R of box): {sd[:40]}', fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"L{L}: paths {q.get('n')}, body clearance >= 0.05 m vs seen boxes + walls "
                 f"{100 * (q.get('frac_seen05') or 0):.0f} % (worst {q.get('seen_min'):.3f}), vs all boxes "
                 f"{100 * (q.get('frac_clear05') or 0):.0f} %, curvature <= 1.35 in "
                 f"{100 * (q.get('frac_kappa_ok') or 0):.0f} %, "
                 f"side flips {q.get('flips')}, blocked {q.get('blocked')}   (colour: early -> late)", fontsize=9)
    fig.tight_layout()
    path = os.path.join(OUT, f'L{L}.png')
    fig.savefig(path, dpi=80)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layouts', nargs='*', type=int, default=[0, 1, 2, 5, 8, 11, 12, 14, 16, 17])   # set A layout ids (first 10 csv rows)
    ap.add_argument('--sim-time', type=float, default=14.0)
    ap.add_argument('--workers', type=int, default=5)
    ap.add_argument('--plot-only', action='store_true')
    ap.add_argument('--simple', action='store_true', help='wpsimple.py (--wp-simple) -> out/analysis/wp_gallery_simple')
    a = ap.parse_args()
    global OUT, FLAG
    if a.simple:
        OUT, FLAG = OUT + '_simple', '--wp-simple'
    os.makedirs(OUT, exist_ok=True)
    rows = list(csv.DictReader(open(os.path.join(ROOT, 'others', 'docs', 'ifac_set_A_layouts.csv'))))
    byid = {int(r['layout']): r for r in rows}   # set A layout id (column 'layout') != csv row index
    lay = {L: [b[:2] for b in ast.literal_eval(byid[L]['obstacles_config'])] for L in a.layouts}
    if a.plot_only:
        runs = {L: (os.path.join(OUT, f'dump_L{L}.npy'), []) for L in a.layouts}
    else:
        with ThreadPoolExecutor(a.workers) as ex:
            futs = {L: ex.submit(run, L, lay[L], a.sim_time) for L in a.layouts}
            runs = {L: f.result() for L, f in futs.items()}
    lines = []
    for L in a.layouts:
        dump, tail = runs[L]
        q = wp_quality.evaluate(dump, 'ifac_2026', FRAME, [b + [0.5, 0.5] for b in lay[L]])
        png = draw(L, lay[L], dump, tail, q)
        line = (f"L{L}: paths {q['n']}, seen clear>=0.05 {100 * q['frac_seen05']:.0f} % (worst {q['seen_min']:.3f}), "
                f"all-box clear>=0.05 {100 * q['frac_clear05']:.0f} %, "
                f"kappa ok {100 * q['frac_kappa_ok']:.0f} % (max {q['kappa_max']:.2f}), worst {q['clear_min']:.3f}, "
                f"flips {q['flips']}, blocked {q['blocked']} | {' | '.join(t.strip() for t in tail)}")
        print(line, flush=True)
        lines.append(line)
    with open(os.path.join(OUT, 'summary.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
