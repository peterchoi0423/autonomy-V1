#!/usr/bin/env python3
"""Replay benchmark for the avoid waypoints: identical inputs for every generator.

Snapshots = (car state, obstacle cells seen so far) of earlier runs (out/analysis/wp_gallery/dump_L<k>.npy, set A
layouts, v2 settings).  For each snapshot the planner's distance field (known walls + seen cells, as driver.py builds it)
and the mode (mode.ModeSelector on the seen cells) are rebuilt, the generator makes its waypoints offline, and
wp_quality.evaluate scores them against the true map.

    python wp_replay.py --gen simple --layouts 0 1 2 3 4 5 6 7 8 9 --every 3
    python wp_replay.py --gen dp ...            (wppath.py, the DP version, for reference)
"""
import argparse
import ast
import csv
import importlib
import math
import os
import sys
import time

import numpy as np
import yaml
from PIL import Image
from scipy.ndimage import distance_transform_edt

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.dirname(HERE)
sys.path.insert(0, SO)
sys.path.insert(0, HERE)
import wp_quality  # noqa: E402
from mode import ModeSelector  # noqa: E402
from planner import SamplingPlanner  # noqa: E402
from reference_line import ReferenceLine  # noqa: E402

ROOT = os.path.dirname(SO)
MDIR = os.path.join(ROOT, 'map', 'ifac_2026')
FRAME = 'waypoint_raceline.csv'
SNAP = os.path.join(SO, 'out', 'analysis', 'wp_gallery')


def setup():
    with open(os.path.join(SO, 'config.yaml'), encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    cfg['sampling']['fallback_prev'] = True
    cfg['mode']['side_rule'] = 'ego'
    cfg['planner']['speed_profile'] = os.path.join(MDIR, FRAME)
    ref = ReferenceLine(os.path.join(MDIR, FRAME), os.path.join(MDIR, 'map'))
    pl = SamplingPlanner(cfg, ref)
    meta = yaml.safe_load(open(os.path.join(MDIR, 'map.yaml')))
    img = np.array(Image.open(os.path.join(MDIR, meta['image'])).convert('L'))
    res, ox, oy = float(meta['resolution']), float(meta['origin'][0]), float(meta['origin'][1])
    occ = np.flipud(img <= 128)
    return cfg, ref, pl, occ, res, ox, oy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gen', default='simple', help='simple (wpsimple.py) | dp (wppath.py) | any module with _make_path')
    ap.add_argument('--layouts', nargs='*', type=int, default=[0, 1, 2, 5, 8, 11, 12, 14, 16, 17])   # set A layout ids (first 10 csv rows)
    ap.add_argument('--every', type=int, default=3, help='use every n-th snapshot')
    ap.add_argument('--set', nargs='*', default=[], metavar='NAME=VALUE', help='override module constants')
    ap.add_argument('--save', default='', help='save the generated paths per layout to this folder (dump_L<k>.npy)')
    a = ap.parse_args()
    modname = {'simple': 'wpsimple', 'dp': 'wppath'}.get(a.gen, a.gen)
    G = importlib.import_module(modname)
    for kv in a.set:
        k, v = kv.split('=')
        setattr(G, k, ast.literal_eval(v))
    cfg, ref, pl, occ, res, ox, oy = setup()
    rows = list(csv.DictReader(open(os.path.join(ROOT, 'others', 'docs', 'ifac_set_A_layouts.csv'))))
    byid = {int(r['layout']): r for r in rows}   # set A layout id (column 'layout') != csv row index
    tot = dict(n=0, seen05=0.0, all05=0.0, kap=0.0, ms=0.0)
    for L in a.layouts:
        boxes = [b[:2] + [0.5, 0.5] for b in ast.literal_eval(byid[L]['obstacles_config'])]
        snaps = list(np.load(os.path.join(SNAP, f'dump_L{L}.npy'), allow_pickle=True))[::a.every]
        out = []
        ms = []
        for e in snaps:
            x0 = np.asarray(e['x0'], float)
            pts = np.asarray(e['pts'], float).reshape(-1, 2)
            obs = occ.copy()
            if len(pts):
                ci = ((pts[:, 0] - ox) / res).astype(int)
                cj = ((pts[:, 1] - oy) / res).astype(int)
                obs[cj, ci] = True
            field = np.ascontiguousarray(distance_transform_edt(~obs) * res)
            pl.set_distance_field(field, ox, oy, res)
            s_e, d_e = ref.to_frenet(float(x0[0]), float(x0[1]))
            pl.i0 = int(round(s_e / ref.grid_ds)) % len(ref.gs)
            ms_ = ModeSelector(ref, cfg['mode'], cfg['vehicle']['width'], cfg['planner']['clearance'])
            ms_.pts = pts
            mode = ms_.select(s_e, d_e)
            if mode['name'] != 'avoid':
                continue
            G._state['pts'] = pts
            t = time.perf_counter()
            if modname == 'wppath':
                wx, wy, vlim = G._make_path(pl, x0)
                blocked = bool(pl._wpp_dbg['blocked'])
                s_w = pl._wpp_dbg['s_w']
            else:
                dump0 = G.DUMP
                G.DUMP = []
                wx, wy, vlim = G._make_path(pl, x0, mode)
                q = G.DUMP[-1]
                G.DUMP = dump0
                blocked, s_w = bool(q['blocked']), q['s_w']
            ms.append((time.perf_counter() - t) * 1e3)
            out.append(dict(wx=wx, wy=wy, s_w=s_w, blocked=blocked, pts=pts, x0=x0, s_car=s_e))
        if a.save:
            os.makedirs(a.save, exist_ok=True)
            np.save(os.path.join(a.save, f'dump_L{L}.npy'), np.array(out, dtype=object), allow_pickle=True)
        q = wp_quality.evaluate(out, 'ifac_2026', FRAME, boxes)
        print(f"L{L}: {q['n']} snapshots, clear>=0.05 vs seen boxes {100 * q['frac_seen05']:.0f} % (worst "
              f"{q['seen_min']:+.3f}), vs all boxes {100 * q['frac_clear05']:.0f} %, kappa ok {100 * q['frac_kappa_ok']:.0f} % "
              f"(max {q['kappa_max']:.2f}), blocked {q['blocked']}, {np.median(ms[1:] or ms):.1f} ms", flush=True)
        tot['n'] += q['n']
        tot['seen05'] += q['frac_seen05'] * q['n']
        tot['all05'] += q['frac_clear05'] * q['n']
        tot['kap'] += q['frac_kappa_ok'] * q['n']
    n = max(tot['n'], 1)
    print(f"{a.gen}: {tot['n']} snapshots: clear>=0.05 vs seen {100 * tot['seen05'] / n:.1f} %, vs all boxes "
          f"{100 * tot['all05'] / n:.1f} %, kappa ok {100 * tot['kap'] / n:.1f} %")


if __name__ == '__main__':
    main()
