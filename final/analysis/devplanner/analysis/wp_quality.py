#!/usr/bin/env python3
"""Quality of the generated avoid paths (wppath.py dump, WPP_DUMP=<file.npy>) against the TRUE map (boxes complete,
also their unseen sides), independent of how well the MPPI then drives.

Per path (one per avoid-mode cycle):
  clear   = min body-rectangle clearance along the path (car pose = path point, heading = path tangent; same body
            sample points and half-cell convention as the planner), true walls + boxes
  seen    = the same against walls + only the boxes already seen when the path was made (whole true box)
  kappa   = max |curvature| of the path beyond its first 0.3 m (set by the car's heading) vs the vehicle limit
            tan(s_max) / wheelbase = 1.35 1/m
  blocked = the search found no way to the end of its 10 m lattice
Per obstacle: the side (left / right of the box centre on the frame line) every path passes it on; flips = side changes
between consecutive paths that pass it.

    python wp_quality.py dump.npy --map ifac_2026 --frame waypoint_raceline.csv --obstacles "s,d[,l,w];..."
"""
import argparse
import math
import os
import sys

import numpy as np
import yaml
from PIL import Image
from scipy.ndimage import distance_transform_edt

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.dirname(HERE)
sys.path.insert(0, SO)
from reference_line import ReferenceLine  # noqa: E402

MAPS = os.path.join(os.path.dirname(SO), 'map')
KAPPA_VEH = math.tan(0.4189) / 0.3302
_cache = {}


def true_field(map_name, frame, boxes):
    key = (map_name, frame, tuple(map(tuple, boxes)))
    if key in _cache:
        return _cache[key]
    mdir = os.path.join(MAPS, map_name)
    meta = yaml.safe_load(open(os.path.join(mdir, 'map.yaml')))
    img = np.array(Image.open(os.path.join(mdir, meta['image'])).convert('L'))
    res, ox, oy = float(meta['resolution']), float(meta['origin'][0]), float(meta['origin'][1])
    H, W = img.shape
    ref = ReferenceLine(os.path.join(mdir, frame))
    cols, rows = np.meshgrid(np.arange(W), np.arange(H))
    wx = ox + (cols + 0.5) * res
    wy = oy + (H - 1 - rows + 0.5) * res
    occ = img <= 128
    for b in boxes:
        s, d = b[0], b[1]
        ln, wd = (b[2], b[3]) if len(b) >= 4 else (0.5, 0.5)
        cx, cy = ref.to_cartesian(s, d)
        th = float(ref.yaw(s))
        dx, dy = wx - float(cx), wy - float(cy)
        occ |= (np.abs(dx * math.cos(th) + dy * math.sin(th)) <= ln / 2) & (np.abs(-dx * math.sin(th) + dy * math.cos(th)) <= wd / 2)
    edt = distance_transform_edt(~np.flipud(occ)) * res
    out = (edt, res, ox, oy, ref)
    _cache[key] = out
    return out


def lookup(edt, res, ox, oy, x, y):
    fx = (x - ox) / res - 0.5
    fy = (y - oy) / res - 0.5
    i0 = np.clip(np.floor(fx).astype(int), 0, edt.shape[1] - 2)
    j0 = np.clip(np.floor(fy).astype(int), 0, edt.shape[0] - 2)
    tx, ty = np.clip(fx - i0, 0, 1), np.clip(fy - j0, 0, 1)
    return ((1 - tx) * (1 - ty) * edt[j0, i0] + tx * (1 - ty) * edt[j0, i0 + 1]
            + (1 - tx) * ty * edt[j0 + 1, i0] + tx * ty * edt[j0 + 1, i0 + 1])


BODY = np.array([(xx, sy * 0.155) for xx in np.linspace(-0.29, 0.29, 5) for sy in (-1, 1)]
                + [(sx * 0.29, 0.0) for sx in (-1, 1)])


def evaluate(dump, map_name, frame, boxes):
    edt, res, ox, oy, ref = true_field(map_name, frame, boxes)
    D = list(np.load(dump, allow_pickle=True)) if isinstance(dump, str) else dump
    clears, kaps, blocked = [], [], 0
    clears_seen = []
    box_xy0 = [tuple(float(v) for v in ref.to_cartesian(b[0], b[1])) for b in boxes]
    sides = {k: [] for k in range(len(boxes))}
    box_xy = [tuple(float(v) for v in ref.to_cartesian(b[0], b[1])) for b in boxes]
    for e in D:
        wx, wy = np.asarray(e['wx']), np.asarray(e['wy'])
        if len(wx) < 3:
            continue
        hd = np.unwrap(np.arctan2(np.gradient(wy), np.gradient(wx)))
        c, s_ = np.cos(hd), np.sin(hd)
        px = wx[:, None] + BODY[None, :, 0] * c[:, None] - BODY[None, :, 1] * s_[:, None]
        py = wy[:, None] + BODY[None, :, 0] * s_[:, None] + BODY[None, :, 1] * c[:, None]
        cl = lookup(edt, res, ox, oy, px, py).min(axis=1) - 0.5 * res
        clears.append(float(cl.min()))
        # only the boxes the LiDAR had seen when this path was made (any observed cell within 0.4 m of the centre)
        P_ = e.get('pts')
        if P_ is not None:
            seen = tuple(k for k, (bx, by) in enumerate(box_xy0)
                         if len(P_) and np.min(np.hypot(P_[:, 0] - bx, P_[:, 1] - by)) < 0.4)
            e2, _, _, _, _ = true_field(map_name, frame, [boxes[k] for k in seen])
            cs = lookup(e2, res, ox, oy, px, py).min(axis=1) - 0.5 * res
            clears_seen.append(float(cs.min()))
        seg = np.maximum(np.hypot(np.gradient(wx), np.gradient(wy)), 1e-4)
        k = np.gradient(hd) / seg
        sw = np.asarray(e['s_w'])
        k = k[sw > 0.3] if (sw > 0.3).sum() > 2 else np.zeros(1)
        kaps.append(float(np.abs(k).max()))
        blocked += int(bool(e['blocked']))
        for bi, (bx, by) in enumerate(box_xy):          # side of the box this path passes it on
            dd = np.hypot(wx - bx, wy - by)
            j = int(np.argmin(dd))
            if dd[j] > 1.5 or j == 0 or j == len(wx) - 1:
                continue
            cross = c[j] * (by - wy[j]) - s_[j] * (bx - wx[j])
            sides[bi].append('R' if cross > 0 else 'L')      # box on the left of the path -> path passes on its right
    flips = sum(sum(1 for a, b in zip(v[:-1], v[1:]) if a != b) for v in sides.values())
    clears = np.array(clears)
    kaps = np.array(kaps)
    cs = np.array(clears_seen)
    return dict(n=len(clears), clear_min=float(clears.min()) if len(clears) else None,
                frac_clear05=float(np.mean(clears >= 0.05)) if len(clears) else None,
                frac_clear0=float(np.mean(clears >= 0.0)) if len(clears) else None,
                clear_p10=float(np.percentile(clears, 10)) if len(clears) else None,
                frac_kappa_ok=float(np.mean(kaps <= KAPPA_VEH)) if len(kaps) else None,
                kappa_max=float(kaps.max()) if len(kaps) else None,
                frac_seen05=float(np.mean(cs >= 0.05)) if len(cs) else None,
                frac_seen0=float(np.mean(cs >= 0.0)) if len(cs) else None,
                seen_min=float(cs.min()) if len(cs) else None, blocked=blocked, flips=flips,
                sides={k: ''.join(v) for k, v in sides.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dump')
    ap.add_argument('--map', default='ifac_2026')
    ap.add_argument('--frame', default='waypoint_raceline.csv')
    ap.add_argument('--obstacles', required=True)
    a = ap.parse_args()
    boxes = [[float(v) for v in t.split(',')] for t in a.obstacles.split(';') if t.strip()]
    r = evaluate(a.dump, a.map, a.frame, boxes)
    for k, v in r.items():
        print(f'{k:14s} {v}')


if __name__ == '__main__':
    main()
