#!/usr/bin/env python3
"""Nominal speed profile from a raceline csv: v x scale or v - minus (same path), ax recomputed (= v dv/ds).

    python scale_profile.py IN.csv OUT.csv --scale 0.8
    python scale_profile.py IN.csv OUT.csv --minus 1.0 [--v-floor 0.5]
    ... --compare A.csv B.csv       print the margin to other profiles (e.g. the planner's speed bound) along the path

csv format (maps/<name>/waypoint*.csv): s; x; y; psi; kappa; vx; ax, '#' comment lines kept and extended.
"""
import argparse
import os

import numpy as np


def read(path):
    head = [ln.rstrip('\n') for ln in open(path, encoding='utf-8') if ln.startswith('#')]
    w = np.loadtxt(path, delimiter=';', comments='#')
    return head, w


def ax_of(s, v, L):
    """a = v dv/ds on a closed line (central differences)."""
    ds_f = np.roll(s, -1) - s
    ds_f[-1] += L
    ds_b = np.roll(ds_f, 1)
    dv = (np.roll(v, -1) - np.roll(v, 1)) / (ds_f + ds_b)
    return v * dv


def lap_time(s, v, L):
    ds = np.diff(np.r_[s, L])
    return float(np.sum(ds / np.maximum(0.5 * (v + np.roll(v, -1)), 1e-6)))


def margin_to(w, other):
    """for every point of w: other's speed at the nearest point of the other line, and that distance."""
    from scipy.spatial import cKDTree
    _, wo = other
    d, j = cKDTree(wo[:, 1:3]).query(w[:, 1:3])
    return wo[j, 5], d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inp')
    ap.add_argument('out')
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--scale', type=float)
    g.add_argument('--minus', type=float)
    ap.add_argument('--v-floor', type=float, default=0.5, help='lower speed bound after the change [m/s]')
    ap.add_argument('--compare', nargs='*', default=[], help='profiles to report the margin to')
    a = ap.parse_args()
    head, w = read(a.inp)
    s, v = w[:, 0], w[:, 5]
    L = float(s[-1] + np.hypot(w[0, 1] - w[-1, 1], w[0, 2] - w[-1, 2]))
    vn = v * a.scale if a.scale is not None else v - a.minus
    vn = np.maximum(vn, a.v_floor)
    wn = w.copy()
    wn[:, 5] = vn
    wn[:, 6] = ax_of(s, vn, L)
    how = f'vx = {a.scale} x' if a.scale is not None else f'vx = -{a.minus} m/s +'
    head = head[:-1] + [f'# NOMINAL profile: {how} {os.path.basename(a.inp)} (floor {a.v_floor} m/s), ax = v dv/ds; '
                        f'lap {lap_time(s, vn, L):.3f} s (source {lap_time(s, v, L):.3f} s)'] + head[-1:]
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(head) + '\n')
        for r in wn:
            f.write('; '.join(f'{q:.7f}' for q in r) + '\n')
    print(f'{os.path.basename(a.out)}: {how} source; v {vn.min():.2f}-{vn.max():.2f} m/s, |ax| max {np.abs(wn[:, 6]).max():.2f}, '
          f'lap {lap_time(s, vn, L):.3f} s (source {lap_time(s, v, L):.3f} s)')
    for c in a.compare:
        vo, dist = margin_to(wn, read(c))
        m = vo - vn
        print(f'   margin to {os.path.basename(c)} (nearest point, path offset max {dist.max():.2f} m): '
              f'min {m.min():+.2f} (at s {s[np.argmin(m)]:.1f}), median {np.median(m):+.2f}, max {m.max():+.2f} m/s; '
              f'points with margin < 0: {np.mean(m < 0) * 100:.0f} %, < 0.5 m/s: {np.mean(m < 0.5) * 100:.0f} %')


if __name__ == '__main__':
    main()
