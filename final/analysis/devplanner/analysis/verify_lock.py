#!/usr/bin/env python3
"""Does mode.lock_side lock when the obstacle face is really fully seen?  Runs run.py unchanged (same process,
methods wrapped for recording only) and compares, per obstacle, the moment the planner locks the side with the
ground truth "both front corners of the box have been observed" (an observed cell within 1.5 px of each corner of
the face towards the car). At every LOCK a picture: walls, true box, observed cells, this cycle's beams (wall hits
grey, obstacle hits red), the two beams just past the face ends (blue), the car.

    cd sampling_obstacle/analysis
    python verify_lock.py --layout 95                    # x0.8 nominal + lock (benchmark variant ocp_x08_lock)
    python verify_lock.py --layout 95 --v2               # v2 line + lock (prev_ego_lock)
-> ../out/analysis/verify_lock_L<n>[_v2]_<k>.png and a table on stdout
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
sys.path.insert(0, SO)
CSV = os.path.join(ROOT, 'others', 'docs', 'ifac_set_A_layouts.csv')
MDIR = os.path.join(ROOT, 'map', 'ifac_2026')
OUTA = os.path.join(SO, 'out', 'analysis')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layout', type=int, required=True)
    ap.add_argument('--v2', action='store_true', help='v2 reference line instead of the x0.8 nominal variant')
    ap.add_argument('--sim-time', type=float, default=25.0)
    a = ap.parse_args()
    import numpy as np
    import driver as DRV
    import mode as MODE
    from reference_line import ReferenceLine

    rows = {int(r['layout']): r for r in csv.DictReader(open(CSV))}
    boxes = ast.literal_eval(rows[a.layout]['obstacles_config'])
    fr = ReferenceLine(os.path.join(MDIR, 'waypoint_raceline.csv'))      # frame of the set A boxes
    BOX = []
    for s, d, ln, wd in boxes:                                            # same geometry as run.make_obstacle_map
        cx, cy = (float(q) for q in fr.to_cartesian(s, d))
        th = float(fr.yaw(s))
        c, sn = math.cos(th), math.sin(th)
        corner = lambda al, la: (cx + al * c - la * sn, cy + al * sn + la * c)  # noqa: E731
        BOX.append(dict(s=s, c=(cx, cy), front=[corner(-ln / 2, wd / 2), corner(-ln / 2, -wd / 2)],
                        poly=[corner(-ln / 2, wd / 2), corner(-ln / 2, -wd / 2), corner(ln / 2, -wd / 2),
                              corner(ln / 2, wd / 2)]))
    st = dict(x=None, t=0.0)
    rec = []                                        # per select(): t, info, corner flags, lock events
    events = []
    step0 = DRV.Driver.step

    def step(self, t, x_pl, scan, u_prev, opp_pose=None):
        st['x'], st['t'] = (float(x_pl[0]), float(x_pl[1]), float(x_pl[2])), t
        return step0(self, t, x_pl, scan, u_prev, opp_pose)
    DRV.Driver.step = step
    sel0 = MODE.ModeSelector.select

    def select(self, s_ego, d_ego=0.0):
        out = sel0(self, s_ego, d_ego)
        X, Y, _ = st['x']
        pts = self.pts
        flags = []
        for b in BOX:                                # ground truth: both face corners observed (1.5 px)?
            if len(pts):
                dc = [float(np.min(np.hypot(pts[:, 0] - qx, pts[:, 1] - qy))) for qx, qy in b['front']]
            else:
                dc = [9.9, 9.9]
            flags.append((dc[0] <= 0.075, dc[1] <= 0.075, math.hypot(b['c'][0] - X, b['c'][1] - Y)))
        rec.append(dict(t=st['t'], info=out.get('info', ''), flags=flags))
        if out.get('info', '').find('LOCK') >= 0:
            sc = self._scan
            events.append(dict(t=st['t'], x=st['x'], info=out['info'], pts=pts.copy(),
                               scan=tuple(np.array(q, copy=True) for q in sc), lock=dict(self.lock)))
        return out
    MODE.ModeSelector.select = select

    obs = ';'.join(f'{b[0]},{b[1]}' for b in boxes)
    if a.v2:
        args = ['--waypoint', 'waypoint_raceline.csv', '--fallback-prev']
        tag = f'verify_L{a.layout}_v2'
    else:
        args = ['--waypoint', 'waypoint.csv', '--obstacle-frame', 'waypoint_raceline.csv', '--nominal',
                'waypoint_nominal_x08.csv', '--no-speed-clip', '--fallback-prev']
        tag = f'verify_L{a.layout}'
    sys.argv = ['run.py'] + args + ['--lock-side', '--obstacles', obs, '--seed', '0', '--no-render', '--no-plot',
                                    '--sim-time', str(a.sim_time), '--tag', tag]
    import run as RUN
    RUN.main()

    # ------------------------------------------------ per obstacle approach: truth vs lock
    print(f'\n=== L{a.layout} {"v2" if a.v2 else "x0.8"} + lock: box face corners observed (truth) vs planner view / LOCK')
    for k, b in enumerate(BOX):
        ts_truth = [r['t'] for r in rec if r['flags'][k][0] and r['flags'][k][1]]
        print(f'box {k} (FMTC s {b["s"]:.2f}): both face corners first observed at t '
              f'{ts_truth[0] if ts_truth else None}')
    import re
    prev = None
    for r in rec:
        m = re.search(r'(view R\d L\d|LOCK|locked|unlocked)', r['info'])
        key = (m.group(1) if m else '-', r['info'][:5])
        if key != prev:
            fl = ' '.join(f'b{k}:{"R" if f[0] else "-"}{"L" if f[1] else "-"}@{f[2]:.1f}m'
                          for k, f in enumerate(r['flags']) if f[2] < 6.0)
            print(f"  t {r['t']:6.3f}  {r['info'][:95]:95s} | truth {fl}")
            prev = key
    # ------------------------------------------------ pictures at the LOCK moments
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import yaml
    from PIL import Image
    meta = yaml.safe_load(open(os.path.join(MDIR, 'map.yaml')))
    img = np.array(Image.open(os.path.join(MDIR, 'map.png')).convert('L'))
    res, ox, oy = meta['resolution'], meta['origin'][0], meta['origin'][1]
    H, W = img.shape
    os.makedirs(OUTA, exist_ok=True)
    for k, e in enumerate(events):
        rng, hx, hy, typ = e['scan']
        X, Y, psi = e['x']
        fig, ax = plt.subplots(figsize=(7, 7))
        ax.imshow(np.where(img[::-1] <= 128, 0.35, 1.0), cmap='gray', vmin=0, vmax=1, origin='lower',
                  extent=[ox, ox + W * res, oy, oy + H * res], interpolation='nearest')
        for b in BOX:
            P = np.array(b['poly'] + [b['poly'][0]])
            ax.plot(P[:, 0], P[:, 1], 'k-', lw=1.5)
            F = np.array(b['front'])
            ax.plot(F[:, 0], F[:, 1], 'o', mfc='none', mec='k', ms=9)
        ax.plot(hx[typ == 1], hy[typ == 1], '.', color='#999999', ms=2, label='beam hit: known wall')
        ax.plot(hx[typ == 2], hy[typ == 2], '.', color='#d62728', ms=4, label='beam hit: obstacle')
        if len(e['pts']):
            ax.plot(e['pts'][:, 0], e['pts'][:, 1], 's', mfc='none', mec='#ff7f0e', ms=4, label='observed cells')
        # the beams just past the face ends (same rule as ModeSelector._edges_seen) on the box ahead
        bx = min(BOX, key=lambda b: math.hypot(b['c'][0] - X, b['c'][1] - Y) if
                 math.cos(math.atan2(b['c'][1] - Y, b['c'][0] - X) - psi) > 0 else 99)['c']
        ob = np.nonzero(typ == 2)[0]
        near = ob[np.hypot(hx[ob] - bx[0], hy[ob] - bx[1]) < 0.6]
        for i_e, stp in ((near.min(), -1), (near.max(), +1)) if len(near) else ():
            j = i_e + stp
            while 0 <= j < len(rng) and j in set(near.tolist()):
                j += stp
            if 0 <= j < len(rng):
                ax.plot([X, hx[j]], [Y, hy[j]], '-', color='#1f77b4', lw=1)
                ax.plot([X, hx[i_e]], [Y, hy[i_e]], '--', color='#d62728', lw=0.8)
        ax.plot(X, Y, 'b^', ms=10)
        ax.arrow(X, Y, 0.4 * math.cos(psi), 0.4 * math.sin(psi), color='b', width=0.02)
        cx, cy = 0.5 * (X + bx[0]), 0.5 * (Y + bx[1])
        half = max(2.0, 0.6 * math.hypot(bx[0] - X, bx[1] - Y) + 1.0)
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy - half, cy + half)
        ax.set_aspect('equal')
        ax.legend(loc='lower left', fontsize=7)
        ax.set_title(f"L{a.layout} t {e['t']:.3f}: {e['info'][:70]}\n{e['info'][70:140]}", fontsize=8)
        p = os.path.join(OUTA, f'verify_lock_L{a.layout}{"_v2" if a.v2 else ""}_{k}.png')
        fig.savefig(p, dpi=110)
        plt.close(fig)
        print(f'-> {p}')


if __name__ == '__main__':
    main()
