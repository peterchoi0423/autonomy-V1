#!/usr/bin/env python3
"""Why did the gap clearance check (wpnom_side.py) reject a side?  Re-runs a layout with a --wp-side-check variant and,
at every new waypoint plan (one per obstacle), records both sides' waypoints and the body clearance check; draws the
plans whose first time is after --t-min: both paths, the body at the worst point of each, the margins.

    cd sampling_obstacle/analysis
    python side_check_diag.py --variant pw5s_wpsc --layout 119 --t-min 9 --t-max 12
-> out/analysis/sidecheck_<variant>_L<layout>.png
"""
import argparse
import ast
import contextlib
import csv
import io
import math
import os
import sys
import tempfile

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.dirname(HERE)
ROOT = os.path.dirname(SO)
sys.path.insert(0, SO)
sys.path.insert(0, HERE)
INK, INK2 = '#191919', '#666666'


class Done(Exception):
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', default='pw5s_wpsc')
    ap.add_argument('--layout', type=int, required=True)
    ap.add_argument('--t-min', type=float, default=0.0)
    ap.add_argument('--t-max', type=float, required=True)
    a = ap.parse_args()
    from compare_fallback import VARIANTS
    import driver as DRV
    import wpnom_side as WS
    import run as R
    rows = {int(r['layout']): r for r in csv.DictReader(open(os.path.join(ROOT, 'others', 'docs', 'ifac_set_A_layouts.csv')))}
    boxes = ast.literal_eval(rows[a.layout]['obstacles_config'])
    with open(os.path.join(SO, 'config.yaml'), encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    upd = dict(VARIANTS[a.variant])
    cfg['mode'].update(upd.pop('_mode', {}))
    waypoint = upd.pop('_waypoint', 'waypoint_raceline.csv')
    extra = list(upd.pop('_args', []))
    cfg['sampling'].update(upd)
    tmp = os.path.join(tempfile.gettempdir(), f'cfg_sidediag_{a.variant}_L{a.layout}.yaml')
    with open(tmp, 'w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f)
    st = dict(t=0.0, calls=[], events=[])
    m0 = WS._margin

    def margin(pl, wx, wy, upto, start=0):
        r = m0(pl, wx, wy, upto, start)
        st['calls'].append(dict(wx=np.array(wx), wy=np.array(wy), upto=int(upto), m=r[0], k=r[1]))
        return r
    WS._margin = margin
    step0 = DRV.Driver.step

    def step(self, t, x_pl, *args, **kw):
        st['t'] = t
        n_new = WS.STATS['new']
        st['calls'] = []
        out = step0(self, t, x_pl, *args, **kw)
        if WS.STATS['new'] > n_new and t >= a.t_min and len(st['calls']) >= 2:
            pl = self.planner
            dbg = pl._wp_dbg
            st['events'].append(dict(t=t, x=np.array(x_pl, float), calls=st['calls'][:2], edt=np.array(pl.edt), eo=tuple(pl.eo),
                                     body=np.array(pl.body), mode_left=dbg['mode_left'], chosen_left=dbg['left'],
                                     note=dbg['note'], info=out[1]['mode'].get('info', '')))
        if t >= a.t_max:
            raise Done()
        return out
    DRV.Driver.step = step
    obs = ';'.join(f'{o[0]},{o[1]}' for o in boxes)
    sys.argv = ['run.py', '--config', tmp, '--map', 'ifac_2026', '--waypoint', waypoint, '--obstacles', obs, '--seed', '0',
                '--no-plot', '--no-render', '--tag', f'sidediag_{a.variant}_L{a.layout}', '--sim-time', str(a.t_max + 0.1)] + extra
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            R.main()
    except Done:
        pass
    ev = st['events']
    if not ev:
        raise SystemExit('no new waypoint plan in the window')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    from scipy.spatial import ConvexHull
    from reference_line import ReferenceLine
    plt.rcParams['font.family'] = 'Malgun Gothic'
    plt.rcParams['axes.unicode_minus'] = False
    oref = ReferenceLine(os.path.join(ROOT, 'map', 'ifac_2026', 'waypoint_raceline.csv'))
    fig, axs = plt.subplots(1, len(ev), figsize=(8.5 * len(ev), 8.5), facecolor='white', squeeze=False)
    for ax, E in zip(axs[0], ev):
        hull = E['body'][ConvexHull(E['body']).vertices]

        def body_at(X, Y, h):
            c, s_ = math.cos(h), math.sin(h)
            return np.column_stack([X + hull[:, 0] * c - hull[:, 1] * s_, Y + hull[:, 0] * s_ + hull[:, 1] * c])
        edt = E['edt']
        ox, oy, er = E['eo']
        H, Wd = edt.shape
        ax.imshow(edt <= 1e-9, origin='lower', extent=(ox, ox + Wd * er, oy, oy + H * er), cmap='Greys', vmin=0, vmax=2.2,
                  interpolation='nearest')
        ax.contour(ox + (np.arange(Wd) + 0.5) * er, oy + (np.arange(H) + 0.5) * er, edt, levels=[0.05 + 0.5 * er],
                   colors=[INK2], linewidths=0.6, linestyles='dashed')
        for bx in boxes:
            cs = [oref.to_cartesian(bx[0] + i * 0.25, bx[1] + j * 0.25) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            ax.add_patch(Polygon(np.array([[float(c[0]), float(c[1])] for c in cs]), closed=True, fill=False, ec=INK2,
                                 lw=1.0, ls=':'))
        pts = [E['x'][:2]]
        for i, C in enumerate(E['calls']):
            left = E['mode_left'] if i == 0 else (not E['mode_left'])
            col = '#257de0' if left else '#f47230'
            n = C['upto']
            ax.plot(C['wx'][:n], C['wy'][:n], color=col, lw=2.4 if left == E['chosen_left'] else 1.4,
                    ls='-' if left == E['chosen_left'] else '--',
                    label=f"{'왼쪽' if left else '오른쪽'}{' (모드)' if i == 0 else ''}{' ← 선택' if left == E['chosen_left'] else ''}: "
                          f"간격 여유 {C['m']:+.3f} m")
            k = C['k']
            hd = math.atan2(C['wy'][min(k + 1, n - 1)] - C['wy'][max(k - 1, 0)], C['wx'][min(k + 1, n - 1)] - C['wx'][max(k - 1, 0)])
            ax.add_patch(Polygon(body_at(C['wx'][k], C['wy'][k], hd), closed=True, fill=False, ec=col, lw=1.8))
            ax.plot(C['wx'][k], C['wy'][k], 'x', color=col, ms=10, mew=2)
            pts.append(np.c_[C['wx'][:n], C['wy'][:n]])
        x = E['x']
        ax.add_patch(Polygon(body_at(x[0], x[1], x[2]), closed=True, fc='#257de0', ec=INK, alpha=0.3))
        P = np.vstack(pts)
        lo, hi = P.min(axis=0) - 0.6, P.max(axis=0) + 0.6
        cx, cy, r = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, max(hi - lo) / 2
        ax.set_xlim(cx - r, cx + r)
        ax.set_ylim(cy - r, cy + r)
        ax.set_aspect('equal')
        ax.tick_params(colors=INK2, labelsize=7)
        ax.set_title(f"t = {E['t']:.2f} s, v = {x[3]:.2f} m/s, 계획 생성 ({E['note'] or '모드 쪽 유지'})\n{E['info'][:60]}",
                     fontsize=10, color=INK, loc='left')
        ax.legend(loc='lower left', fontsize=8.5, framealpha=0.9)
        print(f"t {E['t']:.2f}: mode {'L' if E['mode_left'] else 'R'}, chosen {'L' if E['chosen_left'] else 'R'} ({E['note']}); "
              + '; '.join(f"{'L' if (E['mode_left'] if i == 0 else not E['mode_left']) else 'R'} margin {C['m']:+.3f} at waypoint "
                          f"{C['k']} of {C['upto']}" for i, C in enumerate(E['calls'])))
    fig.suptitle(f"{a.variant} L{a.layout}: 틈 선택 검사 - 양쪽 waypoint (복귀 끝까지)와 차체 간격이 가장 작은 지점(x, 몸체), "
                 f"회색 점선 = 차체 한계선", fontsize=11, color=INK, x=0.01, ha='left')
    fig.subplots_adjust(left=0.03, right=0.99, top=0.86, bottom=0.04, wspace=0.1)
    out = os.path.join(SO, 'out', 'analysis', f'sidecheck_{a.variant}_L{a.layout}.png')
    fig.savefig(out, dpi=100)
    print('saved', out)


if __name__ == '__main__':
    main()
