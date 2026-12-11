#!/usr/bin/env python3
"""What did the waypoint avoid nominal (wpnom.py) look like at given moments of a benchmark run?  Re-runs the layout
with the variant (same config as the benchmark) and, at each requested time, draws: walls / observed obstacle cells /
true boxes, the car, the waypoints of the waypoint nominal (if a base-planner avoid cycle), the nominal rollout
(sample 0), feasible sample trajectories, and the applied plan.

    cd sampling_obstacle/analysis
    python plot_wpnom.py --variant pw5s_wp --layout 119 --times 11.4 11.8 12.2 12.6
-> out/analysis/wpnom_<variant>_L<layout>.png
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
    ap.add_argument('--variant', default='pw5s_wp')
    ap.add_argument('--layout', type=int, required=True)
    ap.add_argument('--times', type=float, nargs='+', required=True)
    ap.add_argument('--half', type=float, default=2.2, help='half width of each panel [m]')
    ap.add_argument('--no-replan', action='store_true',
                    help='wpnom.REPLAN = False: the waypoint plan before the 2026-12-03 fix (ramp fixed at first sight)')
    a = ap.parse_args()
    if a.no_replan:
        import wpnom
        wpnom.REPLAN = False
    from compare_fallback import VARIANTS
    import driver as DRV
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
    tmp = os.path.join(tempfile.gettempdir(), f'cfg_plotwp_{a.variant}_L{a.layout}.yaml')
    with open(tmp, 'w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f)
    times = sorted(a.times)
    snaps = []
    step0 = DRV.Driver.step

    def step(self, t, x_pl, *args, **kw):
        pl = self.planner
        k_before = getattr(pl, '_wp_dbg', {}).get('k', -1) if hasattr(pl, '_wp_dbg') else -1
        out = step0(self, t, x_pl, *args, **kw)
        if len(snaps) < len(times) and t >= times[len(snaps)] - 1e-9:
            o = out[0]
            dbg = getattr(pl, '_wp_dbg', None)
            fresh = dbg is not None and dbg['k'] != k_before
            feas = np.maximum(0., -pl.sG).max(axis=1) <= pl.feas_tol
            show = np.nonzero(feas)[0][:60]
            snaps.append(dict(t=t, x=np.array(x_pl, float), status=o['status'], traj=np.array(o['traj']),
                              nom=np.array(pl.sT[0]) if not o['status'].startswith('pw_') else None,
                              samples=np.array(pl.sT[show, :, :2]), nfeas=int(feas.sum()),
                              info=out[1]['mode'].get('info', '') if isinstance(out[1]['mode'], dict) else '',
                              wp=dict(dbg) if fresh else None, edt=np.array(pl.edt), eo=tuple(pl.eo),
                              body=np.array(pl.body), clr=float(pl.cfgv[4])))
            if len(snaps) == len(times):
                raise Done()
        return out
    DRV.Driver.step = step
    obs = ';'.join(f'{o[0]},{o[1]}' for o in boxes)
    sys.argv = ['run.py', '--config', tmp, '--map', 'ifac_2026', '--waypoint', waypoint, '--obstacles', obs, '--seed', '0',
                '--no-plot', '--no-render', '--tag', f'plotwp_{a.variant}_L{a.layout}', '--sim-time', str(times[-1] + 0.1)] + extra
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            R.main()
    except Done:
        pass
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    from scipy.spatial import ConvexHull
    from reference_line import ReferenceLine
    plt.rcParams['font.family'] = 'Malgun Gothic'
    plt.rcParams['axes.unicode_minus'] = False
    oref = ReferenceLine(os.path.join(ROOT, 'map', 'ifac_2026', 'waypoint_raceline.csv'))
    n = len(snaps)
    fig, axs = plt.subplots(1, n, figsize=(5.6 * n, 7.2), facecolor='white', squeeze=False)
    for ax, S in zip(axs[0], snaps):
        hull = S['body'][ConvexHull(S['body']).vertices]

        def body_xy(x):
            c, s_ = math.cos(x[2]), math.sin(x[2])
            return np.column_stack([x[0] + hull[:, 0] * c - hull[:, 1] * s_, x[1] + hull[:, 0] * s_ + hull[:, 1] * c])
        edt = S['edt']
        ox, oy, er = S['eo']
        H, W = edt.shape
        ax.imshow(edt <= 1e-9, origin='lower', extent=(ox, ox + W * er, oy, oy + H * er), cmap='Greys', vmin=0, vmax=2.2,
                  interpolation='nearest')
        ax.contour(ox + (np.arange(W) + 0.5) * er, oy + (np.arange(H) + 0.5) * er, edt, levels=[S['clr'] + 0.5 * er],
                   colors=[INK2], linewidths=0.6, linestyles='dashed')
        for bx in boxes:
            cs = [oref.to_cartesian(bx[0] + i * 0.25, bx[1] + j * 0.25) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            ax.add_patch(Polygon(np.array([[float(c[0]), float(c[1])] for c in cs]), closed=True, fill=False, ec=INK2,
                                 lw=1.0, ls=':'))
        for tr in S['samples']:
            ax.plot(tr[:, 0], tr[:, 1], color='#00b894', lw=0.5, alpha=0.35)
        if S['wp'] is not None:
            w = S['wp']
            if w.get('corr') is not None:              # wpnom_side corridor: its free edges + the formula waypoints
                import wpnom_side as WSD
                C = w['corr']
                n_c = C['n_c']
                px, py, yaw = w['px'][:n_c], w['py'][:n_c], w['yaw'][:n_c]
                jd = np.clip(np.round((w['d_w'][:n_c] - WSD.DGRID[0]) / 0.02).astype(int), 0, len(WSD.DGRID) - 1)
                lo, hi = [], []
                for r in range(n_c):
                    row = C['free'][r]
                    j0 = jd[r]
                    if not row[j0]:
                        lo.append(np.nan)
                        hi.append(np.nan)
                        continue
                    a_ = j0
                    while a_ > 0 and row[a_ - 1]:
                        a_ -= 1
                    b_ = j0
                    while b_ < len(row) - 1 and row[b_ + 1]:
                        b_ += 1
                    lo.append(WSD.DGRID[a_])
                    hi.append(WSD.DGRID[b_])
                for e, lab in ((np.array(lo), '통로 경계 (차 중심)'), (np.array(hi), None)):
                    ax.plot(px - e * np.sin(yaw), py + e * np.cos(yaw), color='#008a17', lw=1.0, label=lab)
                df = C['d_formula'][:len(w['wx'])]
                ax.plot(w['px'] - df * np.sin(w['yaw']), w['py'] + df * np.cos(w['yaw']), color='#257de0', lw=1.0, ls=':',
                        label='공식 waypoint (자르기 전)')
            if w.get('pts') is not None:                # wpnom_clo: entry Pa, gap centre P1, behind P2, exit Px
                for (qx, qy), nm_ in zip(w['pts'], ('Pa', 'P1', 'P2', 'Px')):
                    ax.plot(qx, qy, 'o', color='#f2a600', ms=8, mec=INK, mew=0.9, zorder=6)
                    ax.annotate(nm_, (qx, qy), textcoords='offset points', xytext=(5, 5), fontsize=9, color=INK, zorder=7)
            ax.plot(w['wx'], w['wy'], color='#257de0', lw=2.2, label=f"waypoint ({'왼쪽' if w['left'] else '오른쪽'}, "
                    f"d_hold {w['d_hold']:+.2f}" + (f", 간격 여유 {w['margin']:+.3f}" if 'margin' in w else
                                                     f", 속도 상한 {min(w['v_cap'], 99):.1f}") + ")")
        if S['nom'] is not None:
            ax.plot(S['nom'][:, 0], S['nom'][:, 1], color='#6a4ce2', lw=1.6, ls='--', label='노미널 1 s (샘플 0)')
        ax.plot(S['traj'][:, 0], S['traj'][:, 1], color='#f47230', lw=2.0, label=f"적용 계획 ({S['status']})")
        ax.add_patch(Polygon(body_xy(S['x']), closed=True, fc='#257de0', ec=INK, alpha=0.35))
        x0 = S['x']
        ax.set_xlim(x0[0] - a.half + 1.2 * math.cos(x0[2]), x0[0] + a.half + 1.2 * math.cos(x0[2]))
        ax.set_ylim(x0[1] - a.half + 1.2 * math.sin(x0[2]), x0[1] + a.half + 1.2 * math.sin(x0[2]))
        ax.set_aspect('equal')
        ax.tick_params(colors=INK2, labelsize=7)
        ax.set_title(f"t = {S['t']:.2f} s, v = {x0[3]:.2f} m/s, 살아남은 샘플 {S['nfeas']}\n{S['info'][:48]}",
                     fontsize=9.5, color=INK, loc='left')
        ax.legend(loc='lower left', fontsize=7.5, framealpha=0.9)
    fig.suptitle(f"{a.variant} L{a.layout}" + (' [수정 전: 이동 구간을 처음 본 순간 고정]' if a.no_replan else ' [수정 후]') + ": 파랑 = waypoint, 보라 점선 = 노미널 1 s, 주황 = 적용 계획, 초록 = 살아남은 샘플 일부, "
                 f"회색 점선 = 차체 한계선, 점선 상자 = 실제 장애물", fontsize=11, color=INK, x=0.01, ha='left')
    fig.subplots_adjust(left=0.03, right=0.99, top=0.86, bottom=0.04, wspace=0.12)
    out = os.path.join(SO, 'out', 'analysis', f'wpnom_{a.variant}_L{a.layout}' + ('_old' if a.no_replan else '') + '.png')
    fig.savefig(out, dpi=100)
    print('saved', out)
    for S in snaps:
        w = S['wp']
        print(f"t {S['t']:.2f} v {S['x'][3]:.2f} {S['status']:12s} feas {S['nfeas']:3d} | "
              + (f"wp {'L' if w['left'] else 'R'} d_hold {w['d_hold']:+.2f} d_start {w['d_start']:+.2f} ramp {w['s_in'][0]:.2f}->{w['s_in'][1]:.2f} "
                 f"out {w['s_out'][0]:.2f}->{w['s_out'][1]:.2f} v_cap {min(w['v_cap'], 99):.2f} obs s {w['obs'][0]:.2f}..{w['obs'][1]:.2f} "
                 f"d {w['obs'][2]:+.2f}..{w['obs'][3]:+.2f}" if w else 'no waypoint this cycle'))
        if w:
            # car vs waypoints: signed lateral distance of the car from the nearest waypoint (left of the path +),
            # waypoint d at s = 0 (the car's station) and the body clearance if the car drove exactly on the waypoints
            import dodge_nominal as DN
            wx, wy = w['wx'], w['wy']
            X, Y = S['x'][0], S['x'][1]
            j = int(np.argmin((wx - X) ** 2 + (wy - Y) ** 2))
            j2 = min(j + 1, len(wx) - 1)
            hx, hy = wx[j2] - wx[max(j2 - 1, 0)], wy[j2] - wy[max(j2 - 1, 0)]
            lat = ((X - wx[j]) * -hy + (Y - wy[j]) * hx) / max(math.hypot(hx, hy), 1e-9)
            hd = np.unwrap(np.arctan2(np.gradient(wy), np.gradient(wx)))
            ox, oy, er = S['eo']
            clr = []
            for k in range(len(wx)):
                c, s_ = math.cos(hd[k]), math.sin(hd[k])
                bx = wx[k] + S['body'][:, 0] * c - S['body'][:, 1] * s_
                by = wy[k] + S['body'][:, 0] * s_ + S['body'][:, 1] * c
                clr.append(DN.bilinear(S['edt'], ox, oy, er, bx, by).min() - 0.5 * er - S['clr'])
            clr = np.array(clr)
            kb = int(np.argmin(clr))
            print(f"      car is {lat:+.3f} m from the waypoint path (left +), nearest waypoint index {j} (s {w['s_w'][j]:.2f}); "
                  f"waypoint d at the car station {w['d_w'][0]:+.3f}; body-on-waypoints clearance margin min {clr.min():+.3f} m "
                  f"at s {w['s_w'][kb]:.2f}")


if __name__ == '__main__':
    main()
