#!/usr/bin/env python3
"""Pass-warm start: the plan locked when the warm start starts (or the plan applied at --at T), the next cycle's
shifted plan, and the three choices for the appended last step:
  1 nominal PP steering + full brake   2 nominal PP steering + accel 0   3 last steering + accel 0 (= --pw-tail coast)
Each variant is rolled out from the next cycle's real state on the planner's distance field (walls + observed
obstacle cells) with the planner's own model and clearance check.

    cd sampling_obstacle/analysis
    python plot_pw_tail.py --layout 1                 # first warm-start activation of L1 (pw5sv05_x08 settings)
    python plot_pw_tail.py --layout 1 --at 5.2        # the warm plan applied at t = 5.2 s and the next cycle
-> out/analysis/pw_tail_L<layout>_<t>.png
"""
import argparse
import ast
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.dirname(HERE)
ROOT = os.path.dirname(SO)
sys.path.insert(0, SO)

ARGS = ['--pass-warm', '--pw-clear', '0.05', '--pw-tail', 'coast', '--pw-noise', '0.5', '--pw-sd', '0.05', '--pw-view',
        '--pw-pass', '0.5', '--waypoint', 'waypoint.csv', '--obstacle-frame', 'waypoint_raceline.csv', '--nominal',
        'waypoint_nominal_x08.csv', '--no-speed-clip', '--fallback-prev']
C_PLAN, C_T1, C_T2, C_T3 = '#257de0', '#f47230', '#00b894', '#f2a600'    # categorical slots 1-4
INK, INK2, WALL = '#191919', '#666666', '#c8c8c8'


class Done(Exception):
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layout', type=int, default=1)
    ap.add_argument('--at', type=float, default=None, help='use the warm plan applied at this time instead of the activation')
    ap.add_argument('--extra', default='')
    a = ap.parse_args()
    import numpy as np
    import passwarm as PW
    import run as R
    from reference_line import ReferenceLine
    rows = {int(r['layout']): r for r in csv.DictReader(open(os.path.join(ROOT, 'others', 'docs', 'ifac_set_A_layouts.csv')))}
    boxes = ast.literal_eval(rows[a.layout]['obstacles_config'])
    st = dict(t=-0.025, A=None, B=None)

    def snap(self, x0, traj, U, status):
        return dict(t=st['t'], x0=np.array(x0, float), traj=np.array(traj, float), U=np.array(U, float), status=status,
                    edt=np.array(self.edt, copy=True), eo=tuple(self.eo), body=np.array(self.body, float),
                    s_pass=float(self.pw['s_pass']), clr=float(self.cfgv[4]), N=self.N, dt=self.dt)
    act0 = PW._activate

    def activate(self, steps, s_ego, z2, traj):
        act0(self, steps, s_ego, z2, traj)
        if a.at is None and st['A'] is None:
            st['A'] = snap(self, self.x0, traj, steps, 'warm start ON')
    PW._activate = activate
    active0 = PW._active

    def active(self, x0, u_prev, i0, t0):
        if st['A'] is not None and st['B'] is None:              # next cycle: the shifted plan + the 3 tails
            U = self.pw['U']
            s_ego = float(self.ref.gs[int(i0)])
            d_pp = PW._tail_steer(self, s_ego)
            res = {}
            for key, tail in (('1', [d_pp, -self.amax]), ('2', [d_pp, 0.0]), ('3', [U[-1, 0], 0.0])):
                mean = np.vstack([U[1:], [tail]])
                J, g, tr = self._eval_steps(mean)
                res[key] = dict(g=np.array(g), tr=np.array(tr), tail=tail, J=float(J))
            st['B'] = dict(t=st['t'], x0=np.array(x0, float), res=res)
            raise Done()
        out = active0(self, x0, u_prev, i0, t0)
        if a.at is not None and st['A'] is None and st['t'] >= a.at - 1e-9 and out is not None:
            st['A'] = snap(self, x0, out['traj'], out['u'], out['status'])
        return out
    PW._active = active
    plan0 = PW.plan

    def plan(self, x0, u_prev, i0, mode):
        st['t'] += 0.025
        return plan0(self, x0, u_prev, i0, mode)
    PW.plan = plan
    obs = ';'.join(f'{o[0]},{o[1]}' for o in boxes)
    sys.argv = ['run.py'] + ARGS + a.extra.split() + ['--obstacles', obs, '--seed', '0', '--no-render', '--no-plot',
                                                      '--sim-time', '60', '--tag', f'plottail_L{a.layout}']
    try:
        R.main()
    except Done:
        pass
    if st['B'] is None:
        raise SystemExit('no warm start (or no next cycle) found')

    # ---------------- plot ----------------
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    from scipy.spatial import ConvexHull
    plt.rcParams['font.family'] = 'Malgun Gothic'
    plt.rcParams['axes.unicode_minus'] = False
    A, B = st['A'], st['B']
    N, dt, clr = A['N'], A['dt'], A['clr']
    edt = A['edt']
    ox, oy, er = A['eo']
    H, W = edt.shape
    ext = (ox, ox + W * er, oy, oy + H * er)
    hull = A['body'][ConvexHull(A['body']).vertices]
    mdir = os.path.join(ROOT, 'map', 'ifac_2026')
    oref = ReferenceLine(os.path.join(mdir, 'waypoint_raceline.csv'))

    def body_xy(x):
        c, s = np.cos(x[2]), np.sin(x[2])
        return np.column_stack([x[0] + hull[:, 0] * c - hull[:, 1] * s, x[1] + hull[:, 0] * s + hull[:, 1] * c])

    def base(ax, lim):
        ax.imshow((edt <= 1e-9)[::-1] if False else (edt <= 1e-9), origin='lower', extent=ext, cmap='Greys',
                  vmin=0, vmax=2.2, interpolation='nearest')
        xs = ox + (np.arange(W) + 0.5) * er
        ys = oy + (np.arange(H) + 0.5) * er
        ax.contour(xs, ys, edt, levels=[clr + 0.5 * er], colors=[INK2], linewidths=0.8, linestyles='dashed')
        for b in boxes:                                       # true boxes (only the observed cells are in the field)
            l, w = (b[2], b[3]) if len(b) > 2 else (0.5, 0.5)
            cs = [oref.to_cartesian(b[0] + i * l / 2, b[1] + j * w / 2) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            ax.add_patch(Polygon(np.array([[float(c[0]), float(c[1])] for c in cs]), closed=True, fill=False,
                                 ec=INK2, lw=1.0, ls=':'))
        ax.set_xlim(lim[0], lim[1])
        ax.set_ylim(lim[2], lim[3])
        ax.set_aspect('equal')
        ax.tick_params(colors=INK2, labelsize=8)
        for sp in ax.spines.values():
            sp.set_color(WALL)

    def lims(pts, pad):
        lo, hi = pts.min(axis=0) - pad, pts.max(axis=0) + pad
        c, r = (lo + hi) / 2, max(hi - lo) / 2
        return (c[0] - r, c[0] + r, c[1] - r, c[1] + r)

    trA = A['traj']
    res = B['res']
    pts = np.vstack([trA[:, :2]] + [r['tr'][:, :2] for r in res.values()] + [A['x0'][None, :2]])
    L1 = lims(pts, 0.8)
    fig, axs = plt.subplots(1, 3, figsize=(19, 8), facecolor='white')
    # A: the locked / applied plan
    ax = axs[0]
    base(ax, L1)
    ax.plot(trA[:, 0], trA[:, 1], color=C_PLAN, lw=2, label='웜스타트 궤적 (1 s)')
    ax.plot(trA[::10, 0], trA[::10, 1], 'o', color=C_PLAN, ms=5)
    ax.add_patch(Polygon(body_xy(A['x0']), closed=True, fc=C_PLAN, ec=INK, alpha=0.35, lw=1))
    ax.add_patch(Polygon(body_xy(trA[-1]), closed=True, fill=False, ec=C_PLAN, lw=1.5))
    ax.set_title(f"A. {A['status']}  t = {A['t']:.3f} s, v = {A['x0'][3]:.2f} m/s\n"
                 f"고정된 궤적: 끝 속도 {trA[-1, 3]:.2f} m/s (점 = 0.25 s 간격)", fontsize=11, color=INK, loc='left')
    ax.legend(loc='lower left', fontsize=9, frameon=False)
    # B: next cycle
    ax = axs[1]
    base(ax, L1)
    ax.plot(trA[:, 0], trA[:, 1], color=C_PLAN, lw=1, alpha=0.35, label='이전 사이클 궤적')
    tr3 = res['3']['tr']
    ax.plot(tr3[:N, 0], tr3[:N, 1], color=C_PLAN, lw=2, label='당긴 궤적 (0 - 0.975 s, 공통)')
    names = {'1': '1. 노미널 조향 + 최대 제동', '2': '2. 노미널 조향 + 가속 0', '3': '3. 조향 그대로 + 가속 0'}
    cols = {'1': C_T1, '2': C_T2, '3': C_T3}
    lws = {'1': 9, '2': 5.5, '3': 2.2}                     # stacked widths: the three tails overlap
    for k, r in res.items():
        tr = r['tr']
        ax.plot(tr[N - 1:, 0], tr[N - 1:, 1], color=cols[k], lw=lws[k] * 0.6, solid_capstyle='butt')
    ax.add_patch(Polygon(body_xy(B['x0']), closed=True, fc=C_PLAN, ec=INK, alpha=0.35, lw=1))
    ax.set_title(f"B. 다음 사이클  t = {B['t']:.3f} s, v = {B['x0'][3]:.2f} m/s\n당긴 궤적 + 끝 0.025 s (확대: 오른쪽)",
                 fontsize=11, color=INK, loc='left')
    ax.legend(loc='lower left', fontsize=9, frameon=False)
    # C: zoom on the end
    ax = axs[2]
    ends = np.vstack([r['tr'][N - 3:, :2] for r in res.values()])
    base(ax, lims(ends, 0.45))
    ax.plot(tr3[N - 6:N, 0], tr3[N - 6:N, 1], color=C_PLAN, lw=2)
    ax.add_patch(Polygon(body_xy(tr3[N - 1]), closed=True, fill=False, ec=C_PLAN, lw=1.2, ls='--'))
    lines = []
    for k, r in res.items():
        tr, g = r['tr'], r['g']
        ax.plot(tr[N - 1:, 0], tr[N - 1:, 1], color=cols[k], lw=lws[k], label=names[k], solid_capstyle='butt')
        ax.add_patch(Polygon(body_xy(tr[N]), closed=True, fill=False, ec=cols[k], lw=lws[k] * 0.45))
        ok = g[:N].min() >= -1e-3 and g[N:].min() >= -1e-3
        lines.append(f"{names[k]}: 조향 {np.degrees(r['tail'][0]):+.1f}°, 가속 {r['tail'][1]:+.1f} → 끝 간격 여유 "
                     f"{g[N - 1]:+.3f} m, 끝 속도 {tr[N, 3]:.2f} m/s, {'제약 만족' if ok else '위반'}")
    ax.set_title(f"C. 끝부분 확대: 파란 점선 몸체 = t+0.975 s, 색 실선 몸체 = t+1.0 s\n회색 점선 = 차체가 넘으면 안 되는 선 "
                 f"(벽/장애물 + {clr:.2f} m)\n1-3은 위치가 거의 같아 굵기로 구분", fontsize=11, color=INK, loc='left')
    ax.legend(loc='lower left', fontsize=9, frameon=False)
    fig.text(0.01, 0.015, '\n'.join(lines) + f"\n직전 스텝(t+0.950–0.975 s) 간격 여유 {res['3']['g'][N - 2]:+.3f} m;"
             f"  점선 상자 = 실제 장애물, 회색 = 플래너 거리장의 점유 셀 (벽 + 관측된 장애물 셀)",
             fontsize=9.5, color=INK, va='bottom')
    fig.subplots_adjust(left=0.03, right=0.995, top=0.88, bottom=0.17, wspace=0.12)
    out = os.path.join(SO, 'out', 'analysis', f"pw_tail_L{a.layout}_{A['t']:.3f}.png")
    fig.savefig(out, dpi=110)
    print('saved', out)
    for ln in lines:
        print(ln)


if __name__ == '__main__':
    main()
