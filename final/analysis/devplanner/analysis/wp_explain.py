#!/usr/bin/env python3
"""Explanation figures for wpsimple.py (the avoid waypoints used as the MPPI sample centre).

Uses the snapshots (car state + obstacle cells seen so far) of a --wp-simple gallery run
(out/analysis/wp_gallery_simple/dump_L<k>.npy), rebuilds the planner's distance field and the mode for one snapshot as
wp_replay.py does, runs wpsimple._make_path with its debug record (wpsimple.DBG) and draws

  explain_steps_L<k>.png : how ONE set of waypoints is built (map view, Frenet d(s) view of the steps, speed, input)
  explain_drive_L<k>.png : the waypoints the car makes while it drives past the obstacles (snapshots in time order)

    python wp_explain.py --layout 0 --snap 60 --seq 0 40 60 75 90 105 120 135
"""
import argparse
import ast
import csv
import math
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import distance_transform_edt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.dirname(HERE)
sys.path.insert(0, SO)
sys.path.insert(0, HERE)
import wp_replay  # noqa: E402
import wpsimple as G  # noqa: E402
import planner as P  # noqa: E402
from mode import ModeSelector  # noqa: E402

plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False
GAL = os.path.join(SO, 'out', 'analysis', 'wp_gallery_simple')
OUT = os.path.join(SO, 'out', 'analysis', 'wp_explain')


class Scene:
    def __init__(self):
        self.cfg, self.ref, self.pl, self.occ, self.res, self.ox, self.oy = wp_replay.setup()
        self.img = np.flipud(self.occ)          # row 0 = top, for imshow
        H, W = self.occ.shape
        self.ext = [self.ox, self.ox + W * self.res, self.oy, self.oy + H * self.res]

    def build(self, e):
        """rebuild field + mode for one dump entry, make the waypoints with the debug record, roll out the nominal
        input and a few MPPI samples around it."""
        pl, ref = self.pl, self.ref
        x0 = np.asarray(e['x0'], float)
        pts = np.asarray(e['pts'], float).reshape(-1, 2)
        obs = self.occ.copy()
        if len(pts):
            obs[((pts[:, 1] - self.oy) / self.res).astype(int), ((pts[:, 0] - self.ox) / self.res).astype(int)] = True
        pl.set_distance_field(np.ascontiguousarray(distance_transform_edt(~obs) * self.res), self.ox, self.oy, self.res)
        s_e, d_e = ref.to_frenet(float(x0[0]), float(x0[1]))
        pl.i0 = int(round(s_e / ref.grid_ds)) % len(ref.gs)
        ms = ModeSelector(ref, self.cfg['mode'], self.cfg['vehicle']['width'], self.cfg['planner']['clearance'])
        ms.pts = pts
        mode = ms.select(s_e, d_e)
        out = dict(x0=x0, pts=pts, mode=mode)
        if mode['name'] != 'avoid':
            return out
        G._state['pts'] = pts
        G.DBG = {}
        wx, wy, vlim = G._make_path(pl, x0, mode)
        dbg, G.DBG = G.DBG, None
        U = np.zeros((pl.nb, 2))
        G._pursuit_nb(x0, np.asarray(pl.p, float), pl.nb, pl.nblk, pl.nsub, pl.h, pl.dt, pl.dmax, pl.amax, U,
                      np.ascontiguousarray(wx), np.ascontiguousarray(wy), np.ascontiguousarray(vlim, dtype=float))
        rng = np.random.default_rng(0)
        samples = [self.rollout(x0, U)]
        for _ in range(40):
            Us = np.clip(U + rng.standard_normal(U.shape) * np.array([pl.sigma[0], pl.sigma[1]]),
                         [-pl.dmax, -pl.amax], [pl.dmax, pl.amax])
            samples.append(self.rollout(x0, Us))
        out.update(dbg=dbg, wx=wx, wy=wy, vlim=vlim, U=U, nom=samples[0], samples=samples[1:])
        return out

    def rollout(self, x0, U):
        pl = self.pl
        x = x0.copy()
        k1, k2, xm = np.empty(7), np.empty(7), np.empty(7)
        tr = [x[:2].copy()]
        for b in range(pl.nb):
            for _ in range(pl.nblk * pl.nsub):
                P._step(x, U[b, 0], U[b, 1], np.asarray(pl.p, float), pl.h, k1, k2, xm)
                tr.append(x[:2].copy())
        return np.array(tr)

    def box_poly(self, b, ln=0.5, wd=0.5):
        cx, cy = (float(v) for v in self.ref.to_cartesian(b[0], b[1]))
        t = float(self.ref.yaw(b[0]))
        c = np.array([[-ln / 2, -wd / 2], [ln / 2, -wd / 2], [ln / 2, wd / 2], [-ln / 2, wd / 2]])
        R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
        return c @ R.T + [cx, cy]

    def sd_poly(self, s0, s1, d0, d1, s_car):
        """rectangle in the reference frame (s relative to the car) -> polygon in x, y."""
        ss = np.r_[np.linspace(s0, s1, 8), np.linspace(s1, s0, 8)]
        dd = np.r_[np.full(8, d0), np.full(8, d1)]
        sa = np.mod(s_car + ss, self.ref.length)
        th = np.arctan2(self.ref.sy(sa, 1), self.ref.sx(sa, 1))
        return np.column_stack([self.ref.sx(sa) - dd * np.sin(th), self.ref.sy(sa) + dd * np.cos(th)])


def colored_line(ax, x, y, c, vmin, vmax, lw=2.5, cmap='viridis'):
    seg = np.stack([np.column_stack([x[:-1], y[:-1]]), np.column_stack([x[1:], y[1:]])], axis=1)
    lc = LineCollection(seg, cmap=cmap, norm=plt.Normalize(vmin, vmax), lw=lw, zorder=5)
    lc.set_array(np.asarray(c)[:-1])
    ax.add_collection(lc)
    return lc


def draw_map(ax, sc, r, boxes, view, show_samples=True, show_clusters=True, legend=False, vmax=7.0):
    x0, dbg = r['x0'], r['dbg']
    ax.imshow(sc.img, cmap='gray_r', extent=sc.ext, origin='upper', alpha=0.35, vmin=0, vmax=1.6)
    sa = np.mod(dbg['s_car'] + np.arange(-2, 12, 0.05), sc.ref.length)
    ax.plot(sc.ref.sx(sa), sc.ref.sy(sa), ':', color='gray', lw=1, label='기준선 (reference line)')
    lx = dbg['bx'] + dbg['dline'] * dbg['nx']
    ly = dbg['by'] + dbg['dline'] * dbg['ny']
    ax.plot(lx, ly, '--', color='0.45', lw=1.2, label='평소 주행선 (장애물 없을 때)')
    for k, b in enumerate(boxes):
        q = sc.box_poly(b)
        ax.add_patch(Polygon(q, closed=True, fill=False, ls='--', ec='k', lw=1.2,
                             label='실제 박스 (차는 모름)' if k == 0 else None))
    if show_clusters:
        for k, c in enumerate(dbg['clusters']):
            q = sc.sd_poly(c['s0'], c['s1'], c['d0'], c['d1'], dbg['s_car'])
            ax.add_patch(Polygon(q, closed=True, fc='orange', alpha=0.25, ec='darkorange', lw=1,
                                 label='장애물 덩어리 (본 셀 + 뒤쪽 가정)' if k == 0 else None))
    if len(r['pts']):
        ax.plot(r['pts'][:, 0], r['pts'][:, 1], 's', color='red', ms=2, label='LiDAR로 본 셀', zorder=4)
    if show_samples:
        for k, tr in enumerate(r['samples']):
            ax.plot(tr[:, 0], tr[:, 1], '-', color='tab:blue', alpha=0.18, lw=0.8,
                    label='MPPI 샘플 (nominal + 잡음, 일부)' if k == 0 else None)
    lc = colored_line(ax, r['wx'], r['wy'], r['vlim'], 0, vmax)
    ax.plot(r['nom'][:, 0], r['nom'][:, 1], '-', color='magenta', lw=2, zorder=6,
            label='nominal 입력 롤아웃 (1 s) = 샘플 중심')
    ax.plot([], [], '-', color='tab:green', lw=2.5, label='생성된 waypoint (색 = 속도)')
    ax.arrow(x0[0], x0[1], 0.35 * math.cos(x0[2]), 0.35 * math.sin(x0[2]), color='k', width=0.03, zorder=7)
    ax.plot(x0[0], x0[1], 'ko', ms=5, zorder=7)
    ax.set_xlim(view[0], view[1])
    ax.set_ylim(view[2], view[3])
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    if legend:
        ax.legend(loc='best', fontsize=7.5, framealpha=0.9)
    return lc


def view_of(r, pad=0.8):
    xs = np.r_[r['wx'], r['x0'][0]]
    ys = np.r_[r['wy'], r['x0'][1]]
    cx, cy = 0.5 * (xs.min() + xs.max()), 0.5 * (ys.min() + ys.max())
    h = 0.5 * max(xs.max() - xs.min(), ys.max() - ys.min()) + pad
    return cx - h, cx + h, cy - h, cy + h


def fig_steps(sc, r, boxes, L, k):
    d = r['dbg']
    s = d['s_w']
    fig = plt.figure(figsize=(19, 11))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1.3, 0.9], height_ratios=[1, 1])
    # (a) map
    ax = fig.add_subplot(gs[:, 0])
    near = s <= 5.0
    lc = draw_map(ax, sc, r, boxes, view_of(dict(wx=r['wx'][near], wy=r['wy'][near], x0=r['x0']), pad=0.5))
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.01), ncol=2, fontsize=8, framealpha=0.9)
    fig.colorbar(lc, ax=ax, fraction=0.04, pad=0.01, label='waypoint 속도 한계 [m/s]')
    m = r['mode']
    ax.set_title(f"(a) 지도 위: L{L} 스냅샷 #{k}, 차 속도 {r['x0'][3]:.1f} m/s\n"
                 f"mode = avoid, 통과 쪽 = {m.get('side')} (mode.py가 결정)", fontsize=10)
    # (b) Frenet view of the steps
    ax = fig.add_subplot(gs[0, 1:])
    ax.fill_between(s, d['hi_w'] + d['need'], 3, color='0.85', lw=0)
    ax.fill_between(s, -3, d['lo_w'] - d['need'], color='0.85', lw=0, label='벽 (기준선 법선 방향, 참고)')
    for j, c in enumerate(d['clusters']):
        ax.add_patch(Rectangle((c['s0'], c['d0']), c['s1'] - c['s0'], c['d1'] - c['d0'], fc='orange', alpha=0.5,
                               ec='darkorange', label='① 장애물 덩어리 (s, d 범위)' if j == 0 else None))
        ax.axvspan(c['a'], c['b'], color='orange', alpha=0.08)
        req = c['req']
        on = req != d['dline']
        col = 'tab:green' if c['side'] == 'left' else 'tab:red'
        lab = f"② 덩어리별 요구선 ({'왼쪽 통과: d ≥ 이 선' if c['side'] == 'left' else '오른쪽 통과: d ≤ 이 선'})"
        ax.plot(s, np.where(np.abs(req - d['dline']) > 1e-6, req, np.nan), '--', color=col, lw=1.6,
                label=lab if lab not in ax.get_legend_handles_labels()[1] else None)
        ax.annotate('', xy=(0.5 * (c['a'] + c['b']), c['target']),
                    xytext=(0.5 * (c['a'] + c['b']), c['d1'] if c['side'] == 'left' else c['d0']),
                    arrowprops=dict(arrowstyle='<->', color=col, lw=1))
        ax.text(0.5 * (c['a'] + c['b']) + 0.08, 0.5 * (c['target'] + (c['d1'] if c['side'] == 'left' else c['d0'])),
                f"반폭+clearance\n+0.08 = {d['need']:.2f} m", fontsize=7, color=col, va='center')
        ax.text(max(c['a'] - c['L'], 0.05), c['target'], f" 램프 {c['L']:.1f} m", fontsize=7, color=col,
                va='bottom' if c['side'] == 'left' else 'top')
    ax.plot(s, d['dline'], '-', color='0.45', lw=1.2, label='평소 주행선 (d_line)')
    ax.plot(s, d['d_clip'], ':', color='tab:blue', lw=2, label='③ d_line을 요구선으로 밀어냄')
    ax.plot(s, d['d_blend'], '-.', color='tab:purple', lw=1.5, label=f"③' 차 위치에서 출발 ({d['L0']:.1f} m 블렌드)")
    ax.plot(s, d['d'], '-', color='k', lw=2.2, label='④ 거리장 push + 평활화 후 = 최종 waypoint')
    ax.plot(0, d['d_car'], 'ko', ms=6)
    ax.text(0.05, d['d_car'], ' 차', fontsize=9, va='bottom')
    lo = min(d['d'].min(), d['dline'].min(), *(c['d0'] for c in d['clusters'])) - 0.35
    hi = max(d['d'].max(), d['dline'].max(), *(c['d1'] for c in d['clusters'])) + 0.35
    ax.set_ylim(lo, hi)
    ax.set_xlim(0, s[-1])
    ax.set_xlabel('차 앞쪽 거리 s [m] (기준선 따라)')
    ax.set_ylabel('횡방향 d [m] (+ = 왼쪽)')
    ax.set_title('(b) 기준선 좌표 (s, d)에서 본 생성 단계', fontsize=10)
    ax.legend(fontsize=7.5, loc='upper right', ncol=2, framealpha=0.9)
    ax.grid(alpha=0.3)
    # (c) speed
    ax = fig.add_subplot(gs[1, 1])
    ax.plot(s, d['vline'], '--', color='0.5', label='주행선 속도 프로파일')
    ax.plot(s, d['vlim'], '-', color='tab:green', lw=2, label='⑤ waypoint 속도 = min(프로파일, √(a_lat/|κ|)) + 감속 구간')
    ax.plot(0, r['x0'][3], 'ko')
    ax2 = ax.twinx()
    ax2.plot(s, np.abs(d['kap']), '-', color='tab:orange', lw=0.8, alpha=0.7)
    ax2.axhline(math.tan(0.4189) / 0.3302, color='tab:orange', ls=':', lw=0.8)
    ax2.set_ylabel('|곡률| [1/m] (주황, 점선 = 차량 한계)', color='tab:orange', fontsize=8)
    ax2.set_ylim(0, 3)
    ax.set_xlabel('s [m]')
    ax.set_ylabel('속도 [m/s]')
    ax.set_title('(c) waypoint 속도와 곡률', fontsize=10)
    ax.legend(fontsize=7.5, loc='lower left')
    ax.grid(alpha=0.3)
    # (d) nominal input
    ax = fig.add_subplot(gs[1, 2])
    tb = sc.pl.nblk * sc.pl.dt
    t = np.arange(sc.pl.nb + 1) * tb
    U = r['U']
    ax.step(t, np.r_[U[:, 0], U[-1, 0]], where='post', color='magenta', lw=2, label='조향 (nominal)')
    ax.fill_between(t, np.r_[U[:, 0], U[-1, 0]] - sc.pl.sigma[0], np.r_[U[:, 0], U[-1, 0]] + sc.pl.sigma[0],
                    step='post', color='magenta', alpha=0.12, label='샘플 ±1σ')
    ax.set_ylabel('조향 요청 [rad]')
    ax.set_xlabel('시간 [s]')
    ax3 = ax.twinx()
    ax3.step(t, np.r_[U[:, 1], U[-1, 1]], where='post', color='tab:cyan', lw=1.5)
    ax3.set_ylabel('가속 요청 [m/s²] (청록)', color='tab:cyan')
    ax.set_title(f'(d) ⑥ pure pursuit → nominal 입력 ({sc.pl.nb}블록 × {tb:.2f} s)\n'
                 f'MPPI {sc.pl.M}개 샘플 = 이 입력 + 잡음', fontsize=10)
    ax.legend(fontsize=7.5, loc='lower left')
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(OUT, f'explain_steps_L{L}.png')
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return path


def fig_drive(sc, rs, boxes, L):
    n = len(rs)
    nc = 4
    nr = int(math.ceil(n / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(4.6 * nc, 4.6 * nr + 0.6))
    axs = np.atleast_2d(axs)
    allx = np.concatenate([np.r_[r['wx'], r['x0'][0]] for k, r in rs])
    ally = np.concatenate([np.r_[r['wy'], r['x0'][1]] for k, r in rs])
    lc = None
    for i, (k, r) in enumerate(rs):
        ax = axs[i // nc, i % nc]
        x0 = r['x0']
        v = (x0[0] - 3.2, x0[0] + 3.2, x0[1] - 3.2, x0[1] + 3.2)
        # keep the window centred between the car and 3 m ahead
        cx, cy = x0[0] + 2.0 * math.cos(x0[2]), x0[1] + 2.0 * math.sin(x0[2])
        v = (cx - 3.0, cx + 3.0, cy - 3.0, cy + 3.0)
        lc = draw_map(ax, sc, r, boxes, v, show_samples=True, legend=(i == 0))
        nb = len(r['dbg']['clusters'])
        ax.set_title(f"#{k}: 차 s = {r['dbg']['s_car']:.1f} m, v {x0[3]:.1f} m/s\n본 셀 {len(r['pts'])}개, 덩어리 {nb}개, "
                     f"통과 쪽 {r['mode'].get('side')}", fontsize=9)
    for j in range(n, nr * nc):
        axs[j // nc, j % nc].axis('off')
    fig.suptitle(f'L{L}: 주행하면서 매 제어 사이클(0.025 s)마다 새로 만드는 waypoint 중 일부 — 시간 순서 (왼→오, 위→아래)', fontsize=12)
    fig.colorbar(lc, ax=axs, fraction=0.015, pad=0.01, label='waypoint 속도 한계 [m/s]')
    path = os.path.join(OUT, f'explain_drive_L{L}.png')
    fig.savefig(path, dpi=85, bbox_inches='tight')
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layout', type=int, default=0)
    ap.add_argument('--snap', type=int, default=60, help='dump index for the step figure')
    ap.add_argument('--seq', nargs='*', type=int, default=[0, 30, 50, 60, 70, 85, 100, 120])
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rows = list(csv.DictReader(open(os.path.join(wp_replay.ROOT, 'others', 'docs', 'ifac_set_A_layouts.csv'))))
    byid = {int(r['layout']): r for r in rows}   # set A layout id (column 'layout') != csv row index
    boxes = [b[:2] for b in ast.literal_eval(byid[a.layout]['obstacles_config'])]
    D = list(np.load(os.path.join(GAL, f'dump_L{a.layout}.npy'), allow_pickle=True))
    sc = Scene()
    r = sc.build(D[a.snap])
    print(fig_steps(sc, r, boxes, a.layout, a.snap))
    for c in r['dbg']['clusters']:
        print({kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in c.items() if kk != 'req'})
    rs = []
    for k in a.seq:
        rr = sc.build(D[k])
        if rr['mode']['name'] == 'avoid':
            rs.append((k, rr))
    print(fig_drive(sc, rs, boxes, a.layout))


if __name__ == '__main__':
    main()
