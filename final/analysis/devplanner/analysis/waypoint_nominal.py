#!/usr/bin/env python3
"""User idea (2026-12-03): avoidance waypoints from the known map + the estimated obstacle position.
  - obstacle: observed cells of the nearest cluster in the nominal-line frame (s, d); the unseen back side is assumed
    to extend to at least --box-len behind the first seen face (set A boxes are 0.5 m)
  - required lateral position beside it (only as much as needed): obstacle edge + car half width + clearance + margin
    on the side chosen by the mode, i.e. the shift from the nominal line is the smallest one that clears the box
  - shift profile d(s) on the nominal line: quintic ramp from the car's current offset, finished 0.3 m before the
    obstacle start; ramp length = what lateral acceleration a_lat allows at the current speed
    (max curvature of a quintic ramp = 5.77 dd / L^2), shorter if the obstacle is closer -> speed cap
    v <= sqrt(a_lat L^2 / (5.77 dd)); held to the obstacle end + 0.3 m, quintic ramp back to the nominal line
  - waypoints = nominal line point + d(s) x normal; checked with the car body along the path heading against walls +
    observed cells; speed = min(nominal profile, curvature limit sqrt(a_lat / kappa), ramp cap) with braking a_max
  - tracked with pure pursuit on the waypoints (look-ahead max(0.6, 0.25 v)) on the planner model
The current nominal (trapezoid shift of the reference line, nominal_pp_line) is drawn for comparison.

    cd sampling_obstacle/analysis
    python waypoint_nominal.py --layout 180 --t-min 15
-> out/analysis/wpnom_L<layout>_<t>.png
"""
import argparse
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.dirname(HERE)
ROOT = os.path.dirname(SO)
sys.path.insert(0, SO)
sys.path.insert(0, HERE)
import dodge_nominal as DN  # noqa: E402

INK, INK2 = '#191919', '#666666'
C_WP, C_TRK = '#257de0', '#f47230'


def quintic(u):
    u = np.clip(u, 0.0, 1.0)
    return u ** 3 * (10 - 15 * u + 6 * u ** 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', default='pw5s_ns_x08')
    ap.add_argument('--layout', type=int, required=True)
    ap.add_argument('--t-min', type=float, default=0.0)
    ap.add_argument('--s-lo', type=float, nargs=2, default=(2.5, 4.0))
    ap.add_argument('--a-lat', type=float, default=7.0, help='lateral acceleration limit [m/s^2]')
    ap.add_argument('--margin', type=float, default=0.05, help='extra lateral margin beyond the hard clearance [m]')
    ap.add_argument('--box-len', type=float, default=0.5, help='assumed obstacle length along the line [m]')
    a = ap.parse_args()
    S = DN.capture(a.variant, a.layout, a.t_min, a.s_lo)
    sim = DN.Sim(S)
    clr, x0 = S['clr'], S['x0']
    halfw = float(np.abs(S['body'][:, 1]).max())
    halfl = float(np.abs(S['body'][:, 0]).max())
    na, nds = sim.na, sim.nds
    gx, gy, gyaw, gs = na
    Mn = na.shape[1]
    Ln = float(S['nom']['ref'].length)

    def nproj(X, Y, i_hint, back=20, ahead=300):
        cand = (i_hint + np.arange(-back, ahead)) % Mn
        j = int(cand[np.argmin((gx[cand] - X) ** 2 + (gy[cand] - Y) ** 2)])
        c, s_ = math.cos(gyaw[j]), math.sin(gyaw[j])
        ex, ey = X - gx[j], Y - gy[j]
        return j, ex * c + ey * s_, -ex * s_ + ey * c          # index, along offset, lateral d
    i_car, ds_car, d_car = nproj(x0[0], x0[1], int(S['nom']['i']))
    s_car = i_car * nds + ds_car                                  # unwrapped s on the nominal line from i_car
    # obstacle cells of the nearest cluster ahead, in the nominal frame
    cells = np.argwhere(S['observed'])
    cx = S['ox'] + (cells[:, 1] + 0.5) * S['res']
    cy = S['oy'] + (cells[:, 0] + 0.5) * S['res']
    # = the cluster the mode decided on: cells within its s range on the reference (cost) line
    s_lo_abs, s_hi_abs = S['s_ego'] + S['mode']['s_lo'], S['s_ego'] + S['mode']['s_hi']
    so, do = [], []
    for X, Y in zip(cx, cy):
        if (X - x0[0]) ** 2 + (Y - x0[1]) ** 2 > 100:
            continue
        s_c, _ = sim.s_of(X, Y, s_lo_abs)
        if not (s_lo_abs - 0.15 <= s_c <= s_hi_abs + 0.15):
            continue
        j, al, d = nproj(X, Y, i_car, back=0, ahead=int(10 / nds))
        so.append(((j - i_car) % Mn) * nds + al - ds_car)
        do.append(d)
    so, do = np.array(so), np.array(do)
    cl = np.ones(len(so), bool)
    o_s0, o_s1 = so[cl].min(), max(so[cl].max(), so[cl].min() + a.box_len)
    o_d0, o_d1 = do[cl].min(), do[cl].max()
    need = halfw + clr + a.margin
    v0 = max(float(x0[3]), 0.5)
    body = S['body']
    L = sim.L
    mode_side = 1.0 if S['mode']['info'].startswith('left') else -1.0

    def build(side):
        d_side = (o_d1 + need) if side > 0 else (o_d0 - need)    # lateral position beside the obstacle
        d_hold = max(d_side, 0.0) if side > 0 else min(d_side, 0.0)   # only as much as needed
        dd_in = abs(d_hold - d_car)
        s_in_end = o_s0 - halfl - 0.01                             # full offset when the front reaches the obstacle
        L_des = math.sqrt(5.77 * max(dd_in, 1e-3) * v0 ** 2 / a.a_lat) if dd_in > 1e-3 else 0.0
        s_in_start = max(0.2, s_in_end - L_des)
        L_in = max(s_in_end - s_in_start, 0.05)
        v_cap = math.sqrt(a.a_lat * L_in ** 2 / (5.77 * dd_in)) if dd_in > 1e-3 else 99.0
        s_out_start = o_s1 + halfl + 0.01                          # rear passed the obstacle end
        L_out = max(math.sqrt(5.77 * max(abs(d_hold), 1e-3) * v0 ** 2 / a.a_lat), 0.5)
        s_out_end = s_out_start + L_out
        s_w = np.arange(0.0, s_out_end + 2.0, 0.05)                # relative to the car, along the nominal line
        d_w = np.where(s_w < s_in_start, d_car,
                       np.where(s_w < s_in_end, d_car + (d_hold - d_car) * quintic((s_w - s_in_start) / L_in),
                                np.where(s_w < s_out_start, d_hold,
                                         d_hold * (1 - quintic((s_w - s_out_start) / L_out)))))
        s_abs = s_car + s_w
        idx = np.floor(s_abs / nds).astype(int) % Mn
        fr = (s_abs / nds) - np.floor(s_abs / nds)
        i2 = (idx + 1) % Mn
        px = gx[idx] + fr * (gx[i2] - gx[idx])
        py = gy[idx] + fr * (gy[i2] - gy[idx])
        yaw = np.unwrap(gyaw[idx])
        wx, wy = px - d_w * np.sin(yaw), py + d_w * np.cos(yaw)
        hd = np.unwrap(np.arctan2(np.gradient(wy), np.gradient(wx)))
        ds_ = np.hypot(np.gradient(wx), np.gradient(wy))
        kap = np.abs(np.gradient(hd)) / np.maximum(ds_, 1e-6)
        wclr, wobs = [], []                                       # car body exactly on the path
        for X, Y, h in zip(wx, wy, hd):
            c, s_ = math.cos(h), math.sin(h)
            bx = X + body[:, 0] * c - body[:, 1] * s_
            by = Y + body[:, 0] * s_ + body[:, 1] * c
            wclr.append(DN.bilinear(sim.f_all, sim.eo[0], sim.eo[1], sim.eo[2], bx, by).min() - 0.5 * sim.res)
            wobs.append(DN.bilinear(sim.f_obs, sim.ox, sim.oy, sim.res, bx, by).min() - 0.5 * sim.res)
        wclr, wobs = np.array(wclr), np.array(wobs)
        vlim = np.minimum(sim.nv[idx], np.sqrt(a.a_lat / np.maximum(kap, 1e-3)))
        vlim = np.where((s_w >= s_in_start - 0.5) & (s_w <= s_out_end), np.minimum(vlim, v_cap), vlim)
        for k in range(len(vlim) - 2, -1, -1):
            vlim[k] = min(vlim[k], math.sqrt(vlim[k + 1] ** 2 + 2 * S['amax'] * 0.05))
        st = dict(j=0)

        def pol(k, x, s, i_n):
            j0 = st['j']
            cand = np.arange(j0, min(j0 + 80, len(wx)))
            j = int(cand[np.argmin((wx[cand] - x[0]) ** 2 + (wy[cand] - x[1]) ** 2)])
            st['j'] = j
            Ld = max(0.6, 0.25 * x[3])
            jt = min(j + int(round(Ld / 0.05)), len(wx) - 1)
            rx, ry = x[0] - sim.lr * math.cos(x[2]), x[1] - sim.lr * math.sin(x[2])
            al = math.atan2(wy[jt] - ry, wx[jt] - rx) - x[2]
            al = (al + math.pi) % (2 * math.pi) - math.pi
            dl = float(np.clip(math.atan2(2 * L * math.sin(al), Ld), -S['dmax'], S['dmax']))
            jv = min(j + int(round(max(x[3], 0.5) * 0.25 / 0.05)), len(wx) - 1)
            acc = float(np.clip((vlim[jv] - x[3]) / 0.25, -S['amax'], S['amax']))
            return dl, acc, i_n
        trk = sim.roll(x0, 4.0, pol, S['s_ego'] + s_out_end + 1.0)
        return dict(side=side, d_hold=d_hold, d_side=d_side, dd_in=dd_in, L_des=L_des, L_in=L_in, v_cap=v_cap,
                    s_in_start=s_in_start, s_in_end=s_in_end, s_out_start=s_out_start, s_out_end=s_out_end, s_w=s_w,
                    d_w=d_w, wx=wx, wy=wy, px=px, py=py, yaw=yaw, wclr=wclr, wobs=wobs, trk=trk)
    R = [build(mode_side), build(-mode_side)]
    s_stop = S['s_ego'] + max(r['s_out_end'] for r in R) + 1.0
    cur = sim.roll(x0, 4.0, lambda k, x, s, i_n: sim.pp(x, i_n, shift=True, s_now=s), s_stop)
    t = S['t']
    nm_ = lambda sd: '왼쪽' if sd > 0 else '오른쪽'   # noqa: E731
    print(f"L{a.layout} t {t:.3f} s, v {x0[3]:.2f}, {S['mode']['info'][:60]}")
    print(f"   obstacle (nominal frame, rel. to car): s {o_s0:.2f}..{o_s1:.2f} m, d {o_d0:+.2f}..{o_d1:+.2f}; car d {d_car:+.2f}; "
          f"current nominal margin {cur[2].min() - clr:+.3f}")
    for r in R:
        trk = r['trk']
        print(f"   {'left ' if r['side'] > 0 else 'right'}{' (mode)' if r['side'] == mode_side else '       '}: hold d "
              f"{r['d_hold']:+.2f}, ramp {r['s_in_start']:.2f}->{r['s_in_end']:.2f} (L {r['L_in']:.2f}, wanted "
              f"{r['L_des']:.2f}), cap {min(r['v_cap'], 99):.2f} m/s | waypoints margin {r['wclr'].min() - clr:+.3f} "
              f"(obstacle {r['wobs'].min() - clr:+.3f}) | tracked margin {trk[2].min() - clr:+.3f} (obstacle "
              f"{trk[3].min() - clr:+.3f}, walls {trk[4].min() - clr:+.3f}), max v {trk[0][:, 3].max():.2f}")
    # ---------------- plot ----------------
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    from scipy.spatial import ConvexHull
    plt.rcParams['font.family'] = 'Malgun Gothic'
    plt.rcParams['axes.unicode_minus'] = False
    hull = body[ConvexHull(body).vertices]
    COL = {1.0: '#257de0', -1.0: '#f47230'}                      # left = blue, right = orange

    def body_xy(x):
        c, s_ = math.cos(x[2]), math.sin(x[2])
        return np.column_stack([x[0] + hull[:, 0] * c - hull[:, 1] * s_, x[1] + hull[:, 0] * s_ + hull[:, 1] * c])
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(19, 9.8), facecolor='white', gridspec_kw=dict(width_ratios=[1.05, 1]))
    edt = S['edt']
    ox, oy, er = S['eo']
    H, W = edt.shape
    ax.imshow(edt <= 1e-9, origin='lower', extent=(ox, ox + W * er, oy, oy + H * er), cmap='Greys', vmin=0, vmax=2.2,
              interpolation='nearest')
    ax.contour(ox + (np.arange(W) + 0.5) * er, oy + (np.arange(H) + 0.5) * er, edt, levels=[clr + 0.5 * er],
               colors=['#666666'], linewidths=0.7, linestyles='dashed')
    ax.plot(cx, cy, 's', color=INK, ms=2.5, label='관측된 장애물 셀')
    bs = np.r_[np.linspace(o_s0, o_s1, 12), np.linspace(o_s1, o_s0, 12), o_s0]
    bd = np.r_[np.full(12, o_d0), np.full(12, o_d1), o_d0]
    ii = np.floor((s_car + bs) / nds).astype(int) % Mn
    ax.plot(gx[ii] - bd * np.sin(gyaw[ii]), gy[ii] + bd * np.cos(gyaw[ii]), color='#dc3c3d', lw=1.3, ls='--',
            label=f'추정 장애물 (뒷면 {a.box_len:.1f} m 가정)')
    ax.plot(gx, gy, color=INK2, lw=0.8, alpha=0.7, label='노미널 라인 (×0.8)')
    ax.plot(cur[0][:, 0], cur[0][:, 1], color=INK2, lw=2.0, ls=':',
            label=f'현재 노미널 (사다리꼴, {nm_(mode_side)}), 간격 여유 {cur[2].min() - clr:+.3f} m')
    for r in R:
        c = COL[r['side']]
        tag = nm_(r['side']) + (' (모드 선택)' if r['side'] == mode_side else '')
        ax.plot(r['wx'], r['wy'], color=c, lw=2.4, label=f"{tag} waypoint: 차체 간격 여유 {r['wclr'].min() - clr:+.3f} m")
        ax.plot(r['trk'][0][:, 0], r['trk'][0][:, 1], color=c, lw=1.3, ls=(0, (4, 2)),
                label=f"{tag} 추종 결과: 간격 여유 {r['trk'][2].min() - clr:+.3f} m")
        for sx in (r['s_in_start'], r['s_in_end'], r['s_out_start'], r['s_out_end']):
            k = int(np.argmin(np.abs(r['s_w'] - sx)))
            ax.plot(r['wx'][k], r['wy'][k], 'o', color=c, ms=6, mec=INK, mew=0.8)
        bad = np.nonzero(r['wclr'] < clr - 1e-9)[0]
        if len(bad):
            ax.plot(r['wx'][bad[0]], r['wy'][bad[0]], 'x', color=c, ms=11, mew=2.5)
    ax.add_patch(Polygon(body_xy(x0), closed=True, fc='#257de0', ec=INK, alpha=0.3))
    pts = np.vstack([np.c_[r['wx'], r['wy']] for r in R] + [cur[0][:, :2]])
    lo, hi = pts.min(axis=0) - 0.7, pts.max(axis=0) + 0.7
    mx, my, rr = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, max(hi - lo) / 2
    ax.set_xlim(mx - rr, mx + rr)
    ax.set_ylim(my - rr, my + rr)
    ax.set_aspect('equal')
    ax.tick_params(colors=INK2, labelsize=8)
    ax.legend(loc='upper left', fontsize=8.5, framealpha=0.9, bbox_to_anchor=(0, -0.04))
    ax.set_title('지도: 점 = 이동 시작 / 이동 완료 / 복귀 시작 / 복귀 완료, x = waypoint 첫 위반 지점\n'
                 '회색 점선 = 차체가 넘으면 안 되는 선 (벽/관측 장애물 + 0.05 m)', fontsize=11, color=INK, loc='left')
    # d(s) corridor along the nominal line
    r0 = max(R, key=lambda r: len(r['s_w']))
    sgrid, px, py, yaw = r0['s_w'], r0['px'], r0['py'], r0['yaw']
    dl_wall, dr_wall = [], []
    dd = np.linspace(-2.0, 2.0, 401)
    for k in range(len(sgrid)):
        X = px[k] - dd * math.sin(yaw[k])
        Y = py[k] + dd * math.cos(yaw[k])
        occ = DN.bilinear(sim.f_wall, sim.ox, sim.oy, sim.res, X, Y) <= 0.5 * sim.res
        lpos, rpos = dd[(dd > 0) & occ], dd[(dd < 0) & occ]
        dl_wall.append(lpos.min() if len(lpos) else np.nan)
        dr_wall.append(rpos.max() if len(rpos) else np.nan)
    dl_wall, dr_wall = np.array(dl_wall), np.array(dr_wall)
    ax2.fill_between(sgrid, dl_wall, 2.0, color='#c8c8c8', label='벽')
    ax2.fill_between(sgrid, -2.0, dr_wall, color='#c8c8c8')
    ax2.plot(sgrid, dl_wall - halfw - clr, color=INK2, lw=0.8, ls='--', label='차 중심 한계 (벽 − 반폭 − 0.05 m, 차 방향 무시)')
    ax2.plot(sgrid, dr_wall + halfw + clr, color=INK2, lw=0.8, ls='--')
    ax2.add_patch(plt.Rectangle((o_s0, o_d0), o_s1 - o_s0, o_d1 - o_d0, fc='#dc3c3d', alpha=0.25, ec='#dc3c3d', ls='--',
                                label='추정 장애물'))
    ax2.axhline(0, color=INK2, lw=0.8, alpha=0.7)
    for r in R:
        c = COL[r['side']]
        ax2.plot(r['s_w'], r['d_w'], color=c, lw=2.4, label=f"{nm_(r['side'])} waypoint d(s)")
        tr_s, tr_d, jh = [], [], i_car
        for X, Y in r['trk'][0][:, :2]:
            j, al, d = nproj(X, Y, jh, back=5, ahead=60)
            jh = j
            tr_s.append(((j - i_car) % Mn) * nds + al - ds_car)
            tr_d.append(d)
        ax2.plot(tr_s, tr_d, color=c, lw=1.3, ls=(0, (4, 2)))
        ax2.annotate('', xy=(r['s_in_end'], r['d_hold']), xytext=(r['s_in_end'], d_car),
                     arrowprops=dict(arrowstyle='<->', color=c, lw=1))
        ax2.text(r['s_in_end'] - 0.05, (r['d_hold'] + d_car) / 2, f"Δd {r['d_hold'] - d_car:+.2f}", fontsize=9, color=c,
                 ha='right')
        yb = d_car + 0.1 * r['side']
        ax2.annotate('', xy=(r['s_in_end'], yb), xytext=(r['s_in_start'], yb), arrowprops=dict(arrowstyle='<->', color=c, lw=1))
        ax2.text((r['s_in_start'] + r['s_in_end']) / 2, yb + 0.05 * r['side'], f"Δs {r['L_in']:.2f}", fontsize=9,
                 color=c, ha='center', va='bottom' if r['side'] > 0 else 'top')
    ax2.set_xlim(0, sgrid[-1])
    ax2.set_ylim(-1.6, 1.6)
    ax2.set_xlabel('노미널 라인 따라 차로부터 거리 s [m]', color=INK2)
    ax2.set_ylabel('노미널 라인에서 횡방향 d [m] (왼쪽 +)', color=INK2)
    ax2.tick_params(colors=INK2, labelsize=8)
    ax2.legend(loc='lower left', fontsize=8.5, framealpha=0.9)
    ax2.set_title(f"노미널 라인 좌표 (실선 = waypoint, 점선 = 추종 결과): 필요한 만큼만 비키기 = 장애물 모서리 + 반폭 "
                  f"{halfw:.3f} + 0.05 + 여유 {a.margin:.2f} m\n이동 길이 = 횡가속 {a.a_lat:.0f} m/s² 기준 필요 길이, "
                  f"모자라면 속도 상한", fontsize=11, color=INK, loc='left')
    fig.suptitle(f"L{a.layout}  t = {t:.2f} s, v = {x0[3]:.2f} m/s, 모드: {S['mode']['info'].split(' (')[0]} — "
                 f"지도 + 추정 장애물 위치로 만든 회피 waypoint (왼쪽/오른쪽 모두)", fontsize=12, color=INK, x=0.01, ha='left')
    fig.subplots_adjust(left=0.04, right=0.99, top=0.88, bottom=0.22, wspace=0.12)
    out = os.path.join(SO, 'out', 'analysis', f'wpnom_L{a.layout}_{t:.2f}.png')
    fig.savefig(out, dpi=100)
    print('   saved', out)


if __name__ == '__main__':
    main()
