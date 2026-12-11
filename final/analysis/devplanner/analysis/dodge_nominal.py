#!/usr/bin/env python3
"""User idea (2026-12-03): build the avoid nominal from the obstacle-free nominal.
  1. roll out the obstacle-free nominal (pure pursuit on the nominal line, no lateral shift) from the current state
  2. find where it first comes within the hard clearance of the obstacle (collision point)
  3. X m (along that path) before it, steer towards the chosen gap with a constant steering request delta, held
     until the car reaches the obstacle start / middle / end (along the reference line), then follow the nominal line
     again (same pure pursuit); delta = smallest one (0.02 rad steps) whose whole path keeps the clearance from walls
     and observed obstacle cells
The current nominal (trapezoid shift of the reference line by the gap centre, nominal_pp_line) is drawn for comparison.
Rollouts: planner model (planner._step), control every 0.025 s, integration / clearance check every 0.005 s,
speed law of the nominal (profile of the nominal line).  Scene = the first base-planner cycle in avoid mode with the
obstacle start 2.5 - 4 m ahead after --t-min, in a run of --variant.

    cd sampling_obstacle/analysis
    python dodge_nominal.py --layout 180 --t-min 15
-> out/analysis/dodge_L<layout>_<t>.png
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
XS = (0.5, 1.0, 1.5, 2.0)
COLS = ('#257de0', '#f47230', '#00b894', '#6a4ce2')   # categorical slots 1, 2, 3, 7 (yellow is too faint on white)
INK, INK2 = '#191919', '#666666'


class Done(Exception):
    pass


def capture(variant, L, t_min, s_lo_rng):
    from compare_fallback import VARIANTS
    import planner as P
    import driver as DRV
    import run as R
    rows = {int(r['layout']): r for r in csv.DictReader(open(os.path.join(ROOT, 'others', 'docs', 'ifac_set_A_layouts.csv')))}
    boxes = ast.literal_eval(rows[L]['obstacles_config'])
    with open(os.path.join(SO, 'config.yaml'), encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    upd = dict(VARIANTS[variant])
    cfg['mode'].update(upd.pop('_mode', {}))
    waypoint = upd.pop('_waypoint', 'waypoint_raceline.csv')
    extra = list(upd.pop('_args', []))
    cfg['sampling'].update(upd)
    tmp = os.path.join(tempfile.gettempdir(), f'cfg_dodge_{variant}_L{L}.yaml')
    with open(tmp, 'w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f)
    st = dict(snap=None)
    step0 = DRV.Driver.step

    def step(self, t, x_pl, *args, **kw):              # every control cycle (base planner or warm start)
        out = step0(self, t, x_pl, *args, **kw)
        mode = out[1]['mode']
        pl = self.planner
        if (t >= t_min and isinstance(mode, dict) and mode.get('name') == 'avoid'
                and s_lo_rng[0] <= mode['s_lo'] <= s_lo_rng[1]):
            st['snap'] = dict(t=t, x0=np.array(x_pl, float), mode=dict(mode), s_ego=float(pl.ref.gs[int(pl.i0)]),
                              edt=np.array(pl.edt), eo=tuple(pl.eo), body=np.array(pl.body), p=np.array(pl.p),
                              observed=np.array(self.observed), wall_dist=np.array(self.wall_dist), res=float(self.res),
                              ox=float(self.ox), oy=float(self.oy), nom=pl.nom, ref=pl.ref, dmax=float(pl.dmax),
                              amax=float(pl.amax), clr=float(pl.cfgv[4]), boxes=boxes, status=out[0]['status'])
            raise Done()
        return out
    DRV.Driver.step = step
    obs = ';'.join(f'{o[0]},{o[1]}' for o in boxes)
    sys.argv = ['run.py', '--config', tmp, '--map', 'ifac_2026', '--waypoint', waypoint, '--obstacles', obs, '--seed', '0',
                '--no-plot', '--no-render', '--tag', f'dodge_{variant}_L{L}', '--sim-time', '60'] + extra
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            R.main()
    except Done:
        pass
    if st['snap'] is None:
        raise SystemExit('no matching avoid cycle')
    return st['snap']


def bilinear(edt, ox, oy, res, X, Y):
    fx, fy = (X - ox) / res - 0.5, (Y - oy) / res - 0.5
    i0, j0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
    H, W = edt.shape
    ok = (i0 >= 0) & (j0 >= 0) & (i0 + 1 < W) & (j0 + 1 < H)
    i0c, j0c = np.clip(i0, 0, W - 2), np.clip(j0, 0, H - 2)
    tx, ty = fx - i0, fy - j0
    v = ((1 - tx) * (1 - ty) * edt[j0c, i0c] + tx * (1 - ty) * edt[j0c, i0c + 1]
         + (1 - tx) * ty * edt[j0c + 1, i0c] + tx * ty * edt[j0c + 1, i0c + 1])
    return np.where(ok, v, 0.0)


class Sim:
    def __init__(self, S):
        import planner as P
        from scipy.ndimage import distance_transform_edt
        self.P, self.S = P, S
        self.res, self.ox, self.oy = S['res'], S['ox'], S['oy']
        self.f_all = S['edt']                                       # walls + observed obstacle cells (planner field)
        self.eo = S['eo']
        self.f_obs = distance_transform_edt(~S['observed']) * S['res']    # observed obstacle cells only
        self.f_wall = S['wall_dist']
        nm = S['nom']
        self.na, self.nv, self.nds = nm['arr'], nm['vprof'], float(nm['ref'].grid_ds)
        self.ref = S['ref']
        p = S['p']
        self.lr, self.L = p[1], p[0] + p[1]
        self.k = [np.empty(7) for _ in range(3)]
        s0 = S['s_ego']
        md = S['mode']
        self.s_lo, self.s_hi = s0 + md['s_lo'], s0 + md['s_hi']
        self.zone = np.array(md['zone']) + s0                       # absolute s on the reference line
        self.d_t = float(md['d_target'])
        self.side = 1.0 if 'left' in md['info'][:5] else -1.0

    def s_of(self, X, Y, s_hint):
        r = self.ref
        n = len(r.gs)
        i0 = int(round(float(r.wrap(s_hint)) / r.grid_ds)) % n
        win = (i0 + np.arange(-40, 120)) % n
        j = win[np.argmin((r.gx[win] - X) ** 2 + (r.gy[win] - Y) ** 2)]
        s = r.gs[j] + (X - r.gx[j]) * math.cos(r.gyaw[j]) + (Y - r.gy[j]) * math.sin(r.gyaw[j])
        return s_hint + float(r.ds_wrap(s, s_hint)), j

    def pp(self, x, i_n, shift=False, s_now=None):
        """pure pursuit of nominal_pp_line (shift=True: blended towards the shifted reference line in the zone)."""
        na = self.na
        Mn = na.shape[1]
        cand = (i_n + np.arange(-10, 60)) % Mn
        i_n = int(cand[np.argmin((na[0, cand] - x[0]) ** 2 + (na[1, cand] - x[1]) ** 2)])
        v = x[3]
        Ld = max(1.0, 0.3 * v)
        jn = (i_n + int(round(Ld / self.nds))) % Mn
        tx, ty = na[0, jn], na[1, jn]
        if shift:
            from planner import _d_ref
            r = self.ref
            w = _d_ref(s_now + Ld, *self.zone, 1.0)
            _, ic = self.s_of(x[0], x[1], s_now)
            j = (ic + int(round(Ld / r.grid_ds))) % len(r.gs)
            tx = (1 - w) * tx + w * (r.gx[j] - self.d_t * math.sin(r.gyaw[j]))
            ty = (1 - w) * ty + w * (r.gy[j] + self.d_t * math.cos(r.gyaw[j]))
        rx, ry = x[0] - self.lr * math.cos(x[2]), x[1] - self.lr * math.sin(x[2])
        al = math.atan2(ty - ry, tx - rx) - x[2]
        al = (al + math.pi) % (2 * math.pi) - math.pi
        dl = float(np.clip(math.atan2(2 * self.L * math.sin(al), Ld), -self.S['dmax'], self.S['dmax']))
        v_t = self.nv[(i_n + int(v * 0.25 / self.nds)) % Mn]
        a = float(np.clip((v_t - v) / 0.25, -self.S['amax'], self.S['amax']))
        return dl, a, i_n

    def roll(self, x0, T, policy, s_stop):
        """policy(k, x, s, i_n) -> (dreq, areq, i_n); every 0.025 s; stop at T or s >= s_stop.
        returns traj (n, 7), s along the reference line, clearance (all / obstacle-only / wall-only) per check."""
        P = self.P
        x = np.array(x0, float)
        xm = np.empty(7)
        s = self.S['s_ego']
        i_n = int(self.S['nom']['i'])
        tr, ss, ca, co, cw = [x.copy()], [s], [], [], []
        body = self.S['body']
        nk = int(round(T / 0.025))
        for k in range(nk):
            dreq, areq, i_n = policy(k, x, s, i_n)
            for _ in range(5):
                P._step(x, dreq, areq, self.S['p'], 0.005, self.k[0], self.k[1], xm)
                c, sn = math.cos(x[2]), math.sin(x[2])
                bx = x[0] + body[:, 0] * c - body[:, 1] * sn
                by = x[1] + body[:, 0] * sn + body[:, 1] * c
                ca.append(bilinear(self.f_all, self.eo[0], self.eo[1], self.eo[2], bx, by).min() - 0.5 * self.res)
                co.append(bilinear(self.f_obs, self.ox, self.oy, self.res, bx, by).min() - 0.5 * self.res)
                cw.append(bilinear(self.f_wall, self.ox, self.oy, self.res, bx, by).min() - 0.5 * self.res)
            s, _ = self.s_of(x[0], x[1], s)
            tr.append(x.copy())
            ss.append(s)
            if s >= s_stop:
                break
        return np.array(tr), np.array(ss), np.array(ca), np.array(co), np.array(cw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', default='pw5s_ns_x08')
    ap.add_argument('--layout', type=int, required=True)
    ap.add_argument('--t-min', type=float, default=0.0)
    ap.add_argument('--s-lo', type=float, nargs=2, default=(2.5, 4.0), help='obstacle start ahead range for the scene [m]')
    a = ap.parse_args()
    S = capture(a.variant, a.layout, a.t_min, a.s_lo)
    sim = Sim(S)
    clr = S['clr']
    s_end = sim.s_hi + 2.0
    T = 4.0

    def nominal(k, x, s, i_n):
        dl, ac, i_n = sim.pp(x, i_n)
        return dl, ac, i_n
    base = sim.roll(S['x0'], T, nominal, s_end)
    trb, ssb, cab, cob, cwb = base
    hit = np.nonzero(cob < clr)[0]
    cur = sim.roll(S['x0'], T, lambda k, x, s, i_n: sim.pp(x, i_n, shift=True, s_now=s), s_end)
    import re
    m_ = re.match(r'(left|right) gap ([\d.]+) m \(other ([\d.]+)', S['mode']['info'])
    side_name, gap_side, gap_other = m_.group(1), float(m_.group(2)), float(m_.group(3))
    sides = [(side_name, sim.side, gap_side)]
    if gap_other >= 0.51:                                        # the other gap also fits (pass_clearance 0.10)
        sides.append(('right' if side_name == 'left' else 'left', -sim.side, gap_other))
    res = {}                                                     # (side, X) -> chosen (feasible) or least violating
    if len(hit):
        kc = hit[0] // 5 + 1                                     # control step of the collision point
        seg = np.r_[0.0, np.cumsum(np.hypot(np.diff(trb[:, 0]), np.diff(trb[:, 1])))]
        for sname, sgn, gap in sides:
            for X in XS:
                ks = int(np.searchsorted(seg, seg[kc] - X))
                ks = max(0, min(ks, kc))
                best, worst_ok = None, None
                for hold_name, s_hold in (('장애물 시작', sim.s_lo), ('장애물 중간', 0.5 * (sim.s_lo + sim.s_hi)),
                                          ('장애물 끝', sim.s_hi)):
                    for dmag in np.arange(0.02, S['dmax'] + 1e-9, 0.02):
                        dl = sgn * dmag
                        st = dict(done=False)

                        def pol(k, x, s, i_n, dl=dl, s_hold=s_hold, st=st):
                            if k < ks or st['done']:
                                return sim.pp(x, i_n)
                            if s >= s_hold:
                                st['done'] = True
                                return sim.pp(x, i_n)
                            _, ac, i_n = sim.pp(x, i_n)
                            return dl, ac, i_n
                        r = sim.roll(S['x0'], T, pol, s_end)
                        ok = r[2].min() >= clr and r[1][-1] >= s_end - 0.05
                        if ok:
                            if best is None or dmag < best['dmag'] - 1e-9:
                                best = dict(dmag=dmag, hold=hold_name, r=r, ks=ks, ok=True)
                            break
                        if worst_ok is None or r[2].min() > worst_ok['r'][2].min():
                            worst_ok = dict(dmag=dmag, hold=hold_name, r=r, ks=ks, ok=False)
                res[(sname, X)] = best if best is not None else worst_ok
    # ---------------- report + plot ----------------
    t = S['t']
    v0 = S['x0'][3]
    print(f"L{a.layout} t {t:.3f} s, v {v0:.2f} m/s, {S['mode']['info'][:70]}")
    print(f"   base nominal: obstacle hit {'at t+%.2f s' % (hit[0] * 0.005) if len(hit) else 'none'}, "
          f"min clearance all {cab.min():+.3f} / obstacle {cob.min():+.3f} / walls {cwb.min():+.3f} (need {clr:.2f})")
    print(f"   current nominal (trapezoid shift): min clearance all {cur[2].min():+.3f}, obstacle {cur[3].min():+.3f}, "
          f"walls {cur[4].min():+.3f}")
    def first_viol(r):
        ca, co, cw = r[2], r[3], r[4]
        bad = np.nonzero(ca < clr)[0]
        if not len(bad):
            return None
        k = bad[0]
        what = '장애물' if co[k] < cw[k] else '벽'
        return k // 5 + 1, what, float(ca.min() - clr)
    for (sname, X), b in res.items():
        if b is None:
            continue
        fv = first_viol(b['r'])
        print(f"   {sname:5s} X {X:.1f} m: {'OK ' if b['ok'] else 'NO '} delta {math.degrees(b['dmag']):4.1f} deg held to "
              f"{b['hold']}, min clearance margin {b['r'][2].min() - clr:+.3f}"
              + ('' if fv is None else f", first violation ({fv[1]}) at t+{fv[0] * 0.025:.2f} s"))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    from scipy.spatial import ConvexHull
    from reference_line import ReferenceLine
    plt.rcParams['font.family'] = 'Malgun Gothic'
    plt.rcParams['axes.unicode_minus'] = False
    hull = S['body'][ConvexHull(S['body']).vertices]

    def body_xy(x):
        c, s = math.cos(x[2]), math.sin(x[2])
        return np.column_stack([x[0] + hull[:, 0] * c - hull[:, 1] * s, x[1] + hull[:, 0] * s + hull[:, 1] * c])
    edt = S['edt']
    ox, oy, er = S['eo']
    H, W = edt.shape
    oref = ReferenceLine(os.path.join(ROOT, 'map', 'ifac_2026', 'waypoint_raceline.csv'))
    obs_cells = np.argwhere(S['observed'])
    xs_, ys_ = ox + (np.arange(W) + 0.5) * er, oy + (np.arange(H) + 0.5) * er
    pts = np.vstack([trb[:, :2], cur[0][:, :2]] + [b['r'][0][:, :2] for b in res.values() if b is not None])
    lo, hi = pts.min(axis=0) - 0.8, pts.max(axis=0) + 0.8
    cx, cy, rr = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, max(hi - lo) / 2
    fig, axs = plt.subplots(1, len(sides), figsize=(9.5 * len(sides), 10.5), facecolor='white', squeeze=False)
    for ax, (sname, sgn, gap) in zip(axs[0], sides):
        ax.imshow(edt <= 1e-9, origin='lower', extent=(ox, ox + W * er, oy, oy + H * er), cmap='Greys', vmin=0, vmax=2.2,
                  interpolation='nearest')
        if len(obs_cells):
            ax.plot(S['ox'] + (obs_cells[:, 1] + 0.5) * S['res'], S['oy'] + (obs_cells[:, 0] + 0.5) * S['res'], 's',
                    color=INK, ms=2.5, label='관측된 장애물 셀')
        ax.contour(xs_, ys_, edt, levels=[clr + 0.5 * er], colors=[INK2], linewidths=0.7, linestyles='dashed')
        for bx in S['boxes']:
            cs = [oref.to_cartesian(bx[0] + i * 0.25, bx[1] + j * 0.25) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            ax.add_patch(Polygon(np.array([[float(c[0]), float(c[1])] for c in cs]), closed=True, fill=False, ec=INK2,
                                 lw=1.0, ls=':'))
        na = sim.na
        ax.plot(na[0], na[1], color=INK2, lw=0.8, alpha=0.6, label='노미널 라인 (×0.8)')
        ax.plot(trb[:, 0], trb[:, 1], color=INK, lw=1.5, ls='--', label='장애물 무시 노미널')
        if len(hit):
            xc = trb[hit[0] // 5 + 1]
            ax.add_patch(Polygon(body_xy(xc), closed=True, fill=False, ec='#dc3c3d', lw=1.5))
            ax.plot(xc[0], xc[1], 'x', color='#dc3c3d', ms=12, mew=2.5, label=f'충돌 지점 (t+{hit[0] * 0.005:.2f} s)')
        if sname == side_name:
            fvc = first_viol(cur)
            ax.plot(cur[0][:, 0], cur[0][:, 1], color=INK2, lw=2.0, ls=':',
                    label='현재 노미널 (사다리꼴): ' + ('제약 만족' if fvc is None else f'{fvc[1]} 위반 {fvc[2]:+.3f} m'))
        for X, c in zip(XS, COLS):
            b = res.get((sname, X))
            if b is None:
                continue
            tr = b['r'][0]
            fv = first_viol(b['r'])
            lab = (f"X = {X:.1f} m: δ {math.degrees(b['dmag']):.1f}°, {b['hold']}까지 → "
                   + ('제약 만족' if b['ok'] else f"가능한 δ 없음 (가장 덜 위반: {fv[1]} {fv[2]:+.3f} m)"))
            ax.plot(tr[:, 0], tr[:, 1], color=c, lw=2.2 if b['ok'] else 1.4, ls='-' if b['ok'] else (0, (4, 2)), label=lab)
            ax.plot(tr[b['ks'], 0], tr[b['ks'], 1], 'o', color=c, ms=7, mec=INK, mew=0.8)
            if fv is not None:
                ax.plot(tr[fv[0], 0], tr[fv[0], 1], 'x', color=c, ms=9, mew=2)
        ax.add_patch(Polygon(body_xy(S['x0']), closed=True, fc='#257de0', ec=INK, alpha=0.3))
        ax.set_xlim(cx - rr, cx + rr)
        ax.set_ylim(cy - rr, cy + rr)
        ax.set_aspect('equal')
        ax.tick_params(colors=INK2, labelsize=8)
        ax.set_title(f"{'모드가 고른' if sname == side_name else '반대쪽'} 틈: {sname} ({gap:.2f} m)\n"
                     f"동그라미 = 조향 시작 (충돌 지점에서 X m 앞), 색 x = 첫 위반 지점", fontsize=11, color=INK, loc='left')
        ax.legend(loc='upper left', fontsize=8.5, frameon=True, framealpha=0.9, bbox_to_anchor=(0.0, -0.04), ncol=1)
    fig.suptitle(f"L{a.layout}  t = {t:.2f} s, v = {v0:.2f} m/s — 장애물 무시 노미널의 충돌 지점 X m 앞에서 틈 쪽 일정 조향 δ "
                 f"(가장 작은 값) → 장애물 시작/중간/끝까지 유지 → 노미널 라인 추종\n회색 점선 = 차체가 넘으면 안 되는 선 "
                 f"(벽/관측 장애물 + {clr:.2f} m), 점선 상자 = 실제 장애물", fontsize=11.5, color=INK, x=0.01, ha='left')
    fig.subplots_adjust(left=0.04, right=0.99, top=0.88, bottom=0.25, wspace=0.08)
    out = os.path.join(SO, 'out', 'analysis', f'dodge_L{a.layout}_{t:.2f}.png')
    fig.savefig(out, dpi=100)
    print('   saved', out)


if __name__ == '__main__':
    main()
