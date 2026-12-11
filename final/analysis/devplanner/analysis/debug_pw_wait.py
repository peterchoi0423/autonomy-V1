#!/usr/bin/env python3
"""Why does the warm start keep a 'stand now, go later' plan?  Runs run.py with pw5sv05_x08 settings (pass-warm +
view + pass 0.5 m) and, for each warm-start cycle in t0..t1, prints the mean (shifted last plan) and applied
acceleration per 0.25 s block, and splits the warm samples by their block-1 acceleration (go now = above the mean
+ 0.5 sigma, wait = below - 0.5 sigma): share feasible, why the others die (wall/obstacle vs speed bound), whether the
feasible ones still pass the obstacle, and their cost.

    cd sampling_obstacle/analysis
    python debug_pw_wait.py --layout 1 --t0 5.0 --t1 5.6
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layout', type=int, required=True)
    ap.add_argument('--t0', type=float, required=True)
    ap.add_argument('--t1', type=float, required=True)
    ap.add_argument('--extra', default='')
    a = ap.parse_args()
    import numpy as np
    import passwarm as PW
    import run as R
    rows = {int(r['layout']): r for r in csv.DictReader(open(os.path.join(ROOT, 'others', 'docs', 'ifac_set_A_layouts.csv')))}
    boxes = ast.literal_eval(rows[a.layout]['obstacles_config'])
    st = dict(t=-0.025, Us=None)
    rb0 = PW._rb0

    def rb(x0, Us, *rest):
        st['Us'] = np.array(Us, copy=True)
        return rb0(x0, Us, *rest)
    PW._rb0 = rb
    active0 = PW._active

    def active(self, x0, u_prev, i0, t0):
        U_old = self.pw['U'].copy()
        out = active0(self, x0, u_prev, i0, t0)
        t = st['t']
        if a.t0 <= t <= a.t1 and st['Us'] is not None:
            N, nblk, tol = self.N, self.nblk, self.feas_tol
            mean = np.vstack([U_old[1:], [[U_old[-1, 0], 0.0]]])
            blk = lambda U: U[..., :, 1].reshape(U.shape[:-2] + (N // nblk, nblk)).mean(axis=-1)   # noqa: E731
            Us = st['Us']
            feas = PW._feas(self)
            wv = (self.sG[:, :N] < -tol).any(axis=1)
            vv = (self.sG[:, N:] < -tol).any(axis=1)
            s_ego = float(self.ref.gs[int(i0)])
            rel_pass = float(self.ref.ds_wrap(self.pw['s_pass'], s_ego)) if getattr(self, 'pw', None) else np.nan
            end = PW._rel_s(self, self.sT[:, -1, :2], s_ego)
            a1 = blk(Us)[:, 0]
            m1 = blk(mean[None])[0, 0]
            sa = float(self.sigma[1]) * PW.WARM_NOISE
            print(f"t {t:5.3f} v {x0[3]:5.2f} | mean accel/block {np.round(blk(mean[None])[0], 2)} -> applied "
                  f"{'LOST' if out is None else np.round(blk(out['u'][None])[0], 2)} ({'-' if out is None else out['status']}); "
                  f"feasible {int(feas.sum())}/{len(feas)}, pass point +{rel_pass:.2f} m", flush=True)
            for name, sel in (('go now', a1 > m1 + 0.5 * sa), ('middle', np.abs(a1 - m1) <= 0.5 * sa), ('wait', a1 < m1 - 0.5 * sa)):
                n = int(sel.sum())
                if n == 0:
                    continue
                f = sel & feas
                ps = f & (end > rel_pass)
                dead = np.nonzero(sel & wv)[0]
                if len(dead):                             # where / when do the dead ones first touch the 0.05 m limit
                    kk = np.argmax(self.sG[dead, :N] < -tol, axis=1)
                    sv = PW._rel_s(self, self.sT[dead, kk, :2], s_ego)
                    vv_ = self.sT[dead, kk, 3]
                    deadinfo = (f"; dead: first violation at t+{np.median(kk) * self.dt:.2f} s (median), "
                                f"s +{np.median(sv):.2f} m, v {np.median(vv_):.2f} m/s")
                else:
                    deadinfo = ''
                fv = self.sT[f][:, -1, 3] if f.any() else np.array([np.nan])
                Jf = self.sJ[f]
                print(f"    {name:6s} n {n:3d} (block-1 accel {a1[sel].mean():+5.2f}): feasible {f.sum() / n:4.0%}, "
                      f"dead by wall/obst {(sel & wv).sum() / n:4.0%}, by speed bound {(sel & vv & ~wv).sum() / n:4.0%}; "
                      f"feasible + passing {int(ps.sum())}; cost of feasible min {Jf.min() if len(Jf) else np.nan:8.2f} "
                      f"mean {Jf.mean() if len(Jf) else np.nan:8.2f}; plan end +{end[sel].mean():.2f} m, feasible end v "
                      f"{np.nanmedian(fv):.2f}" + deadinfo, flush=True)
            g0 = self.sG[0]                               # sample 0 = the shifted last plan itself (eps[0] = 0)
            k0 = int(np.argmax(g0[:N] < -tol)) if (g0[:N] < -tol).any() else -1
            print(f"    shifted last plan (sample 0): {'FEASIBLE' if feas[0] else 'violates'}"
                  + (f" (first wall/obstacle violation at t+{k0 * self.dt:.3f} s, {-g0[k0]:.4f} m)" if k0 >= 0 else '')
                  + (' speed bound' if (g0[N:] < -tol).any() else '')
                  + f"; clearance margin over 0.05 at steps 36-38: {np.round(g0[N - 4:N - 1], 4)}, end v "
                    f"{self.sT[0, -1, 3]:.2f} m/s"
                  + f"; passes {bool(end[0] > rel_pass)}; cost {self.sJ[0]:.2f} vs best feasible "
                  f"{self.sJ[feas].min() if feas.any() else np.nan:.2f}", flush=True)
            if k0 >= 0:                                   # where is that last state on the distance field?
                ox_, oy_, er_ = self.eo
                tr0 = self.sT[0]
                for kk in (k0, k0 + 1):
                    X, Y = tr0[kk, 0], tr0[kk, 1]
                    fi, fj = (X - ox_) / er_ - 0.5, (Y - oy_) / er_ - 0.5
                    H, W = self.edt.shape
                    inb = 0 <= fi < W - 1 and 0 <= fj < H - 1
                    val = self.edt[int(fj), int(fi)] if inb else np.nan
                    print(f"      traj[{kk}] x {X:.3f} y {Y:.3f} psi {tr0[kk, 2]:+.3f} v {tr0[kk, 3]:.2f} -> field cell "
                          f"({fi:.1f}, {fj:.1f}) of {W}x{H}, inside {inb}, field value {val:.3f}", flush=True)
            print(f"    applied first step: accel {out['u'][0, 1] if out is not None else np.nan:+.2f}, steer "
                  f"{np.degrees(out['u'][0, 0]) if out is not None else np.nan:+.1f} deg; car steering {np.degrees(x0[6]):+.1f} deg, "
                  f"heading err vs line {np.degrees(float(x0[2]) - float(self.ref.gyaw[int(i0)])):+.1f} deg", flush=True)
        return out
    PW._active = active
    plan0 = PW.plan

    def plan(self, x0, u_prev, i0, mode):
        st['t'] += 0.025
        return plan0(self, x0, u_prev, i0, mode)
    PW.plan = plan
    obs = ';'.join(f'{o[0]},{o[1]}' for o in boxes)
    sys.argv = ['run.py'] + ARGS + a.extra.split() + ['--obstacles', obs, '--seed', '0', '--no-render', '--no-plot',
                                                      '--sim-time', str(a.t1 + 0.05), '--tag', f'debugwait_L{a.layout}']
    R.main()


if __name__ == '__main__':
    main()
