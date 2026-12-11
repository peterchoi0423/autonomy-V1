#!/usr/bin/env python3
"""Which constraint kills the warm-started samples?  Runs run.py --pass-warm (pw5 settings by default) and, in a time
window, splits the 500 samples of each cycle by what they violate (known walls / observed obstacle cells / speed bound)
using separate wall and obstacle distance fields, and reports where the applied plan is tightest.

    cd sampling_obstacle/analysis
    python debug_pw_kill.py --layout 194 --t0 5.1 --t1 5.42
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layout', type=int, required=True)
    ap.add_argument('--t0', type=float, required=True)
    ap.add_argument('--t1', type=float, required=True)
    ap.add_argument('--extra', default='--pw-clear 0.05 --pw-tail coast --pw-noise 0.5')
    a = ap.parse_args()
    import numpy as np
    import driver as DRV
    import passwarm as PW
    rows = {int(r['layout']): r for r in csv.DictReader(open(os.path.join(ROOT, 'others', 'docs', 'ifac_set_A_layouts.csv')))}
    obs = ';'.join(f'{o[0]},{o[1]}' for o in ast.literal_eval(rows[a.layout]['obstacles_config']))
    st = dict(t=0.0, drv=None)
    step0 = DRV.Driver.step

    def step(self, t, x_pl, scan, u_prev, opp_pose=None):
        st['t'], st['drv'] = t, self
        return step0(self, t, x_pl, scan, u_prev, opp_pose)
    DRV.Driver.step = step

    def lookup(field, ox, oy, res, X, Y):
        """nearest-cell distance field lookup (vectorized), minus half a cell like the planner."""
        i = np.clip(((X - ox) / res).astype(int), 0, field.shape[1] - 1)
        j = np.clip(((Y - oy) / res).astype(int), 0, field.shape[0] - 1)
        return field[j, i] - 0.5 * res

    def body_clear(self, field, traj):
        """min over the body points of the field distance, per state of traj (M, N+1, 7) -> (M, N+1)."""
        d = self_drv = st['drv']
        X, Y, P = traj[..., 0], traj[..., 1], traj[..., 2]
        out = np.full(X.shape, 1e9)
        for bx, by in self.body:
            c, s_ = np.cos(P), np.sin(P)
            out = np.minimum(out, lookup(field, d.ox, d.oy, d.res, X + bx * c - by * s_, Y + bx * s_ + by * c))
        return out
    active0 = PW._active

    def active(self, x0, u_prev, i0, t0):
        out = active0(self, x0, u_prev, i0, t0)
        if a.t0 <= st['t'] <= a.t1:
            d = st['drv']
            N = self.N
            wall = body_clear(self, d.wall_dist, self.sT[:, 1:, :])
            obsf = body_clear(self, d.obs_dist, self.sT[:, 1:, :]) if hasattr(d, 'obs_dist') else np.full(wall.shape, 9.)
            # early-stopped samples hold their last state: count a violation where it first happens
            clr = self.cfgv[4]
            w_bad = (wall < clr - 1e-3).any(axis=1)
            o_bad = (obsf < clr - 1e-3).any(axis=1)
            v_bad = (self.sG[:, N:] < -self.feas_tol).any(axis=1)
            feas = PW._feas(self)
            print(f"t {st['t']:5.3f} v {x0[3]:4.2f} bound here {self.vprof[int(i0)]:.2f} | {out['status'] if out else 'LOST'} "
                  f"feasible {int(feas.sum())}/{self.M} | killed by: wall {int((w_bad & ~o_bad).sum())}, obstacle {int((o_bad & ~w_bad).sum())}, "
                  f"both {int((w_bad & o_bad).sum())}, speed bound only {int((v_bad & ~w_bad & ~o_bad).sum())}", flush=True)
            if out is not None:
                tr = out['traj'][None, 1:, :]
                wa, ob = body_clear(self, d.wall_dist, tr)[0], body_clear(self, d.obs_dist, tr)[0]
                kw, ko = int(np.argmin(wa)), int(np.argmin(ob))
                print(f"        applied plan: v_end {out['traj'][-1, 3]:.2f}; min clearance to WALL {wa[kw]:.3f} m at step {kw} "
                      f"({(kw + 1) * self.dt:.2f} s, v {out['traj'][kw + 1, 3]:.2f}); to OBSTACLE {ob[ko]:.3f} m at step {ko}", flush=True)
        return out
    PW._active = active
    sys.argv = ['run.py', '--pass-warm'] + a.extra.split() + ['--waypoint', 'waypoint.csv', '--obstacle-frame',
                'waypoint_raceline.csv', '--nominal', 'waypoint_nominal_x08.csv', '--no-speed-clip', '--fallback-prev',
                '--obstacles', obs, '--seed', '0', '--no-render', '--no-plot', '--sim-time', str(a.t1 + 0.05),
                '--tag', f'debugkill_L{a.layout}']
    import run as R
    R.main()


if __name__ == '__main__':
    main()
