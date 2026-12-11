#!/usr/bin/env python3
"""Why does the pass-warm start lose its solution?  Runs run.py --pass-warm (x0.8 settings) and prints per cycle in a
window: new obstacle cells this cycle, the shifted last plan evaluated on the current distance field (violation, min
clearance, end beyond the obstacle?), feasible / passing samples, the MPPI average, and what was applied.

    cd sampling_obstacle/analysis
    python debug_pw_loss.py --layout 95 --t0 14.65 --t1 14.85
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
    ap.add_argument('--extra', default='', help='more run.py options, e.g. "--steer-delay 0.01"')
    a = ap.parse_args()
    import numpy as np
    import driver as DRV
    import passwarm as PW
    rows = {int(r['layout']): r for r in csv.DictReader(open(os.path.join(ROOT, 'others', 'docs', 'ifac_set_A_layouts.csv')))}
    obs = ';'.join(f'{o[0]},{o[1]}' for o in ast.literal_eval(rows[a.layout]['obstacles_config']))
    st = dict(t=0.0, npts=0, new=0)
    step0 = DRV.Driver.step

    def step(self, t, x_pl, scan, u_prev, opp_pose=None):
        st['t'] = t
        out = step0(self, t, x_pl, scan, u_prev, opp_pose)
        n = len(self.modes.pts)
        st['new'], st['npts'] = n - st['npts'], n
        return out
    DRV.Driver.step = step
    active0 = PW._active

    def active(self, x0, u_prev, i0, t0):
        if a.t0 <= st['t'] <= a.t1:
            U = self.pw['U']
            mean = np.vstack([U[1:], U[-1:]])
            J, g, tr = self._eval_steps(mean)
            s_ego = float(self.ref.gs[int(i0)])
            rel = float(self.ref.ds_wrap(self.pw['s_pass'], s_ego))
            endrel = PW._rel_s(self, tr[-1:, :2], s_ego)[0]
            kv = int(np.argmax(np.maximum(0., -g)))
            what = 'wall/obst' if kv < self.N else 'speed'
            prev_tr = st.get('tr')
            if prev_tr is not None:                       # last cycle's predicted states k+1 vs re-run states k
                dp = np.hypot(prev_tr[1:self.N + 1, 0] - tr[:self.N, 0], prev_tr[1:self.N + 1, 1] - tr[:self.N, 1])
                dpsi = np.abs(prev_tr[1:self.N + 1, 2] - tr[:self.N, 2])
                dd = np.abs(prev_tr[1:self.N + 1, 6] - tr[:self.N, 6])
                print(f"        re-run vs last prediction: start {dp[0] * 1e3:.2f} mm, step 5 {dp[5] * 1e3:.1f} mm, step 10 "
                      f"{dp[10] * 1e3:.1f} mm, step 20 {dp[20] * 1e3:.1f} mm, max {dp[:-1].max() * 1e3:.1f} mm | heading diff max "
                      f"{np.degrees(dpsi[:-1].max()):.2f} deg, steering-state diff max {np.degrees(dd[:-1].max()):.2f} deg; "
                      f"x0 vs predicted: v {x0[3] - prev_tr[1, 3]:+.4f} delta {np.degrees(x0[6] - prev_tr[1, 6]):+.3f} deg "
                      f"r {x0[5] - prev_tr[1, 5]:+.4f} beta {x0[4] - prev_tr[1, 4]:+.5f}", flush=True)
            print(f"t {st['t']:6.3f} v {x0[3]:4.2f} new cells {st['new']:3d} | shifted last plan: viol {np.maximum(0., -g).max():.4f} "
                  f"({what} at step {kv % self.N}) min clear {g[:self.N].min() + self.cfgv[4]:+.4f} end {endrel:5.2f} m vs "
                  f"obstacle end {rel:5.2f} m", flush=True)
        out = active0(self, x0, u_prev, i0, t0)
        st['tr'] = None if out is None else np.array(out['traj'], copy=True)
        if a.t0 <= st['t'] <= a.t1:
            feas = PW._feas(self)
            print(f"        -> {('LOST (back to the base planner)' if out is None else out['status'])}; feasible samples "
                  f"{int(feas.sum())}/{self.M}" + ('' if out is None else f"; applied viol {out['viol']:.4f} clear {out['clear_min']:+.4f}"),
                  flush=True)
        return out
    PW._active = active
    plan_pw = PW.plan

    def plan(self, x0, u_prev, i0, mode):
        out = plan_pw(self, x0, u_prev, i0, mode)
        if a.t0 <= st['t'] <= a.t1 and not out['status'].startswith('pw_'):
            print(f"t {st['t']:6.3f} v {x0[3]:4.2f} new cells {st['new']:3d} | base planner: {out['status']} viol {out['viol']:.4f} "
                  f"clear {out['clear_min']:+.4f} feasible {out['n_feasible']} | warm start {'ON' if getattr(self, 'pw', None) else 'off'}",
                  flush=True)
        return out
    PW.plan = plan
    sys.argv = ['run.py', '--pass-warm', '--waypoint', 'waypoint.csv', '--obstacle-frame', 'waypoint_raceline.csv', '--nominal',
                'waypoint_nominal_x08.csv', '--no-speed-clip', '--fallback-prev'] + a.extra.split() + ['--obstacles', obs, '--seed', '0',
                '--no-render', '--no-plot', '--sim-time', str(a.t1 + 0.05), '--tag', f'debugpw_L{a.layout}']
    import run as R
    R.main()


if __name__ == '__main__':
    main()
