#!/usr/bin/env python3
"""Why does TwoScale stand still with many feasible samples?  Runs run.py (ts_x08 settings) unchanged and, inside the
cycles of a time window, records every group average the planner evaluates (cost J, wall / speed-bound violation,
progress and end speed of its 1 s plan) plus the pure-pursuit nominal of the pp_wide group evaluated as it is.

    cd sampling_obstacle/analysis
    python debug_ts_stop.py --layout 97 --t0 2.3 --t1 2.9 [--hold]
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
    ap.add_argument('--hold', action='store_true', help='--ts-hold-tail')
    a = ap.parse_args()
    import numpy as np
    import driver as DRV
    import twoscale_nom as TS

    rows = {int(r['layout']): r for r in csv.DictReader(open(os.path.join(ROOT, 'others', 'docs', 'ifac_set_A_layouts.csv')))}
    obs = ';'.join(f'{o[0]},{o[1]}' for o in ast.literal_eval(rows[a.layout]['obstacles_config']))
    st = dict(t=0.0)
    step0 = DRV.Driver.step

    def step(self, t, x_pl, scan, u_prev, opp_pose=None):
        st['t'] = t
        return step0(self, t, x_pl, scan, u_prev, opp_pose)
    DRV.Driver.step = step
    plan0 = TS.plan

    def summ(self, J, g, tr):
        N = self.N
        wv = float(np.maximum(0., -g[:N]).max())
        vv = float(np.maximum(0., -g[N:]).max())
        prog = float(np.hypot(*(tr[-1, :2] - tr[0, :2])))
        return f'J {J:8.3f}  wall viol {wv:.3f}  speed viol {vv:.3f}  moves {prog:4.2f} m  v_end {tr[-1, 3]:4.2f}'

    def plan(self, x0, u_prev, i0, mode):
        if not (a.t0 <= st['t'] <= a.t1):
            return plan0(self, x0, u_prev, i0, mode)
        log = []
        ev0 = self.evaluate

        def ev(u):
            J, g, tr = ev0(u)
            log.append((float(J), g.copy(), tr.copy()))
            return J, g, tr
        self.evaluate = ev
        out = plan0(self, x0, u_prev, i0, mode)
        del self.evaluate
        gs = out['group_stats']
        print(f"\nt {st['t']:.3f}  v {x0[3]:.2f}  status {out['status']}  chosen {out['group']}  "
              f"v_bound here {self.vprof[i0]:.2f}  nominal v here "
              f"{(self.nom['vprof'][self.nom['i']] if self.nom is not None else float('nan')):.2f}")
        k = 0
        for name, s in gs.items():
            line = f"   {name:10s} n {s['n']:3d} feasible {s['feasible']:3d} ess {s['ess']:6.1f} | "
            if s['feasible'] > 0 and out['status'] in ('mppi', 'best_sample') and k < len(log):
                line += 'average: ' + summ(self, *log[k])
                k += 1
            else:
                line += 'average: (not evaluated: no feasible sample in the group)'
            print(line)
        Jn, gn, trn = ev0(out['nominal_u'].ravel())
        print(f"   pp nominal as is (no noise)            | {summ(self, Jn, gn, trn)}")
        if self.plan_steps is not None:
            Jp, gp, trp = self._eval_steps(self.plan_steps)
            print(f"   applied plan (steps)                   | {summ(self, Jp, gp, trp)}")
        return out
    TS.plan = plan
    args = ['--twoscale', '--waypoint', 'waypoint.csv', '--obstacle-frame', 'waypoint_raceline.csv', '--nominal',
            'waypoint_nominal_x08.csv', '--no-speed-clip', '--fallback-prev'] + (['--ts-hold-tail'] if a.hold else [])
    sys.argv = ['run.py'] + args + ['--obstacles', obs, '--seed', '0', '--no-render', '--no-plot',
                                    '--sim-time', str(a.t1 + 0.05), '--tag', f'debug_ts_L{a.layout}']
    import run as RUN
    RUN.main()


if __name__ == '__main__':
    main()
