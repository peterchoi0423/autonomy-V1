#!/usr/bin/env python3
"""What plan was applied each cycle?  Runs run.py unchanged and prints, inside a time window, the planner status,
feasible samples, the applied plan's max violation / min clearance / end speed and where it passes the given box
(side and lateral offset at the box), so a plan drawn in the window can be judged.

    cd sampling_obstacle/analysis
    python plan_trace.py --layout 95 --box 2 --t0 5.8 --t1 6.9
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
    ap.add_argument('--box', type=int, required=True, help='index of the box in the layout')
    ap.add_argument('--t0', type=float, required=True)
    ap.add_argument('--t1', type=float, required=True)
    ap.add_argument('--args', default='--waypoint waypoint.csv --obstacle-frame waypoint_raceline.csv --nominal '
                                      'waypoint_nominal_x08.csv --no-speed-clip --fallback-prev')
    a = ap.parse_args()
    import numpy as np
    import planner as P
    import driver as DRV
    from reference_line import ReferenceLine
    M = os.path.join(ROOT, 'map', 'ifac_2026')
    rows = {int(r['layout']): r for r in csv.DictReader(open(os.path.join(ROOT, 'others', 'docs', 'ifac_set_A_layouts.csv')))}
    boxes = ast.literal_eval(rows[a.layout]['obstacles_config'])
    fr = ReferenceLine(os.path.join(M, 'waypoint_raceline.csv'))
    op = ReferenceLine(os.path.join(M, 'waypoint.csv'))
    bx, by = (float(q) for q in fr.to_cartesian(boxes[a.box][0], boxes[a.box][1]))
    s_b, d_b = op.to_frenet(bx, by)
    st = dict(t=0.0)
    step0 = DRV.Driver.step

    def step(self, t, x_pl, scan, u_prev, opp_pose=None):
        st['t'] = t
        return step0(self, t, x_pl, scan, u_prev, opp_pose)
    DRV.Driver.step = step
    plan0 = P.SamplingPlanner.plan
    print(f'box {a.box}: map ({bx:.2f}, {by:.2f}), optimal-line s {s_b:.2f} d {d_b:+.2f}')

    def plan(self, x0, u_prev, i0, mode):
        out = plan0(self, x0, u_prev, i0, mode)
        if a.t0 <= st['t'] <= a.t1:
            tr = out['traj']
            sd = np.array([op.to_frenet(float(x), float(y), s_hint=float(self.ref.gs[i0])) for x, y in tr[:, :2]])
            ds = np.array([float(op.ds_wrap(s_b, s)) for s in sd[:, 0]])
            k = int(np.argmin(np.abs(ds)))
            reach = abs(ds[k]) < 0.3
            side = ('left' if sd[k, 1] > d_b else 'right') if reach else '(ends before the box)'
            print(f"t {st['t']:5.3f} v {x0[3]:4.2f} {out['status'][:10]:10s} feas {out['n_feasible']:3d} | plan: viol {out['viol']:.3f} "
                  f"min clear {out['clear_min']:+.3f} v_end {tr[-1, 3]:4.2f} moves {np.hypot(*(tr[-1, :2] - tr[0, :2])):4.2f} m | "
                  f"at the box: {side}{' d %+.2f' % sd[k, 1] if reach else ''} | mode {mode.get('info', '')[:45]}", flush=True)
        return out
    P.SamplingPlanner.plan = plan
    obs = ';'.join(f'{b[0]},{b[1]}' for b in boxes)
    sys.argv = ['run.py'] + a.args.split() + ['--obstacles', obs, '--seed', '0', '--no-render', '--no-plot',
                                              '--sim-time', str(a.t1 + 0.05), '--tag', f'trace_L{a.layout}']
    import run as R
    R.main()


if __name__ == '__main__':
    main()
