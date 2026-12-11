#!/usr/bin/env python3
"""How much of the obstacle had been seen when the pass-warm start was switched on?  Runs run.py with the pw5s_x08
settings and prints per cycle (t0..t1): ego s / speed, planner status, the observed obstacle cluster (s range and d range
on the reference line, relative to the ego) next to the true box extent, the avoid side / gap from mode.py, the warm
start's 'passed' point s_pass (fixed at activation) and the applied plan's end and clearance.

    cd sampling_obstacle/analysis
    python debug_pw_view.py --layout 75 --t0 2.0 --t1 4.0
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

PW5S = ['--pass-warm', '--pw-clear', '0.05', '--pw-tail', 'coast', '--pw-noise', '0.5', '--pw-sd', '0.05',
        '--waypoint', 'waypoint.csv', '--obstacle-frame', 'waypoint_raceline.csv', '--nominal', 'waypoint_nominal_x08.csv',
        '--no-speed-clip', '--fallback-prev']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layout', type=int, required=True)
    ap.add_argument('--t0', type=float, default=0.0)
    ap.add_argument('--t1', type=float, required=True)
    ap.add_argument('--extra', default='', help='more run.py options')
    a = ap.parse_args()
    import numpy as np
    import mode as MODE
    import passwarm as PW
    import run as R
    from reference_line import ReferenceLine
    rows = {int(r['layout']): r for r in csv.DictReader(open(os.path.join(ROOT, 'others', 'docs', 'ifac_set_A_layouts.csv')))}
    boxes = ast.literal_eval(rows[a.layout]['obstacles_config'])
    mdir = os.path.join(ROOT, 'map', 'ifac_2026')
    ref = ReferenceLine(os.path.join(mdir, 'waypoint.csv'))
    oref = ReferenceLine(os.path.join(mdir, 'waypoint_raceline.csv'))
    true = []                                             # true box extent (s0, s1, d0, d1) on the planner's line
    for b in boxes:
        l, w = (b[2], b[3]) if len(b) > 2 else (0.5, 0.5)
        sd = [ref.to_frenet(*(float(q) for q in oref.to_cartesian(b[0] + i * l / 2, b[1] + j * w / 2)))[:2]
              for i in (-1, 1) for j in (-1, 1)]
        sd = np.array(sd)
        true.append((sd[:, 0].min(), sd[:, 0].max(), sd[:, 1].min(), sd[:, 1].max()))
    print('true boxes on the planner line (s0..s1, d0..d1): ' +
          '; '.join(f'{t[0]:.2f}..{t[1]:.2f}, {t[2]:+.2f}..{t[3]:+.2f}' for t in true), flush=True)

    st = dict(t=0.0, cl=None, mode=None)
    sel0 = MODE.ModeSelector.select

    def select(self, s_ego, d_ego=0.0):
        out = sel0(self, s_ego, d_ego)
        st['cl'] = None
        if out['name'] == 'avoid':
            r = self.ref
            _, idx = self.tree.query(self.pts)
            dx, dy = self.pts[:, 0] - r.gx[idx], self.pts[:, 1] - r.gy[idx]
            cy, sy = np.cos(r.gyaw[idx]), np.sin(r.gyaw[idx])
            s_rel = r.ds_wrap(r.gs[idx] + dx * cy + dy * sy, s_ego)
            d = -dx * sy + dy * cy
            ah = (s_rel > -self.c['behind_margin']) & (s_rel < self.c['detect_range'])
            s_rel, d = s_rel[ah], d[ah]
            cl = s_rel <= s_rel.min() + self.c['cluster_len']
            st['cl'] = (s_ego + s_rel[cl].min(), s_ego + s_rel[cl].max(), d[cl].min(), d[cl].max(), int(cl.sum()))
        st['mode'] = out
        return out
    MODE.ModeSelector.select = select
    plan0 = PW.plan

    def plan(self, x0, u_prev, i0, mode):
        was = getattr(self, 'pw', None) is not None
        out = plan0(self, x0, u_prev, i0, mode)
        s_ego = float(self.ref.gs[int(i0)])
        st['t'] += 0.025
        t = st['t'] - 0.025
        if a.t0 <= t <= a.t1:
            pw = getattr(self, 'pw', None)
            end = float(PW._rel_s(self, np.asarray(out['traj'])[-1:, :2], s_ego)[0]) + s_ego
            line = f"t {t:5.3f} s {s_ego:6.2f} v {x0[3]:4.2f} {out['status']:15s} viol {out['viol']:.3f} clr {out['clear_min']:+.3f} plan end s {end:6.2f}"
            if pw is not None:
                line += f" | warm ON s_pass {pw['s_pass']:6.2f}" + (' (NEW)' if not was else '')
            elif was:
                line += ' | warm OFF'
            cl = st['cl']
            if cl is not None:
                tb = min(true, key=lambda q: abs(q[0] - cl[0]))
                line += (f"\n      seen s {cl[0]:6.2f}..{cl[1]:6.2f} d {cl[2]:+.2f}..{cl[3]:+.2f} ({cl[4]} cells) | true s {tb[0]:6.2f}.."
                         f"{tb[1]:6.2f} d {tb[2]:+.2f}..{tb[3]:+.2f} | view_ok {st['mode'].get('view_ok')} | {st['mode']['info']}")
            print(line, flush=True)
        return out
    PW.plan = plan
    obs = ';'.join(f'{o[0]},{o[1]}' for o in boxes)
    sys.argv = ['run.py'] + PW5S + a.extra.split() + ['--obstacles', obs, '--seed', '0', '--no-render', '--no-plot',
                                                      '--sim-time', str(a.t1 + 0.05), '--tag', f'debugview_L{a.layout}']
    R.main()


if __name__ == '__main__':
    main()
