#!/usr/bin/env python3
"""How good is the planner's nominal input (sampling centre) near obstacles?  Re-runs a layout with a benchmark variant
and, for every base-planner cycle (warm-start cycles excluded), checks sample 0 of the MPPI batch (= the nominal input,
noise 0): feasible?, where / when it first violates (wall/obstacle or speed bound), does it get past the obstacle end,
and how many of the 500 samples are feasible.

    cd sampling_obstacle/analysis
    python nominal_check.py --variant pw5s_ns_x08 --layouts 1 45 89 180
"""
import argparse
import ast
import csv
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


def run_one(variant, L, t_end):
    from compare_fallback import VARIANTS
    import planner as P
    import run as R
    rows = {int(r['layout']): r for r in csv.DictReader(open(os.path.join(ROOT, 'others', 'docs', 'ifac_set_A_layouts.csv')))}
    obstacles = ast.literal_eval(rows[L]['obstacles_config'])
    with open(os.path.join(SO, 'config.yaml'), encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    upd = dict(VARIANTS[variant])
    cfg['mode'].update(upd.pop('_mode', {}))
    waypoint = upd.pop('_waypoint', 'waypoint_raceline.csv')
    extra = list(upd.pop('_args', []))
    cfg['sampling'].update(upd)
    tmp = os.path.join(tempfile.gettempdir(), f'cfg_nomchk_{variant}_L{L}.yaml')
    with open(tmp, 'w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f)
    rec = []
    plan0 = P.SamplingPlanner.plan                     # patched BEFORE passwarm captures it as the base planner

    def plan(self, x0, u_prev, i0, mode):
        out = plan0(self, x0, u_prev, i0, mode)
        if isinstance(mode, dict) and mode.get('name') == 'avoid':
            N, tol = self.N, self.feas_tol
            g = self.sG[0]
            kw = np.nonzero(g[:N] < -tol)[0]
            kv = np.nonzero(g[N:] < -tol)[0]
            z2 = float(mode['zone'][2])
            s_ego = float(self.ref.gs[int(i0)])
            tr = self.sT[0]
            # end of the nominal rollout along the line (windowed projection like passwarm)
            ref = self.ref
            n = len(ref.gs)
            i_e = int(round(float(ref.wrap(s_ego)) / ref.grid_ds)) % n
            win = (i_e + np.arange(-int(1 / ref.grid_ds), int(10 / ref.grid_ds) + 1)) % n
            j = win[np.argmin((ref.gx[win] - tr[-1, 0]) ** 2 + (ref.gy[win] - tr[-1, 1]) ** 2)]
            end = float(ref.ds_wrap(ref.gs[j], s_ego))
            feas_all = np.maximum(0., -self.sG).max(axis=1) <= tol
            rec.append(dict(v=float(x0[3]), feas=len(kw) == 0 and len(kv) == 0, kw=int(kw[0]) if len(kw) else -1,
                            kv=int(kv[0]) if len(kv) else -1, passes=end > z2, end=end, z2=z2,
                            nfeas=int(feas_all.sum()), d_t=float(mode['d_target']), status=out['status']))
        return out
    P.SamplingPlanner.plan = plan
    obs = ';'.join(f'{o[0]},{o[1]}' for o in obstacles)
    sys.argv = ['run.py', '--config', tmp, '--map', 'ifac_2026', '--waypoint', waypoint, '--obstacles', obs, '--seed', '0',
                '--no-plot', '--no-render', '--tag', f'nomchk_{variant}_L{L}', '--sim-time', str(t_end)] + extra
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        R.main()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', default='pw5s_ns_x08')
    ap.add_argument('--layout', type=int, required=True)
    ap.add_argument('--t-end', type=float, default=50.0)
    a = ap.parse_args()
    rec = run_one(a.variant, a.layout, a.t_end)
    n = len(rec)
    f = sum(r['feas'] for r in rec)
    fp = sum(r['feas'] and r['passes'] for r in rec)
    wall = [r['kw'] for r in rec if r['kw'] >= 0]
    spd = [r['kv'] for r in rec if r['kv'] >= 0 and r['kw'] < 0]
    print(f"L{a.layout} {a.variant}: base-planner cycles in avoid mode {n}; nominal feasible {f} ({f / max(n, 1):.0%}), "
          f"feasible AND past the obstacle {fp} ({fp / max(n, 1):.0%}); nominal violates wall/obstacle in {len(wall)} "
          f"(first at t+{np.median(wall) * 0.025 if wall else float('nan'):.2f} s median), only speed bound in {len(spd)}; "
          f"feasible samples median {int(np.median([r['nfeas'] for r in rec])) if rec else 0}/500")
    slow = [r for r in rec if r['v'] < 2.0]
    if slow:
        fs = sum(r['feas'] for r in slow)
        print(f"    of these at v < 2 m/s: {len(slow)} cycles, nominal feasible {fs} ({fs / len(slow):.0%}), feasible samples "
              f"median {int(np.median([r['nfeas'] for r in slow]))}/500")


if __name__ == '__main__':
    main()
