#!/usr/bin/env python3
"""Shadow oracle: how good is the planner's avoidance plan, cycle by cycle, compared with a much wider search?

The car drives with the normal planner (variant, seed 0, nothing changed). In every cycle in which the mode is
'avoid', after the planner has planned, the oracle searches from the SAME state (pose, previous input, distance
field = what was seen so far, clearance allowance) with the SAME cost and constraints (rollout_batch), with
  own   : the planner's own 500 samples (so the oracle is never worse than the planner's best sample)
  nom1  : 20000 samples around the planner's own nominal input, planner noise (sigma_delta 0.20, sigma_a 4.0)
  nom2  : 20000 samples around the same nominal, noise x2
  warm  : 10000 samples around the planner's warm-start centre (shifted last plan), if the planner had one
  sweep : 243 seeds x 80 samples, seed = steering d1 for the first 0.5 s and d2 for the last 0.5 s
          (each from 9 values over the full range) x constant acceleration (-6, -2, +2), noise x0.5
          -> covers both sides of the obstacle and S-curves without the planner's waypoints
The oracle's answer = feasible sample with the lowest cost J (no averaging). The planner state is not touched
(own random generator and buffers), so the drive is identical to the normal run.

Per avoid cycle: planner status / J of the applied plan / best feasible J among its own 500 samples, oracle J and
which set found it, feasible counts, and both 1 s trajectories (xy, Frenet d on the cost line, end speed, progress).

    cd sampling_obstacle/analysis
    python shadow_oracle.py --layout 42 [--variant x08_wpsfg2vw4wacA] [--sim-time 50]
    -> ../out/analysis/shadow/shadow_L<layout>.pkl
"""
import argparse
import copy
import math
import os
import pickle
import runpy
import sys
import tempfile
import time

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.dirname(HERE)
OUTD = os.path.join(SO, 'out', 'analysis', 'shadow')
sys.path.insert(0, SO)
sys.path.insert(0, HERE)

N_NOM, N_WARM, N_SWEEP_EACH = 20000, 10000, 80


def build_cmd(L, variant, sim_time):
    import ast
    import bench_set_A as B
    from compare_fallback import VARIANTS
    row = next(r for r in B.load() if int(r['layout']) == L)
    obstacles = [(float(b[0]), float(b[1])) for b in ast.literal_eval(row['obstacles_config'])]
    with open(os.path.join(SO, 'config.yaml'), encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    upd = dict(VARIANTS[variant])
    cfg['mode'].update(upd.pop('_mode', {}))
    waypoint = upd.pop('_waypoint', 'waypoint_raceline.csv')
    extra = list(upd.pop('_args', []))
    cfg['sampling'].update(upd)
    tmp = os.path.join(tempfile.gettempdir(), f'cfg_shadow_{variant}_L{L}.yaml')
    with open(tmp, 'w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f)
    obs = ';'.join(f'{s},{d}' for s, d in obstacles)
    return [os.path.join(SO, 'run.py'), '--config', tmp, '--map', 'ifac_2026', '--waypoint', waypoint,
            '--obstacles', obs, '--seed', '0', '--no-plot', '--no-render', '--sim-time', str(sim_time),
            '--tag', f'shadow_{variant}_L{L}'] + extra, obstacles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layout', type=int, required=True)
    ap.add_argument('--variant', default='x08_wpsfg2vw4wacA')
    ap.add_argument('--sim-time', type=float, default=50.0)
    a = ap.parse_args()
    cmd, obstacles = build_cmd(a.layout, a.variant, a.sim_time)
    os.makedirs(OUTD, exist_ok=True)
    out_path = os.path.join(OUTD, f'shadow_L{a.layout}.pkl')

    os.chdir(SO)
    import driver as DRV
    import planner as PLm
    rb0 = PLm.rollout_batch
    CAP = dict(on=False, M=None, Us=None, J=None, G=None)

    def rb(x0, Us, *args):
        rb0(x0, Us, *args)
        if CAP['on'] and CAP['M'] is not None and Us.shape[0] == CAP['M']:
            if CAP['Us'] is None:                      # first batch of this plan = the planner's samples
                CAP['Us'] = np.array(Us)
            CAP['J'], CAP['G'] = np.array(args[14]), np.array(args[15])
    PLm.rollout_batch = rb

    REC = []
    rng_o = np.random.default_rng(12345)
    step0 = DRV.Driver.step

    def oracle(drv, out, info):
        pl = drv.planner
        x0, u_prev, i0 = np.array(pl.x0), np.array(pl.u_prev), int(pl.i0)
        nb = pl.nb
        lb, ub = pl.lb.reshape(nb, 2), pl.ub.reshape(nb, 2)
        sig = np.array([0.20, 4.0])
        dmax, amax = float(pl.dmax), float(pl.amax)
        Us_pl = CAP['Us']
        nom = Us_pl[0].reshape(nb, 2)
        m_warm = int(round(float(getattr(pl, 'warm_frac', 0.0)) * pl.M))
        warm = Us_pl[pl.M - m_warm].reshape(nb, 2) if m_warm > 0 and CAP.get('had_warm') else None
        sets = {}

        def around(c, n, s):
            e = rng_o.standard_normal((n, nb, 2)) * s
            e[0] = 0.0
            return np.clip(c[None] + e, lb, ub)
        sets['own'] = Us_pl.reshape(-1, nb, 2).copy()          # the planner's own 500 samples (superset)
        sets['nom1'] = around(nom, N_NOM, sig)
        sets['nom2'] = around(nom, N_NOM, 2 * sig)
        if warm is not None:
            sets['warm'] = around(warm, N_WARM, sig)
        seeds = []
        dv = np.linspace(-dmax, dmax, 9)
        for d1 in dv:
            for d2 in dv:
                for acc in (-amax, -2.0, 2.0):
                    c = np.empty((nb, 2))
                    c[: nb // 2, 0], c[nb // 2:, 0], c[:, 1] = d1, d2, acc
                    seeds.append(around(c, N_SWEEP_EACH, 0.5 * sig))
        sets['sweep'] = np.concatenate(seeds)
        best = None
        nfeas = {}

        def run_sets():
            nonlocal best
            for name, U in sets.items():
                M = U.shape[0]
                sJ, sG, sT = np.zeros(M), np.zeros((M, 2 * pl.N)), np.zeros((M, pl.N + 1, 7))
                rb0(x0, np.ascontiguousarray(U), u_prev, pl.p, pl.N, pl.nsub, pl.h, pl.nblk, pl.refarr, i0, pl.edt,
                    pl.eo[0], pl.eo[1], pl.eo[2], pl.body, pl.cfgv, sJ, sG, sT, pl.vprof, pl.opt_batch, pl.opp)
                feas = np.maximum(0.0, -sG).max(axis=1) <= pl.feas_tol
                nfeas[name] = int(feas.sum())
                if feas.any():
                    k = int(np.argmin(np.where(feas, sJ, np.inf)))
                    if best is None or sJ[k] < best[0]:
                        best = (float(sJ[k]), name, sT[k, :, :4].copy(), U[k].copy())
            return None, 0.0
        t = time.perf_counter()
        pl.with_allowance(x0, run_sets)
        ms = (time.perf_counter() - t) * 1e3
        # planner's own best feasible sample (its 500, last batch call of the plan)
        Jp, Gp = CAP['J'], CAP['G']
        fp = np.maximum(0.0, -Gp).max(axis=1) <= pl.feas_tol
        pl_best = float(np.min(np.where(fp, Jp, np.inf))) if fp.any() else None
        ref = drv.ref

        def frenet(tr):
            s_h, ss, dd = None, [], []
            for x, y in tr[:, :2]:
                s_, d_ = ref.to_frenet(float(x), float(y), s_hint=s_h)
                s_h = s_
                ss.append(s_)
                dd.append(d_)
            return np.array(ss), np.array(dd)
        tr_pl = np.array(out['traj'])[:, :4]
        rec = dict(t=drv._t_now, s=info['s'], d=info['d'], v=float(x0[3]), status=out['status'],
                   J_pl=float(out.get('J', np.nan)), n_feas_pl=int(out.get('n_feasible', 0)), J_plbest=pl_best,
                   cur_viol=out.get('cur_viol', 0.0), traj_pl=tr_pl, sd_pl=frenet(tr_pl),
                   nfeas_or=nfeas, ms=ms, mode=copy.deepcopy({k: v for k, v in info['mode'].items()
                                                              if isinstance(v, (int, float, str, tuple, list))}))
        if best is not None:
            rec.update(J_or=best[0], src_or=best[1], traj_or=best[2], sd_or=frenet(best[2]), u_or=best[3])
        REC.append(rec)

    def step(self, t, *args, **kw):
        self._t_now = t
        pl = self.planner
        CAP.update(on=True, M=pl.M, Us=None, J=None, G=None, had_warm=False)
        res = step0(self, t, *args, **kw)
        CAP['on'] = False
        out, info = res
        md = info.get('mode')
        if isinstance(md, dict) and md.get('name') == 'avoid' and CAP['Us'] is not None:
            CAP['had_warm'] = bool(getattr(pl, '_shadow_warm', False))
            oracle(self, out, info)
        return res
    DRV.Driver.step = step

    # did the planner use warm samples this cycle? (wpsimple sets warm_U before the plan and clears it after)
    plan0 = PLm.SamplingPlanner._plan_core

    def plan_core(self, *args, **kw):
        self._shadow_warm = getattr(self, 'warm_U', None) is not None
        return plan0(self, *args, **kw)
    PLm.SamplingPlanner._plan_core = plan_core

    sys.argv = cmd
    t0 = time.time()
    try:
        runpy.run_path(cmd[0], run_name='__main__')
    finally:
        with open(out_path, 'wb') as f:
            pickle.dump(dict(layout=a.layout, variant=a.variant, obstacles=obstacles, rec=REC), f)
        print(f'SHADOW saved {out_path}: {len(REC)} avoid cycles, {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
