#!/usr/bin/env python3
"""Per-sample cost breakdown of the MPPI planner: are the cheap (high-weight) feasible samples faster than the nominal?

Runs run.py unchanged (variant fmtc_x08 settings by default) and, at the given times, takes the 500 sampled input
sequences and their rollouts, recomputes every cost term of planner.rollout() in Python (checked against the planner's
own J), and compares the feasible samples grouped by speed: fastest 20 %, slowest 20 %, the nominal sample (no noise),
the top-weight samples (MPPI weights) and the weighted average.

    cd sampling_obstacle/analysis
    python cost_breakdown.py --layout 57 --times 3 5 7 9
"""
import argparse
import ast
import csv
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.dirname(HERE)
ROOT = os.path.dirname(SO)
sys.path.insert(0, SO)
TERMS = ('ey', 'v_track', 'v_end', 'du', 'progress', 'chi', 'slip')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layout', type=int, required=True)
    ap.add_argument('--times', type=float, nargs='+', required=True)
    ap.add_argument('--args', default='--waypoint waypoint_raceline.csv --no-speed-clip --nominal '
                                      'waypoint_nominal_fmtc_x08.csv --fallback-prev',
                    help='run.py options of the setting (default: fmtc_x08)')
    a = ap.parse_args()
    import numpy as np
    import planner as P
    import driver as DRV

    rows = {int(r['layout']): r for r in csv.DictReader(open(os.path.join(ROOT, 'others', 'docs', 'ifac_set_A_layouts.csv')))}
    obs = ';'.join(f'{o[0]},{o[1]}' for o in ast.literal_eval(rows[a.layout]['obstacles_config']))
    st = dict(t=-1.0)
    cap = {}
    step0 = DRV.Driver.step

    def step(self, t, x_pl, scan, u_prev, opp_pose=None):
        st['t'] = t
        return step0(self, t, x_pl, scan, u_prev, opp_pose)
    DRV.Driver.step = step
    rb0 = P.rollout_batch

    def rb(x0, Us, u_prev, *rest):
        cap['Us'], cap['x0'], cap['u_prev'] = np.array(Us, copy=True), np.array(x0, copy=True), np.array(u_prev, copy=True)
        return rb0(x0, Us, u_prev, *rest)
    P.rollout_batch = rb
    plan0 = P.SamplingPlanner.plan
    todo = sorted(a.times)

    def terms(self, U, tr):
        """cost terms of planner.rollout() for one full-horizon sample (U: (nb, 2) blocks, tr: (N+1, 7) states)."""
        ref, N, nblk = self.ref, self.N, self.nblk
        lf, lr = self.p[0], self.p[1]
        dmax, alpha0 = self.cfgv[3], self.cfgv[5]
        v_const, T = self.cfgv[0], self.cfgv[2]
        out = dict.fromkeys(TERMS, 0.0)
        pd, pa = cap['u_prev']
        s_prev = None
        s_unw = 0.0
        echi = 0.0
        vr = 0.0
        for k in range(N):
            dreq, areq = U[k // nblk]
            out['du'] += ((dreq - pd) / dmax) ** 2 + ((areq - pa) / 6.0) ** 2
            pd, pa = dreq, areq
            x = tr[k + 1]
            s, d = ref.to_frenet(float(x[0]), float(x[1]), s_hint=s_prev)
            if s_prev is not None:
                s_unw += float(ref.ds_wrap(s, s_prev))
            else:
                s0, _ = ref.to_frenet(float(tr[0, 0]), float(tr[0, 1]))
                s_unw += float(ref.ds_wrap(s, s0))
            s_prev = s
            gi = int(round(float(s) / ref.grid_ds)) % len(ref.gs)
            vr = float(self.vprof[gi])
            echi = math.remainder(x[2] + x[4] - float(ref.gyaw[gi]), 2 * math.pi)
            out['ey'] += (d / 0.5) ** 2
            out['v_track'] += ((x[3] - vr) / 2.0) ** 2
            out['chi'] += (echi / (math.pi / 6)) ** 2
            v = x[3]
            w = min(max((v - 0.3) / 0.5, 0.0), 1.0)
            w = w * w * (3.0 - 2.0 * w)
            if w > 0.0:
                vs = max(v, 0.3)
                for al in (x[6] - x[4] - lf * x[5] / vs, -x[4] + lr * x[5] / vs):
                    qn = abs(al) / alpha0
                    ex = max(qn - 2.0, 0.0)
                    out['slip'] += w * (0.2 * qn ** 2 + 0.05 * qn ** 4 + 4.0 * ex ** 4)
        out['ey'] *= 0.2 / N
        out['v_track'] /= N
        out['v_end'] = ((tr[N, 3] - vr) / 2.0) ** 2
        out['du'] *= 0.1 / N
        out['progress'] = -4.0 * s_unw / (v_const * T)
        out['chi'] = 0.5 / N * out['chi'] + 0.5 * (echi / (math.pi / 6)) ** 2
        out['slip'] /= 2.0 * N
        out['_vmean'] = float(np.mean(tr[1:, 3]))
        out['_dist'] = s_unw
        return out

    def plan(self, x0, u_prev, i0, mode):
        out = plan0(self, x0, u_prev, i0, mode)
        if todo and st['t'] >= todo[0] - 1e-9:
            todo.pop(0)
            report(self, x0, i0, mode, out)
        return out

    def report(self, x0, i0, mode, out):
        Us = cap['Us'].reshape(self.M, self.nb, 2)
        feas = np.maximum(0., -self.sG).max(axis=1) <= self.feas_tol
        S = self.sJ + self.c_hit * (~feas) + self.c_viol * np.maximum(0., -self.sG).sum(axis=1)
        w = np.exp(-(S - S.min()) / self.lam)
        w /= w.sum()
        fi = np.nonzero(feas)[0]
        T = {m: terms(self, Us[m], self.sT[m]) for m in fi}
        err = max(abs(sum(T[m][q] for q in TERMS) - self.sJ[m]) for m in fi) if len(fi) else float('nan')
        vm = np.array([T[m]['_vmean'] for m in fi])
        order = fi[np.argsort(vm)]
        n5 = max(1, len(fi) // 5)
        topw = fi[np.argsort(-w[fi])][:max(1, len(fi) // 10)]
        nom = 0 if feas[0] else None
        vprof_here = float(self.vprof[i0])
        vnom_here = float(self.nom['vprof'][self.nom['i']]) if self.nom is not None else float('nan')
        print(f"\n=== t {st['t']:.2f}  s {float(self.ref.gs[i0]):.2f}  v {x0[3]:.2f}  bound here {vprof_here:.2f}  "
              f"nominal speed here {vnom_here:.2f}  mode {mode['name']}  status {out['status']}  feasible {len(fi)}/{self.M}  "
              f"ESS {out['ess']:.1f}  (term-sum vs planner J: max |diff| {err:.4f})")

        def row(label, ms, wts=None):
            if ms is None or len(ms) == 0:
                print(f'   {label:24s} (none)')
                return
            ms = np.atleast_1d(ms)
            ww = np.ones(len(ms)) / len(ms) if wts is None else wts / wts.sum()
            avg = {q: float(np.sum([T[m][q] * x for m, x in zip(ms, ww)])) for q in TERMS + ('_vmean', '_dist')}
            Jt = sum(avg[q] for q in TERMS)
            print(f"   {label:24s} v_mean {avg['_vmean']:4.2f}  dist {avg['_dist']:4.2f} m | J {Jt:7.3f} = "
                  + '  '.join(f'{q} {avg[q]:+6.3f}' for q in TERMS))
        row('nominal (no noise)', None if nom is None else [nom])
        row('slowest 20 % feasible', order[:n5])
        row('fastest 20 % feasible', order[-n5:])
        vtr = np.array([T[m]['v_track'] + T[m]['v_end'] for m in fi])
        closest = fi[np.argsort(vtr)][:max(1, len(fi) // 10)]
        row('closest to OCP speed 10 %', closest)
        row('top-weight 10 %', topw)
        row('all feasible, MPPI weights', fi, w[fi])
        # speed-tracking weight x c: same samples, cost + (c - 1) x (v_track + v_end), lambda as configured
        vt_all = np.zeros(self.M)
        vt_all[fi] = vtr
        for cmul in (1.0, 2.0, 4.0, 8.0):
            Sc = S + (cmul - 1.0) * vt_all
            wc = np.exp(-(Sc - Sc.min()) / self.lam)
            wc /= wc.sum()
            Uc = np.einsum('m,mbk->bk', wc, Us)
            Jc, gc, trc = self.evaluate(Uc.ravel())
            okc = np.maximum(0., -gc).max() <= self.feas_tol
            share = float(np.sum(wc[order[-n5:]]))
            print(f'   v_track weight x{cmul:3.0f}: ESS {1.0 / np.sum(wc * wc):6.1f}  weight on fastest 20 % {share:4.2f}  '
                  f'averaged plan v_mean {np.mean(trc[1:, 3]):4.2f} v_end {trc[-1, 3]:4.2f}  '
                  f'{"feasible" if okc else "INFEASIBLE"}')
        # the same samples re-weighted with other temperatures: what would the averaged plan do?
        for lam in (1.0, 0.3, 0.1, 0.03):
            wl = np.exp(-(S - S.min()) / lam)
            wl /= wl.sum()
            Ua = np.einsum('m,mbk->bk', wl, Us)
            Ja, ga, tra = self.evaluate(Ua.ravel())
            ok = np.maximum(0., -ga).max() <= self.feas_tol
            print(f'   lambda {lam:4.2f}: ESS {1.0 / np.sum(wl * wl):6.1f}  averaged plan v_mean {np.mean(tra[1:, 3]):4.2f}  '
                  f'v_end {tra[-1, 3]:4.2f}  J {Ja:7.3f}  {"feasible" if ok else "INFEASIBLE"}')
        kb = int(np.argmin(S))
        print(f"   best single sample       : v_mean {np.mean(self.sT[kb][1:, 3]):4.2f}  v_end {self.sT[kb][-1, 3]:4.2f}  J {self.sJ[kb]:7.3f}")
        faster = int(np.sum(vm > (T[nom]['_vmean'] if nom is not None else vm.mean())))
        print(f'   feasible samples faster than the nominal: {faster} / {len(fi)}; weight on them '
              f"{float(np.sum(w[fi][vm > (T[nom]['_vmean'] if nom is not None else vm.mean())])):.2f}; "
              f'all samples: speed-bound violated {int((self.sG[:, self.N:] < -self.feas_tol).any(axis=1).sum())}, '
              f'wall/obstacle violated {int((self.sG[:, :self.N] < -self.feas_tol).any(axis=1).sum())}')
    P.SamplingPlanner.plan = plan
    sys.argv = ['run.py'] + a.args.split() + ['--obstacles', obs, '--seed', '0', '--no-render', '--no-plot',
                                              '--sim-time', str(max(a.times) + 0.1), '--tag', f'costbd_L{a.layout}']
    import run as R
    R.main()


if __name__ == '__main__':
    main()
