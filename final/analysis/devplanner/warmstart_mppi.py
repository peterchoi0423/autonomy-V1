"""Warm-started MPPI (the textbook form) for comparison with TwoScale (twoscale_nom.py).

Per control cycle (control_dt = prediction step dt):
  mean      = the input sequence applied last cycle (one input per prediction step), shifted by one step, last input
              held. First cycle: the pure-pursuit nominal.
  samples   ws  : around the mean, planner noise (sigma_delta, sigma_a)              350 (400 without the other gap)
            pp  : around the pure-pursuit nominal of the mode (nominal line if set)  100
            alt : around the pure pursuit through the other gap (if it fits)          50
            (the first sample of each group has no noise)
  noise     piecewise constant on input blocks that are FIXED IN ABSOLUTE TIME (block = n_blocks-th of the horizon,
            0.25 s): the shifted mean stays exactly representable; the first / last block of the horizon are partial
  update    ONE MPPI weighted average over all samples (no group competition) -> new mean; applied if feasible
            (full rollout), else the best feasible sample, else the TwoScale safety layer (VERIFIED_SHIFT /
            VERIFIED_BRAKE / INFEASIBLE braking candidates)
  next mean = what was applied (one input per step)
Cost, constraints, model and rollouts are the planner's (rollout_batch with one input per step).
install() is called by run.py --warm-start; uses twoscale_nom.select_with_alternate for the other-gap target.
"""
import time

import numpy as np

import planner as P
import twoscale_nom as TS
from mode import ModeSelector

COUNTS = dict(ws=350, pp=100, alt=50)
KEEP = False    # run.py --ws-keep: the exactly shifted last plan is a candidate every cycle; the new MPPI average
                # replaces it only if it is feasible AND not more expensive (a found solution is never dropped for a
                # worse / infeasible one). With mode.lock_side, no other-gap group once the side is locked.


def _to_abs_blocks(steps, ids):
    """average a per-step sequence (N, 2) over the absolute blocks ids (N,) -> piecewise constant (N, 2)."""
    out = steps.copy()
    for b in np.unique(ids):
        m = ids == b
        out[m] = steps[m].mean(axis=0)
    return out


def plan(self, x0, u_prev, i0, mode):
    if isinstance(mode, (list, tuple)):
        raise ValueError('Only static obstacle mode is supported')
    t0 = time.perf_counter()
    tm = {}
    self.x0 = np.asarray(x0, float)
    self.u_prev = np.asarray(u_prev, float)
    self.i0 = int(i0)
    self._ckey = self._gkey = None
    self.n_rollouts = 0
    self.tm = dict(single_rollout_ms=0., grad_batch_ms=0., candidates_ms=0., n_single=0, n_batch=0)
    N, nblk = self.N, self.nblk
    k = getattr(self, 'ws_k', 0)
    self.ws_k = k + 1
    ids = (k + np.arange(N)) // nblk                    # absolute block of every horizon step
    ids -= ids[0]
    nu = int(ids[-1]) + 1
    # ---- nominal inputs (per step)
    t = time.perf_counter()
    if self.nom is not None:
        nm, arr = self.nom, self.nom['arr']
        cand = np.arange(arr.shape[1]) if nm['i'] is None else (nm['i'] + np.arange(-60, 61)) % arr.shape[1]
        nm['i'] = int(cand[np.argmin((arr[0, cand] - self.x0[0]) ** 2 + (arr[1, cand] - self.x0[1]) ** 2)])
    pp = _to_abs_blocks(np.repeat(TS._nominal(self, mode), nblk, axis=0), ids)
    groups = [('pp', pp)]
    if (mode['name'] == 'avoid' and mode.get('alt_gap', 0) >= mode.get('alt_need', float('inf'))
            and not (KEEP and mode.get('locked'))):
        alt = _to_abs_blocks(np.repeat(TS._nominal(self, dict(mode, d_target=mode['alt_target'])), nblk, axis=0), ids)
        groups.append(('alt', alt))
    prev = getattr(self, 'ws_U', None)
    mean = pp if prev is None else np.vstack([prev[1:], prev[-1:]])
    groups.insert(0, ('ws', mean))
    counts = [COUNTS['ws'] + (COUNTS['alt'] if len(groups) == 2 else 0), COUNTS['pp']] + \
             ([COUNTS['alt']] if len(groups) == 3 else [])
    assert sum(counts) == self.M
    tm['nominal_ms'] = (time.perf_counter() - t) * 1000
    # ---- samples
    t = time.perf_counter()
    sd, sa = float(self.sigma[0]), float(self.sigma[1])
    eb = self.rng.standard_normal((self.M, nu, 2)) * np.array([sd, sa])
    eps = eb[:, ids, :]
    base = np.empty((self.M, N, 2))
    gid = np.empty(self.M, int)
    bounds = np.cumsum([0] + counts)
    idx = [np.arange(bounds[g], bounds[g + 1]) for g in range(len(counts))]
    for g, ii in enumerate(idx):
        eps[ii[0]] = 0.0
        base[ii] = groups[g][1]
        gid[ii] = g
    lo = np.array([-self.dmax, -self.amax])
    Us = np.clip(base + eps, lo, -lo)
    n_inclip = int(np.any(Us != base + eps, axis=(1, 2)).sum())
    n_vclip = 0
    if self.speed_clip:
        a_before = Us[:, :, 1].copy()
        P.clip_speed(Us, float(self.x0[3]), float(self.ref.gs[self.i0]), self.ref.length, self.grid_ds, self.vprof,
                     float(self.cfgv[1]), self.dt, -self.amax, self.speed_clip_margin, 5)
        n_vclip = int(np.any(Us[:, :, 1] != a_before, axis=1).sum())
    Us = np.ascontiguousarray(Us)
    tm['sample_ms'] = (time.perf_counter() - t) * 1000
    # ---- rollouts (one input per step)
    t = time.perf_counter()
    P.rollout_batch(self.x0, Us, self.u_prev, self.p, N, self.nsub, self.h, 1, self.refarr, self.i0, self.edt,
                    *self.eo, self.body, self.cfgv, self.sJ, self.sG, self.sT, self.vprof, self.opt_batch, self.opp)
    self.n_rollouts += self.M
    tm['rollouts_ms'] = (time.perf_counter() - t) * 1000
    tm['rerun_ms'] = 0.
    # ---- one MPPI update over all samples
    t = time.perf_counter()
    feas = np.maximum(0., -self.sG).max(axis=1) <= self.feas_tol
    n_vviol = int((self.sG[:, N:] < -self.feas_tol).any(axis=1).sum())
    n_wviol = int((self.sG[:, :N] < -self.feas_tol).any(axis=1).sum())
    S = self.sJ + self.c_hit * (~feas) + self.c_viol * np.maximum(0., -self.sG).sum(axis=1)
    w = np.exp(-(S - S.min()) / self.lam)
    w /= w.sum()
    ess = float(1.0 / np.sum(w * w))
    Ustar = np.einsum('m,mnk->nk', w, Us)
    tm['weights_ms'] = (time.perf_counter() - t) * 1000
    t = time.perf_counter()
    fallback = ''
    keep = None                                         # the last plan, exactly shifted (last input held)
    if KEEP and prev is not None:
        Jk, gk, trk = self._eval_steps(mean)
        if np.maximum(0., -gk).max() <= self.feas_tol:
            keep = (Jk, gk, trk)
    if feas.any() or keep is not None:
        J, g, tr = self._eval_steps(Ustar)
        star_ok = np.maximum(0., -g).max() <= self.feas_tol
        if star_ok and (keep is None or J <= keep[0]):
            steps, status = Ustar, 'mppi'
        elif keep is not None:
            (J, g, tr), steps, status = keep, mean, 'kept'
        else:
            kb = int(np.argmin(np.where(feas, self.sJ, np.inf)))
            steps, J, g, tr = Us[kb].copy(), float(self.sJ[kb]), self.sG[kb].copy(), self.sT[kb].copy()
            status = 'best_sample'
    else:                                               # TwoScale safety layer
        shift = None
        if getattr(self, 'safety_valid', False) and self.plan_steps is not None:
            U = np.vstack([self.plan_steps[1:], [[self.plan_steps[-1, 0], -self.amax]]])
            j, gg, tt = self._eval_steps(U)
            if np.maximum(0., -gg).max() <= self.feas_tol:
                shift = (j, gg, tt, U)
        if shift:
            J, g, tr, steps = shift
            status, fallback = 'VERIFIED_SHIFT', 'shift_prev'
        else:
            ab = -self.amax if self.x0[3] > .05 else 0.

            def brake(u, a):
                v = np.asarray(u).copy()
                v[:, 1] = a
                return v
            cand = [('pp_brake', brake(pp, ab))]
            if len(groups) == 3:
                cand.append(('alt_brake', brake(groups[2][1], ab)))
            for name, delta in [('hold_steer_brake', self.x0[6]), ('straight_brake', 0.),
                                ('left_brake', self.x0[6] + .15), ('right_brake', self.x0[6] - .15)]:
                cand.append((name, np.tile([np.clip(delta, -self.dmax, self.dmax), ab], (N, 1))))
            cand.append(('mild_pp_brake', brake(pp, .5 * ab)))
            ev = []
            for name, U in cand:
                j, gg, tt = self._eval_steps(U)
                cv = np.maximum(0., -gg[:N])
                sv = np.maximum(0., -gg[N:])
                ev.append((name, j, gg, tt, U, float(gg[:N].min() + self.cfgv[4]),
                           (float(cv.max()), float(cv.sum()), float(sv.max()))))
            ok = [e for e in ev if max(e[6][0], e[6][2]) <= self.feas_tol]
            if ok:
                pick = min(ok, key=lambda e: (-e[5], e[1]))
                status = 'VERIFIED_BRAKE'
            else:
                pick = min(ev, key=lambda e: e[6])
                status = 'INFEASIBLE'
            fallback, J, g, tr, steps = pick[:5]
    tm['check_ms'] = (time.perf_counter() - t) * 1000
    steps = np.asarray(steps, float)
    self.ws_U = steps.copy()                            # next cycle's mean
    self.plan_steps = steps.copy()
    self.prev = steps.reshape(self.nb, nblk, 2).mean(axis=1).ravel()
    self.safety_valid = status != 'INFEASIBLE'
    gstats = {}
    for gi, ii in enumerate(idx):
        wi = w[ii]
        gstats[groups[gi][0]] = dict(n=len(ii), feasible=int(feas[ii].sum()), weight=float(wi.sum()))
    show = self.rng.choice(self.M, size=min(40, self.M), replace=False)
    top = max(gstats, key=lambda q: gstats[q]['weight'])
    return dict(u=steps, J=float(J), viol=float(np.maximum(0., -g).max()), clear_min=float(g[:N].min() + self.cfgv[4]),
                traj=tr, status=status, start='ws', group=fallback or top, iters=0, rollouts=self.n_rollouts,
                ms=(time.perf_counter() - t0) * 1000, timing=tm, ess=ess, n_feasible=int(feas.sum()),
                nominal_traj=self.sT[0].copy(), sample_trajs=self.sT[show, :, :2].copy(),
                nominal_u=steps.reshape(self.nb, nblk, 2).mean(axis=1), group_stats=gstats,
                fallback_candidate=fallback, n_inclip=n_inclip, n_vclip=n_vclip, n_vviol=n_vviol, n_wviol=n_wviol)


def install():
    ModeSelector.select = TS.select_with_alternate
    P.SamplingPlanner.plan = plan
