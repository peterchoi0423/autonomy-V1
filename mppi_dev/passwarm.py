"""Pass-and-keep warm start (user design 2026-11-29): once ANY feasible plan that gets past the obstacle is found
(whichever side, whatever the mode says), continue it with a textbook warm-started MPPI until the obstacle is passed.

  base      : the planner's own plan() (unchanged; e.g. x0.8 nominal on the optimal line)
  found     : in avoid mode, after the base plan, every feasible sample is checked: does its 1 s rollout end beyond
              the obstacle end + s_margin (zone z2 of the mode, along the reference line)?  If the applied plan does,
              it is kept; else the cheapest passing sample is applied instead (status 'pw_found')
  active    : mean = the plan applied last cycle, shifted one step (last input held); all M samples around it with the
              planner noise, piecewise constant on blocks fixed in absolute time; ONE MPPI weighted average ->
              applied if feasible ('pw_mppi'), else the best feasible sample ('pw_best'), else (no feasible sample)
              the shifted plan if still feasible ('pw_keep'), else the warm start ends and the base plan is used
  ends      : when the car passes that obstacle end (or as above)
install() is called by run.py --pass-warm.
"""
import time
from collections import Counter

import numpy as np
from scipy.spatial import cKDTree

import planner as P

PASS_ONLY = True       # while active, a plan is kept only if its rollout still ends beyond the obstacle end
ACTIVATE_CLEAR = None  # run.py --pw-clear C: a found passing plan starts the warm start only if its min clearance >= C
TAIL = 'hold'          # run.py --pw-tail coast: the shifted plan's appended last step = (last steering, accel 0)
WARM_NOISE = 1.0       # run.py --pw-noise f: noise of the warm-started samples = f x the planner noise
WARM_SD = None         # run.py --pw-sd S: steering noise of the warm-started samples [rad] (overrides the scaled one)
_plan0 = P.SamplingPlanner.plan
_rb0 = P.rollout_batch
_cap = {}


NO_SLOW = False  # reject stalled or braking pass-warm plans when explicitly enabled
GUARD_COUNTS = Counter()

def _guard_reasons(self, tr, steps, s_ego):
    ds = float(_rel_s(self, np.asarray(tr)[-1:, :2], s_ego)[0])
    a0 = float(np.asarray(steps)[:self.nblk, 1].mean())
    v25 = float(np.asarray(tr)[self.nblk, 3])
    reasons = []
    if ds < 0.8:
        reasons.append('short_progress')
    if self.x0[3] < 1.0 and a0 < -0.1:
        reasons.append('early_braking')
    if self.x0[3] < 1.0 and v25 < 0.3:
        reasons.append('low_v_025')
    return reasons

def _record_guard(stage, reasons):
    if reasons:
        GUARD_COUNTS[stage + '_reject_events'] += 1
        for reason in reasons:
            GUARD_COUNTS[stage + '_' + reason] += 1


def _rb(x0, Us, *rest):
    _cap['Us'] = Us
    return _rb0(x0, Us, *rest)


def _rel_s(self, xy, s_ego, back=1.0, ahead=10.0):
    """s of points (n, 2) relative to s_ego along the reference line: nearest grid point among the line points from
    s_ego - back to s_ego + ahead only (a global nearest point can lie on another part of the track, e.g. the other
    leg of a hairpin), + projection on its tangent."""
    ref = self.ref
    n = len(ref.gs)
    i0 = int(round(float(ref.wrap(s_ego)) / ref.grid_ds)) % n
    win = (i0 + np.arange(-int(back / ref.grid_ds), int(ahead / ref.grid_ds) + 1)) % n
    gx, gy = ref.gx[win], ref.gy[win]
    d2 = (xy[:, 0:1] - gx[None, :]) ** 2 + (xy[:, 1:2] - gy[None, :]) ** 2
    idx = win[np.argmin(d2, axis=1)]
    s = ref.gs[idx] + (xy[:, 0] - ref.gx[idx]) * np.cos(ref.gyaw[idx]) + (xy[:, 1] - ref.gy[idx]) * np.sin(ref.gyaw[idx])
    return np.asarray(ref.ds_wrap(s, s_ego), float)


def _feas(self):
    return np.maximum(0., -self.sG).max(axis=1) <= self.feas_tol


def _activate(self, steps, s_ego, z2):
    self.pw = dict(U=np.asarray(steps, float).copy(), s_pass=float(self.ref.wrap(s_ego + z2)))


def _active(self, x0, u_prev, i0, t0):
    N, nblk = self.N, self.nblk
    k = self.pw_k
    ids = (k + np.arange(N)) // nblk
    ids -= ids[0]
    nu = int(ids[-1]) + 1
    U = self.pw['U']
    mean = np.vstack([U[1:], [[U[-1, 0], 0.0]] if TAIL == 'coast' else U[-1:]])
    sd, sa = float(self.sigma[0]) * WARM_NOISE, float(self.sigma[1]) * WARM_NOISE
    if WARM_SD is not None:
        sd = float(WARM_SD)
    eps = (self.rng.standard_normal((self.M, nu, 2)) * np.array([sd, sa]))[:, ids, :]
    eps[0] = 0.0
    lo = np.array([-self.dmax, -self.amax])
    Us = np.clip(mean[None] + eps, lo, -lo)
    n_inclip = int(np.any(Us != mean[None] + eps, axis=(1, 2)).sum())
    n_vclip = 0
    if self.speed_clip:
        a_b = Us[:, :, 1].copy()
        P.clip_speed(Us, float(x0[3]), float(self.ref.gs[i0]), self.ref.length, self.grid_ds, self.vprof,
                     float(self.cfgv[1]), self.dt, -self.amax, self.speed_clip_margin, 5)
        n_vclip = int(np.any(Us[:, :, 1] != a_b, axis=1).sum())
    Us = np.ascontiguousarray(Us)
    t = time.perf_counter()
    _rb0(self.x0, Us, self.u_prev, self.p, N, self.nsub, self.h, 1, self.refarr, self.i0, self.edt, *self.eo, self.body,
         self.cfgv, self.sJ, self.sG, self.sT, self.vprof, self.opt_batch, self.opp)
    t_roll = (time.perf_counter() - t) * 1e3
    feas = _feas(self)
    n_vviol = int((self.sG[:, N:] < -self.feas_tol).any(axis=1).sum())
    n_wviol = int((self.sG[:, :N] < -self.feas_tol).any(axis=1).sum())
    s_ego = float(self.ref.gs[int(i0)])
    rel_pass = float(self.ref.ds_wrap(self.pw['s_pass'], s_ego))

    def passes(tr_):
        return _rel_s(self, tr_[-1:, :2], s_ego)[0] > rel_pass
    if feas.any():
        S = self.sJ + self.c_hit * (~feas) + self.c_viol * np.maximum(0., -self.sG).sum(axis=1)
        w = np.exp(-(S - S.min()) / self.lam)
        w /= w.sum()
        ess = float(1.0 / np.sum(w * w))
        Ustar = np.einsum('m,mnk->nk', w, Us)
        J, g, tr = self._eval_steps(Ustar)
        if np.maximum(0., -g).max() <= self.feas_tol and (not PASS_ONLY or passes(tr)):
            steps, status = Ustar, 'pw_mppi'
        else:
            fi = np.nonzero(feas)[0]
            if PASS_ONLY:                                 # only plans that still get past the obstacle
                fi = fi[_rel_s(self, self.sT[fi, -1, :2], s_ego) > rel_pass]
                if len(fi) == 0:
                    return None                           # no passing plan any more: back to the base planner
            kb = int(fi[np.argmin(self.sJ[fi])])
            steps, J, g, tr, status = Us[kb].copy(), float(self.sJ[kb]), self.sG[kb].copy(), self.sT[kb].copy(), 'pw_best'
    else:
        ess = 0.0
        J, g, tr = self._eval_steps(mean)
        if np.maximum(0., -g).max() > self.feas_tol or (PASS_ONLY and not passes(tr)):
            return None                                   # the found solution is lost: back to the base planner
        steps, status = mean, 'pw_keep'
    if NO_SLOW:
        reasons = _guard_reasons(self, tr, steps, s_ego)
        if reasons:
            _record_guard('active', reasons)
            self._pw_guard_released = True
            return None
    self.pw['U'] = np.asarray(steps, float).copy()
    self.plan_steps = self.pw['U'].copy()
    self.prev = self.pw['U'].reshape(self.nb, nblk, 2).mean(axis=1).ravel()
    show = self.rng.choice(self.M, size=min(40, self.M), replace=False)
    return dict(u=self.pw['U'], J=float(J), viol=float(np.maximum(0., -g).max()), clear_min=float(g[:N].min() + self.cfgv[4]),
                traj=tr, status=status, start='pw', group='pw', iters=0, rollouts=self.M,
                ms=(time.perf_counter() - t0) * 1e3,
                timing=dict(nominal_ms=0., sample_ms=0., rollouts_ms=t_roll, rerun_ms=0., weights_ms=0., check_ms=0.),
                ess=ess, n_feasible=int(feas.sum()), nominal_traj=self.sT[0].copy(), sample_trajs=self.sT[show, :, :2].copy(),
                nominal_u=self.prev.reshape(self.nb, 2).copy(), n_inclip=n_inclip, n_vclip=n_vclip, n_vviol=n_vviol,
                n_wviol=n_wviol)


def plan(self, x0, u_prev, i0, mode):
    t0 = time.perf_counter()
    self.pw_k = getattr(self, 'pw_k', -1) + 1
    s_ego = float(self.ref.gs[int(i0)])
    self._pw_guard_released = False
    pw = getattr(self, 'pw', None)
    if pw is not None and float(self.ref.ds_wrap(pw['s_pass'], s_ego)) < 0.0:
        self.pw = pw = None                               # obstacle passed
    if pw is not None:
        self.x0, self.u_prev, self.i0 = np.asarray(x0, float), np.asarray(u_prev, float), int(i0)
        out = _active(self, x0, u_prev, i0, t0)
        if out is not None:
            return out
        self.pw = None
    out = _plan0(self, x0, u_prev, i0, mode)
    if NO_SLOW and self._pw_guard_released:
        return out  # do not reactivate in the cycle just released
    if NO_SLOW and out['status'] == 'prev_plan':
        GUARD_COUNTS['activation_prev_plan_block'] += 1
        return out
    if isinstance(mode, dict) and mode.get('name') == 'avoid':
        z2 = float(mode['zone'][2])
        if z2 > 0.0:
            steps_out = np.asarray(out['u'], float)
            if steps_out.shape[0] == self.nb:
                steps_out = np.repeat(steps_out, self.nblk, axis=0)
            cmin = -1e9 if ACTIVATE_CLEAR is None else float(ACTIVATE_CLEAR) - self.cfgv[4]   # min g[:N] required
            can_use = (out['status'] in ('mppi', 'best_sample', 'prev_plan') and out['viol'] <= self.feas_tol
                       and out['clear_min'] - self.cfgv[4] >= cmin
                       and _rel_s(self, out['traj'][-1:, :2], s_ego)[0] > z2)
            if can_use and NO_SLOW:
                reasons = _guard_reasons(self, out['traj'], steps_out, s_ego)
                if reasons:
                    _record_guard('activation_base', reasons)
                    can_use = False
            if can_use:
                _activate(self, steps_out, s_ego, z2)
                GUARD_COUNTS['activation_base_accept'] += 1
                out['status'] = out['status'] + '+pw'
            else:
                Us = _cap['Us'].reshape(self.M, self.nb, 2)
                feas = _feas(self)
                if feas.any():
                    fi = np.nonzero(feas)[0]
                    passing = fi[(_rel_s(self, self.sT[fi, -1, :2], s_ego) > z2)
                                 & (self.sG[fi, :self.N].min(axis=1) >= cmin)]
                    if NO_SLOW:
                        kept = []
                        for m in passing:
                            steps = np.repeat(Us[m], self.nblk, axis=0)
                            reasons = _guard_reasons(self, self.sT[m], steps, s_ego)
                            if reasons:
                                _record_guard('activation_sample', reasons)
                            else:
                                kept.append(m)
                        passing = np.asarray(kept, dtype=int)
                    if len(passing):
                        m = int(passing[np.argmin(self.sJ[passing])])
                        steps = np.repeat(Us[m], self.nblk, axis=0)
                        _activate(self, steps, s_ego, z2)
                        GUARD_COUNTS['activation_sample_accept'] += 1
                        self.plan_steps = steps.copy()
                        self.prev = Us[m].ravel().copy()
                        out.update(u=Us[m].copy(), J=float(self.sJ[m]), viol=float(np.maximum(0., -self.sG[m]).max()),
                                   clear_min=float(self.sG[m][:self.N].min() + self.cfgv[4]), traj=self.sT[m].copy(),
                                   status='pw_found')
    return out


def install():
    P.rollout_batch = _rb
    P.SamplingPlanner.plan = plan
