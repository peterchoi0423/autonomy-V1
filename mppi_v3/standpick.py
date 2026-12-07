"""Standstill pick (user request 2026-12-06, run.py --stand-pick): when the car stands, take a feasible sample that
moves off instead of a plan that keeps it standing.

After the final selection of the cycle (base planner MPPI / best sample / fallback, or the pass-and-keep warm start),
if
  - the car's speed is below V_STOP, and
  - the chosen plan does not move off (speed after 0.25 s < V_GO),
then among this cycle's samples (base-planner or warm-start samples, whichever were rolled out last) the feasible ones
(no constraint violated) that move off now (speed after 0.25 s >= V_GO, >= MIN_PROGRESS m in the 1 s plan) are taken
and the cheapest of them is applied (status '<old status>+sp'); the fallback state (prev, plan_steps) and, when the warm
start is running, its plan are set to it, so the next cycle continues from the moving plan.
install_capture() (before passwarm) keeps the sampled inputs of every batch rollout; install_top() (after passwarm)
wraps the outermost plan().
"""
import numpy as np

import planner as P

V_STOP = 0.2
V_GO = 0.3
A_GO = 1.0             # [m/s^2] first applied step must accelerate (plans that brake now and go later keep standing)
MIN_PROGRESS = 0.5
STATS = dict(standing_cycles=0, picked=0, picked_warm=0, none_moving=0)
_top0 = None
_rb0 = None
_cap = {}


def _rb(x0, Us, *rest):
    _cap['Us'] = Us
    return _rb0(x0, Us, *rest)


def plan(self, x0, u_prev, i0, mode):
    out = _top0(self, x0, u_prev, i0, mode)
    if float(x0[3]) >= V_STOP:
        return out
    tr = np.asarray(out['traj'])
    k = min(self.nblk, tr.shape[0] - 1)
    a_first = float(np.asarray(out['u'], float).reshape(-1, 2)[0, 1])   # the input actually applied this cycle
    if tr[k, 3] >= V_GO and a_first >= A_GO:
        return out                                           # the chosen plan moves off now
    STATS['standing_cycles'] += 1
    Us = _cap.get('Us')
    if Us is None or Us.shape[0] != self.M:
        return out
    feas = np.maximum(0.0, -self.sG).max(axis=1) <= self.feas_tol
    v25 = self.sT[:, k, 3]
    a0 = np.asarray(Us, float).reshape(self.M, -1, 2)[:, 0, 1]
    prog = np.hypot(self.sT[:, -1, 0] - self.sT[:, 0, 0], self.sT[:, -1, 1] - self.sT[:, 0, 1])
    movers = np.nonzero(feas & (v25 >= V_GO) & (a0 >= A_GO) & (prog >= MIN_PROGRESS))[0]
    if len(movers) == 0:
        STATS['none_moving'] += 1
        return out
    m = int(movers[np.argmin(self.sJ[movers])])
    U = np.asarray(Us[m], float).reshape(Us.shape[1], 2)
    if U.shape[0] == self.N:                                 # warm-start samples: one input per prediction step
        steps = U.copy()
        blocks = steps.reshape(self.nb, self.nblk, 2).mean(axis=1)
    else:                                                    # base-planner samples: one input per block
        blocks = U.reshape(self.nb, 2)
        steps = np.repeat(blocks, self.nblk, axis=0)
    self.prev = blocks.ravel().copy()
    self.plan_steps = steps.copy()
    pw = getattr(self, 'pw', None)
    if pw is not None:                                       # the warm start continues from the moving plan
        pw['U'] = steps.copy()
        if 'x_end' in pw:
            pw['x_end'] = self.sT[m][-1].copy()
        STATS['picked_warm'] += 1
    STATS['picked'] += 1
    out = dict(out)
    out.update(u=steps.copy() if pw is not None else blocks.copy(), J=float(self.sJ[m]),
               viol=float(np.maximum(0.0, -self.sG[m]).max()), clear_min=float(self.sG[m][:self.N].min() + self.cfgv[4]),
               traj=self.sT[m].copy(), status=out['status'] + '+sp')
    return out


def install_capture():
    """before passwarm: keep the sampled inputs of every batch rollout (base planner and warm start)."""
    global _rb0
    _rb0 = P.rollout_batch
    P.rollout_batch = _rb


def install_top():
    """after passwarm: wrap the outermost plan()."""
    import atexit
    global _top0
    _top0 = P.SamplingPlanner.plan
    P.SamplingPlanner.plan = plan
    atexit.register(lambda: print(f"stand pick: {STATS}", flush=True))
