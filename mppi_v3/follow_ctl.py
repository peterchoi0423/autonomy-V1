"""Overtake phase without MPPI in 'follow' (run.py --follow-ctl).

Why (2026-12-07): in the MPPI 'follow' group the opponent speed only capped the nominal input; the cost still tracked
the full speed profile (v_weight 4), so the chosen plan ran 1-3 m/s faster than the opponent, drew alongside where no
pass was allowed and ended with no feasible sample (all overtake-eval collisions happened in 'follow').

While the overtake decider returns sample groups (opponent within range):
  1. commit: the last applied plan was a pass group and the opponent is within (-behind, COMMIT_GAP) along the line
     -> that pass side is kept even if the decider dropped it (no follow in the middle of a pass).
  2. pass groups available -> MPPI with the pass groups only; a feasible result (status mppi / best_sample) is applied.
  3. otherwise the follow controller (deterministic):
       lateral : pure pursuit on the ego's own static-obstacle waypoints (wpsimple.follow_path: walls + seen boxes,
                 the mode's side / gap check; the opponent is ignored laterally)
       speed   : target = clip(v_opp + K_GAP (gap - D0 - TH v), 0, waypoint speed), gap = bumper gap along the line
                 (centre distance - car length), v_opp = estimated speed along the line
     the input sequence (one (steer, accel) per block, like the nominal) is checked with the planner's rollout
     (walls / obstacles / predicted opponent / speed bound) and applied if feasible.
  4. follow plan infeasible -> MPPI with the follow group (previous behaviour).
"""
import math
import time

import numpy as np

import mode as MD
import wpsimple as W

COMMIT_GAP = 1.0    # [m] centre gap along the line below which a started pass is kept
D0 = 0.6            # [m] bumper gap kept at standstill
TH = 0.3            # [s] time headway
K_GAP = 1.0         # [1/s] gap error -> speed


class FollowCtl:
    def __init__(self, cfg):
        self.cfg = cfg
        self.oc = cfg['opponent']
        self.car_l = float(cfg['vehicle']['length'])
        self.car_w = float(cfg['vehicle']['width'])
        self.last = None
        self.stats = dict(pass_mppi=0, pass_fail=0, follow_ctl=0, follow_bad=0, commit=0)

    def plan(self, drv, x0, u_prev, i0, groups, s_e, opp_pred):
        pl, ref = drv.planner, drv.ref
        est = drv.tracker.est
        s_o, d_o = ref.to_frenet(float(opp_pred[0, 0]), float(opp_pred[0, 1]), s_hint=s_e)
        gap = float(ref.ds_wrap(s_o, s_e))
        v_o = max(est['v'] * math.cos(est['psi'] - float(ref.yaw(s_o))), 0.0)
        follow = groups[0]
        passes = [g for g in groups if g['name'].startswith('pass_')]
        if (self.last or '').startswith('pass_') and -self.oc['behind'] < gap < COMMIT_GAP \
                and not any(g['name'] == self.last for g in passes):
            gs, _ = MD.overtake_groups(ref, follow, s_e, s_o, d_o, v_o, pl.T, self.oc, drv.cfg['mode'], self.car_w,
                                       self.car_l, float(self.oc['clearance']), sides=(self.last[5:],))
            passes = [g for g in gs if g['name'] == self.last]
            self.stats['commit'] += 1
        if passes:
            out = pl.plan(x0, u_prev, i0, passes)
            if out['status'] in ('mppi', 'best_sample'):
                self.stats['pass_mppi'] += 1
                self.last = out['group']
                return out
            self.stats['pass_fail'] += 1
        out = self._follow(drv, x0, u_prev, i0, follow, gap, v_o)
        if out is None:
            self.stats['follow_bad'] += 1
            out = pl.plan(x0, u_prev, i0, [follow])
        else:
            self.stats['follow_ctl'] += 1
        self.last = out['group']
        return out

    def _follow(self, drv, x0, u_prev, i0, follow, gap, v_o):
        t0 = time.perf_counter()
        pl = drv.planner
        x0 = np.asarray(x0, float)
        wx, wy, vlim = W.follow_path(pl, x0, i0, dict(follow))
        v = float(x0[3])
        v_t = v_o + K_GAP * ((gap - self.car_l) - D0 - TH * v)
        vf = np.clip(np.minimum(vlim, v_t), 0.0, None)
        U = np.zeros((pl.nb, 2))
        W._pursuit_nb(x0, np.asarray(pl.p, float), int(pl.nb), int(pl.nblk), int(pl.nsub), float(pl.h), float(pl.dt),
                      float(pl.dmax), float(pl.amax), U, np.ascontiguousarray(wx), np.ascontiguousarray(wy),
                      np.ascontiguousarray(vf, dtype=float))
        if W.FIT:
            W._fit_nb(x0, np.asarray(pl.p, float), int(pl.nb), int(pl.nblk), int(pl.nsub), float(pl.h), float(pl.dmax),
                      U, np.ascontiguousarray(wx), np.ascontiguousarray(wy), W.FIT_K, W.FIT_R)
        steps = np.repeat(U, pl.nblk, axis=0)
        pl.x0, pl.u_prev, pl.i0 = x0, np.asarray(u_prev, float), int(i0)
        (J, g, traj), _ = pl.with_allowance(x0, lambda: pl._eval_steps(steps))
        viol = float(np.max(np.maximum(0.0, -g)))
        if viol > pl.feas_tol:
            return None
        pl.prev = U.ravel().copy()
        pl.plan_steps = steps
        pl.prev_group = 'follow'
        W.note_applied(pl, steps, 'mppi')
        ms = (time.perf_counter() - t0) * 1e3
        return dict(u=U, J=float(J), viol=viol, clear_min=float(np.min(g[:pl.N]) + pl.cfgv[4]), traj=traj,
                    status='follow_ctl', start='follow', group='follow', iters=0, rollouts=1, ms=ms,
                    timing=dict(follow_ctl_ms=ms), ess=0.0, n_feasible=1, nominal_traj=traj,
                    sample_trajs=np.zeros((0, pl.N + 1, 2)), nominal_u=U.copy(), n_inclip=0, n_vclip=0, n_vviol=0,
                    n_wviol=0, v_target=float(min(v_t, float(vlim[0]))))
