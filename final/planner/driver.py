"""Ego software stack for one control cycle (simulator independent): Driver.step(t, state, scan) -> planner output.

  1. perception : LiDAR returns farther than perception.wall_assoc from the known walls = static obstacle cells;
                  they are added to the planner's distance field (whole-map field patched incrementally, or a
                  local window per cycle) and to the mode selector.
  2. decision   : mode.ModeSelector (normal / avoid) and, with an opponent, opponent_est (visibility, estimate,
                  CTRV prediction -> planner constraint) + mode.OvertakeDecider (follow / pass groups).
  3. planning   : planner.SamplingPlanner.plan(state, previous input, mode).
The simulator (run.py) supplies the ego state, the scan and, with an opponent, its true pose (ideal detection).
"""
import math
import time

import numpy as np
from scipy.ndimage import distance_transform_edt

from mode import ModeSelector, OvertakeDecider
from opponent_est import OpponentTracker, opponent_visible


class Driver:
    def __init__(self, cfg, ref, planner, occ_static, wall_dist, res, ox, oy, scan_angles):
        """occ_static / wall_dist: known (obstacle-free) map occupancy and its distance field, row 0 = y = oy."""
        veh, pl = cfg['vehicle'], cfg['planner']
        self.cfg, self.ref, self.planner = cfg, ref, planner
        self.per = cfg['perception']
        self.occ_static, self.wall_dist = occ_static, wall_dist
        self.res, self.ox, self.oy = res, ox, oy
        self.angles = scan_angles
        self.observed = np.zeros_like(occ_static)               # static obstacle cells seen so far
        # D) whole-map distance field: walls computed once, observed obstacles patched in incrementally
        self.global_field = pl.get('distance_field', 'local') == 'global'
        if self.global_field:
            self.cap = float(pl.get('obstacle_dist_cap', 2.0))
            self.rc = int(math.ceil(self.cap / res))
            self.field = wall_dist.copy()                        # min(dist to walls, dist to observed obstacles)
            self.obs_dist = np.full(occ_static.shape, self.cap)
        self.modes = ModeSelector(ref, cfg['mode'], veh['width'], pl['clearance'])
        self.s_hint = None
        self.oc = oc = cfg.get('opponent')
        if oc:
            self.tracker = OpponentTracker(oc['est_window'], oc['coast'])
            planner.opp_geom[4] = float(oc['clearance'])
            planner.opt_batch[13] = planner.opt_full[13] = planner.opt[13] = float(oc['clearance'])
            self.n_chk = planner.N * planner.nsub + 1
            self.s_hint_o = None                                 # opponent's s on the reference line (set by caller)
            self.overtake = OvertakeDecider(ref, oc, cfg['mode'], veh['width'], veh['length'], 0.5 * res, planner.T)

    def _patch_field(self, ci_new, cj_new):
        """exact (capped) obstacle distances around the new cells: any obstacle cell within `cap` of
        a point in the inner box lies inside the outer box, so the patch EDT is exact there."""
        rc, res = self.rc, self.res
        H_, W_ = self.occ_static.shape
        i0_, i1_ = max(ci_new.min() - rc, 0), min(ci_new.max() + rc + 1, W_)
        j0_, j1_ = max(cj_new.min() - rc, 0), min(cj_new.max() + rc + 1, H_)
        a0_, a1_ = max(i0_ - rc, 0), min(i1_ + rc, W_)
        b0_, b1_ = max(j0_ - rc, 0), min(j1_ + rc, H_)
        sub = self.observed[b0_:b1_, a0_:a1_]
        d = distance_transform_edt(~sub) * res
        inner = d[j0_ - b0_:j1_ - b0_, i0_ - a0_:i1_ - a0_]
        self.obs_dist[j0_:j1_, i0_:i1_] = np.minimum(self.cap, inner)
        self.field[j0_:j1_, i0_:i1_] = np.minimum(self.wall_dist[j0_:j1_, i0_:i1_], self.obs_dist[j0_:j1_, i0_:i1_])

    def step(self, t, x_pl, scan, u_prev, opp_pose=None):
        """one control cycle.
        x_pl = [X, Y, psi, v, beta, r, delta]; scan = LiDAR ranges; u_prev = last applied input;
        opp_pose = (x, y, theta) of the opponent (ideal pose; only its visibility comes from the scan).
        -> (planner output dict, info dict: s, d, i0, mode, plan_mode, edt_ms, mode_ms, plan_call_ms, cycle_ms,
            opp (log fields), opp_pred)
        Computation time of the cycle (design document 1.4: distance field update + mode selection + planning):
          edt_ms       distance field update with the new cells,
          mode_ms      static mode (normal / avoid) + opponent prediction + overtake / follow decision,
          plan_call_ms the planning call (MPPI or follow controller, incl. its re-plans),
          cycle_ms     = edt_ms + mode_ms + plan_call_ms.
        Perception is not counted: LiDAR -> new cells, ego Frenet pose, opponent visibility and state estimate."""
        ref, planner, per, oc = self.ref, self.planner, self.per, self.oc
        res, ox, oy = self.res, self.ox, self.oy
        X, Y, psi = float(x_pl[0]), float(x_pl[1]), float(x_pl[2])
        # ---- 1. perception: new static obstacle cells -> distance field
        rng = np.asarray(scan)
        sel = rng < per['range']
        px = X + rng[sel] * np.cos(psi + self.angles[sel])
        py = Y + rng[sel] * np.sin(psi + self.angles[sel])
        if oc:          # returns from the opponent car are not static obstacles (opponent pose: ideal)
            far = np.hypot(px - opp_pose[0], py - opp_pose[1]) > oc['scan_exclude_r']
            px, py = px[far], py[far]
        ci = ((px - ox) / res).astype(int)
        cj = ((py - oy) / res).astype(int)
        ok = (ci >= 0) & (cj >= 0) & (ci < self.occ_static.shape[1]) & (cj < self.occ_static.shape[0])
        ci, cj = ci[ok], cj[ok]
        new = (self.wall_dist[cj, ci] > per['wall_assoc']) & ~self.observed[cj, ci]
        self.observed[cj[new], ci[new]] = True
        t_edt = time.perf_counter()
        if self.global_field:
            if new.any():
                self._patch_field(ci[new], cj[new])
            planner.set_distance_field(self.field, ox, oy, res)
        else:
            planner.build_local_edt(X, Y, self.occ_static | self.observed, res, ox, oy)
        t_edt = (time.perf_counter() - t_edt) * 1e3
        s_e, d_e = ref.to_frenet(X, Y, s_hint=self.s_hint)
        self.s_hint = s_e
        i0 = int(round(s_e / ref.grid_ds)) % len(ref.gs)
        # ---- 2. decision: static obstacle mode, opponent estimate + overtake groups
        t_mode = time.perf_counter()
        self.modes.add_cells(np.column_stack([ox + (ci[new] + 0.5) * res, oy + (cj[new] + 0.5) * res]))
        if self.cfg['mode'].get('lock_side', False) or self.cfg['mode'].get('view_test', False):     # every beam (angle order): range, hit point, wall / obstacle
            hx = X + rng * np.cos(psi + self.angles)
            hy = Y + rng * np.sin(psi + self.angles)
            hi = ((hx - ox) / res).astype(int)
            hj = ((hy - oy) / res).astype(int)
            inb = sel & (hi >= 0) & (hj >= 0) & (hi < self.occ_static.shape[1]) & (hj < self.occ_static.shape[0])
            typ = np.zeros(len(rng), np.int8)
            typ[inb] = np.where(self.wall_dist[hj[inb], hi[inb]] > per['wall_assoc'], 2, 1)
            self.modes.set_scan(rng, hx, hy, typ)
        mode = self.modes.select(s_e, d_e)
        t_mode = (time.perf_counter() - t_mode) * 1e3
        plan_mode, orow, opp_pred = mode, {}, None
        if oc:
            tracker = self.tracker
            xo_t, yo_t, tho_t = float(opp_pose[0]), float(opp_pose[1]), float(opp_pose[2])
            seen = opponent_visible((X, Y, psi), (xo_t, yo_t), rng, self.angles, oc['detect_range'], oc['occlusion_tol'])
            if seen:
                tracker.update(t, xo_t, yo_t)
            else:
                tracker.hist = []                           # a new track starts at the next sighting
            s_o_t, d_o_t = ref.to_frenet(xo_t, yo_t, s_hint=self.s_hint_o)
            self.s_hint_o = s_o_t
            orow = dict(opp_visible=seen, opp_s=s_o_t, opp_d=d_o_t, opp_gap=float(ref.ds_wrap(s_o_t, s_e)),
                        opp_x=xo_t, opp_y=yo_t, opp_th=tho_t, psi=psi, opp_group_active=False)
            t_dec = time.perf_counter()                     # opponent prediction + overtake decision (mode selection)
            if tracker.valid(t):
                pred = tracker.predict(t, self.n_chk, planner.h)
                planner.set_opponent(pred)
                opp_pred = pred
                est = tracker.est
                s_o, d_o = ref.to_frenet(float(pred[0, 0]), float(pred[0, 1]), s_hint=s_o_t)
                orow.update(opp_v_est=est['v'], opp_psi_err=math.remainder(est['psi'] - tho_t, 2 * math.pi),
                            opp_pos_err=math.hypot(pred[0, 0] - xo_t, pred[0, 1] - yo_t), opp_w_est=est['w'])
                plan_mode = self.overtake.decide(t, mode, s_e, s_o, d_o, pred, est, self.modes.cells_sd, self.n_chk, orow)
            else:
                planner.set_opponent(None)
            t_mode += (time.perf_counter() - t_dec) * 1e3
        # ---- 3. planning (follow_ctl.py: overtake phase with a deterministic follow controller, run.py --follow-ctl)
        t_plan = time.perf_counter()
        if getattr(self, 'follow_ctl', None) is not None and isinstance(plan_mode, list) and opp_pred is not None:
            out = self.follow_ctl.plan(self, x_pl, u_prev, i0, plan_mode, s_e, opp_pred)
        else:
            out = planner.plan(x_pl, u_prev, i0, plan_mode)
        t_plan = (time.perf_counter() - t_plan) * 1e3
        info = dict(s=s_e, d=d_e, i0=i0, mode=mode, plan_mode=plan_mode, edt_ms=t_edt, mode_ms=t_mode,
                    opp=orow, opp_pred=opp_pred)
        info.update(plan_call_ms=t_plan, cycle_ms=t_edt + t_mode + t_plan)
        return out, info
