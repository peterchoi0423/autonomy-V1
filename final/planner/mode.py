"""Driving-mode decision (behaviour layer) for the sampling planner: which nominal input(s) to sample around.

ModeSelector     : static obstacles. normal = follow the reference line; avoid = shifted line through the centre of
                   a gap beside the nearest observed obstacle ahead (cells observed by the LiDAR). mode.side_rule:
                   'wider' = the wider gap; 'closer' = of the gaps >= car width + 2 x pass_clearance the one whose
                   centre is closer to the reference line (gap width otherwise ignored; none fits -> wider);
                   'ego' = like closer, but closer to the car's current lateral position d.
OvertakeDecider  : opponent ahead -> sample groups follow / pass_left / pass_right (pass sides checked against the
                   free width beside the opponent's predicted path, follow hold).
overtake_groups  : the group definitions (idea of examples/mpc_overtake: try both sides and keep a 'follow' option):
                   follow = base mode with the nominal speed capped at the opponent's speed,
                   pass_left / pass_right = shifted line beside the opponent's lateral position.
pass_gaps        : free lateral width left / right of the opponent's predicted path.
A mode is a dict(name, zone=(z0, z1, z2, z3), d_target, info[, vcap]) or a list of such dicts (sample groups);
SamplingPlanner.plan() takes it as input.
"""
import math

import numpy as np
from scipy.spatial import cKDTree


class ModeSelector:
    """normal / avoid from the observed obstacle cells (overtake: not implemented)."""

    def __init__(self, ref, cfg_mode, car_width, clearance):
        self.ref, self.c = ref, cfg_mode
        self.tree = cKDTree(np.column_stack([ref.gx, ref.gy]))
        self.half = car_width / 2 + clearance
        self.car_w = car_width
        self.pts = np.zeros((0, 2))
        self.lock = None            # mode.lock_side: dict(s = obstacle start on the line, side) once fully seen
        self._scan = None           # (ranges, hit x, hit y, type 0 none / 1 wall / 2 obstacle) of this cycle
        self.viewed = None          # mode.view_test: dict(s0, s1) of the obstacle whose face + side walls were seen

    def set_scan(self, rng, hx, hy, typ):
        """this cycle's LiDAR beams in angle order (index 0 = rightmost), for the lock_side view test."""
        self._scan = (rng, hx, hy, typ)

    def _edges_seen(self, s_ego, s_lo, s_hi, d_lo, d_hi):
        """(right, left): is that end of the obstacle's visible face confirmed in this scan? = the first beam past
        the outermost beam on the obstacle returns from a known WALL farther away than that edge (the beam passes
        beside the obstacle, the edge is not an occlusion and the wall beside the gap is seen)."""
        if self._scan is None:
            return False, False
        rng, hx, hy, typ = self._scan
        ob = np.nonzero(typ == 2)[0]
        if len(ob) == 0:
            return False, False
        ref = self.ref
        _, idx = self.tree.query(np.column_stack([hx[ob], hy[ob]]))
        dx, dy = hx[ob] - ref.gx[idx], hy[ob] - ref.gy[idx]
        cy, sy = np.cos(ref.gyaw[idx]), np.sin(ref.gyaw[idx])
        s_rel = ref.ds_wrap(ref.gs[idx] + dx * cy + dy * sy, s_ego)
        d = -dx * sy + dy * cy
        m = 0.15
        on = (s_rel > s_lo - m) & (s_rel < s_hi + m) & (d > d_lo - m) & (d < d_hi + m)
        if not on.any():
            return False, False
        box = set(ob[on].tolist())
        beyond = self.c.get('edge_beyond', 0.1)

        def seen(i_edge, step):
            j = i_edge + step
            while 0 <= j < len(rng) and j in box:
                j += step
            return 0 <= j < len(rng) and typ[j] == 1 and rng[j] > rng[i_edge] + beyond
        return seen(min(box), -1), seen(max(box), +1)

    def add_cells(self, xy):
        if len(xy):
            self.pts = np.unique(np.vstack([self.pts, xy]), axis=0)
            self._sd = None

    def cells_sd(self):
        """Frenet (s, d) of all observed obstacle cells (cached until new cells arrive)."""
        if getattr(self, '_sd', None) is None:
            if len(self.pts) == 0:
                self._sd = (np.zeros(0), np.zeros(0))
            else:
                ref = self.ref
                _, idx = self.tree.query(self.pts)
                dx, dy = self.pts[:, 0] - ref.gx[idx], self.pts[:, 1] - ref.gy[idx]
                cy, sy = np.cos(ref.gyaw[idx]), np.sin(ref.gyaw[idx])
                self._sd = (ref.wrap(ref.gs[idx] + dx * cy + dy * sy), -dx * sy + dy * cy)
        return self._sd

    def select(self, s_ego, d_ego=0.0):
        """d_ego = current lateral position of the car on the reference line (used by side_rule 'ego')."""
        c, ref = self.c, self.ref
        normal = dict(name='normal', zone=(0.0, 0.0, 0.0, 0.0), d_target=0.0, info='')
        if len(self.pts) == 0:
            return normal
        _, idx = self.tree.query(self.pts)
        dx, dy = self.pts[:, 0] - ref.gx[idx], self.pts[:, 1] - ref.gy[idx]
        cy, sy = np.cos(ref.gyaw[idx]), np.sin(ref.gyaw[idx])
        s = ref.gs[idx] + dx * cy + dy * sy
        d = -dx * sy + dy * cy
        s_rel = ref.ds_wrap(s, s_ego)
        ahead = (s_rel > -c['behind_margin']) & (s_rel < c['detect_range'])
        if not ahead.any():
            return normal
        s_rel, d = s_rel[ahead], d[ahead]
        s_n = s_rel.min()
        cl = s_rel <= s_n + c['cluster_len']
        s_lo, s_hi, d_lo, d_hi = s_rel[cl].min(), s_rel[cl].max(), d[cl].min(), d[cl].max()
        s_mid = s_ego + 0.5 * (s_lo + s_hi)
        wall_r, wall_l = ref.d_bounds(s_mid)
        gap = {'left': float(wall_l - d_hi), 'right': float(d_lo - wall_r)}
        d_c = {'left': 0.5 * (d_hi + float(wall_l)), 'right': 0.5 * (d_lo + float(wall_r))}   # gap centres
        wider = 'left' if gap['left'] >= gap['right'] else 'right'
        side, why = wider, 'wider'
        rule = c.get('side_rule', 'wider')
        # mode.lock_side: once the obstacle's face and the walls on both sides are seen, the side chosen then is kept
        # until the obstacle is passed (unless that gap drops below car width + 2 x hard clearance)
        lock_on = c.get('lock_side', False)
        s0, s1 = float(ref.wrap(s_ego + s_lo)), float(ref.wrap(s_ego + s_hi))   # this cluster along the line
        lk = self.lock
        if lock_on and lk is not None and ref.ds_wrap(lk['s1'], s_ego) < -(c['behind_margin'] + 0.1):
            self.lock = lk = None                                   # its obstacle is behind: forget it
        # same obstacle = s ranges overlap (the cluster start moves while the obstacle is passed alongside)
        same = (lk is not None and ref.ds_wrap(s0, lk['s1']) <= 0.3 and ref.ds_wrap(s1, lk['s0']) >= -0.3)
        locked = lk['side'] if lock_on and same else None
        if locked:
            if ref.ds_wrap(s0, lk['s0']) < 0:
                lk['s0'] = s0
            if ref.ds_wrap(s1, lk['s1']) > 0:
                lk['s1'] = s1
        forced = None                                   # side switched by wpsimple's path check (--wp-gap-check)
        for f in (getattr(self, 'force', None) or ()):
            if ref.ds_wrap(s0, f['s1']) <= 0.3 and ref.ds_wrap(s1, f['s0']) >= -0.3:
                forced = f['side']
                break
        unlock = ''
        if locked and gap[locked] < 2.0 * self.half:
            unlock, locked, self.lock = f'; unlocked ({locked} {gap[locked]:.2f} < {2.0 * self.half:.2f})', None, None
        if locked:
            side, why = locked, 'locked'
        elif forced:
            side, why = forced, 'wp path check'
        elif rule in ('closer', 'ego'):
            # every gap the car fits through with pass_clearance on both sides counts the same; take the one whose
            # centre is nearer to the raceline (closer: |d_c|) or to the car's current lateral position
            # (ego: |d_c - d_ego|). Neither fits -> the wider gap as before.
            ref_d = float(d_ego) if rule == 'ego' else 0.0
            need = self.car_w + 2.0 * c.get('pass_clearance', 0.10)
            ok = [k for k in ('left', 'right') if gap[k] >= need]
            if ok:
                side = min(ok, key=lambda k: (abs(d_c[k] - ref_d), -gap[k]))
                why = ((f'{rule} dist L {abs(d_c["left"] - ref_d):.2f} R {abs(d_c["right"] - ref_d):.2f}'
                        + (f' from d {ref_d:+.2f}' if rule == 'ego' else ''))
                       if len(ok) == 2 else 'only fitting')
            else:
                why = f'none fits {need:.2f}, wider'
        if lock_on and not locked:
            seen_r, seen_l = self._edges_seen(s_ego, s_lo, s_hi, d_lo, d_hi)
            if seen_r and seen_l:
                self.lock = dict(s0=s0, s1=s1, side=side)
                why += '; LOCK'
            else:
                why += f'; view R{int(seen_r)} L{int(seen_l)}'
            why += unlock
        view_ok = False
        if c.get('view_test', False):   # passwarm --pw-view: both face ends + side walls seen once (latched per obstacle)
            vw = self.viewed
            if vw is not None and ref.ds_wrap(vw['s1'], s_ego) < -(c['behind_margin'] + 0.1):
                self.viewed = vw = None
            if vw is not None and ref.ds_wrap(s0, vw['s1']) <= 0.3 and ref.ds_wrap(s1, vw['s0']) >= -0.3:
                view_ok = True
                if ref.ds_wrap(s1, vw['s1']) > 0:
                    vw['s1'] = s1
            elif all(self._edges_seen(s_ego, s_lo, s_hi, d_lo, d_hi)):
                self.viewed, view_ok = dict(s0=s0, s1=s1), True
        oth = 'right' if side == 'left' else 'left'
        z1, z2 = s_lo - c['s_margin'], s_hi + c['s_margin']
        is_locked = bool(lock_on and self.lock is not None and (locked or '; LOCK' in why))
        return dict(name='avoid', zone=(z1 - c['ramp_len'], z1, z2, z2 + c['ramp_len']), d_target=d_c[side],
                    locked=is_locked, view_ok=view_ok, s_lo=float(s_lo), s_hi=float(s_hi), side=side,
                    cells=self.pts[ahead][cl],                      # x, y of the obstacle cluster (wpnom.py)
                    info=f'{side} gap {gap[side]:.2f} m (other {gap[oth]:.2f}; {why}), obstacle at +{s_lo:.1f} m')


class OvertakeDecider:
    """which overtake groups to sample while an opponent is ahead (follow / pass_left / pass_right).

    Active while the predicted opponent is within (-behind, overtake_range) along the reference line.
    With opponent.pass_gap_factor: a pass side is allowed only if the free width beside the opponent's predicted
    path (walls + observed static obstacles) is >= factor x car width; with no side allowed the ego only follows
    for follow_hold s and then decides again. The check is made while the opponent is still ahead (gap > car
    length); alongside, the current decision is kept (no hold started in the middle of a pass)."""

    def __init__(self, ref, cfg_o, cfg_mode, car_w, car_l, cell_half, T):
        self.ref, self.oc, self.cfg_mode = ref, cfg_o, cfg_mode
        self.car_w, self.car_l, self.cell_half, self.T = car_w, car_l, cell_half, T
        self.hold = dict(until=-1.0, sides=None, n=0)        # follow-hold state

    def decide(self, t, base_mode, s_e, s_o, d_o, pred, est, cells_sd, n_chk, orow):
        """-> planner mode (base_mode or the list of overtake groups); fills orow (log fields)."""
        ref, oc, hold = self.ref, self.oc, self.hold
        gap = float(ref.ds_wrap(s_o, s_e))
        if not (-oc['behind'] < gap < oc['overtake_range']):
            hold['sides'] = None
            return base_mode
        # speed along the raceline for the follow cap: v cos(heading - raceline yaw)
        v_along = est['v'] * math.cos(est['psi'] - float(ref.yaw(s_o)))
        sides = ('left', 'right')
        if oc.get('pass_gap_factor'):
            if t < hold['until']:
                sides = ()
            elif gap > self.car_l or hold['sides'] is None:
                k_ = np.linspace(0, n_chk - 1, 11).astype(int)
                sd = ref.to_frenet_many([float(pred[j, 0]) for j in k_], [float(pred[j, 1]) for j in k_], s_o)
                cs, cd = cells_sd()
                gap_l, gap_r = pass_gaps(ref, np.array([q[0] for q in sd]), np.array([q[1] for q in sd]),
                                         cs, cd, self.car_w, self.car_l, self.cell_half)
                need = oc['pass_gap_factor'] * self.car_w
                sides = tuple(n_ for n_, g_ in (('left', gap_l), ('right', gap_r)) if g_ >= need)
                orow.update(pass_gap_l=gap_l, pass_gap_r=gap_r)
                if not sides:
                    hold['until'] = t + oc['follow_hold']
                    hold['n'] += 1
            else:
                sides = hold['sides']
            hold['sides'] = sides
            orow['follow_hold'] = t < hold['until']
        plan_mode, _ = overtake_groups(ref, base_mode, s_e, s_o, d_o, v_along, self.T, oc, self.cfg_mode,
                                       self.car_w, self.car_l, float(oc['clearance']), sides)
        orow['opp_group_active'] = True
        return plan_mode


GAP_NOW = False     # run.py --gap-now: opponent band = its current d +- w/2 (not the min-max over the prediction)


def pass_gaps(ref, s_pred, d_pred, cells_s, cells_d, car_w, car_l, cell_half):
    """free lateral width [m] left and right of the opponent over its predicted path.

    Opponent band = [min d_pred - w/2, max d_pred + w/2] over the horizon (GAP_NOW: [d_pred[0] -+ w/2], the
    current lateral position; 2026-12-07, the min-max band over a 1 s prediction blocked passes that fit);
    s-range = predicted s span +- car_l/2.
    Boundaries: known walls (ref.d_bounds) and the static obstacle cells observed so far (cell centres
    -+ half a cell) inside that s-range, on the respective side of the band."""
    s0 = float(s_pred[0])
    rel = ref.ds_wrap(np.asarray(s_pred), s0)
    lo_s, hi_s = float(rel.min()) - car_l / 2, float(rel.max()) + car_l / 2
    ss = s0 + np.arange(lo_s, hi_s + 1e-9, 0.05)
    wall_r, wall_l = ref.d_bounds(ss)
    if GAP_NOW:
        o_lo, o_hi = float(d_pred[0]) - car_w / 2, float(d_pred[0]) + car_w / 2
    else:
        o_lo, o_hi = float(np.min(d_pred)) - car_w / 2, float(np.max(d_pred)) + car_w / 2
    left, right = float(np.min(wall_l)), float(np.max(wall_r))
    if len(cells_s):
        cr = ref.ds_wrap(cells_s, s0)
        inside = (cr >= lo_s) & (cr <= hi_s)
        cl = inside & (cells_d > o_hi)
        cr_ = inside & (cells_d < o_lo)
        if cl.any():
            left = min(left, float(cells_d[cl].min()) - cell_half)
        if cr_.any():
            right = max(right, float(cells_d[cr_].max()) + cell_half)
    return left - o_hi, o_lo - right


def overtake_groups(ref, base_mode, s_e, s_o, d_o, v_o, T, cfg_o, cfg_mode, car_w, car_l, clearance,
                    sides=('left', 'right')):
    """sample groups while the opponent is ahead: follow + pass_<side> for the allowed sides (see module doc)."""
    gap = float(ref.ds_wrap(s_o, s_e))
    follow = dict(base_mode, name='follow', vcap=max(v_o, 0.0))
    lat = car_w + clearance + cfg_o['lat_margin']               # centre-to-centre lateral offset when alongside
    wall_r, wall_l = ref.d_bounds(s_o)
    edge = car_w / 2 + clearance
    z1 = gap - car_l - cfg_mode['s_margin']
    z2 = gap + max(v_o, 0.0) * T + car_l + cfg_mode['s_margin']
    zone = (z1 - cfg_mode['ramp_len'], z1, z2, z2 + cfg_mode['ramp_len'])
    out = [follow]
    for name, sgn, lim in (('pass_left', 1.0, float(wall_l) - edge), ('pass_right', -1.0, float(wall_r) + edge)):
        if name[5:] not in sides:
            continue
        d_t = d_o + sgn * lat
        d_t = min(d_t, lim) if sgn > 0 else max(d_t, lim)
        out.append(dict(name=name, zone=zone, d_target=d_t, info=f'{name} d_t {d_t:+.2f}'))
    return out, gap
