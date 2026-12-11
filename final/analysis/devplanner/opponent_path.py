"""Scripted opponent for the overtake evaluation: a fixed closed path per obstacle layout, followed by pure pursuit.

Why (2026-12-07): the follow-the-gap opponent ran into boxes / walls on 3 of the 5 overtake layouts (gym stops, stuck
for seconds), so the evaluation mostly measured a stalled car. The opponent must still not drive the raceline (the
ego predicts a car returning to the raceline, and that prediction is meant to be wrong), so its path is the track
CENTRE line, pushed around the boxes:

  make_path(ref, edt, ...):
    1. d_c(s) = middle between the walls (ray widths of the reference line), on the 0.05 m reference grid.
    2. per box (ref frame centre sb, db; 0.5 m square): of the sides with a gap >= car width + 0.24 m the one needing
       less shift from the reference line (the opponent starts on it), else the wider one; requirement
       d >= db + 0.25 + half width + BOX_CLEAR (left) or <= db - ... (right) over the box +- (half length + 0.1) m,
       reached / released by quintic ramps of length max(RAMP_MIN, sqrt(5.77 offset / KAPPA_RAMP)).
    3. d(s) = d_c pushed by the requirements, periodic moving average.
    4. Cartesian relaxation on the true distance field (walls + boxes): where the car body (rectangle points,
       heading = path tangent) is closer than BODY_CLEAR, the point moves along the field gradient; smoothing
       after every round.
    5. speed = min(speed_factor x reference profile, sqrt(A_LAT / |kappa|)), forward / backward accel passes.
  PathOpponent.step(x, y, yaw, v) -> (steering, speed command) by pure pursuit (look-ahead max(LD_MIN, LD_T v)).
"""
import math

import numpy as np

HALF_L, HALF_W = 0.29, 0.155        # gym default car 0.58 x 0.31 m (pose = car centre)
BOX_CLEAR = 0.20                    # lateral clearance body <-> box wanted by the requirement [m]
BODY_CLEAR = 0.15                   # body clearance kept by the relaxation [m]
KAPPA_RAMP = 0.3
RAMP_MIN = 1.5
SMOOTH = 0.5                        # moving-average half width [m]
A_LAT = 4.0
A_LON = 3.0
LD_MIN, LD_T = 0.5, 0.2
WHEELBASE = 0.33


def _quintic(u):
    u = np.clip(u, 0.0, 1.0)
    return u ** 3 * (10 - 15 * u + 6 * u ** 2)


def _smooth_periodic(a, hw):
    k = np.ones(2 * hw + 1) / (2 * hw + 1)
    return np.convolve(np.r_[a[-hw:], a, a[:hw]], k, mode='valid')


def _bilinear(edt, ox, oy, res, x, y):
    fx = (x - ox) / res - 0.5
    fy = (y - oy) / res - 0.5
    i0 = np.clip(np.floor(fx).astype(int), 0, edt.shape[1] - 2)
    j0 = np.clip(np.floor(fy).astype(int), 0, edt.shape[0] - 2)
    tx, ty = fx - i0, fy - j0
    return ((1 - tx) * (1 - ty) * edt[j0, i0] + tx * (1 - ty) * edt[j0, i0 + 1]
            + (1 - tx) * ty * edt[j0 + 1, i0] + tx * ty * edt[j0 + 1, i0 + 1])


BODY = np.array([(bx, by) for bx in np.linspace(-HALF_L, HALF_L, 7) for by in (-HALF_W, 0.0, HALF_W)])


def body_clearance(edt, ox, oy, res, x, y, th):
    """min distance field value over the body points (minus half a cell) per pose."""
    c, s = np.cos(th)[:, None], np.sin(th)[:, None]
    px = x[:, None] + BODY[None, :, 0] * c - BODY[None, :, 1] * s
    py = y[:, None] + BODY[None, :, 0] * s + BODY[None, :, 1] * c
    return _bilinear(edt, ox, oy, res, px, py).min(axis=1) - 0.5 * res


def make_path(ref, boxes_xy, edt, ox, oy, res, vprof, speed_factor, rounds=80):
    """-> dict(x, y, v, s_ref, d, kappa, clear) closed path on the reference grid."""
    gs = ref.gs
    n = len(gs)
    wr, wl = ref.d_bounds(gs)
    d_c = _smooth_periodic(0.5 * (np.asarray(wr) + np.asarray(wl)), int(round(1.0 / ref.grid_ds)))
    lb, ub = np.full(n, -np.inf), np.full(n, np.inf)
    sides = []
    for bx, by in boxes_xy:
        sb, db = ref.to_frenet(bx, by)
        wr_b, wl_b = ref.d_bounds(sb)
        gap_l, gap_r = float(wl_b) - (db + 0.25), (db - 0.25) - float(wr_b)
        # the sides the car fits through with margin: the one needing less shift from the reference line (the
        # opponent starts on it, >= 2 m before a box); none fits with margin -> the wider gap
        need_ = 0.25 + HALF_W + BOX_CLEAR
        fit = [sd for sd, g in (('left', gap_l), ('right', gap_r)) if g >= 2 * HALF_W + 2 * 0.12]
        side = (min(fit, key=lambda sd: abs(db + need_ if sd == 'left' else db - need_)) if fit
                else ('left' if gap_l >= gap_r else 'right'))
        sides.append((round(float(sb), 2), side, round(gap_l, 2), round(gap_r, 2)))
        need = 0.25 + HALF_W + BOX_CLEAR
        target = db + need if side == 'left' else db - need
        rel = np.asarray(ref.ds_wrap(gs, sb), float)           # s relative to the box centre
        a_, b_ = -0.25 - HALF_L - 0.1, 0.25 + HALF_L + 0.1
        L = max(RAMP_MIN, math.sqrt(5.77 * max(abs(target - float(np.interp(sb, gs, d_c))), 1e-3) / KAPPA_RAMP))
        sig = np.minimum(_quintic((rel - (a_ - L)) / L), 1.0 - _quintic((rel - b_) / L))
        req = d_c + sig * (target - d_c)
        if side == 'left':
            lb = np.maximum(lb, np.where(sig > 0, req, -np.inf))
        else:
            ub = np.minimum(ub, np.where(sig > 0, req, np.inf))
    with np.errstate(invalid='ignore'):
        d = np.where(lb > ub, 0.5 * (lb + ub), np.clip(d_c, lb, np.maximum(lb, ub)))
    hw = int(round(SMOOTH / ref.grid_ds))
    d = _smooth_periodic(d, hw)
    x, y = ref.to_cartesian(gs, d)
    x, y = np.asarray(x, float), np.asarray(y, float)
    for _ in range(rounds):                                     # push the body out of the walls / boxes
        th = np.arctan2(np.roll(y, -1) - np.roll(y, 1), np.roll(x, -1) - np.roll(x, 1))
        cl = body_clearance(edt, ox, oy, res, x, y, th)
        bad = cl < BODY_CLEAR
        if not bad.any():
            break
        e = 0.05
        gx = (_bilinear(edt, ox, oy, res, x + e, y) - _bilinear(edt, ox, oy, res, x - e, y)) / (2 * e)
        gy = (_bilinear(edt, ox, oy, res, x, y + e) - _bilinear(edt, ox, oy, res, x, y - e)) / (2 * e)
        gn = np.maximum(np.hypot(gx, gy), 1e-6)
        step = np.where(bad, 0.5 * (BODY_CLEAR - cl), 0.0)
        x, y = x + step * gx / gn, y + step * gy / gn
        x, y = _smooth_periodic(x, hw // 2), _smooth_periodic(y, hw // 2)
    th = np.arctan2(np.roll(y, -1) - np.roll(y, 1), np.roll(x, -1) - np.roll(x, 1))
    cl = body_clearance(edt, ox, oy, res, x, y, th)
    ds = np.hypot(np.diff(np.r_[x, x[0]]), np.diff(np.r_[y, y[0]]))
    dth = np.diff(np.unwrap(np.r_[th, th[0]]))
    kap = _smooth_periodic(dth / np.maximum(ds, 1e-4), 3)
    v = np.minimum(speed_factor * np.asarray(vprof, float), np.sqrt(A_LAT / np.maximum(np.abs(kap), 1e-3)))
    for _ in range(2):                                          # closed loop: two sweeps each way
        for i in range(n - 1, -1, -1):
            j = (i + 1) % n
            v[i] = min(v[i], math.sqrt(v[j] ** 2 + 2 * A_LON * ds[i]))
        for i in range(n):
            j = (i - 1) % n
            v[i] = min(v[i], math.sqrt(v[j] ** 2 + 2 * A_LON * ds[j]))
    return dict(x=x, y=y, v=v, d=d, kappa=kap, clear=cl, sides=sides)


class PathOpponent:
    """pure pursuit on a closed path (x, y, v arrays); the speed command is the path speed at the nearest point."""

    def __init__(self, x, y, v, steer_max=0.4189):
        self.x, self.y, self.v = np.asarray(x, float), np.asarray(y, float), np.asarray(v, float)
        self.n = len(self.x)
        self.ds = float(np.mean(np.hypot(np.diff(self.x), np.diff(self.y))))
        self.i = None
        self.steer_max = steer_max

    def step(self, X, Y, yaw, v):
        if self.i is None:
            self.i = int(np.argmin((self.x - X) ** 2 + (self.y - Y) ** 2))
        else:
            w = (self.i + np.arange(-20, 80)) % self.n
            self.i = int(w[np.argmin((self.x[w] - X) ** 2 + (self.y[w] - Y) ** 2)])
        Ld = max(LD_MIN, LD_T * max(v, 0.0))
        j = (self.i + int(round(Ld / self.ds))) % self.n
        rx, ry = X - 0.5 * WHEELBASE * math.cos(yaw), Y - 0.5 * WHEELBASE * math.sin(yaw)   # ~ rear axle
        alpha = math.atan2(self.y[j] - ry, self.x[j] - rx) - yaw
        alpha = (alpha + math.pi) % (2 * math.pi) - math.pi
        Lr = math.hypot(self.x[j] - rx, self.y[j] - ry)
        steer = math.atan2(2.0 * WHEELBASE * math.sin(alpha), max(Lr, 1e-3))
        return float(np.clip(steer, -self.steer_max, self.steer_max)), float(self.v[self.i])
