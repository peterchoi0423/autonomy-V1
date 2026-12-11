"""Ego-side perception of the opponent car: LiDAR visibility gate, state estimate and prediction.

opponent_visible  : True if the opponent is inside the scan FOV, within range and not hidden by a wall
                    (pose itself ideal; from examples/mpc_overtake/prediction.py).
OpponentTracker   : estimate of the opponent's speed, heading and yaw rate from its observed positions
                    (quadratic least-squares fit of x(t), y(t) over a short window), prediction with the
                    CTRV model (constant turn rate and velocity) at every collision-check time of the horizon.
                    set_line() (run.py --opp-pred-rl LD, 2026-12-07): instead of CTRV, a kinematic rollout from the
                    estimated pose at constant speed that steers by pure pursuit to the point LD ahead on the ego's
                    reference line (raceline) -- 'converges to the raceline' (design doc). Offline on the 50 path-
                    opponent runs: 1 s error mean / p95 91.7 / 202 cm (CTRV) -> 56.3 / 99.5 cm (LD 1.5 m).
"""
import math

import numpy as np
from numba import njit


def opponent_visible(ego_pose, opp_pose, scan, scan_angles, det_range, occl_tol):
    """True if the opponent is inside the scan FOV, within det_range and not hidden by a wall.

    Pose itself is taken as exactly known (ideal assumption); the scan only decides
    whether the ego 'sees' the opponent: the beam pointing at the opponent centre must
    return at least (distance - occl_tol), i.e. it hit the opponent (or beyond), not a wall.
    """
    ex, ey, eyaw = ego_pose
    dx, dy = opp_pose[0] - ex, opp_pose[1] - ey
    dist = math.hypot(dx, dy)
    if dist > det_range:
        return False
    bearing = math.remainder(math.atan2(dy, dx) - eyaw, 2 * math.pi)
    if bearing < scan_angles[0] or bearing > scan_angles[-1]:
        return False
    i = int(round((bearing - scan_angles[0]) / (scan_angles[1] - scan_angles[0])))
    return bool(scan[i] >= dist - occl_tol)


class OpponentTracker:
    def __init__(self, window=0.1, coast=0.5):
        self.window, self.coast = window, coast
        self.hist = []                       # [(t, x, y)]
        self.est = None                      # dict(t, x, y, v, psi, w)
        self.line = None                     # set_line(): raceline-convergence prediction instead of CTRV

    def set_line(self, ref, ld, kmax):
        """ref: ReferenceLine (dense grid gx, gy, grid_ds); ld: look-ahead along it [m]; kmax: max curvature [1/m]"""
        self.line = ref
        self.gx, self.gy = np.asarray(ref.gx, float), np.asarray(ref.gy, float)
        self.ng = len(self.gx)
        self.ld_n = int(round(ld / ref.grid_ds))
        self.kmax = float(kmax)
        self.win = np.arange(-20, 61)
        # compile the numba prediction now (cache=True), so no control cycle pays for it
        _predict_line_nb(self.gx, self.gy, self.win, self.ng, self.ld_n, self.kmax,
                         float(self.gx[0]), float(self.gy[0]), 0.0, 1.0, 0.0, 0.01, 2, 0.025)

    def update(self, t, x, y):
        self.hist = [h for h in self.hist if h[0] >= t - self.window - 1e-9] + [(t, x, y)]
        if len(self.hist) >= 3 and self.hist[-1][0] - self.hist[0][0] > 0.04:
            H = np.array(self.hist)
            tau = H[:, 0] - t
            A = np.column_stack([np.ones_like(tau), tau, tau ** 2])
            cx = np.linalg.lstsq(A, H[:, 1], rcond=None)[0]
            cy = np.linalg.lstsq(A, H[:, 2], rcond=None)[0]
            vx, vy, ax, ay = cx[1], cy[1], 2 * cx[2], 2 * cy[2]
            v = math.hypot(vx, vy)
            psi = math.atan2(vy, vx) if v > 0.2 else (self.est['psi'] if self.est else 0.0)
            w = (vx * ay - vy * ax) / (v * v) if v > 0.5 else 0.0
            self.est = dict(t=t, x=float(cx[0]), y=float(cy[0]), v=v, psi=psi, w=w)

    def lost(self):
        self.hist = []

    def valid(self, t):
        return self.est is not None and t - self.est['t'] <= self.coast + 1e-9

    def _nearest(self, x, y, i):
        if i is None:
            return int(np.argmin((self.gx - x) ** 2 + (self.gy - y) ** 2))
        idx = (i + self.win) % self.ng
        return int(idx[np.argmin((self.gx[idx] - x) ** 2 + (self.gy[idx] - y) ** 2)])

    def _predict_line(self, t_now, n, h):
        """poses (x, y, psi) at t_now + j h: constant speed, pure pursuit to the reference line point ld ahead
        (numba version of _predict_line_py below, same steps in the same order)."""
        e = self.est
        return _predict_line_nb(self.gx, self.gy, self.win, self.ng, self.ld_n, self.kmax,
                                float(e['x']), float(e['y']), float(e['psi']), float(e['v']), float(e['t']),
                                float(t_now), int(n), float(h))

    def _predict_line_py(self, t_now, n, h):
        """reference: the original pure-python prediction (about 6 ms per call), kept for checks"""
        e = self.est
        x, y, psi, v = e['x'], e['y'], e['psi'], max(e['v'], 0.0)
        out = np.zeros((n, 3))
        i = None
        sub_h = min(h, 0.0125)
        for j in range(n):
            dt_tot = (t_now - e['t']) if j == 0 else h
            m = max(1, int(math.ceil(dt_tot / sub_h - 1e-9)))
            dt = dt_tot / m
            for _ in range(m if dt_tot > 0 else 0):
                i = self._nearest(x, y, i)
                k = (i + self.ld_n) % self.ng
                dx, dy = self.gx[k] - x, self.gy[k] - y
                kap = 2.0 * math.sin(math.atan2(dy, dx) - psi) / max(math.hypot(dx, dy), 1e-3)
                psi += v * max(-self.kmax, min(self.kmax, kap)) * dt
                x += v * math.cos(psi) * dt
                y += v * math.sin(psi) * dt
            out[j] = x, y, psi
        return out

    def predict(self, t_now, n, h):
        """CTRV poses (x, y, psi) at t_now + j h, j = 0..n-1, from the last estimate (set_line: raceline rollout)."""
        if self.line is not None:
            return self._predict_line(t_now, n, h)
        e = self.est
        tau = (t_now - e['t']) + np.arange(n) * h
        th = e['psi'] + e['w'] * tau
        if abs(e['w']) < 1e-3:
            x = e['x'] + e['v'] * np.cos(e['psi']) * tau
            y = e['y'] + e['v'] * np.sin(e['psi']) * tau
        else:
            x = e['x'] + e['v'] / e['w'] * (np.sin(th) - math.sin(e['psi']))
            y = e['y'] - e['v'] / e['w'] * (np.cos(th) - math.cos(e['psi']))
        return np.column_stack([x, y, th])


# ----------------------------------------------------------------------------- numba prediction
@njit(cache=True)
def _nearest_nb(gx, gy, x, y, i, win):
    """index of the grid point nearest to (x, y): whole grid if i < 0, else the window i + win (first minimum)"""
    ng = gx.shape[0]
    best, bi = np.inf, 0
    if i < 0:
        for k in range(ng):
            dd = (gx[k] - x) ** 2 + (gy[k] - y) ** 2
            if dd < best:
                best, bi = dd, k
        return bi
    for w in win:
        k = (i + w) % ng
        dd = (gx[k] - x) ** 2 + (gy[k] - y) ** 2
        if dd < best:
            best, bi = dd, k
    return bi


@njit(cache=True)
def _predict_line_nb(gx, gy, win, ng, ld_n, kmax, ex, ey, epsi, ev, et, t_now, n, h):
    """OpponentTracker._predict_line_py in numba (same sub-steps, same order)"""
    x, y, psi, v = ex, ey, epsi, max(ev, 0.0)
    out = np.zeros((n, 3))
    i = -1
    sub_h = min(h, 0.0125)
    for j in range(n):
        dt_tot = (t_now - et) if j == 0 else h
        m = max(1, int(math.ceil(dt_tot / sub_h - 1e-9)))
        dt = dt_tot / m
        reps = m if dt_tot > 0 else 0
        for _ in range(reps):
            i = _nearest_nb(gx, gy, x, y, i, win)
            k = (i + ld_n) % ng
            dx, dy = gx[k] - x, gy[k] - y
            kap = 2.0 * math.sin(math.atan2(dy, dx) - psi) / max(math.hypot(dx, dy), 1e-3)
            psi += v * max(-kmax, min(kmax, kap)) * dt
            x += v * math.cos(psi) * dt
            y += v * math.sin(psi) * dt
        out[j, 0], out[j, 1], out[j, 2] = x, y, psi
    return out
