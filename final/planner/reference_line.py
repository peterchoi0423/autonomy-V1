"""Reference line (raceline) in arc length s: spline, Frenet <-> Cartesian, curvature, track widths."""
import math
import os

import numpy as np
import yaml
from PIL import Image
from scipy.interpolate import CubicSpline


class ReferenceLine:
    def __init__(self, waypoints_csv, map_base=None, occupied_pixel=128, grid_ds=0.05):
        d = np.loadtxt(waypoints_csv, delimiter=';', comments='#')     # header = '#' lines (any number)
        xy = d[:, 1:3]
        if np.hypot(*(xy[0] - xy[-1])) < 1e-6:     # last row duplicates the first
            xy = xy[:-1]
        self.vx_csv = d[:len(xy), 5]
        # periodic spline; refit twice on points resampled uniformly in the spline's own
        # arc length so that the spline parameter == arc length (|r'(s)| ~= 1)
        n = len(xy)
        for _ in range(3):
            pts = np.vstack([xy, xy[:1]])
            s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
            self.sx = CubicSpline(s, pts[:, 0], bc_type='periodic')
            self.sy = CubicSpline(s, pts[:, 1], bc_type='periodic')
            fine = np.linspace(0.0, s[-1], 50 * n + 1)
            arc = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(self.sx(fine)), np.diff(self.sy(fine))))])
            u = np.interp(np.arange(n) * arc[-1] / n, arc, fine)
            xy = np.stack([self.sx(u), self.sy(u)], axis=1)
        self.length = float(s[-1])
        # lookup tables on a fine grid
        self.grid_ds = grid_ds
        self.gs = np.arange(0.0, self.length, grid_ds)
        self.gx, self.gy = self.sx(self.gs), self.sy(self.gs)
        dx, dy = self.sx(self.gs, 1), self.sy(self.gs, 1)
        ddx, ddy = self.sx(self.gs, 2), self.sy(self.gs, 2)
        self.gyaw = np.unwrap(np.arctan2(dy, dx))
        self.gkappa = (dx * ddy - dy * ddx) / np.power(dx * dx + dy * dy, 1.5)
        # raceline speed profile (csv vx) on the grid, for the raceline-following mode
        s_csv = np.arange(len(self.vx_csv)) * self.length / len(self.vx_csv)
        self.gv = np.interp(self.gs, s_csv, self.vx_csv, period=self.length)
        self.d_left = self.d_right = None
        if map_base:
            self._track_widths(map_base, occupied_pixel)

    # ---------------------------------------------------------------- helpers
    def wrap(self, s):
        return np.mod(s, self.length)

    def ds_wrap(self, a, b):
        """a - b wrapped into [-L/2, L/2)."""
        return np.mod(np.asarray(a) - np.asarray(b) + self.length / 2, self.length) - self.length / 2

    def _lookup(self, table, s):
        s = self.wrap(np.asarray(s, dtype=float))
        return np.interp(s, np.r_[self.gs, self.length], np.r_[table, table[0]])

    def kappa(self, s):
        return self._lookup(self.gkappa, s)

    def yaw(self, s):
        s = self.wrap(np.asarray(s, dtype=float))
        return np.arctan2(self.sy(s, 1), self.sx(s, 1))

    def v_ref(self, s):
        return self._lookup(self.gv, s)

    def d_bounds(self, s):
        """(d_min, d_max) of the drivable corridor at s (d_min < 0 = right wall)."""
        return -self._lookup(self.d_right, s), self._lookup(self.d_left, s)

    # ---------------------------------------------------------------- frames
    def to_cartesian(self, s, d, e_psi=None):
        s = self.wrap(np.asarray(s, dtype=float))
        x, y = self.sx(s), self.sy(s)
        th = np.arctan2(self.sy(s, 1), self.sx(s, 1))
        X, Y = x - np.asarray(d) * np.sin(th), y + np.asarray(d) * np.cos(th)
        if e_psi is None:
            return X, Y
        return X, Y, th + np.asarray(e_psi)

    def to_frenet(self, x, y, yaw=None, s_hint=None, window=5.0):
        """Exact projection (grid search + Newton on the spline). Returns s, d[, e_psi]."""
        if s_hint is None:
            i = int(np.argmin((self.gx - x) ** 2 + (self.gy - y) ** 2))
        else:
            n = int(window / self.grid_ds)
            idx = (int(round(self.wrap(s_hint) / self.grid_ds)) + np.arange(-n, n + 1)) % len(self.gs)
            i = int(idx[np.argmin((self.gx[idx] - x) ** 2 + (self.gy[idx] - y) ** 2)])
        s = self.gs[i]
        for _ in range(5):
            px, py = self.sx(s), self.sy(s)
            tx, ty = self.sx(s, 1), self.sy(s, 1)
            ax, ay = self.sx(s, 2), self.sy(s, 2)
            ex, ey = x - px, y - py
            g = -(ex * tx + ey * ty)
            h = tx * tx + ty * ty - (ex * ax + ey * ay)
            s = s - g / h
        s = float(self.wrap(s))
        th = math.atan2(float(self.sy(s, 1)), float(self.sx(s, 1)))
        d = -(x - float(self.sx(s))) * math.sin(th) + (y - float(self.sy(s))) * math.cos(th)
        if yaw is None:
            return s, d
        e = math.remainder(yaw - th, 2 * math.pi)
        return s, d, e

    def to_frenet_many(self, xs, ys, s_hint, window=5.0):
        """to_frenet(x, y, s_hint=s_hint) for many points at once: the same grid search and Newton steps on arrays
        (identical results, one spline call per step instead of one per point). Returns [(s, d), ...]."""
        xs, ys = np.asarray(xs, float), np.asarray(ys, float)
        n = int(window / self.grid_ds)
        idx = (int(round(self.wrap(s_hint) / self.grid_ds)) + np.arange(-n, n + 1)) % len(self.gs)
        D = (self.gx[idx][None, :] - xs[:, None]) ** 2 + (self.gy[idx][None, :] - ys[:, None]) ** 2
        s = self.gs[idx[np.argmin(D, axis=1)]]
        for _ in range(5):
            px, py = self.sx(s), self.sy(s)
            tx, ty = self.sx(s, 1), self.sy(s, 1)
            ax, ay = self.sx(s, 2), self.sy(s, 2)
            ex, ey = xs - px, ys - py
            g = -(ex * tx + ey * ty)
            h = tx * tx + ty * ty - (ex * ax + ey * ay)
            s = s - g / h
        s = self.wrap(s)
        t1x, t1y, px, py = self.sx(s, 1), self.sy(s, 1), self.sx(s), self.sy(s)
        out = []
        for q in range(len(xs)):
            th = math.atan2(float(t1y[q]), float(t1x[q]))
            d = -(float(xs[q]) - float(px[q])) * math.sin(th) + (float(ys[q]) - float(py[q])) * math.cos(th)
            out.append((float(s[q]), d))
        return out

    # ---------------------------------------------------------------- widths
    def _track_widths(self, map_base, occupied_pixel, step=0.02, r_max=6.0):
        with open(map_base + '.yaml', encoding='utf-8') as f:
            meta = yaml.safe_load(f)
        img = np.flipud(np.array(Image.open(os.path.join(os.path.dirname(map_base), meta['image'])).convert('L')).astype(float))
        occ = img <= occupied_pixel
        res, ox, oy = float(meta['resolution']), float(meta['origin'][0]), float(meta['origin'][1])
        H, W = occ.shape
        nx, ny = -np.sin(self.gyaw), np.cos(self.gyaw)
        r = np.arange(0.0, r_max, step)

        def cast(sign):
            px = self.gx[:, None] + sign * r[None, :] * nx[:, None]
            py = self.gy[:, None] + sign * r[None, :] * ny[:, None]
            c = ((px - ox) / res).astype(int)
            rw = ((py - oy) / res).astype(int)
            inside = (c >= 0) & (rw >= 0) & (c < W) & (rw < H)
            hit = ~inside
            hit[inside] = occ[rw[inside], c[inside]]
            first = np.argmax(hit, axis=1)
            first[~hit.any(axis=1)] = len(r) - 1
            return r[first]
        self.d_left, self.d_right = cast(+1.0), cast(-1.0)
