"""Opponent car driver for the simulation: follow the gap (reactive, on its own LiDAR scan).

FollowTheGap : standard F1TENTH "follow the gap": clip + smooth the scan, safety bubble around the nearest point,
               longest free gap, steer to its centre (or deepest beam); optional disparity extension.
The ego side (detection, estimate, prediction) is in opponent_est.py, the overtake decision in mode.py.
"""
import math

import numpy as np


class FollowTheGap:
    """best = 'centre' (centre of the longest free run) | 'farthest' (deepest beam inside it);
    disparity > 0: disparity extension (F1TENTH 'disparity extender'): at every range jump larger than
    `disparity` the nearer range is copied over the beams that cover `half_width` on the far side."""

    def __init__(self, scan_angles, fov_half=math.pi / 2, max_range=3.0, smooth=5, bubble=0.35, gap_range=1.5,
                 steer_max=0.4189, best='centre', disparity=0.0, half_width=0.25):
        self.ang = np.asarray(scan_angles, float)
        self.sel = np.abs(self.ang) <= fov_half
        self.a = self.ang[self.sel]
        self.max_range, self.smooth, self.bubble, self.gap_range = max_range, smooth, bubble, gap_range
        self.steer_max = steer_max
        self.best, self.disparity, self.half_width = best, disparity, half_width
        self.da = float(self.ang[1] - self.ang[0])
        self.target = 0.0

    def _extend(self, r):
        out = r.copy()
        jump = np.nonzero(np.abs(np.diff(r)) > self.disparity)[0]
        for i in jump:
            near = min(r[i], r[i + 1])
            n = int(math.ceil(math.atan2(self.half_width, max(near, 0.05)) / self.da))
            if r[i] < r[i + 1]:                                  # far side is to the right of the jump (+ index)
                sl = slice(i + 1, min(i + 1 + n, len(r)))
            else:
                sl = slice(max(i + 1 - n, 0), i + 1)
            out[sl] = np.minimum(out[sl], near)
        return out

    def plan(self, scan):
        r = np.clip(np.asarray(scan, float)[self.sel], 0.0, self.max_range)
        if self.smooth > 1:
            r = np.convolve(r, np.ones(self.smooth) / self.smooth, mode='same')
        if self.disparity > 0:
            r = self._extend(r)
        i_near = int(np.argmin(r))
        dth = self.bubble / max(r[i_near], 0.05)                 # half-angle of the safety bubble
        r = r.copy()
        r[np.abs(self.a - self.a[i_near]) <= dth] = 0.0
        free = r > self.gap_range
        if not free.any():
            free = r > 0.5 * r.max()
        # longest run of free beams
        best_len, best_i, run, start = 0, 0, 0, 0
        for i, f in enumerate(free):
            if f:
                if run == 0:
                    start = i
                run += 1
                if run > best_len:
                    best_len, best_i = run, start
            else:
                run = 0
        if best_len == 0:
            self.target = float(self.a[int(np.argmax(r))])
        elif self.best == 'farthest':
            seg = r[best_i:best_i + best_len]
            far = np.nonzero(seg >= seg.max() - 1e-6)[0]
            self.target = float(self.a[best_i + far[len(far) // 2]])   # middle of the deepest beams in the gap
        else:
            self.target = float(self.a[best_i + best_len // 2])         # centre of the largest gap
        return float(np.clip(self.target, -self.steer_max, self.steer_max))
