#!/usr/bin/env python3
"""Minimum-lap-time raceline + speed profile for any closed track map (CasADi + IPOPT).

Input : a map (yaml + png/pgm, ROS map_server format), the vehicle model / dynamic limits (vehicle.yaml), the
        driving direction (cw / ccw) and optionally the start point.
Output: ../maps/<name>/  map.png + map.yaml (image converted to png if needed), waypoint.csv or --out-name
        (s; x; y; psi; kappa; vx; ax  = format of the sampling planner), raceline.png (plot).

Method (flying lap, the state at the end of the lap = the state at the start):
  1. walls = map pixels <= 128 (the planner's rule; negate handled). Centre line = zero level of
     dist(inner wall) - dist(outer wall) inside the drivable ring; it is only the coordinate frame (arc length s,
     lateral offset n); the line itself is free between the walls.
  2. OCP in s: states (n, heading error, v, slip angle beta, yaw rate r, steering delta), inputs (steering rate, a),
     RK4 between the nodes, minimise the lap time. Model = the sampling planner's prediction model (dynamic single
     track, tanh tyres, load transfer). Constraints: |delta|, |d delta/dt|, |a| <= a_max, motor taper, v_min..v_max,
     |tyre slip| <= slip_max_deg, the 12 body points of the car rectangle >= clearance from the walls (B-spline of
     the distance field), n * kappa_frame <= 0.9 (frame stays one-to-one; while this is active the solved line
     becomes the next frame and the OCP is solved again).
  3. mesh check: re-solve with ds/2 (--fine-ds), then a clearance check of the body points on a 10x finer grid with
     the planner's bilinear distance-field lookup.
Initial guess: centre line, 0.9 x the point-mass speed profile on it.

    cd raceline
    python make_raceline.py path/to/map.yaml --direction cw --start 0,0 --vehicle my_car.yaml
    # conservative line of mppi_dev (busan): steering 0.30 rad, wall clearance 0.10 m, start = waypoint.csv s = 0
    python make_raceline.py ../maps/busan/map.yaml --direction ccw --start 5.5688,2.1633 \
        --vehicle vehicle_conservative.yaml --out-name waypoint_ocp_cons.csv
(needs casadi, scipy, matplotlib, pyyaml, pillow)
"""
import argparse
import math
import os
import time

import casadi as ca
import numpy as np
import yaml
from PIL import Image
from scipy import ndimage
from scipy.interpolate import CubicSpline, splev, splprep

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
G = 9.81
OCC_PIXEL = 128          # pixel <= 128 = wall (same rule as sampling_obstacle/run.py)
NK_MAX = 0.9
FRAME_DS = 0.05          # point spacing of the coordinate-frame curve [m]
OK_STATUS = ('Solve_Succeeded', 'Solved_To_Acceptable_Level')


def log(msg):
    print(msg, flush=True)


# ============================================================================ inputs
def load_vehicle(path):
    with open(path, encoding='utf-8') as f:
        p = yaml.safe_load(f)
    need = ['lf', 'lr', 'm', 'I', 'mu', 'C_Sf', 'C_Sr', 'h', 'length', 'width', 's_max', 'sv_max', 'a_max',
            'a_motor', 'v_switch', 'v_max', 'v_min', 'slip_max_deg', 'clearance']
    miss = [k for k in need if k not in p]
    if miss:
        raise SystemExit(f'{path}: missing keys {miss}')
    return p


def load_map(yaml_path):
    """-> image (uint8, row 0 = top, black = wall), meta; negate is folded into the image."""
    with open(yaml_path, encoding='utf-8') as f:
        meta = yaml.safe_load(f)
    img = np.array(Image.open(os.path.join(os.path.dirname(os.path.abspath(yaml_path)), meta['image'])).convert('L'))
    if meta.get('negate', 0):
        img = 255 - img
    return img, meta


# ============================================================================ coordinate frame
class Frame:
    """closed curve parametrised by arc length s (periodic cubic spline, re-fitted so |r'(s)| ~ 1)."""

    def __init__(self, xy, grid_ds=0.05):
        xy = np.asarray(xy, float)
        if np.hypot(*(xy[0] - xy[-1])) < 1e-9:
            xy = xy[:-1]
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
        self.gs = np.arange(0.0, self.length, grid_ds)
        dx, dy, ddx, ddy = self.sx(self.gs, 1), self.sy(self.gs, 1), self.sx(self.gs, 2), self.sy(self.gs, 2)
        self.gkappa = (dx * ddy - dy * ddx) / np.power(dx * dx + dy * dy, 1.5)

    def kappa(self, s):
        s = np.mod(np.asarray(s, float), self.length)
        return np.interp(s, np.r_[self.gs, self.length], np.r_[self.gkappa, self.gkappa[0]])

    def yaw(self, s):
        s = np.mod(np.asarray(s, float), self.length)
        return np.arctan2(self.sy(s, 1), self.sx(s, 1))

    def to_cartesian(self, s, n):
        s = np.mod(np.asarray(s, float), self.length)
        th = self.yaw(s)
        return self.sx(s) - np.asarray(n) * np.sin(th), self.sy(s) + np.asarray(n) * np.cos(th)


def ring_and_walls(occ):
    """drivable ring = free component (not touching the image border) touching >= 2 wall components;
    inner wall = touched component with the smallest bounding box, outer = the others."""
    free_lab, nf = ndimage.label(~occ)
    wall_lab, _ = ndimage.label(occ, structure=np.ones((3, 3)))
    border = set(np.unique(np.r_[free_lab[0], free_lab[-1], free_lab[:, 0], free_lab[:, -1]])) - {0}
    best = None
    for k in range(1, nf + 1):
        comp = free_lab == k
        if k in border or comp.sum() < 1000:
            continue
        touch = np.unique(wall_lab[ndimage.binary_dilation(comp, np.ones((3, 3))) & occ])
        touch = [t for t in touch if t > 0 and (wall_lab == t).sum() > 50]
        if len(touch) < 2:
            continue

        def bbox_area(t):
            ys, xs = np.nonzero(wall_lab == t)
            return (np.ptp(xs) + 1) * (np.ptp(ys) + 1)
        inner = min(touch, key=bbox_area)
        if best is None or comp.sum() > best[0].sum():
            best = (comp, wall_lab == inner, np.isin(wall_lab, [t for t in touch if t != inner]))
    if best is None:
        raise SystemExit('no closed drivable ring found (walls must form a closed inner and outer boundary; '
                         'check gaps in the map or the 128 pixel threshold)')
    return best


def centre_line(occ, res, ox, oy):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ring, inner, outer = ring_and_walls(occ)
    d_in = ndimage.distance_transform_edt(~inner) * res
    d_out = ndimage.distance_transform_edt(~outer) * res
    f = np.where(ring, d_in - d_out, np.nan)
    H, W = occ.shape
    cs = plt.contour(ox + (np.arange(W) + 0.5) * res, oy + (np.arange(H) + 0.5) * res, f, levels=[0.0])
    seg = max(cs.allsegs[0], key=len)
    plt.close('all')
    if np.hypot(*(seg[0] - seg[-1])) > 3 * res:
        raise SystemExit('centre line contour is not closed')
    seg = seg[:-1] if np.allclose(seg[0], seg[-1]) else seg
    tck, _ = splprep([seg[:, 0], seg[:, 1]], s=len(seg) * (0.5 * res) ** 2, per=True)
    px, py = splev(np.linspace(0, 1, 20000, endpoint=False), tck)
    return np.column_stack([px, py])


def make_frame(xy, smooth, direction=None, start=None):
    """smoothed closed curve with ~FRAME_DS spacing; optional orientation / start point."""
    tck, _ = splprep([xy[:, 0], xy[:, 1]], s=smooth * len(xy), per=True)
    L = float(np.sum(np.hypot(*np.diff(np.vstack([xy, xy[:1]]), axis=0).T)))
    n = max(200, int(L / FRAME_DS))
    p = np.column_stack(splev(np.linspace(0, 1, n, endpoint=False), tck))
    if direction is not None:
        area = 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
        if (area > 0) != (direction == 'ccw'):
            p = p[::-1].copy()
    if start is not None:
        p = np.roll(p, -int(np.argmin(np.hypot(p[:, 0] - start[0], p[:, 1] - start[1]))), axis=0)
    return Frame(p)


# ============================================================================ speed profile (initial guess)
def point_mass(fr, p):
    """forward/backward point-mass profile on the frame (lateral limit = tyre model at slip_max_deg)."""
    a_fric = p['mu'] * G
    if p['slip_max_deg'] is None:
        a_lat = a_fric
    else:
        al = math.radians(p['slip_max_deg'])
        a_lat = a_fric * min(math.tanh(p['C_Sf'] * al), math.tanh(p['C_Sr'] * al))
    k = fr.gkappa
    ds = fr.gs[1] - fr.gs[0]
    v = np.minimum(np.sqrt(a_lat / np.maximum(np.abs(k), 1e-9)), p['v_max'])
    n = len(v)

    def room(vi, ki):
        return a_fric * math.sqrt(max(1.0 - (vi * vi * abs(ki) / a_lat) ** 2, 0.0))
    for _ in range(6):
        v0 = v.copy()
        for i in range(n):
            j = (i + 1) % n
            acc = min(p['a_max'], p['a_motor'] * min(1.0, p['v_switch'] / max(v[i], 1e-6)), room(v[i], k[i]))
            v[j] = min(v[j], math.sqrt(v[i] ** 2 + 2 * acc * ds))
        for i in range(n - 1, -1, -1):
            j = (i - 1) % n
            v[j] = min(v[j], math.sqrt(v[i] ** 2 + 2 * min(p['a_max'], room(v[i], k[i])) * ds))
        if np.max(np.abs(v - v0)) < 1e-9:
            break
    return v, float(np.sum(ds / np.maximum(0.5 * (v + np.roll(v, -1)), 1e-6)))


# ============================================================================ OCP
def body_points(p):
    Lc, Wc = p['length'] / 2, p['width'] / 2                    # = sampling planner body points
    pts = [(xx, sy * Wc) for xx in np.linspace(-Lc, Lc, 5) for sy in (-1, 1)]
    pts += [(sx * Lc, yy) for yy in np.linspace(-Wc, Wc, 3)[1:-1] for sx in (-1, 1)]
    return np.array(pts, float)


def build_rk4(p):
    lf, lr, m, iz, mu, csf, csr, hcg = p['lf'], p['lr'], p['m'], p['I'], p['mu'], p['C_Sf'], p['C_Sr'], p['h']
    L = lf + lr
    x, u = ca.SX.sym('x', 6), ca.SX.sym('u', 2)
    k0, km, k1, h = ca.SX.sym('k0'), ca.SX.sym('km'), ca.SX.sym('k1'), ca.SX.sym('h')

    def fs(xx, kap):
        n, mu_, v, beta, r, delta = xx[0], xx[1], xx[2], xx[3], xx[4], xx[5]
        a = u[1]
        fzf, fzr = m * (G * lr - a * hcg) / L, m * (G * lf + a * hcg) / L
        fyf = mu * fzf * ca.tanh(csf * (delta - beta - lf * r / v))
        fyr = mu * fzr * ca.tanh(csr * (-beta + lr * r / v))
        sdot = v * ca.cos(mu_ + beta) / (1 - n * kap)
        dx = ca.vertcat(v * ca.sin(mu_ + beta), r - kap * sdot, a, (fyf + fyr) / (m * v) - r,
                        (lf * fyf - lr * fyr) / iz, u[0])
        return ca.vertcat(dx / sdot, 1 / sdot)                   # d/ds of (state, time)
    z1 = fs(x, k0)
    z2 = fs(x + h / 2 * z1[:6], km)
    z3 = fs(x + h / 2 * z2[:6], km)
    z4 = fs(x + h * z3[:6], k1)
    z = h / 6 * (z1 + 2 * z2 + 2 * z3 + z4)
    return ca.Function('rk4', [x, u, k0, km, k1, h], [x + z[:6], z[6]])


class LapOCP:
    def __init__(self, fr, field, p, ds, margin=0.01):
        self.fr, self.p, self.margin = fr, p, margin
        self.edt, self.res, self.ox, self.oy = field
        self.N = N = int(round(fr.length / ds))
        self.ds = fr.length / N
        self.s = np.arange(N) * self.ds
        H, W = self.edt.shape
        xg = self.ox + (np.arange(W) + 0.5) * self.res
        yg = self.oy + (np.arange(H) + 0.5) * self.res
        self.edt_fun = ca.interpolant('edt', 'bspline', [xg, yg], self.edt.T.ravel(order='F'))
        self.body = body_points(p)
        self.rk4 = build_rk4(p)
        self.th = np.asarray(fr.yaw(self.s), float)
        self.px, self.py = np.asarray(fr.sx(self.s)), np.asarray(fr.sy(self.s))

    def initial(self, n_path, v_path):
        p, ds = self.p, self.ds
        L = p['lf'] + p['lr']
        kap = self.fr.kappa(self.s)
        X = np.zeros((6, self.N))
        X[0] = n_path
        X[2] = np.maximum(v_path, p['v_min'] + 0.5)
        kp = kap / (1 - n_path * kap)
        X[4] = X[2] * kp
        X[5] = np.clip(np.arctan(L * kp), -p['s_max'], p['s_max'])
        X[1] = np.arctan2(np.gradient(n_path, ds), 1.0)
        dt = ds / X[2]
        U = np.zeros((2, self.N))
        U[0] = np.clip((np.roll(X[5], -1) - X[5]) / dt, -p['sv_max'], p['sv_max'])
        U[1] = np.clip((np.roll(X[2], -1) - X[2]) / dt, -p['a_max'], p['a_max'])
        return dict(X=X, U=U)

    def solve(self, init, max_iter=3000):
        p, N, ds = self.p, self.N, self.ds
        opti = ca.Opti()
        X, U = opti.variable(6, N), opti.variable(2, N)
        k0, km, k1 = (np.asarray(self.fr.kappa(self.s + o), float) for o in (0.0, ds / 2, ds))
        T = 0
        for k in range(N):
            xn, dt = self.rk4(X[:, k], U[:, k], k0[k], km[k], k1[k], ds)
            opti.subject_to(X[:, (k + 1) % N] == xn)                  # periodic: flying lap
            T = T + dt
        n, mu, v, beta, r, delta = X[0, :], X[1, :], X[2, :], X[3, :], X[4, :], X[5, :]
        opti.subject_to(opti.bounded(-p['s_max'], delta, p['s_max']))
        opti.subject_to(opti.bounded(-p['sv_max'], U[0, :], p['sv_max']))
        opti.subject_to(opti.bounded(-p['a_max'], U[1, :], p['a_max']))
        opti.subject_to(U[1, :] * v <= p['a_motor'] * p['v_switch'])
        opti.subject_to(opti.bounded(p['v_min'], v, p['v_max']))
        opti.subject_to(opti.bounded(-1.0, mu, 1.0))
        row = lambda a_: ca.DM(np.asarray(a_, float).reshape(1, -1))  # noqa: E731
        opti.subject_to(n * row(k0) <= NK_MAX)
        if p['slip_max_deg'] is not None:
            sl = math.radians(p['slip_max_deg'])
            opti.subject_to(opti.bounded(-sl, delta - beta - p['lf'] * r / v, sl))
            opti.subject_to(opti.bounded(-sl, -beta + p['lr'] * r / v, sl))
        cx = row(self.px) - row(np.sin(self.th)) * n
        cy = row(self.py) + row(np.cos(self.th)) * n
        psi = row(self.th) + mu
        for bx, by in self.body:
            qx = cx + bx * ca.cos(psi) - by * ca.sin(psi)
            qy = cy + bx * ca.sin(psi) + by * ca.cos(psi)
            opti.subject_to(self.edt_fun(ca.vertcat(qx, qy)) >= p['clearance'] + 0.5 * self.res + self.margin)
        opti.minimize(T)
        opti.set_initial(X, init['X'])
        opti.set_initial(U, init['U'])
        opti.solver('ipopt', {'expand': True, 'print_time': False},
                    {'max_iter': max_iter, 'tol': 1e-6, 'print_level': 0, 'sb': 'yes', 'mu_strategy': 'adaptive'})
        t0 = time.perf_counter()
        try:
            sol = opti.solve()
        except RuntimeError:
            sol = opti.debug
        st = sol.stats()
        out = dict(status=st.get('return_status'), iters=st.get('iter_count'), wall=time.perf_counter() - t0,
                   X=np.array(sol.value(X)), U=np.array(sol.value(U)), T=float(sol.value(T)))
        out['nk'] = float((out['X'][0] * k0).max())
        out.update(self.verify(out))
        return out

    def verify(self, sol, sub=10):
        """planner-style check: bilinear distance-field lookup of the body points on a grid sub x finer."""
        p, N, ds = self.p, self.N, self.ds
        Xc = np.hstack([sol['X'], sol['X'][:, :1]])
        w = np.arange(sub) / sub
        s_ = (np.arange(N)[:, None] + w[None, :]).ravel() * ds
        n_ = ((1 - w)[None, :] * Xc[0, :-1, None] + w[None, :] * Xc[0, 1:, None]).ravel()
        m_ = ((1 - w)[None, :] * Xc[1, :-1, None] + w[None, :] * Xc[1, 1:, None]).ravel()
        x0, y0 = self.fr.to_cartesian(s_, n_)
        ps = self.fr.yaw(s_) + m_
        c, sn = np.cos(ps), np.sin(ps)
        cmin, at = np.inf, 0.0
        for bx, by in self.body:
            d = bilinear(self.edt, self.ox, self.oy, self.res, x0 + bx * c - by * sn, y0 + bx * sn + by * c) - 0.5 * self.res
            i = int(np.argmin(d))
            if d[i] < cmin:
                cmin, at = float(d[i]), float(s_[i])
        Xs = sol['X']
        af = Xs[5] - Xs[3] - p['lf'] * Xs[4] / Xs[2]
        ar = -Xs[3] + p['lr'] * Xs[4] / Xs[2]
        return dict(clear_min=cmin, clear_at=at, slip_max_deg=math.degrees(max(np.abs(af).max(), np.abs(ar).max())),
                    v_min=float(Xs[2].min()), v_max=float(Xs[2].max()),
                    a_min=float(sol['U'][1].min()), a_max=float(sol['U'][1].max()))


def bilinear(edt, ox, oy, res, x, y):
    """= the planner's _edt_lookup (bilinear, 0 outside), vectorised."""
    fx, fy = (x - ox) / res - 0.5, (y - oy) / res - 0.5
    i0, j0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
    H, W = edt.shape
    ok = (i0 >= 0) & (j0 >= 0) & (i0 + 1 < W) & (j0 + 1 < H)
    i0c, j0c = np.clip(i0, 0, W - 2), np.clip(j0, 0, H - 2)
    tx, ty = fx - i0, fy - j0
    v = ((1 - tx) * (1 - ty) * edt[j0c, i0c] + tx * (1 - ty) * edt[j0c, i0c + 1]
         + (1 - tx) * ty * edt[j0c + 1, i0c] + tx * ty * edt[j0c + 1, i0c + 1])
    return np.where(ok, v, 0.0)


# ============================================================================ output
def write_csv(path, xy, v, a, notes):
    """s; x; y; psi; kappa; vx; ax (last row = first row); psi / kappa from a periodic spline through xy."""
    pts = np.vstack([xy, xy[:1]])
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    sx, sy = CubicSpline(s, pts[:, 0], bc_type='periodic'), CubicSpline(s, pts[:, 1], bc_type='periodic')
    dx, dy, ddx, ddy = sx(s, 1), sy(s, 1), sx(s, 2), sy(s, 2)
    psi = np.arctan2(dy, dx)
    kap = (dx * ddy - dy * ddx) / np.power(dx * dx + dy * dy, 1.5)
    v, a = np.r_[v, v[0]], np.r_[a, a[0]]
    with open(path, 'w', newline='\n') as f:
        for t in notes:
            f.write(f'# {t}\n')
        f.write('# s_m; x_m; y_m; psi_rad; kappa_radpm; vx_mps; ax_mps2\n')
        for i in range(len(s)):
            f.write('%.7f; %.7f; %.7f; %.7f; %.7f; %.7f; %.7f\n' % (s[i], pts[i, 0], pts[i, 1], psi[i], kap[i], v[i], a[i]))
    return float(s[-1])


def plot(path, occ, res, ox, oy, fr0, x, y, r, p, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    X, U = r['X'], r['U']
    s_line = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    H, W = occ.shape
    fig = plt.figure(figsize=(16, 8.5))
    a0 = fig.add_subplot(1, 2, 1)
    a0.imshow(occ, cmap='gray_r', origin='lower', extent=[ox, ox + W * res, oy, oy + H * res], alpha=0.7)
    a0.plot(fr0.sx(fr0.gs), fr0.sy(fr0.gs), 'k--', lw=0.7, label=f'centre line {fr0.length:.1f} m')
    sc = a0.scatter(x, y, c=X[2], s=5, cmap='turbo')
    k_ar = min(len(x) - 1, int(np.searchsorted(s_line, 2.0)))             # direction arrow over the first ~2 m
    a0.annotate('', xy=(x[k_ar], y[k_ar]), xytext=(x[0], y[0]), arrowprops=dict(arrowstyle='-|>', lw=2.5, color='k'))
    a0.plot([x[0]], [y[0]], 'ko', ms=6, label='start (s = 0)')
    a0.plot([], [], 'o', color='tab:orange', label=f'raceline {s_line[-1]:.1f} m: {r["T"]:.3f} s')
    fig.colorbar(sc, ax=a0, label='v [m/s]', shrink=0.8)
    pad = 1.5
    cx, cy = fr0.sx(fr0.gs), fr0.sy(fr0.gs)
    a0.set_xlim(min(x.min(), cx.min()) - pad, max(x.max(), cx.max()) + pad)
    a0.set_ylim(min(y.min(), cy.min()) - pad, max(y.max(), cy.max()) + pad)
    a0.set_aspect('equal'); a0.legend(fontsize=9, loc='lower left'); a0.set_title(title, fontsize=10)
    a1 = fig.add_subplot(2, 2, 2)
    a1.plot(s_line, X[2]); a1.set_ylabel('v [m/s]'); a1.grid(alpha=.3)
    a1.set_title(f'flying lap {r["T"]:.3f} s, v {r["v_min"]:.2f}-{r["v_max"]:.2f} m/s, min clearance {r["clear_min"]:.3f} m',
                 fontsize=9)
    a2 = fig.add_subplot(2, 2, 4)
    af = X[5] - X[3] - p['lf'] * X[4] / X[2]
    ar = -X[3] + p['lr'] * X[4] / X[2]
    a2.plot(s_line, U[1], label='a [m/s^2]'); a2.plot(s_line, np.degrees(af), label='alpha_f [deg]')
    a2.plot(s_line, np.degrees(ar), label='alpha_r [deg]'); a2.set_xlabel('s along the raceline [m]')
    a2.legend(fontsize=8); a2.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=85); plt.close(fig)


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('map', help='map yaml (ROS map_server format, image png or pgm)')
    ap.add_argument('--direction', required=True, choices=['cw', 'ccw'], help='driving direction seen on the map (x right, y up)')
    ap.add_argument('--vehicle', default=os.path.join(HERE, 'vehicle.yaml'), help='vehicle model + dynamic limits')
    ap.add_argument('--start', default=None, metavar='X,Y', help='start point [m] (s = 0 at the closest point); default 0,0')
    ap.add_argument('--name', default=None, help='output folder ../maps/<name> (default: map yaml name or its folder name)')
    ap.add_argument('--out-dir', default=None, help='output folder (overrides --name)')
    ap.add_argument('--out-name', default='waypoint.csv', help='csv file name in the output folder')
    ap.add_argument('--ds', type=float, default=0.1, help='OCP node spacing [m]')
    ap.add_argument('--fine-ds', type=float, default=0.05, help='mesh-check re-solve spacing [m] (0 = skip); its result is written')
    ap.add_argument('--force', action='store_true', help='overwrite an existing waypoint.csv')
    a = ap.parse_args()
    t_all = time.perf_counter()

    p = load_vehicle(a.vehicle)
    img, meta = load_map(a.map)
    res, ox, oy = float(meta['resolution']), float(meta['origin'][0]), float(meta['origin'][1])
    occ = np.flipud(img <= OCC_PIXEL)                                   # row 0 = bottom (y = oy)
    if a.out_dir:
        out_dir = os.path.abspath(a.out_dir)
    else:
        name = a.name or (os.path.basename(os.path.dirname(os.path.abspath(a.map)))
                          if os.path.splitext(os.path.basename(a.map))[0] == 'map'
                          else os.path.splitext(os.path.basename(a.map))[0])
        out_dir = os.path.join(ROOT, 'maps', name)
    out_csv = os.path.join(out_dir, a.out_name)
    if os.path.exists(out_csv) and not a.force:
        raise SystemExit(f'{out_csv} exists: use --force to overwrite or --name / --out-dir for another folder')
    start = (0.0, 0.0) if a.start is None else tuple(float(t) for t in a.start.split(','))
    log(f'map {a.map}: {img.shape[1]} x {img.shape[0]} px, {res} m/px; direction {a.direction}, start near {start}')
    log(f'vehicle {a.vehicle}: |a| <= {p["a_max"]}, v <= {p["v_max"]}, slip <= {p["slip_max_deg"]} deg, '
        f'clearance {p["clearance"]} m, mu {p["mu"]}')

    # ------------------------------------------------ frame 0 = centre line; distance field cropped around it
    cl = centre_line(occ, res, ox, oy)
    fr = make_frame(cl[::10], 0.01, a.direction, start)
    fr0 = fr
    edt_full = ndimage.distance_transform_edt(~occ) * res
    pad = 1.5
    H, W = occ.shape
    i0 = max(int((fr.sx(fr.gs).min() - pad - ox) / res), 0)
    i1 = min(int((fr.sx(fr.gs).max() + pad - ox) / res) + 1, W)
    j0 = max(int((fr.sy(fr.gs).min() - pad - oy) / res), 0)
    j1 = min(int((fr.sy(fr.gs).max() + pad - oy) / res) + 1, H)
    field = (np.ascontiguousarray(edt_full[j0:j1, i0:i1]), res, ox + i0 * res, oy + j0 * res)
    v_pm, lap_pm = point_mass(fr, p)
    log(f'centre line {fr.length:.2f} m, |kappa| max {np.abs(fr.gkappa).max():.2f} 1/m, '
        f'point-mass lap on it {lap_pm:.2f} s (initial guess: 0.9 x that profile)')

    def run(fr_, ds, init_fn, tag):
        t0 = time.perf_counter()
        ocp = LapOCP(fr_, field, p, ds)
        log(f'[{tag}] frame {fr_.length:.2f} m, ds {ocp.ds:.3f} ({ocp.N} nodes): solving ... (setup {time.perf_counter() - t0:.0f} s)')
        r = ocp.solve(init_fn(ocp))
        log(f'[{tag}] lap {r["T"]:.3f} s  {r["status"]}  {r["iters"]} it  {r["wall"]:.0f} s  '
            f'clearance {r["clear_min"]:.3f} m  slip max {r["slip_max_deg"]:.1f} deg  v {r["v_min"]:.2f}-{r["v_max"]:.2f}  '
            f'a [{r["a_min"]:.1f}, {r["a_max"]:.1f}]  n*kappa max {r["nk"]:.2f} '
            f'({"ACTIVE" if r["nk"] > NK_MAX - 0.01 else "inactive"})')
        return r, ocp

    r, ocp = run(fr, a.ds, lambda o: o.initial(np.zeros(o.N), 0.9 * np.interp(o.s, fr.gs, v_pm, period=fr.length)), 'frame 0')
    it = 0
    while r['nk'] > NK_MAX - 0.01 and it < 3:               # frame limit active -> solved line = next frame
        it += 1
        x, y = ocp.fr.to_cartesian(ocp.s, r['X'][0])
        v_prev = r['X'][2]
        fr = make_frame(np.column_stack([x, y]), 0.0005)
        r, ocp = run(fr, a.ds, lambda o: o.initial(np.zeros(o.N), np.interp(np.linspace(0, 1, o.N, endpoint=False),
                                                                               np.linspace(0, 1, len(v_prev), endpoint=False), v_prev)),
                     f'frame {it}')
    if a.fine_ds > 0:
        r1, o1 = r, ocp
        si = np.r_[o1.s, fr.length]
        r, ocp = run(fr, a.fine_ds, lambda o: dict(X=np.array([np.interp(o.s, si, np.r_[q, q[0]]) for q in r1['X']]),
                                                    U=np.array([np.interp(o.s, si, np.r_[q, q[0]]) for q in r1['U']])),
                     f'frame {it}, mesh check')
        log(f'mesh check ds {o1.ds:.3f} -> {ocp.ds:.3f}: lap {100 * (r["T"] / r1["T"] - 1):+.2f} %')
    if r['status'] not in OK_STATUS:
        raise SystemExit(f'IPOPT did not converge ({r["status"]}); nothing written. Try another --start, --ds or limits.')
    if r['clear_min'] < p['clearance'] - 0.005:
        log(f'WARNING: fine-grid clearance {r["clear_min"]:.3f} m < {p["clearance"]} m at s {r["clear_at"]:.1f}')

    # ------------------------------------------------ outputs
    os.makedirs(out_dir, exist_ok=True)
    src_dir = os.path.dirname(os.path.abspath(a.map))
    if not (os.path.samefile(src_dir, out_dir) and meta['image'] == 'map.png' and not meta.get('negate', 0)):
        Image.fromarray(img).save(os.path.join(out_dir, 'map.png'))
        m_out = {k: meta[k] for k in ('resolution', 'origin', 'occupied_thresh', 'free_thresh') if k in meta}
        with open(os.path.join(out_dir, 'map.yaml'), 'w', encoding='utf-8') as f:
            yaml.safe_dump(dict(image='map.png', negate=0, **m_out), f, sort_keys=False)
    x, y = ocp.fr.to_cartesian(ocp.s, r['X'][0])
    L_line = write_csv(out_csv, np.column_stack([x, y]), r['X'][2], r['U'][1], [
        f'minimum-time raceline ({a.direction}), flying lap {r["T"]:.3f} s; make_raceline.py (CasADi/IPOPT), map {os.path.abspath(a.map)}',
        f'vehicle {os.path.abspath(a.vehicle)}: tanh tyres, |a| <= {p["a_max"]} + motor taper, v <= {p["v_max"]}, '
        f'|slip| <= {p["slip_max_deg"]} deg, wall clearance {p["clearance"]} m (fine-grid check {r["clear_min"]:.3f} m); '
        'vx / ax = OCP speed / acceleration'])
    plot(os.path.join(out_dir, 'raceline.png'), occ, res, ox, oy, fr0, x, y, r, p,
         f'{os.path.basename(out_dir)} ({a.direction}): minimum-time flying lap')
    log(f'raceline {L_line:.2f} m (centre line {fr0.length:.2f} m), flying lap {r["T"]:.3f} s')
    log(f'-> {out_dir}  (map.png, map.yaml, waypoint.csv, raceline.png; total {time.perf_counter() - t_all:.0f} s)')


if __name__ == '__main__':
    main()
