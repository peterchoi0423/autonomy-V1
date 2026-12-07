"""Simple heuristic passing waypoints as the avoid-mode sampling centre (run.py --wp-simple).

No search: every cycle the waypoints are built directly in the Frenet frame of the reference line.
  1. obstacle cells seen ahead (within S_H) -> clusters (cells closer than 0.3 m are one obstacle); the unseen back side
     is assumed: each cluster is at least DEPTH long along the line.
  2. per cluster one lateral requirement over its s-range +- (half car length + S_MARGIN):
         pass left : d >= d_max(cluster) + NEED      pass right: d <= d_min(cluster) - NEED
     NEED = car half width + planner clearance + LAT_MARGIN; reached by a quintic ramp before the obstacle and released
     by one after it, ramp length sqrt(5.77 offset / KAPPA_RAMP) (>= RAMP_MIN).  Side: the mode's side for the mode's
     obstacle (gap choice stays in mode.py); other clusters: of the sides that fit between the walls, the one closer to
     the line.
  3. d(s) = the line (nominal line in the reference frame, or 0) pushed by the requirements (max of the left ones, min
     of the right ones; overlapping opposite ones -> their middle); the first RAMP0 m blend from the car's own offset.
  4. walls (and anything else seen) from the planner's distance field: where the circles covering the car come closer
     than planner clearance + FIELD_MARGIN, the waypoint is pushed sideways along the field gradient by PUSH_GAIN x
     the deficit; PUSH_ROUNDS rounds, each followed by a moving average (SMOOTH).
  5. speed = min(line profile, sqrt(a_lat / |kappa|)) + backward braking pass; nominal input = pure pursuit on the
     waypoints rolled out on the planner model (one (steer, accel) per input block, like planner.nominal_pp).
"""
import itertools
import math
import time

import numpy as np
from numba import njit
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import mode as MD
import planner as P

S_H = 10.0          # waypoints this far ahead [m]
STEP = 0.05         # waypoint spacing along the line [m]
DEPTH = 0.5         # assumed obstacle length along the line (unseen back side) [m]
S_MARGIN = 0.10     # extra s-range before / after an obstacle (on top of half the car length) [m]
LAT_MARGIN = 0.08   # lateral margin on top of half width + planner clearance [m]
KAPPA_RAMP = 0.6    # curvature the quintic ramps add at most [1/m] (ramp length sqrt(5.77 offset / KAPPA_RAMP))
RAMP_MIN = 0.5      # shortest ramp [m]
RAMP0 = 1.0         # blend from the car's offset over this length [m] (>= 0.5 v)
SMOOTH = 0.4        # moving-average half width after each push round [m]
FIELD_MARGIN = 0.03 # circle clearance wanted on top of the planner clearance [m]
PUSH_ROUNDS = 12    # damped relaxation: a full push per round oscillates across narrow gaps
PUSH_GAIN = 0.5     # fraction of the deficit pushed per round

_ctx = {}
_state = dict(pts=np.zeros((0, 2)), force=[], try_=None)
_plan0 = P.SamplingPlanner.plan
_pp0 = P.nominal_pp
_ppl0 = P.nominal_pp_line
_sel0 = MD.ModeSelector.select
STATS = dict(used=0, ms=0.0, conflict=0, blocked=0, fail=0, soft=0, switch=0, nofix=0, check_ms=0.0, checks=0, late=0,
             two=0, b_won=0, drop=0)
DUMP = None
DBG = None          # dict -> _make_path stores its intermediate arrays here (analysis/wp_explain.py)


def _line_data(pl):
    lc = getattr(pl, '_wps_line', None)
    if lc is not None:
        return lc
    ref = pl.ref
    if pl.nom is not None:
        rn = pl.nom['ref']
        _, k = cKDTree(np.column_stack([rn.gx, rn.gy])).query(np.column_stack([ref.gx, ref.gy]))
        dx, dy = rn.gx[k] - ref.gx, rn.gy[k] - ref.gy
        dline = -dx * np.sin(ref.gyaw) + dy * np.cos(ref.gyaw)
        vline = pl.nom['vprof'][k]
        a_lat = float(np.percentile(pl.nom['vprof'] ** 2 * np.abs(rn.gkappa), 99))
    else:
        dline = np.zeros(len(ref.gs))
        vline = pl.vprof if len(pl.vprof) else np.full(len(ref.gs), float(pl.cfgv[0]))
        a_lat = float(np.percentile(vline ** 2 * np.abs(ref.gkappa), 99))
    lc = dict(dline=dline, vline=np.asarray(vline, float), a_lat=a_lat,
              tree=cKDTree(np.column_stack([ref.gx, ref.gy])))
    pl._wps_line = lc
    return lc


def _bilinear(edt, ox, oy, res, x, y):
    """vectorised planner._edt_lookup (0 outside the field)."""
    fx = (x - ox) / res - 0.5
    fy = (y - oy) / res - 0.5
    i0 = np.floor(fx).astype(int)
    j0 = np.floor(fy).astype(int)
    H, W = edt.shape
    ok = (i0 >= 0) & (j0 >= 0) & (i0 + 1 < W) & (j0 + 1 < H)
    i0c, j0c = np.clip(i0, 0, W - 2), np.clip(j0, 0, H - 2)
    tx, ty = fx - i0c, fy - j0c
    v = ((1 - tx) * (1 - ty) * edt[j0c, i0c] + tx * (1 - ty) * edt[j0c, i0c + 1]
         + (1 - tx) * ty * edt[j0c + 1, i0c] + tx * ty * edt[j0c + 1, i0c + 1])
    return np.where(ok, v, 0.0)


@njit(cache=True)
def _push(d, bx, by, nx, ny, edt, ox, oy, res, r_c, off_c, need_c, gain, rounds, hw, d_car):
    """in place: damped sideways pushes along the field gradient where the covering circles are too close, each round
    followed by a (2 hw + 1)-point moving average; d[0] stays the car's offset."""
    n = d.shape[0]
    wx = np.empty(n)
    wy = np.empty(n)
    push = np.empty(n)
    tmp = np.empty(n)
    for _ in range(rounds):
        for i in range(n):
            wx[i] = bx[i] + d[i] * nx[i]
            wy[i] = by[i] + d[i] * ny[i]
        moved = False
        for i in range(n):
            i0 = i - 1 if i > 0 else 0
            i1 = i + 1 if i < n - 1 else n - 1
            hx, hy = wx[i1] - wx[i0], wy[i1] - wy[i0]
            hn = math.sqrt(hx * hx + hy * hy)
            if hn < 1e-9:
                hx, hy, hn = -ny[i], nx[i], 1.0
            hx /= hn
            hy /= hn
            best = 1e9
            gbest = 0.0
            for o in (-off_c, 0.0, off_c):
                cx, cy = wx[i] + o * hx, wy[i] + o * hy
                f = P._edt_lookup(edt, ox, oy, res, cx, cy)
                if f < best:
                    best = f
                    gbest = (P._edt_lookup(edt, ox, oy, res, cx + 0.05 * nx[i], cy + 0.05 * ny[i])
                             - P._edt_lookup(edt, ox, oy, res, cx - 0.05 * nx[i], cy - 0.05 * ny[i])) / 0.1
            deficit = need_c - (best - 0.5 * res - r_c)
            push[i] = 0.0
            if i > 0 and deficit > 0.0 and abs(gbest) > 0.2:
                push[i] = gain * deficit * (1.0 if gbest > 0 else -1.0)
                moved = True
        if not moved:
            break
        for i in range(n):
            tmp[i] = d[i] + push[i]
        for i in range(n):
            acc = 0.0
            for k in range(i - hw, i + hw + 1):
                acc += tmp[min(max(k, 0), n - 1)]
            d[i] = acc / (2 * hw + 1)
        d[0] = d_car


def _quintic(u):
    u = np.clip(u, 0.0, 1.0)
    return u ** 3 * (10 - 15 * u + 6 * u ** 2)


def _clusters(pts, X0, Y0, ref, tree, s_car, halfl):
    """seen obstacle cells ahead -> list of (s0, s1, d0, d1) relative to the car on the reference line."""
    if len(pts) == 0:
        return []
    p = pts[np.hypot(pts[:, 0] - X0, pts[:, 1] - Y0) < S_H + 2.0]
    if len(p) == 0:
        return []
    _, idx = tree.query(p)
    dx, dy = p[:, 0] - ref.gx[idx], p[:, 1] - ref.gy[idx]
    cy, sy = np.cos(ref.gyaw[idx]), np.sin(ref.gyaw[idx])
    sc = ref.ds_wrap(ref.gs[idx] + dx * cy + dy * sy, s_car)
    dc = -dx * sy + dy * cy
    keep = (sc > -halfl - DEPTH) & (sc < S_H)
    p, sc, dc = p[keep], sc[keep], dc[keep]
    if len(p) == 0:
        return []
    pairs = cKDTree(p).query_pairs(0.3, output_type='ndarray')
    n = len(p)
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)) if len(pairs) else coo_matrix((n, n))
    ncl, lab = connected_components(g, directed=False)
    out = []
    for c in range(ncl):
        q = lab == c
        s0 = float(sc[q].min())
        out.append((s0, max(float(sc[q].max()), s0 + DEPTH), float(dc[q].min()), float(dc[q].max())))
    return out


def _make_path(pl, x0, mode):
    ref = pl.ref
    lc = _line_data(pl)
    M = len(ref.gs)
    gds = float(ref.grid_ds)
    X0, Y0, v0 = float(x0[0]), float(x0[1]), max(float(x0[3]), 0.5)
    gx, gy, gyaw = pl.refarr[0], pl.refarr[1], pl.refarr[2]
    win = (pl.i0 + np.arange(-30, 60)) % M
    ic = int(win[np.argmin((gx[win] - X0) ** 2 + (gy[win] - Y0) ** 2)])
    c0, s0 = math.cos(gyaw[ic]), math.sin(gyaw[ic])
    s_car = ic * gds + (X0 - gx[ic]) * c0 + (Y0 - gy[ic]) * s0
    d_car = -(X0 - gx[ic]) * s0 + (Y0 - gy[ic]) * c0
    s_w = np.arange(0.0, S_H + 1e-9, STEP)
    sa = np.mod(s_car + s_w, ref.length)
    sg = np.r_[ref.gs, ref.length]
    dline = np.interp(sa, sg, np.r_[lc['dline'], lc['dline'][0]])
    kap_r = np.interp(sa, sg, np.r_[ref.gkappa, ref.gkappa[0]])
    halfw = float(np.abs(pl.body[:, 1]).max())
    halfl = float(np.abs(pl.body[:, 0]).max())
    need = halfw + float(pl.cfgv[4]) + LAT_MARGIN
    wr, wl = ref.d_bounds(sa)
    lo_w, hi_w = wr + need, wl - need                     # waypoint band between the walls
    # 1. one lateral requirement per seen obstacle, reached with a quintic ramp before it and released after it
    m_lo = mode.get('s_lo') if isinstance(mode, dict) else None
    lb = np.full(len(s_w), -np.inf)
    ub = np.full(len(s_w), np.inf)
    cl_dbg = []
    used = []                                              # (s0, s1 along the line [absolute], side, b) per cluster
    forced = _state.get('try_') if _state.get('try_') is not None else _state['force']
    items = [(c, None) for c in _clusters(_state['pts'], X0, Y0, ref, lc['tree'], s_car, halfl)]
    items += [(tuple(b[:4]), b[4]) for b in (_state.get('extra') or ())]     # --wp-opp: opponent box, side fixed
    for (cs0, cs1, cd0, cd1), fixed in sorted(items, key=lambda it: it[0]):
        a_, b_ = cs0 - halfl - S_MARGIN, cs1 + halfl + S_MARGIN
        on = (s_w >= a_) & (s_w <= b_)
        if not on.any() and b_ < 0:
            continue
        on_ = on if on.any() else (s_w <= b_)
        need_l, need_r = cd1 + need, cd0 - need
        g0, g1 = float(ref.wrap(s_car + cs0)), float(ref.wrap(s_car + cs1))
        fs = None if fixed is not None else _match(ref, forced, g0, g1)
        if fixed is not None:
            side = fixed
        elif fs is not None:
            side = fs['side']                              # side switched by the path check (--wp-side-check)
        elif m_lo is not None and cs0 - 0.3 <= m_lo <= cs1 + 0.3:
            side = mode.get('side', 'left')                # the mode's obstacle: its gap choice
        else:
            # the side the path moves less for, from where it already is over this obstacle's s-range (the line
            # pushed by the requirements of the obstacles before it = the mode's 'ego' rule along the path); no wall
            # band test (the normal-ray wall distance is unreliable in bends; walls: distance-field push + path check)
            with np.errstate(invalid='ignore'):
                dp = np.where(lb > ub, 0.5 * (lb + ub), np.clip(dline, lb, np.maximum(lb, ub)))
            d_prev = float(np.mean(dp[on_]))
            dev_l = max(need_l - d_prev, 0.0)
            dev_r = max(d_prev - need_r, 0.0)
            side = 'left' if dev_l <= dev_r else 'right'
        target = need_l if side == 'left' else need_r
        dd_ = abs(target - float(np.mean(dline[on_])))
        L = max(RAMP_MIN, math.sqrt(5.77 * max(dd_, 1e-3) / KAPPA_RAMP))   # quintic: max d'' = 5.77 dd / L^2
        rise = _quintic((s_w - (a_ - L)) / L)
        fall = 1.0 - _quintic((s_w - b_) / L)
        sig = np.minimum(rise, fall)                       # 0 -> 1 before, 1 over the obstacle, 1 -> 0 after
        req = dline + sig * (target - dline)
        cl_dbg.append(dict(s0=cs0, s1=cs1, d0=cd0, d1=cd1, side=side, target=target, a=a_, b=b_, L=L, req=req.copy()))
        if fixed is None:
            used.append((g0, g1, side, b_, cs0, cd0, cd1))
        if side == 'left':
            lb = np.maximum(lb, np.where(sig > 0, req, -np.inf))
        else:
            ub = np.minimum(ub, np.where(sig > 0, req, np.inf))
    # 2. line pushed by the requirements (opposite requirements overlapping -> their middle)
    bad = lb > ub
    if bad.any():
        STATS['conflict'] += 1
    with np.errstate(invalid='ignore'):
        d = np.where(bad, 0.5 * (lb + ub), np.clip(dline, lb, np.maximum(lb, ub)))
    # 3. start at the car: blend from its offset
    d_clip = d.copy()
    L0 = max(RAMP0, 0.5 * v0)
    wgt = _quintic(s_w / L0)
    d = (1 - wgt) * d_car + wgt * d
    d_blend = d.copy()
    # 4. clearance from the distance field (walls + every seen cell): where the circles covering the car are closer
    #    than the planner clearance + FIELD_MARGIN, push the waypoint sideways along the field gradient by part of the
    #    deficit; damped rounds with smoothing (in a narrow gap this settles in its middle)
    th = np.arctan2(ref.sy(sa, 1), ref.sx(sa, 1))
    nx, ny = -np.sin(th), np.cos(th)
    bx, by = ref.sx(sa), ref.sy(sa)
    eo = pl.eo
    res = float(eo[2])
    r_c, off_c = float(pl.opp_geom[0]), float(pl.opp_geom[1])
    need_c = float(pl.cfgv[4]) + FIELD_MARGIN
    _push(d, bx, by, nx, ny, pl.edt, float(eo[0]), float(eo[1]), res, r_c, off_c, need_c, PUSH_GAIN, PUSH_ROUNDS,
          int(round(SMOOTH / STEP)), float(d_car))
    # 5. x, y, speed
    wx, wy = bx + d * nx, by + d * ny
    hx = np.unwrap(np.arctan2(np.gradient(wy), np.gradient(wx)))
    kap = np.gradient(hx) / np.maximum(np.hypot(np.gradient(wx), np.gradient(wy)), 1e-4)
    vline = np.interp(sa, sg, np.r_[lc['vline'], lc['vline'][0]])
    vlim = np.minimum(vline, np.sqrt(lc['a_lat'] / np.maximum(np.abs(kap), 1e-3)))
    dist = np.hypot(np.diff(wx), np.diff(wy))
    a_b = float(pl.amax)
    for q in range(len(vlim) - 2, -1, -1):
        vlim[q] = min(vlim[q], math.sqrt(vlim[q + 1] ** 2 + 2 * a_b * dist[q]))
    _state['used'], _state['s_w'], _state['s_car'] = used, s_w, s_car
    _state['d_car'], _state['need'], _state['halfl'] = d_car, need, halfl
    _state.setdefault('sd_of', {})[id(wx)] = (sa, d.copy(), kap_r)     # for the guide-path cost (--wp-cost)
    if DBG is not None:
        DBG.update(s_w=s_w, sa=sa, s_car=s_car, d_car=d_car, dline=dline, lb=lb, ub=ub, lo_w=lo_w, hi_w=hi_w,
                   clusters=cl_dbg, d_clip=d_clip, d_blend=d_blend, d=d.copy(), L0=L0, bx=bx, by=by, nx=nx, ny=ny,
                   wx=wx, wy=wy, vlim=vlim.copy(), vline=vline, kap=kap, need=need, halfl=halfl)
    if DUMP is not None:
        DUMP.append(dict(wx=wx, wy=wy, vlim=vlim, s_w=s_w, d_st=d[::10], blocked=False, s_car=s_car,
                         x0=np.array(x0, float), pts=_state['pts'].copy()))
    return wx, wy, vlim


@njit(cache=True)
def _pursuit_nb(x0, p, nb, nblk, nsub, h, dt, dmax, amax, U, wx, wy, vlim):
    lr = p[1]
    L = p[0] + p[1]
    x = x0.copy()
    k1, k2, xm = np.empty(7), np.empty(7), np.empty(7)
    jw = 0
    n = wx.shape[0]
    tb = nblk * dt
    for b in range(nb):
        best = 1e18
        jb = jw
        for c in range(jw, min(jw + 80, n)):
            d2 = (wx[c] - x[0]) ** 2 + (wy[c] - x[1]) ** 2
            if d2 < best:
                best, jb = d2, c
        jw = jb
        Ld = max(0.4, 0.25 * x[3])
        jt = min(jw + int(round(Ld / 0.05)), n - 1)
        rx, ry = x[0] - lr * math.cos(x[2]), x[1] - lr * math.sin(x[2])
        alp = math.atan2(wy[jt] - ry, wx[jt] - rx) - x[2]
        alp = (alp + math.pi) % (2 * math.pi) - math.pi
        delta = min(max(math.atan2(2.0 * L * math.sin(alp), Ld), -dmax), dmax)
        jv = min(jw + int(round(max(x[3], 0.5) * tb / 0.05)), n - 1)
        a = min(max((vlim[jv] - x[3]) / tb, -amax), amax)
        U[b, 0] = delta
        U[b, 1] = a
        for _ in range(nblk * nsub):
            P._step(x, delta, a, p, h, k1, k2, xm)


@njit(cache=True)
def _near(wx, wy, px, py, jw):
    n = wx.shape[0]
    best = 1e18
    jb = jw
    for c in range(jw, min(jw + 80, n)):
        d2 = (wx[c] - px) ** 2 + (wy[c] - py) ** 2
        if d2 < best:
            best, jb = d2, c
    return best, jb


@njit(cache=True)
def _block_cost(x0, p, nblk, nsub, h, dl, a0, a1, nb_, wx, wy, jw0):
    """roll nb_ (1 or 2) blocks from x0 with steering dl (accel a0, then a1): sum of squared distances of the
    prediction-step points to the waypoints."""
    x = x0.copy()
    k1, k2, xm = np.empty(7), np.empty(7), np.empty(7)
    jw = jw0
    J = 0.0
    for b in range(nb_):
        a = a0 if b == 0 else a1
        for _i in range(nblk):
            for _ in range(nsub):
                P._step(x, dl, a, p, h, k1, k2, xm)
            d2, jw = _near(wx, wy, x[0], x[1], jw)
            J += d2
    return J


@njit(cache=True)
def _fit_nb(x0, p, nb, nblk, nsub, h, dmax, U, wx, wy, K, R):
    """C1: block by block, steering = the best of K values over [-dmax, dmax] (then R rounds of +-step refinement,
    step halved each round) by the squared distance to the waypoints over this block and the next one (same steering,
    as a short look-ahead); the accelerations of U (pure pursuit) are kept. U[:, 0] is overwritten."""
    x = x0.copy()
    k1, k2, xm = np.empty(7), np.empty(7), np.empty(7)
    jw = 0
    for b in range(nb):
        nb_ = 2 if b + 1 < nb else 1
        a1 = U[b + 1, 1] if b + 1 < nb else U[b, 1]
        best, dbest = 1e18, 0.0
        for c in range(K):
            dl = -dmax + 2.0 * dmax * c / (K - 1)
            J = _block_cost(x, p, nblk, nsub, h, dl, U[b, 1], a1, nb_, wx, wy, jw)
            if J < best:
                best, dbest = J, dl
        step = dmax / (K - 1)
        for _r in range(R):
            for sgn in (-1.0, 1.0):
                dl = min(max(dbest + sgn * step, -dmax), dmax)
                J = _block_cost(x, p, nblk, nsub, h, dl, U[b, 1], a1, nb_, wx, wy, jw)
                if J < best:
                    best, dbest = J, dl
            step *= 0.5
        U[b, 0] = dbest
        for _ in range(nblk * nsub):
            P._step(x, dbest, U[b, 1], p, h, k1, k2, xm)
        _, jw = _near(wx, wy, x[0], x[1], jw)


COST = False        # run.py --wp-cost: avoid mode: the planner's lateral / heading cost terms relative to the waypoints


def _set_guide(pl, path):
    """store the waypoints used for the nominal on the reference grid (refarr rows 4-6) and switch the planner's
    guide-path errors on (opt[16]); path None = off."""
    ra = pl.refarr
    ra[4:7] = 0.0
    on = 0.0
    sd = None if path is None else _state.get('sd_of', {}).get(id(path[0]))
    if sd is not None:
        sa, d, kap = sd
        M = ra.shape[1]
        gds = float(pl.ref.grid_ds)
        idx = np.round(sa / gds).astype(int) % M
        dp = np.gradient(d, STEP)
        ra[4, idx] = d
        ra[5, idx] = np.arctan2(dp, 1.0 - kap * d)
        ra[6, idx] = 1.0
        on = 1.0
    for o in (pl.opt_batch, pl.opt_full, pl.opt):
        if o.shape[0] > 16:
            o[16] = on


PW_EY_OFF = False   # run.py --wp-cost-pw-ey-off: no lateral-offset cost at all in pass-warm's own cycles
COST_PW_OFF = False # run.py --wp-cost-pw-off: guide-path cost off in cycles run by pass-warm (outer plan wrapper)


def install_outer():
    """wrap the outermost planner (after passwarm.install): every cycle starts with the guide-path cost off; only
    this module's own plan (the base planner's avoid nominal) switches it on, so pass-warm's own cycles use the
    reference-line errors."""
    outer = P.SamplingPlanner.plan

    def plan_outer(self, x0, u_prev, i0, mode):
        _set_guide(self, None)
        if PW_EY_OFF:                      # pass-warm's own cycles: lateral-offset term off (opt[16] = 2); the base
            for o in (self.opt_batch, self.opt_full, self.opt):     # planner's avoid nominal resets / sets it again
                if o.shape[0] > 16:
                    o[16] = 2.0
        return outer(self, x0, u_prev, i0, mode)
    P.SamplingPlanner.plan = plan_outer


WARM = False        # run.py --wp-warm: pass-warm elements inside the waypoint planner (no separate pass-warm module):
WARM_RANGE = 4.0    # ... active while the nearest checked obstacle starts within this distance ahead (or is alongside)
WARM_ST = ('mppi', 'best_sample', 'prev_plan')   # ... and last cycle applied a feasible plan
WARM_NOM_SD = 0.5   # samples around the waypoint nominal: noise x this
WARM_FRAC = 0.3     # fraction of the samples around the shifted last plan (warm start) ...
WARM_SD_D = 0.05    # ... with steering noise [rad] (pass-warm's value)
WARM_SD_A = 0.5     # ... and acceleration noise x this (pass-warm's value)


WARM_ALL = False    # run.py --warm-all: the warm-start samples in every cycle (normal mode too), not only near obstacles
WARM_ALL_NOM_SD = 1.0   # ... noise factor of the nominal-centred samples in those cycles


def _warm_setup(pl, x0, require_near=True, nom_sd=None):
    """switch the warm elements on for this cycle if the conditions hold; returns the planner's sigma to restore."""
    used = _state.get('used') or []
    near = [u for u in used if u[4] < WARM_RANGE and u[3] > 0.0]       # start within range, end not yet passed
    last = _state.get('last_plan')
    if (require_near and not near) or last is None or _state.get('last_status') not in WARM_ST:
        pl.warm_U = None
        return None
    nb, nblk = pl.nb, pl.nblk
    steps = np.vstack([last[1:], last[-1:]])                          # shifted by one prediction step
    pl.warm_U = steps[:nb * nblk].reshape(nb, nblk, 2).mean(axis=1)
    pl.warm_frac = WARM_FRAC
    pl.warm_sigma = np.tile([WARM_SD_D, WARM_SD_A * float(pl.sigma[1])], nb)
    sig0 = pl.sigma.copy()
    pl.sigma = sig0 * (WARM_NOM_SD if nom_sd is None else nom_sd)
    STATS['warm'] = STATS.get('warm', 0) + 1
    return sig0


FIT = False         # run.py --wp-fit: block steering fitted to the waypoints by rollouts (C1) instead of pure pursuit
FIT_K = 5
FIT_R = 2


CHECK = False       # run.py --wp-side-check: the mode's side fails the path check -> try the other sides
CHECK_RANGE = 6.0   # clusters starting within this distance ahead take part in the check / the side search
CHECK_KAPPA = 1.0   # fraction of the vehicle curvature limit tan(dmax) / wheelbase (1.35 1/m) the path may use
CLEAR_FAIL = 0.03   # the current side fails below this path clearance [m] (or above the curvature limit) ...
                    # ... and another side counts as passing from the planner clearance (0.05) on: two thresholds
COMMIT_MIN = 1.5    # an obstacle's side may only change while its start is at least max(COMMIT_MIN,
COMMIT_T = 0.5      # COMMIT_T x speed) ahead [m, s]; nearer obstacles keep their side
NEAR_DIST = 1.0     # obstacle (nearest checked) farther than this: one threshold (fail below the planner clearance or
K_FAR = 2.0         # at curvature >= K_FAR; another side passes from the planner clearance and curvature < K_FAR);
                    # nearer: two thresholds (fail: clearance < CLEAR_FAIL or curvature > 100 % of the vehicle limit;
K_PASS_NEAR = 0.9   # pass: planner clearance and curvature <= K_PASS_NEAR x vehicle limit)
CLEAR_GAIN = None   # also switch when the current path is below the planner clearance and another side's path has at
                    # least the planner clearance and CLEAR_GAIN more [m] (None = off)
LOG = None          # env WPS_CHECKLOG=<file.npy>: one record per check (s, v, sides, clearance, curvature, tries)


def _match(ref, entries, s0, s1):
    """the entry (dict s0, s1, side; absolute s on the line) whose s-range overlaps [s0, s1] (0.3 m tolerance)."""
    for f in entries:
        if ref.ds_wrap(s0, f['s1']) <= 0.3 and ref.ds_wrap(s1, f['s0']) >= -0.3:
            return f
    return None


def _check(pl, wx, wy, s_hi):
    """path check over 0.3 m < s <= s_hi (beyond the car's own pose, up to just behind the last obstacle checked):
    min body clearance (planner body points, heading = path tangent, planner field = walls + seen cells, half-cell
    convention) and max |curvature|. -> (clearance, kappa, kappa limit)"""
    s_w = _state['s_w']
    m = (s_w > 0.3) & (s_w <= s_hi)
    kv = CHECK_KAPPA * math.tan(float(pl.dmax)) / float(pl.p[0] + pl.p[1])
    if m.sum() < 3:
        return 1.0, 0.0, kv
    hd = np.unwrap(np.arctan2(np.gradient(wy), np.gradient(wx)))
    c, s_ = np.cos(hd[m]), np.sin(hd[m])
    B = pl.body
    px = wx[m][:, None] + B[None, :, 0] * c[:, None] - B[None, :, 1] * s_[:, None]
    py = wy[m][:, None] + B[None, :, 0] * s_[:, None] + B[None, :, 1] * c[:, None]
    eo = pl.eo
    cl = float(_bilinear(pl.edt, float(eo[0]), float(eo[1]), float(eo[2]), px, py).min() - 0.5 * float(eo[2]))
    k = np.abs(np.gradient(hd) / np.maximum(np.hypot(np.gradient(wx), np.gradient(wy)), 1e-4))[m]
    return cl, float(k.max()), kv


COMMIT_SHIFT = False    # run.py --wp-commit-shift: an obstacle's side may change only while its start is at least
                        # max(L(dd) + halfl + S_MARGIN, COMMIT_T v) ahead, dd = lateral shift from the car to the other
                        # side's target, L = the waypoints' own ramp length sqrt(5.77 dd / KAPPA_RAMP) (>= RAMP_MIN)


def _free(x0, used):
    """per checked obstacle: may its side still change?"""
    v = float(x0[3])
    if not COMMIT_SHIFT:
        d_commit = max(COMMIT_MIN, COMMIT_T * v)
        return [u[4] >= d_commit for u in used]
    d_car, need, halfl = _state['d_car'], _state['need'], _state['halfl']
    out = []
    for u in used:
        target = (u[6] + need) if u[2] == 'right' else (u[5] - need)        # the other side's lateral target
        dd = abs(target - d_car)
        L = max(RAMP_MIN, math.sqrt(5.77 * max(dd, 1e-3) / KAPPA_RAMP))
        out.append(u[4] >= max(L + halfl + S_MARGIN, COMMIT_T * v))
    return out


def _side_check(pl, x0, mode):
    """make the waypoints for the current sides; if they fail the check, try the other side combinations of the
    clusters ahead (fewest changes first, then larger clearance); a passing one is kept per obstacle in
    _state['force'] (the ModeSelector reads it for its obstacle, _make_path for every cluster) and the mode dict is
    re-selected in place. Returns the path for the nominal."""
    ref = pl.ref
    path = _make_path(pl, x0, mode)
    s_car = _state['s_car']
    _state['force'][:] = [f for f in _state['force'] if ref.ds_wrap(f['s1'], s_car) > -1.5]   # passed: forget
    used = [u for u in _state['used'] if u[4] < CHECK_RANGE]
    if not used:
        return path
    s_hi = max(u[3] for u in used) + 0.5
    STATS['checks'] += 1
    cl, km, kv = _check(pl, path[0], path[1], s_hi)
    need_c = float(pl.cfgv[4])
    kveh = math.tan(float(pl.dmax)) / float(pl.p[0] + pl.p[1])          # vehicle limit 1.35 1/m
    dist = min(u[4] for u in used)                                       # nearest checked obstacle ahead
    if dist > NEAR_DIST:          # far: a path below the planner clearance is not kept (it would be fixed early)
        ok = cl >= need_c and km < K_FAR
        k_pass = K_FAR - 1e-9
    else:                         # near: fail only when clearly not passable, pass only with margin
        ok = cl >= CLEAR_FAIL and km <= kveh
        k_pass = K_PASS_NEAR * kveh
    soft = CLEAR_GAIN is not None and ok and cl < float(pl.cfgv[4])   # below planner clearance: compare sides
    cur = tuple(u[2] for u in used)
    rec = dict(s=float(s_car), v=float(x0[3]), dist=float(dist), cur=cur, cl=cl, km=km, ok=ok, tried=[], new=None) if LOG is not None else None
    if rec is not None:
        LOG.append(rec)
    if ok and not soft:
        return path
    STATS['fail' if not ok else 'soft'] += 1
    # only obstacles still far enough ahead may change side (nearer ones: the car is committed)
    free = _free(x0, used)
    if not any(free):
        STATS['late'] += 1
        return path
    # candidates: first every changeable obstacle on the opposite side of its current one, then the other combinations
    # of the changeable ones (fewest changes first); the first passing one is taken
    flip = {'left': 'right', 'right': 'left'}
    opp = tuple(flip[sd] if fr else sd for sd, fr in zip(cur, free))
    rest = sorted((c for c in itertools.product(('left', 'right'), repeat=len(used))
                   if c not in (cur, opp) and all(a == b for a, b, fr in zip(c, cur, free) if not fr)),
                  key=lambda c: sum(a != b for a, b in zip(c, cur)))
    best = None
    for combo in [opp] + rest:
        _state['try_'] = [dict(s0=u[0], s1=u[1], side=sd) for u, sd in zip(used, combo)]
        try:
            p_ = _make_path(pl, x0, mode)
        finally:
            _state['try_'] = None
        cl_, km_, _ = _check(pl, p_[0], p_[1], s_hi)
        ok_ = cl_ >= need_c and km_ <= k_pass               # passing: planner clearance and the curvature limit
        if soft:
            ok_ = ok_ and cl_ >= cl + CLEAR_GAIN              # comparison: clearly wider than the current side
        if rec is not None:
            rec['tried'].append((combo, round(cl_, 3), round(km_, 2), ok_))
        if ok_:
            best = (None, combo, p_)
            break
    if best is None:
        STATS['nofix'] += 1
        return path
    if rec is not None:
        rec['new'] = best[1]
    STATS['switch'] += 1
    combo = best[1]
    for u, sd in zip(used, combo):                         # keep the passing sides per obstacle
        f = _match(ref, _state['force'], u[0], u[1])
        if f is None:
            _state['force'].append(dict(s0=u[0], s1=u[1], side=sd))
        else:
            f.update(s0=u[0] if ref.ds_wrap(u[0], f['s0']) < 0 else f['s0'],
                     s1=u[1] if ref.ds_wrap(u[1], f['s1']) > 0 else f['s1'], side=sd)
    ms = _state.get('ms')
    if ms is not None and 'sel_args' in _state:            # the mode follows (side, d_target) for its obstacle
        new = _sel0(ms, *_state['sel_args'])
        if isinstance(new, dict) and new.get('name') == 'avoid':
            mode.update(new)
    return _make_path(pl, x0, mode)


def _wp_nominal(x0, p, nb, nblk, nsub, h, U):
    t = time.perf_counter()
    pl = _ctx['pl']
    if _ctx.get('paths') is not None:                      # sample groups: this group's waypoints
        cached = _ctx['paths'][_ctx['gi']]
        _ctx['gi'] += 1
    else:
        cached = _ctx.pop('path', None)
    wx, wy, vlim = cached if cached is not None else _make_path(pl, x0, _ctx['mode'])
    used_path = (wx, wy)
    x0a, pa = np.asarray(x0, float), np.asarray(p, float)
    wx, wy = np.ascontiguousarray(wx), np.ascontiguousarray(wy)
    _pursuit_nb(x0a, pa, int(nb), int(nblk), int(nsub), float(h), float(pl.dt),
                float(pl.dmax), float(pl.amax), U, wx, wy, np.ascontiguousarray(vlim, dtype=float))
    if FIT:
        _fit_nb(x0a, pa, int(nb), int(nblk), int(nsub), float(h), float(pl.dmax), U, wx, wy, FIT_K, FIT_R)
    if COST:                                               # the rollouts after this nominal: errors to these waypoints
        _set_guide(pl, used_path)
    STATS['used'] += 1
    STATS['ms'] += (time.perf_counter() - t) * 1e3


def _use(d_t):
    pl, mode = _ctx.get('pl'), _ctx.get('mode')
    if pl is not None and _ctx.get('paths') is not None and _ctx['gi'] < len(_ctx['paths']):
        return True                                        # one nominal call per sample group, in group order
    return (pl is not None and isinstance(mode, dict) and mode.get('name') == 'avoid'
            and abs(float(d_t) - float(mode['d_target'])) < 1e-9)


def _opp_next():
    """--wp-opp sample groups: the next group's waypoints (None = the original nominal); False = not in that mode."""
    ps = _ctx.get('opp_paths')
    if ps is None or _ctx['gi'] >= len(ps):
        return False
    p_ = ps[_ctx['gi']]
    _ctx['gi'] += 1
    return p_


def nominal_pp(x0, p, nb, nblk, nsub, h, dt, ref, i0, grid_ds, Lref, v_ref, a_max, d_max, zone, d_t, U, vprof):
    p_ = _opp_next()
    if p_ is not False:
        if p_ is not None:
            _ctx['path'] = p_
            return _wp_nominal(x0, p, nb, nblk, nsub, h, U)
    elif _use(d_t):
        return _wp_nominal(x0, p, nb, nblk, nsub, h, U)
    _pp0(x0, p, nb, nblk, nsub, h, dt, ref, i0, grid_ds, Lref, v_ref, a_max, d_max, zone, d_t, U, vprof)


def nominal_pp_line(x0, p, nb, nblk, nsub, h, dt, ref, i0, Lref, refn, i0n, grid_dsn, Lrefn, v_ref, a_max,
                    d_max, zone, d_t, U, vprofn):
    p_ = _opp_next()
    if p_ is not False:
        if p_ is not None:
            _ctx['path'] = p_
            return _wp_nominal(x0, p, nb, nblk, nsub, h, U)
    elif _use(d_t):
        return _wp_nominal(x0, p, nb, nblk, nsub, h, U)
    _ppl0(x0, p, nb, nblk, nsub, h, dt, ref, i0, Lref, refn, i0n, grid_dsn, Lrefn, v_ref, a_max, d_max, zone, d_t, U,
          vprofn)


OPP = False         # run.py --wp-opp: overtake sample groups get waypoints too. The opponent's predicted motion is
                    # projected to one fixed (s, d) box: the s-range it covers while the ego (moving along the line
                    # with min(line profile, accel from its speed)) is longitudinally overlapping it (|ds| <=
                    # car length + S_MARGIN), the d-range of its predicted offset then +- half width.
                    #   follow    : static obstacles only (gap check as in avoid mode), speed capped at its vcap
                    #   pass_<sd> : static obstacles + the box on side sd; checked (body clearance from the field,
                    #               clearance to the box, curvature); failing -> other sides of the free static
                    #               obstacles (not kept); none passes -> the group is dropped
OPP_CLEAR = 0.03    # pass path: min body clearance to walls / seen cells and to the opponent box [m]
OPP_KAPPA = 2.0     # ... and curvature below this [1/m]


def _opp_box(pl, x0, side):
    """opponent prediction (pl.opp: poses at the check times, step pl.h) -> (cs0, cs1, cd0, cd1, side) relative to the
    car on the reference line + (i0, i1) ego-centre index range of body overlap on the s_w grid, or None."""
    pred = getattr(pl, 'opp', None)
    if pred is None or len(pred) < 2:
        return None
    ref = pl.ref
    lc = _line_data(pl)
    M = len(ref.gs)
    gds = float(ref.grid_ds)
    X0, Y0, v0 = float(x0[0]), float(x0[1]), max(float(x0[3]), 0.5)
    gx, gy, gyaw = pl.refarr[0], pl.refarr[1], pl.refarr[2]
    win = (pl.i0 + np.arange(-30, 60)) % M
    ic = int(win[np.argmin((gx[win] - X0) ** 2 + (gy[win] - Y0) ** 2)])
    s_car = ic * gds + (X0 - gx[ic]) * math.cos(gyaw[ic]) + (Y0 - gy[ic]) * math.sin(gyaw[ic])
    _, idx = lc['tree'].query(pred[:, :2])
    dx, dy = pred[:, 0] - ref.gx[idx], pred[:, 1] - ref.gy[idx]
    cy, sy = np.cos(ref.gyaw[idx]), np.sin(ref.gyaw[idx])
    so = np.asarray(ref.ds_wrap(ref.gs[idx] + dx * cy + dy * sy, s_car), float)
    do = -dx * sy + dy * cy
    tp = np.arange(len(pred)) * float(pl.h)
    v_o = max(float(so[-1] - so[0]) / max(tp[-1], 1e-6), 0.0)
    s_w = np.arange(0.0, S_H + 1e-9, STEP)
    sa = np.mod(s_car + s_w, ref.length)
    sg = np.r_[ref.gs, ref.length]
    vl = np.interp(sa, sg, np.r_[lc['vline'], lc['vline'][0]])
    ve = np.maximum(np.minimum(vl, np.sqrt(v0 ** 2 + 2.0 * float(pl.amax) * s_w)), 0.5)
    te = np.r_[0.0, np.cumsum(STEP / (0.5 * (ve[1:] + ve[:-1])))]
    halfl = float(np.abs(pl.body[:, 0]).max())
    halfw = float(np.abs(pl.body[:, 1]).max())
    r = s_w - (float(so[0]) + v_o * te)                     # ego centre - opponent centre when the ego is at s_w
    ov = np.abs(r) <= 2.0 * halfl + S_MARGIN
    if not ov.any():
        return None
    i_in = int(np.argmax(ov))
    rest = np.nonzero(~ov[i_in:])[0]
    i_out = i_in + int(rest[0]) - 1 if len(rest) else len(s_w) - 1
    dd = np.interp(np.linspace(te[i_in], te[i_out], 11), tp, do)
    cs0 = float(s_w[i_in]) + halfl + S_MARGIN
    cs1 = (float(s_w[i_out]) - halfl - S_MARGIN) if i_out < len(s_w) - 1 else S_H
    ov0 = np.nonzero(np.abs(r) <= 2.0 * halfl)[0]
    return (cs0, max(cs1, cs0), float(dd.min()) - halfw, float(dd.max()) + halfw, side), ov0


def _opp_ok(pl, path, box, ov0, used):
    """pass path check: body clearance (field), clearance to the box over the body-overlap range, curvature."""
    s_hi = max([u[3] for u in used] + [box[1] + float(np.abs(pl.body[:, 0]).max())]) + 0.5
    cl, km, _ = _check(pl, path[0], path[1], s_hi)
    sd = _state.get('sd_of', {}).get(id(path[0]))
    co = 1.0
    if sd is not None and len(ov0):
        d = sd[1][ov0]
        halfw = float(np.abs(pl.body[:, 1]).max())
        co = float((d - halfw - box[3]).min()) if box[4] == 'left' else float((box[2] - d - halfw).min())
    return cl >= OPP_CLEAR and co >= OPP_CLEAR and km < OPP_KAPPA


def _opp_pass_path(pl, x0, base, side):
    bx = _opp_box(pl, x0, side)
    if bx is None:
        STATS['opp_nobox'] = STATS.get('opp_nobox', 0) + 1
        return _make_path(pl, x0, base)                    # no overlap within S_H: static waypoints
    box, ov0 = bx
    _state['extra'] = [box]
    try:
        p_ = _make_path(pl, x0, base)
        used = [u for u in _state['used'] if u[4] < CHECK_RANGE]
        if _opp_ok(pl, p_, box, ov0, used):
            STATS['opp_ok'] = STATS.get('opp_ok', 0) + 1
            return p_
        free = _free(x0, used) if used else []
        cur = tuple(u[2] for u in used)
        combos = sorted((c for c in itertools.product(('left', 'right'), repeat=len(used))
                         if c != cur and all(a == b for a, b, fr in zip(c, cur, free) if not fr)),
                        key=lambda c: sum(a != b for a, b in zip(c, cur)))
        for combo in combos:
            _state['try_'] = [dict(s0=u[0], s1=u[1], side=sd) for u, sd in zip(used, combo)]
            try:
                q = _make_path(pl, x0, base)
            finally:
                _state['try_'] = None
            if _opp_ok(pl, q, box, ov0, used):
                STATS['opp_flip'] = STATS.get('opp_flip', 0) + 1
                return q
        STATS['opp_drop'] = STATS.get('opp_drop', 0) + 1
        return None
    finally:
        _state['extra'] = []


def _opp_groups(pl, x0, groups):
    """-> (groups kept, their waypoints (None = original nominal)); see OPP."""
    base = next((g for g in groups if g['name'] == 'follow'), None)
    sel = dict(base) if base is not None else dict(name='normal')
    keep, paths = [], []
    for gr in groups:
        if gr['name'].startswith('pass_'):
            p_ = _opp_pass_path(pl, x0, sel, gr['name'][5:])
            if p_ is None:
                continue
            keep.append(gr)
            paths.append(p_)
        else:
            keep.append(gr)
            paths.append('follow')
    for k, gr in enumerate(keep):                          # follow last: _state['used'] etc. = the static waypoints
        if paths[k] != 'follow':
            continue
        if 's_lo' not in gr:                               # base mode normal: original nominal (line, speed cap)
            paths[k] = None
            continue
        if CHECK:
            p_ = _side_check(pl, x0, gr)                    # may re-select the static mode in place
            gr['name'] = 'follow'
        else:
            p_ = _make_path(pl, x0, gr)
        vc = gr.get('vcap')
        paths[k] = p_ if vc is None else (p_[0], p_[1], np.minimum(p_[2], float(vc)))
    if not keep:
        keep, paths = groups[:1], [None]
    return keep, paths


def follow_path(pl, x0, i0, mode):
    """waypoints for a mode outside the planner (follow_ctl.py): the static obstacles only, sides as in avoid mode
    (gap check with --wp-gap-check). -> (wx, wy, vlim)"""
    global _state
    prev = _swap(pl)
    try:
        pl.i0 = int(i0)
        if CHECK and isinstance(mode, dict) and mode.get('s_lo') is not None:
            return _side_check(pl, x0, dict(mode))
        return _make_path(pl, x0, mode)
    finally:
        if prev is not None:
            _state = prev


def note_applied(pl, steps, status):
    """a plan applied without the planner (follow_ctl.py): the warm start of the next cycle continues it."""
    st = getattr(pl, '_wps_state', None) or _state
    st['last_plan'] = np.array(steps, float)
    st['last_status'] = status


GROUPS = False      # run.py --wp-groups: two MPPI sample groups (current sides / opposite sides), the planner's group
                    # selection (feasible average with the lowest cost, hysteresis for last cycle's) picks the side
GROUP_DROP_K = 2.0  # group B is not made when its waypoints are clearly impossible: curvature >= this ...
GROUP_DROP_C = 0.0  # ... or body clearance < this [m] (penetrating walls / seen cells)


def _keep(ref, used, sides):
    """remember these sides per obstacle (_state['force'], read by the ModeSelector and _make_path); obstacles more
    than 1.5 m behind the car are forgotten."""
    s_car = _state['s_car']
    _state['force'][:] = [f for f in _state['force'] if ref.ds_wrap(f['s1'], s_car) > -1.5]
    for u, sd in zip(used, sides):
        f = _match(ref, _state['force'], u[0], u[1])
        if f is None:
            _state['force'].append(dict(s0=u[0], s1=u[1], side=sd))
        else:
            f.update(s0=u[0] if ref.ds_wrap(u[0], f['s0']) < 0 else f['s0'],
                     s1=u[1] if ref.ds_wrap(u[1], f['s1']) > 0 else f['s1'], side=sd)


def _code(sides):
    return '/'.join(sd[0].upper() for sd in sides)


def _groups(pl, x0, mode):
    """[group A = the current sides (mode's side + wpsimple's rule), group B = every obstacle still far enough ahead
    (>= max(COMMIT_MIN, COMMIT_T v)) on the opposite side], their waypoints. One group when no obstacle may change
    or B's waypoints are clearly impossible."""
    pA = _make_path(pl, x0, mode)
    used = [u for u in _state['used'] if u[4] < CHECK_RANGE]
    if not used:
        return [mode], [pA], None
    _state['g_used'] = used
    cur = tuple(u[2] for u in used)
    d_commit = max(COMMIT_MIN, COMMIT_T * float(x0[3]))
    free = [u[4] >= d_commit for u in used]
    if not any(free):
        return [mode], [pA], (cur, None, 'near')
    flip = {'left': 'right', 'right': 'left'}
    opp = tuple(flip[sd] if fr else sd for sd, fr in zip(cur, free))
    _state['try_'] = [dict(s0=u[0], s1=u[1], side=sd) for u, sd in zip(used, opp)]
    try:
        pB = _make_path(pl, x0, mode)
    finally:
        _state['try_'] = None
    cl, km, _ = _check(pl, pB[0], pB[1], max(u[3] for u in used) + 0.5)
    if cl < GROUP_DROP_C or km >= GROUP_DROP_K:
        STATS['drop'] += 1
        return [mode], [pA], (cur, opp, 'drop')
    gA = dict(mode, name='avoid:' + _code(cur))
    gB = dict(mode, name='avoid:' + _code(opp))
    return [gA, gB], [pA, pB], (cur, opp, 'two')


def _swap(obj):
    """per-instance waypoint state: an object with _wps_state (e.g. the MPPI opponent's planner and mode selector)
    uses its own dict while its hook runs; everything else uses the module's (the ego's)."""
    global _state
    st = getattr(obj, '_wps_state', None)
    if st is None:
        return None
    prev, _state = _state, st
    return prev


def new_state():
    return dict(pts=np.zeros((0, 2)), force=[], try_=None)


def plan(self, x0, u_prev, i0, mode):
    global _state
    prev = _swap(self)
    try:
        return _plan_hook(self, x0, u_prev, i0, mode)
    finally:
        if prev is not None:
            _state = prev


def _plan_hook(self, x0, u_prev, i0, mode):
    _ctx['pl'], _ctx['mode'] = self, mode
    _state['sd_of'] = {}
    if COST:
        _set_guide(self, None)                             # off unless this cycle's avoid nominal sets it
    try:
        if OPP and isinstance(mode, (list, tuple)):
            self.i0 = int(i0)
            t = time.perf_counter()
            mode, _ctx['opp_paths'] = _opp_groups(self, x0, list(mode))
            _ctx['gi'] = 0
            STATS['opp_ms'] = STATS.get('opp_ms', 0.0) + (time.perf_counter() - t) * 1e3
            STATS['opp_cycles'] = STATS.get('opp_cycles', 0) + 1
        elif GROUPS and isinstance(mode, dict) and mode.get('name') == 'avoid':
            self.i0 = int(i0)
            t = time.perf_counter()
            groups, paths, info = _groups(self, x0, mode)
            STATS['check_ms'] += (time.perf_counter() - t) * 1e3
            STATS['checks'] += 1
            if len(groups) > 1:
                _ctx['paths'], _ctx['gi'] = paths, 0
                out = _plan0(self, x0, u_prev, i0, groups)
                STATS['two'] += 1
                won_b = out.get('group') == groups[1]['name']
                STATS['b_won'] += int(won_b)
                _keep(self.ref, _state['g_used'], info[1] if won_b else info[0])   # the winner = next cycle's A
                if LOG is not None:
                    LOG.append(dict(s=float(_state['s_car']), v=float(x0[3]), A=info[0], B=info[1], won=out.get('group'),
                                    status=out.get('status'), nfeas=out.get('n_feasible')))
                return out
            _ctx['path'] = paths[0]
            if LOG is not None:
                LOG.append(dict(s=float(_state['s_car']), v=float(x0[3]), A=info[0] if info else None,
                                B=info[1] if info else None, won=info[2] if info else 'one', status=None, nfeas=None))
        elif CHECK and isinstance(mode, dict) and mode.get('name') == 'avoid':
            self.i0 = int(i0)                                  # _make_path's car search window (plan sets it later)
            t = time.perf_counter()
            _ctx['path'] = _side_check(self, x0, mode)         # may switch mode's side in place
            STATS['check_ms'] += (time.perf_counter() - t) * 1e3
        sig0 = None
        if WARM or WARM_ALL:
            self.warm_U = None
            if WARM and isinstance(mode, dict) and mode.get('name') == 'avoid' and _ctx.get('path') is not None:
                sig0 = _warm_setup(self, x0)
            if sig0 is None and WARM_ALL and self.warm_U is None:
                sig0 = _warm_setup(self, x0, require_near=False, nom_sd=WARM_ALL_NOM_SD)
        try:
            out = _plan0(self, x0, u_prev, i0, mode)
        finally:
            if sig0 is not None:
                self.sigma = sig0
            self.warm_U = None
        if WARM or WARM_ALL:
            _state['last_status'] = out.get('status')
            _state['last_plan'] = None if getattr(self, 'plan_steps', None) is None else np.array(self.plan_steps, float)
        return out
    finally:
        _ctx.clear()


def select(self, s_ego, d_ego=0.0):
    global _state
    prev = _swap(self)
    try:
        return _select_hook(self, s_ego, d_ego)
    finally:
        if prev is not None:
            _state = prev


def _select_hook(self, s_ego, d_ego=0.0):
    _state['pts'] = self.pts
    _state['ms'], _state['sel_args'] = self, (s_ego, d_ego)
    self.force = _state['force']                               # mode.py: sides switched by the path check
    return _sel0(self, s_ego, d_ego)


def install():
    import atexit
    import os
    global DUMP
    global LOG
    for kv_ in filter(None, os.environ.get('WPS_SET', '').split(',')):   # experiments: WPS_SET="NAME=value,..."
        k_, v_ = kv_.split('=')
        globals()[k_.strip()] = eval(v_)
    if os.environ.get('WPS_CHECKLOG'):
        LOG = []
        atexit.register(lambda: np.save(os.environ['WPS_CHECKLOG'], np.array(LOG, dtype=object), allow_pickle=True))
    if os.environ.get('WPP_DUMP'):
        DUMP = []
        atexit.register(lambda: np.save(os.environ['WPP_DUMP'], np.array(DUMP, dtype=object), allow_pickle=True))
    atexit.register(lambda: print(f"wp path: used in {STATS['used']} avoid plans (nominal feasible in 0), blocked {STATS['blocked']}, "
                                  f"mean {STATS['ms'] / max(STATS['used'], 1):.1f} ms (conflicts {STATS['conflict']})"
                                  + (f"; gap check: {STATS['checks']} checks, failed {STATS['fail']}, below clearance {STATS['soft']}, switched {STATS['switch']}, "
                                     f"no passing side {STATS['nofix']}, too near to switch {STATS['late']}, mean {STATS['check_ms'] / max(STATS['checks'], 1):.1f} ms"
                                     if CHECK else '')
                                  + (f"; groups: {STATS['checks']} avoid cycles, two groups in {STATS['two']} (B won {STATS['b_won']}), "
                                     f"B dropped {STATS['drop']}, mean {STATS['check_ms'] / max(STATS['checks'], 1):.1f} ms"
                                     if GROUPS else '')
                                  + (f"; warm cycles {STATS.get('warm', 0)}" if (WARM or WARM_ALL) else ''), flush=True))
    P.nominal_pp = nominal_pp
    P.nominal_pp_line = nominal_pp_line
    P.SamplingPlanner.plan = plan
    MD.ModeSelector.select = select
