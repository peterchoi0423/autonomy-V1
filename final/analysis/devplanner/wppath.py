"""Obstacle-passing waypoint path as the avoid-mode sampling centre (run.py --wp-path).

In avoid mode the nominal input of the MPPI (the mean the samples are drawn around) is pure pursuit on a path that is
searched every cycle through the free space ahead, instead of a line shifted by a fixed offset to one side.  Nothing in
it is specific to one obstacle, one side or one layout: the side, the passing offset, several obstacles in a row, gaps
next to walls and the way back to the line all come out of the same search.

1. Free space = the planner's own distance field (known walls + every obstacle cell the LiDAR has seen) plus, for the
   path only, an assumed depth behind every seen obstacle surface: each seen cell is extended SHADOW m along the ray
   from the car (the far side of an obstacle is unseen; the samples are still checked against seen cells only).
2. Control points on a lattice in the Frenet frame of the reference line: stations every DS m from the car over S_H m,
   lateral grid DD m.  The path itself is the quadratic uniform B-spline of these control points (Bezier segments
   between edge midpoints, C1); the first control point is the car, with a phantom point behind it along the car's
   heading.  Dynamic programming over (station, lateral cell, incoming lateral step); a transition fixes three
   consecutive control points = one whole spline segment, so its exact maximum curvature and its point nearest the
   corner are known.  Cost per metre:
       W_CLR  * (max(0, C_PREF - c) / C_PREF)^2      c = clearance of the 3 circles covering the body
       W_OFF  * (d - d_line)^2                       d_line = the nominal line (or the reference line itself)
       W_SLOPE * d'^2 + W_DD * (kappa - kappa_parallel)^2   (kappa_parallel = curvature of a path parallel to the line)
       W_PREV * (d - d_prev)^2                       last cycle's path (no left / right flicker)
   Hard limits (from the second station on): body clearance (the planner's body points and half-cell rule;
   checked only where the covering circles are closer) >= the planner's clearance on the control polygon (every
   DS / NSUB) and at every segment's corner point of the spline, max |kappa| <= KAPPA_MAX x the vehicle's tan(delta_max) / wheelbase,
   lateral steps from DJ_SET (|slope| <= 1.5), Frenet frame valid (kappa_ref d < 0.9).  No way to the end of the
   lattice (blocked) -> the path ends at the farthest reachable station and the speed target brakes to 0 there.
3. Speed along the path = min(line speed profile, sqrt(a_lat / |kappa_path|)) with a_lat = the line's own lateral
   acceleration budget (99th percentile of v^2 |kappa| of its profile), then a backward braking pass with a_max.
4. Nominal input = pure pursuit on the path (look-ahead max(0.4, 0.25 v)) rolled out on the planner model, one
   (steer, accel) per input block, like planner.nominal_pp.
Everything else (noise, cost, constraints, selection, fallbacks) is unchanged.
"""
import math
import time

import numpy as np
from numba import njit
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

import mode as MD
import planner as P

DS = 0.5            # station spacing [m]
NSUB = 2            # clearance checks per polygon edge (every 0.25 m)
DD = 0.05           # lateral grid [m]
S_H = 10.0          # path length searched [m]
# lateral steps per station [cells]: fine near 0, coarse up to slope 1.5 (56 deg to the reference line; the line may
# bend away from where the path has to go)
DJ_SET = np.array([-15, -11, -8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 8, 11, 15], np.int64)
KAPPA_MAX = 0.9     # x vehicle curvature limit
C_PREF = 0.25       # body clearance wanted when there is room
SHADOW = 0.5        # assumed depth behind seen obstacle surfaces [m]
W_CLR, W_OFF, W_SLOPE, W_DD, W_PREV = 20.0, 1.0, 0.5, 0.5, 2.0
PREV_CYCLES = 10    # last path used for consistency if made within this many plan calls

_ctx = {}
_state = dict(pts=np.zeros((0, 2)), calls=0)
_plan0 = P.SamplingPlanner.plan
_pp0 = P.nominal_pp
_ppl0 = P.nominal_pp_line
_sel0 = MD.ModeSelector.select
STATS = dict(used=0, blocked=0, ms=0.0)
DUMP = None         # list -> every path is kept and saved at exit (env WPP_DUMP=<file.npy>)


@njit(cache=True)
def _field(edt, ox, oy, res, loc, lox, loy, x, y):
    v = P._edt_lookup(edt, ox, oy, res, x, y)
    if loc.shape[0] > 1:
        fx = (x - lox) / res - 0.5
        fy = (y - loy) / res - 0.5
        if fx >= 0.0 and fy >= 0.0 and fx < loc.shape[1] - 1 and fy < loc.shape[0] - 1:
            w = P._edt_lookup(loc, lox, loy, res, x, y)
            if w < v:
                v = w
    return v


@njit(cache=True)
def _body_clear(edt, ox, oy, res, loc, lox, loy, body, X, Y, ch, sh):
    """min clearance of the body points at pose (X, Y, heading (ch, sh)), - half a cell like the planner."""
    c = 1e9
    for q in range(body.shape[0]):
        v = _field(edt, ox, oy, res, loc, lox, loy, X + body[q, 0] * ch - body[q, 1] * sh,
                   Y + body[q, 0] * sh + body[q, 1] * ch) - 0.5 * res
        if v < c:
            c = v
    return c


@njit(cache=True)
def _circ_clear(edt, ox, oy, res, loc, lox, loy, r_c, off_c, X, Y, ch, sh):
    """clearance of the 3 circles covering the body (<= body clearance), - half a cell."""
    c = 1e9
    for o in range(-1, 2):
        v = _field(edt, ox, oy, res, loc, lox, loy, X + o * off_c * ch, Y + o * off_c * sh) - r_c - 0.5 * res
        if v < c:
            c = v
    return c


@njit(cache=True)
def _clear(edt, ox, oy, res, loc, lox, loy, body, r_c, off_c, clr, X, Y, ch, sh):
    """(clearance for the cost, body clearance >= clr?): circles first (they contain the body), body points only if
    the circles are closer than clr."""
    c = _circ_clear(edt, ox, oy, res, loc, lox, loy, r_c, off_c, X, Y, ch, sh)
    if c >= clr:
        return c, True
    cb = _body_clear(edt, ox, oy, res, loc, lox, loy, body, X, Y, ch, sh)
    return c, cb >= clr


@njit(cache=True)
def _edge_row(i, j, C, E, CEND, DJ, NK, NJ, d_lo, dd, ds, nsub, h, CC, fx, fy, fs, fc, fkap, dline, dprev, hprev,
              edt, ox, oy, res, loc, lox, loy, body, r_c, off_c, bmax, halfw, clr, c_pref, w_clr, w_off, w_slope,
              w_prev):
    """E[j, k] = cost of the polygon edge from (station i, cell j) with lateral step DJ[k] (inf = invalid /
    unreachable); CEND[i + 1, j + DJ[k], k] = body clearance at its end point (heading of the edge)."""
    INF = 1e18
    reach = False
    for ki in range(NK):
        if C[i, j, ki] < INF:
            reach = True
    for kk in range(NK):
        E[j, kk] = INF
    if not reach:
        return
    d0 = d_lo + j * dd
    for kk in range(NK):
        dj = DJ[kk]
        jn = j + dj
        if jn < 0 or jn >= NJ:
            continue
        slope = dj * dd / ds
        c_sum = 0.0
        ok = True
        c = c_pref
        for q in range(1, nsub + 1):
            f = i * nsub + q
            d = d0 + dj * dd * q / nsub
            jl = int((d - d_lo) / dd)
            jh = jl + 1 if jl + 1 < NJ else jl
            cl = min(CC[f, jl], CC[f, jh])
            if cl < -0.5 or (i > 0 and max(CC[f, jl], CC[f, jh]) < halfw - 0.5 * dd):
                ok = False                       # an obstacle inside the body's inscribed band at the centre
                break
            if cl - 0.5 * dd - bmax >= c_pref:
                # the field is 1-Lipschitz: every body point is within bmax + dd / 2 of a grid centre -> all body
                # points have clearance >= c_pref: no cost, hard limit met, no lookups needed
                c = c_pref
            else:
                X = fx[f] - d * fs[f]
                Y = fy[f] + d * fc[f]
                tq = 1.0 - fkap[f] * d                  # heading = ref yaw + atan2(slope, 1 - kappa d)
                nq = math.sqrt(tq * tq + slope * slope)
                ch = (fc[f] * tq - fs[f] * slope) / nq
                sh = (fs[f] * tq + fc[f] * slope) / nq
                c, fine = _clear(edt, ox, oy, res, loc, lox, loy, body, r_c, off_c, clr, X, Y, ch, sh)
                if i > 0 and not fine:
                    ok = False
                    break
            e = c_pref - c
            if e < 0.0:
                e = 0.0
            c_sum += w_clr * (e / c_pref) ** 2 + w_off * (d - dline[f]) ** 2
            if hprev[f] > 0.5:
                c_sum += w_prev * (d - dprev[f]) ** 2
        if ok:
            E[j, kk] = c_sum * h + w_slope * slope * slope * ds
            CEND[i + 1, jn, kk] = c


@njit(cache=True)
def _search(fx, fy, fyaw, fkap, dline, dprev, hprev, NS, NJ, DJ, d_lo, j0, X0, Y0, hx0, hy0, edt, ox, oy, res,
            loc, lox, loy, body, r_c, off_c, kap_max, prm):
    """DP over (station, lateral cell, incoming lateral step index).  f* arrays = reference samples every DS / NSUB
    from the car.  Returns d per station (control points) of the best path and the last reachable station."""
    ds, nsub, dd = prm[0], int(prm[1]), prm[2]
    clr, c_pref = prm[3], prm[4]
    w_clr, w_off, w_slope, w_dd, w_prev = prm[5], prm[6], prm[7], prm[8], prm[9]
    NK = DJ.shape[0]
    INF = 1e18
    h = ds / nsub
    nf = fx.shape[0]
    fs, fc = np.sin(fyaw), np.cos(fyaw)
    bmax = 0.0
    halfw = 1e9
    for q in range(body.shape[0]):
        bmax = max(bmax, math.hypot(body[q, 0], body[q, 1]))
        if abs(body[q, 1]) > 1e-6:
            halfw = min(halfw, abs(body[q, 1]))
    # centre clearance on the grid (heading independent): cheap rejection of walls / obstacles / frame folds
    CC = np.empty((nf, NJ))
    for f in range(nf):
        for j in range(NJ):
            d = d_lo + j * dd
            if fkap[f] * d > 0.9:
                CC[f, j] = -1.0
            else:
                CC[f, j] = _field(edt, ox, oy, res, loc, lox, loy, fx[f] - d * fs[f], fy[f] + d * fc[f]) - 0.5 * res
    # control points (station nodes) in x, y; station 0 = the car itself
    NX = np.empty((NS + 1, NJ))
    NY = np.empty((NS + 1, NJ))
    for i in range(NS + 1):
        f = i * nsub
        for j in range(NJ):
            d = d_lo + j * dd
            NX[i, j] = fx[f] - d * fs[f]
            NY[i, j] = fy[f] + d * fc[f]
    NX[0, j0] = X0
    NY[0, j0] = Y0
    C = np.full((NS + 1, NJ, NK), INF)
    CEND = np.full((NS + 1, NJ, NK), c_pref)
    BJ = np.zeros((NS + 1, NJ, NK), np.int32)
    BK = np.zeros((NS + 1, NJ, NK), np.int32)
    C[0, j0, 0] = 0.0
    E = np.empty((NJ, NK))
    last = 0
    for i in range(NS):
        for j in range(NJ):
            _edge_row(i, j, C, E, CEND, DJ, NK, NJ, d_lo, dd, ds, nsub, h, CC, fx, fy, fs, fc, fkap, dline, dprev,
                      hprev, edt, ox, oy, res, loc, lox, loy, body, r_c, off_c, bmax, halfw, clr, c_pref, w_clr, w_off,
                      w_slope, w_prev)
        any_ = False
        kap = fkap[i * nsub]
        for j in range(NJ):
            d0 = d_lo + j * dd
            qn = 1.0 - kap * d0
            if qn < 0.1:
                continue
            k_par = kap / qn                          # curvature of a path parallel to the line here
            px, py = NX[i, j], NY[i, j]
            cnode = CC[i * nsub, j]
            for ki in range(NK):
                cc = C[i, j, ki]
                if cc >= INF:
                    continue
                if i == 0:                            # phantom control point behind the car along its heading
                    ax, ay = px - ds * hx0, py - ds * hy0
                    c_in = c_pref
                else:
                    jp = j - DJ[ki]
                    ax, ay = NX[i - 1, jp], NY[i - 1, jp]
                    c_in = CEND[i, j, ki]
                for ko in range(NK):
                    e = E[j, ko]
                    if e >= INF:
                        continue
                    jn = j + DJ[ko]
                    bx, by = NX[i + 1, jn], NY[i + 1, jn]
                    # quadratic B-spline segment of control point i: Bezier from the edge midpoint before it to the
                    # one after it, control point P.  With half edges a, b: r'(t) = 2((1-t) a + t b), r'' = 2(b - a),
                    # kappa(t) = (a x b) / (2 |(1-t) a + t b|^3) -> exact maximum over the whole segment
                    ax2, ay2 = 0.5 * (px - ax), 0.5 * (py - ay)
                    bx2, by2 = 0.5 * (bx - px), 0.5 * (by - py)
                    cr = ax2 * by2 - ay2 * bx2
                    gx_, gy_ = ax2 - bx2, ay2 - by2
                    g2 = gx_ * gx_ + gy_ * gy_
                    tt = (ax2 * gx_ + ay2 * gy_) / g2 if g2 > 1e-12 else 0.5
                    tt = min(max(tt, 0.0), 1.0)
                    mx, my = (1.0 - tt) * ax2 + tt * bx2, (1.0 - tt) * ay2 + tt * by2
                    mn = math.sqrt(mx * mx + my * my)
                    if mn < 1e-6:
                        continue
                    if i > 0 and abs(cr) / (2.0 * mn ** 3) > kap_max:
                        continue
                    hx_, hy_ = 0.5 * (ax2 + bx2), 0.5 * (ay2 + by2)      # r'(1/2) / 4
                    hn = math.sqrt(hx_ * hx_ + hy_ * hy_)
                    if hn < 1e-6:
                        continue
                    kp = cr / (2.0 * hn ** 3)                            # curvature at the segment's middle
                    v = cc + e + w_dd * (kp - k_par) ** 2 * ds
                    if v >= C[i + 1, jn, ko]:
                        continue                              # no improvement: skip the clearance check
                    if i > 0:
                        # body clearance at the curve's point nearest the corner, (A + 6P + B) / 8.  Bounds from the
                        # 1-Lipschitz field before the exact check: (1) any heading: centre clearance at the node -
                        # |K - P| - body radius; (2) the incoming edge's end clearance - |K - P| - bmax |heading change|
                        kx, ky = (ax + 6.0 * px + bx) / 8.0, (ay + 6.0 * py + by) / 8.0
                        dk = math.hypot(kx - px, ky - py)
                        if cnode - dk - bmax < clr:
                            hin = math.atan2(py - ay, px - ax)
                            hk = math.atan2(hy_, hx_)
                            dh = abs((hk - hin + math.pi) % (2.0 * math.pi) - math.pi)
                            if c_in - dk - bmax * dh < clr:
                                if not _clear(edt, ox, oy, res, loc, lox, loy, body, r_c, off_c, clr, kx, ky,
                                              hx_ / hn, hy_ / hn)[1]:
                                    continue
                    if v < C[i + 1, jn, ko]:
                        C[i + 1, jn, ko] = v
                        BJ[i + 1, jn, ko] = j
                        BK[i + 1, jn, ko] = ki
                        any_ = True
        if not any_:
            break
        last = i + 1
    # best end state at the last reachable station (+ terminal pull to the line)
    best = INF
    bj, bk = j0, 0
    for j in range(NJ):
        d = d_lo + j * dd
        for k in range(NK):
            if C[last, j, k] < INF:
                v = C[last, j, k] + w_off * (d - dline[last * nsub]) ** 2 + w_slope * (DJ[k] * dd / ds) ** 2
                if v < best:
                    best, bj, bk = v, j, k
    out = np.zeros(last + 1)
    j, k = bj, bk
    for i in range(last, -1, -1):
        out[i] = d_lo + j * dd
        if i > 0:
            j, k = BJ[i, j, k], BK[i, j, k]
    return out, last


def _qbspline(P_, step=0.05):
    """quadratic uniform B-spline of control points P_ (n, 2; P_[0] = phantom behind the car): Bezier segments from
    edge midpoint to edge midpoint, then straight from the last midpoint to the last control point.  -> points every
    ~step m (constant arc length) and their parameter (control-point index, 0 = the car)."""
    t = np.linspace(0.0, 1.0, 21)[:-1][:, None]
    seg, par = [], []
    for i in range(1, len(P_) - 1):
        A, B, C = 0.5 * (P_[i - 1] + P_[i]), P_[i], 0.5 * (P_[i] + P_[i + 1])
        seg.append((1 - t) ** 2 * A + 2 * t * (1 - t) * B + t ** 2 * C)
        par.append(i - 1.5 + t[:, 0])
    A, B = 0.5 * (P_[-2] + P_[-1]), P_[-1]
    seg.append((1 - t) * A + t * B)
    par.append(len(P_) - 2.5 + 0.5 * t[:, 0])
    seg.append(P_[-1][None, :])
    par.append(np.array([len(P_) - 2.0]))
    Q = np.vstack(seg)
    u = np.concatenate(par)
    keep = u >= 0.0 - 1e-9                                  # from the car on (drop the part behind it)
    Q, u = Q[keep], u[keep]
    sl = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(Q, axis=0).T))])
    s_new = np.arange(0.0, sl[-1] + 1e-9, step)
    return np.interp(s_new, sl, Q[:, 0]), np.interp(s_new, sl, Q[:, 1]), np.interp(s_new, sl, u), s_new


def _line_data(pl):
    """per planner (cached): d of the nominal line in the reference frame, line speed on the reference grid, a_lat."""
    lc = getattr(pl, '_wpp_line', None)
    if lc is not None:
        return lc
    ref = pl.ref
    if pl.nom is not None:
        rn = pl.nom['ref']
        tree = cKDTree(np.column_stack([rn.gx, rn.gy]))
        _, k = tree.query(np.column_stack([ref.gx, ref.gy]))
        dx, dy = rn.gx[k] - ref.gx, rn.gy[k] - ref.gy
        dline = -dx * np.sin(ref.gyaw) + dy * np.cos(ref.gyaw)
        vline = pl.nom['vprof'][k]
        a_lat = float(np.percentile(pl.nom['vprof'] ** 2 * np.abs(rn.gkappa), 99))
    else:
        dline = np.zeros(len(ref.gs))
        vline = pl.vprof if len(pl.vprof) else np.full(len(ref.gs), float(pl.cfgv[0]))
        a_lat = float(np.percentile(vline ** 2 * np.abs(ref.gkappa), 99))
    veh_k = math.tan(pl.dmax) / float(pl.p[0] + pl.p[1])
    lc = dict(dline=dline, vline=np.asarray(vline, float), a_lat=a_lat, kap_max=KAPPA_MAX * veh_k)
    pl._wpp_line = lc
    print(f'wp path: line a_lat {a_lat:.2f} m/s^2, curvature limit {lc["kap_max"]:.2f} 1/m', flush=True)
    return lc


def _shadow_field(pts, X0, Y0, res, margin):
    """local distance field of seen obstacle cells + their assumed depth along the ray from the car."""
    if len(pts) == 0:
        return np.zeros((1, 1)), 0.0, 0.0
    sel = np.hypot(pts[:, 0] - X0, pts[:, 1] - Y0) < S_H + 2.0
    p = pts[sel]
    if len(p) == 0:
        return np.zeros((1, 1)), 0.0, 0.0
    u = p - np.array([X0, Y0])
    u /= np.maximum(np.hypot(u[:, 0], u[:, 1]), 1e-6)[:, None]
    t = np.arange(0.0, SHADOW + 1e-9, 0.5 * res)
    q = (p[:, None, :] + t[None, :, None] * u[:, None, :]).reshape(-1, 2)
    lox, loy = q[:, 0].min() - margin, q[:, 1].min() - margin
    W = int(math.ceil((q[:, 0].max() + margin - lox) / res)) + 1
    H = int(math.ceil((q[:, 1].max() + margin - loy) / res)) + 1
    occ = np.zeros((H, W), bool)
    occ[((q[:, 1] - loy) / res).astype(int), ((q[:, 0] - lox) / res).astype(int)] = True
    return np.ascontiguousarray(distance_transform_edt(~occ) * res), float(lox), float(loy)


def _make_path(pl, x0):
    ref = pl.ref
    lc = _line_data(pl)
    M = len(ref.gs)
    gds = float(ref.grid_ds)
    X0, Y0 = float(x0[0]), float(x0[1])
    gx, gy, gyaw = pl.refarr[0], pl.refarr[1], pl.refarr[2]
    win = (pl.i0 + np.arange(-30, 60)) % M
    ic = int(win[np.argmin((gx[win] - X0) ** 2 + (gy[win] - Y0) ** 2)])
    c0, s0 = math.cos(gyaw[ic]), math.sin(gyaw[ic])
    s_car = ic * gds + (X0 - gx[ic]) * c0 + (Y0 - gy[ic]) * s0
    d_car = -(X0 - gx[ic]) * s0 + (Y0 - gy[ic]) * c0
    hcar = float(x0[2]) + float(x0[4])                     # direction of travel
    NS = int(round(S_H / DS))
    sf = s_car + np.arange(NS * NSUB + 1) * (DS / NSUB)
    sg = np.r_[ref.gs, ref.length]
    sfm = np.mod(sf, ref.length)
    fx, fy = ref.sx(sfm), ref.sy(sfm)
    fyaw = np.unwrap(np.arctan2(ref.sy(sfm, 1), ref.sx(sfm, 1)))
    fkap = np.interp(sfm, sg, np.r_[ref.gkappa, ref.gkappa[0]])
    dline = np.interp(sfm, sg, np.r_[lc['dline'], lc['dline'][0]])
    wr, wl = ref.d_bounds(sf)
    d_lo = min(float(max(np.min(wr), -4.0)), d_car - DD)
    d_hi = max(float(min(np.max(wl), 4.0)), d_car + DD)
    NJ = int((d_hi - d_lo) / DD) + 1
    j0 = int(np.clip(round((d_car - d_lo) / DD), 0, NJ - 1))
    # last path (consistency)
    dprev = np.zeros(len(sf))
    hprev = np.zeros(len(sf))
    pv = getattr(pl, '_wpp_prev', None)
    if pv is not None and _state['calls'] - pv['call'] <= PREV_CYCLES:
        rel = ref.ds_wrap(sf, pv['s0'])
        inside = (rel >= 0.0) & (rel <= pv['s_st'][-1])
        dprev[inside] = np.interp(rel[inside], pv['s_st'], pv['d_st'])
        hprev[inside] = 1.0
    eo = pl.eo
    res = float(eo[2])
    t1 = time.perf_counter()
    loc, lox, loy = _shadow_field(_state['pts'], X0, Y0, res, C_PREF + 0.5)
    t2 = time.perf_counter()
    prm = np.array([DS, NSUB, DD, float(pl.cfgv[4]), C_PREF, W_CLR, W_OFF, W_SLOPE, W_DD, W_PREV], float)
    d_st, last = _search(fx, fy, fyaw, fkap, dline, dprev, hprev, NS, NJ, DJ_SET, d_lo, j0, X0, Y0,
                         math.cos(hcar), math.sin(hcar), pl.edt, float(eo[0]), float(eo[1]), res, loc, lox, loy,
                         np.ascontiguousarray(pl.body, dtype=float), float(pl.opp_geom[0]), float(pl.opp_geom[1]),
                         lc['kap_max'], prm)
    t3 = time.perf_counter()
    STATS['shadow_ms'] = STATS.get('shadow_ms', 0.0) + (t2 - t1) * 1e3
    STATS['search_ms'] = STATS.get('search_ms', 0.0) + (t3 - t2) * 1e3
    blocked = last < NS
    STATS['blocked'] += int(blocked)
    # the path = the B-spline of the control points the search fixed (car, stations, phantom ahead)
    s_st = np.arange(last + 1) * DS
    k_ = (np.arange(last + 1) * NSUB)
    Pc = np.column_stack([fx[k_] - d_st * np.sin(fyaw[k_]), fy[k_] + d_st * np.cos(fyaw[k_])])
    Pc[0] = (X0, Y0)
    ph0 = Pc[0] - DS * np.array([math.cos(hcar), math.sin(hcar)])
    wx, wy, u, s_w = _qbspline(np.vstack([ph0, Pc]))
    # speed: line profile, curvature limit with the line's lateral acceleration, braking pass
    hx = np.unwrap(np.arctan2(np.gradient(wy), np.gradient(wx)))
    kap = np.gradient(hx) / np.maximum(np.hypot(np.gradient(wx), np.gradient(wy)), 1e-4)
    sa = np.mod(s_car + u * DS, ref.length)
    vline = np.interp(sa, sg, np.r_[lc['vline'], lc['vline'][0]])
    vlim = np.minimum(vline, np.sqrt(lc['a_lat'] / np.maximum(np.abs(kap), 1e-3)))
    if blocked:
        vlim[-1] = 0.0
    a_b = float(pl.amax)
    dist = np.hypot(np.diff(wx), np.diff(wy))
    for q in range(len(vlim) - 2, -1, -1):
        vlim[q] = min(vlim[q], math.sqrt(vlim[q + 1] ** 2 + 2 * a_b * dist[q]))
    pl._wpp_prev = dict(s0=s_car, s_st=s_st, d_st=d_st, call=_state['calls'])
    pl._wpp_dbg = dict(wx=wx, wy=wy, vlim=vlim, s_w=s_w, d_st=d_st, blocked=blocked, s_car=s_car, ctrl=Pc)
    if DUMP is not None:
        DUMP.append(dict(pl._wpp_dbg, x0=np.array(x0, float), call=_state['calls'], d_lo=d_lo, NJ=NJ, j0=j0,
                         pts=_state['pts'].copy()))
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
        if math.hypot(wx[jt] - rx, wy[jt] - ry) < 0.3:     # path end reached (blocked): keep the wheel straight
            delta = 0.0
        else:
            alp = math.atan2(wy[jt] - ry, wx[jt] - rx) - x[2]
            alp = (alp + math.pi) % (2 * math.pi) - math.pi
            delta = min(max(math.atan2(2.0 * L * math.sin(alp), Ld), -dmax), dmax)
        jv = min(jw + int(round(max(x[3], 0.5) * tb / 0.05)), n - 1)
        a = min(max((vlim[jv] - x[3]) / tb, -amax), amax)
        U[b, 0] = delta
        U[b, 1] = a
        for _ in range(nblk * nsub):
            P._step(x, delta, a, p, h, k1, k2, xm)


def _wp_nominal(x0, p, nb, nblk, nsub, h, U):
    t = time.perf_counter()
    pl = _ctx['pl']
    wx, wy, vlim = _make_path(pl, x0)
    _pursuit_nb(np.asarray(x0, float), np.asarray(p, float), int(nb), int(nblk), int(nsub), float(h), float(pl.dt),
                float(pl.dmax), float(pl.amax), U, np.ascontiguousarray(wx), np.ascontiguousarray(wy),
                np.ascontiguousarray(vlim, dtype=float))
    STATS['used'] += 1
    STATS['ms'] += (time.perf_counter() - t) * 1e3


def _use(d_t):
    pl, mode = _ctx.get('pl'), _ctx.get('mode')
    return (pl is not None and isinstance(mode, dict) and mode.get('name') == 'avoid'
            and abs(float(d_t) - float(mode['d_target'])) < 1e-9)


def nominal_pp(x0, p, nb, nblk, nsub, h, dt, ref, i0, grid_ds, Lref, v_ref, a_max, d_max, zone, d_t, U, vprof):
    if _use(d_t):
        return _wp_nominal(x0, p, nb, nblk, nsub, h, U)
    _pp0(x0, p, nb, nblk, nsub, h, dt, ref, i0, grid_ds, Lref, v_ref, a_max, d_max, zone, d_t, U, vprof)


def nominal_pp_line(x0, p, nb, nblk, nsub, h, dt, ref, i0, Lref, refn, i0n, grid_dsn, Lrefn, v_ref, a_max,
                    d_max, zone, d_t, U, vprofn):
    if _use(d_t):
        return _wp_nominal(x0, p, nb, nblk, nsub, h, U)
    _ppl0(x0, p, nb, nblk, nsub, h, dt, ref, i0, Lref, refn, i0n, grid_dsn, Lrefn, v_ref, a_max, d_max, zone, d_t, U,
          vprofn)


def plan(self, x0, u_prev, i0, mode):
    _state['calls'] += 1
    _ctx['pl'], _ctx['mode'] = self, mode
    n0 = STATS['used']
    try:
        out = _plan0(self, x0, u_prev, i0, mode)
    finally:
        _ctx.clear()
    if STATS['used'] > n0 and isinstance(out, dict):
        # sample 0 of the (single) group = the path-following nominal input: was it feasible?
        gv = float(np.max(np.maximum(0.0, -self.sG[0])))
        STATS['nom_feasible'] = STATS.get('nom_feasible', 0) + int(gv <= self.feas_tol)
        if DUMP is not None and DUMP:
            DUMP[-1].update(nom_viol=gv, nom_clear=float(np.min(self.sG[0, :self.N]) + self.cfgv[4]),
                            nom_traj=self.sT[0, :, :4].copy(), status=out.get('status'), n_feas=out.get('n_feasible'))
    return out


def select(self, s_ego, d_ego=0.0):
    _state['pts'] = self.pts                     # every obstacle cell seen so far (for the assumed depth)
    return _sel0(self, s_ego, d_ego)


def install():
    import atexit
    import os
    global DUMP
    if os.environ.get('WPP_DUMP'):
        DUMP = []
        atexit.register(lambda: np.save(os.environ['WPP_DUMP'], np.array(DUMP, dtype=object), allow_pickle=True))
    atexit.register(lambda: print(
        f"wp path: used in {STATS['used']} avoid plans (nominal feasible in {STATS.get('nom_feasible', 0)}), blocked "
        f"{STATS['blocked']}, mean {STATS['ms'] / max(STATS['used'], 1):.1f} ms (shadow "
        f"{STATS.get('shadow_ms', 0) / max(STATS['used'], 1):.1f}, search {STATS.get('search_ms', 0) / max(STATS['used'], 1):.1f})",
        flush=True))
    P.nominal_pp = nominal_pp
    P.nominal_pp_line = nominal_pp_line
    P.SamplingPlanner.plan = plan
    MD.ModeSelector.select = select
