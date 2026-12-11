"""Clothoid avoid nominal (user design 2026-12-03, run.py --wp-nominal --wp-clothoid).

Once the obstacle face is seen (mode view_ok; until then the original nominal), one path per obstacle is made and kept:
  Pa : point on the nominal line max(ENTRY_MIN, ENTRY_T x profile speed) before the obstacle start
       (the car's pose instead if the car is already closer)
  P1 : the mode's gap centre (mode d_target, reference-line frame) beside the middle of the obstacle, track heading
  P2 : the same gap centre BEHIND m behind the obstacle end (obstacle length >= wpnom.BOX_LEN), track heading
  Px : point on the nominal line max(EXIT_MIN, EXIT_T x profile speed) after P2
  path = nominal line (car -> Pa) + G1 clothoids Pa -> P1 -> P2 -> Px (pyclothoids) + nominal line after Px
Speed target = min(nominal profile, sqrt(A_LAT / |clothoid curvature|)) with a backward braking pass; nominal input =
pure pursuit on the path exactly as wpnom.py.  The body clearance of the clothoid part is checked and logged (STATS)
but not acted on.  install() replaces wpnom._wp_nominal and calls wpnom.install() (wpnom.py itself unchanged).
"""
import math

import numpy as np
from pyclothoids import Clothoid

import planner as P
import wpnom as W

A_LAT = 7.0
BEHIND = 0.3
ENTRY_MIN, ENTRY_T = 1.5, 0.4
EXIT_MIN, EXIT_T = 1.5, 0.4
STATS = dict(plans=0, waiting_view=0, margin_bad=0, from_car=0, no_gap=0, low_noise=0)
NOISE_SCALE = 1.0      # run.py --wp-clo-noise f: sampling noise (steering and accel) x f in cycles that use the clothoid


def _gap_point(pl, ref, s_abs, d_t, cells, left):
    """point inside the track at reference station s_abs: along the normal, the free run (centre clearance from walls
    and observed obstacle cells >= half width + hard clearance) closest to d_t, then its largest-clearance point.
    Only the chosen side of the obstacle counts: the observed cells projected on this normal give its lateral extent
    (the unseen back of the box is not in the distance field, so a run could otherwise cross the box).
    -> (x, y, track heading) or None if no free run within 0.6 m of d_t."""
    import wpnom_side as WS
    th = float(ref.yaw(s_abs))
    X, Y = (float(v) for v in ref.to_cartesian(s_abs, 0.0))
    D = WS.DGRID
    clr = WS._field(pl, X - D * math.sin(th), Y + D * math.cos(th))
    need = float(np.abs(pl.body[:, 1]).max()) + float(pl.cfgv[4])
    free = clr >= need
    dc = -(cells[:, 0] - X) * math.sin(th) + (cells[:, 1] - Y) * math.cos(th)
    free &= (D >= dc.max() + need) if left else (D <= dc.min() - need)
    if not free.any():
        return None
    runs, i = [], 0
    while i < len(D):                                        # contiguous free runs (start, end) on the d grid
        if free[i]:
            j = i
            while j + 1 < len(D) and free[j + 1]:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1

    def dist(r):
        lo, hi = D[r[0]], D[r[1]]
        return 0.0 if lo <= d_t <= hi else min(abs(d_t - lo), abs(d_t - hi))
    r = min(runs, key=dist)
    if dist(r) > 0.6:
        return None
    k = r[0] + int(np.argmax(clr[r[0]:r[1] + 1]))
    d = float(D[k])
    return X - d * math.sin(th), Y + d * math.cos(th), th


def _sample(c, ds=0.05):
    n = max(2, int(math.ceil(c.length / ds)) + 1)
    xs, ys = c.SampleXY(n)
    s = np.linspace(0.0, c.length, n)
    return np.asarray(xs), np.asarray(ys), c.KappaStart + c.dk * s


def _wp_nominal(pl, mode, x0, p, nb, nblk, nsub, h, U):
    cells = mode.get('cells')
    if cells is None or len(cells) == 0:
        return False
    if 'view_ok' in mode and not mode['view_ok']:
        STATS['waiting_view'] += 1
        return False                                         # face not seen yet: the original nominal
    if pl.nom is not None:
        nm = pl.nom
        gx, gy, gyaw = nm['arr'][0], nm['arr'][1], nm['arr'][2]
        vprof, nds, i_hint = nm['vprof'], float(nm['ref'].grid_ds), int(nm['i'])
    else:
        gx, gy, gyaw = pl.refarr[0], pl.refarr[1], pl.refarr[2]
        vprof, nds, i_hint = pl.vprof, float(pl.grid_ds), int(pl.i0)
    M = gx.shape[0]
    Ln = M * nds
    X0, Y0 = float(x0[0]), float(x0[1])
    win = (i_hint + np.arange(-30, 60)) % M
    i_car = int(win[np.argmin((gx[win] - X0) ** 2 + (gy[win] - Y0) ** 2)])
    c0, s0 = math.cos(gyaw[i_car]), math.sin(gyaw[i_car])
    s_car_abs = i_car * nds + (X0 - gx[i_car]) * c0 + (Y0 - gy[i_car]) * s0

    def rel(sa):
        return ((sa - s_car_abs + 0.5 * Ln) % Ln) - 0.5 * Ln

    def npt(s_abs):
        """nominal line point (x, y, yaw) at absolute station s_abs."""
        q = s_abs / nds
        i = int(math.floor(q)) % M
        f = q - math.floor(q)
        i2 = (i + 1) % M
        return (gx[i] + f * (gx[i2] - gx[i]), gy[i] + f * (gy[i2] - gy[i]), float(gyaw[i]))

    def vat(s_abs):
        return float(vprof[int(math.floor(s_abs / nds)) % M]) if len(vprof) else float(pl.cfgv[0])
    # obstacle along the nominal line (for the entry / exit stations)
    Wn = (i_car + np.arange(-int(1.0 / nds), int(11.0 / nds))) % M
    cx, cy = cells[:, 0], cells[:, 1]
    k = np.argmin((cx[:, None] - gx[Wn][None, :]) ** 2 + (cy[:, None] - gy[Wn][None, :]) ** 2, axis=1)
    j = Wn[k]
    al = (cx - gx[j]) * np.cos(gyaw[j]) + (cy - gy[j]) * np.sin(gyaw[j])
    so = (((j - i_car + M // 2) % M) - M // 2) * nds + al - (s_car_abs - i_car * nds)
    o_s0 = float(so.min())
    o_s1 = max(float(so.max()), o_s0 + W.BOX_LEN)
    ref = pl.ref
    s_ego = float(ref.gs[int(pl.i0)])
    s_lo, s_hi = float(mode['s_lo']), float(mode['s_hi'])
    s_hi = max(s_hi, s_lo + W.BOX_LEN)
    key = float(ref.wrap(s_ego + s_lo))
    plan = getattr(pl, '_clo', None)
    if plan is not None and abs(float(ref.ds_wrap(plan['key'], key))) > 0.6:
        plan = None                                          # another obstacle
    if plan is None:
        d_t = float(mode['d_target'])
        s1 = s_ego + 0.5 * (s_lo + s_hi)
        s2 = s_ego + s_hi + BEHIND
        # P1 / P2 measured on the distance field (walls + observed obstacle cells) at their own station: along the
        # reference-line normal, the free run (car centre >= half width + hard clearance from any occupied cell) nearest
        # the mode's gap centre, and in it the point of largest clearance (its middle between obstacle and wall)
        side_left = mode.get('side', 'left') == 'left'
        p1, p2 = _gap_point(pl, ref, s1, d_t, cells, side_left), _gap_point(pl, ref, s2, d_t, cells, side_left)
        if p1 is None or p2 is None:
            STATS['no_gap'] += 1
            return False                                     # no free corridor there: the original nominal
        STATS['plans'] += 1
        (X1, Y1, th1), (X2, Y2, th2) = p1, p2
        sa_rel = o_s0 - max(ENTRY_MIN, ENTRY_T * vat(s_car_abs + o_s0))
        if sa_rel > 0.3:
            Xa, Ya, tha = npt(s_car_abs + sa_rel)
            pre = True
        else:
            Xa, Ya, tha = X0, Y0, float(x0[2])
            sa_rel, pre = 0.0, False
            STATS['from_car'] += 1
        sx_rel = o_s1 + BEHIND + max(EXIT_MIN, EXIT_T * vat(s_car_abs + o_s1))
        Xx, Yx, thx = npt(s_car_abs + sx_rel)
        segs = [Clothoid.G1Hermite(Xa, Ya, tha, X1, Y1, th1), Clothoid.G1Hermite(X1, Y1, th1, X2, Y2, th2),
                Clothoid.G1Hermite(X2, Y2, th2, Xx, Yx, thx)]
        parts = [_sample(c) for c in segs]
        cxy = np.vstack([np.c_[px[:-1], py[:-1]] for px, py, _ in parts[:-1]] + [np.c_[parts[-1][0], parts[-1][1]]])
        ck = np.concatenate([kk[:-1] for _, _, kk in parts[:-1]] + [parts[-1][2]])
        plan = dict(key=key, pre=pre, a_abs=(s_car_abs + sa_rel) % Ln, x_abs=(s_car_abs + sx_rel) % Ln, cxy=cxy, ck=ck,
                    pts=((Xa, Ya), (X1, Y1), (X2, Y2), (Xx, Yx)), left=mode.get('side', 'left') == 'left', d_t=d_t)
        try:
            import wpnom_side as WS
            m, km = WS._margin(pl, cxy[:, 0], cxy[:, 1], len(cxy))
        except Exception:                                    # pragma: no cover
            m, km = float('nan'), 0
        plan['margin'], plan['k_margin'] = m, km
        if m < 0.0:
            STATS['margin_bad'] += 1
        pl._clo = plan
    # path of this cycle: nominal line car -> Pa, the fixed clothoids, nominal line after Px
    a_rel, x_rel = rel(plan['a_abs']), rel(plan['x_abs'])
    pre_s = np.arange(0.0, a_rel, 0.05) if (plan['pre'] and a_rel > 0.05) else np.zeros(0)
    post_s = np.arange(x_rel + 0.05, x_rel + 8.0, 0.05)
    pre = np.array([npt(s_car_abs + s)[:2] for s in pre_s]).reshape(-1, 2)
    post = np.array([npt(s_car_abs + s)[:2] for s in post_s]).reshape(-1, 2)
    cxy, ck = plan['cxy'], plan['ck']
    path = np.vstack([pre, cxy, post])
    kap = np.concatenate([np.zeros(len(pre)), np.abs(ck), np.zeros(len(post))])
    # stations along the nominal line for the profile speed (clothoid part: interpolated between Pa and Px)
    st_c = np.linspace(max(a_rel, 0.0), x_rel, len(cxy))
    stations = np.concatenate([pre_s, st_c, post_s])
    vbase = np.array([vat(s_car_abs + s) for s in stations])
    vlim = np.minimum(vbase, np.sqrt(A_LAT / np.maximum(kap, 1e-3)))
    # start at the path point nearest to the car
    j0 = int(np.argmin((path[:, 0] - X0) ** 2 + (path[:, 1] - Y0) ** 2))
    path, vlim, kap = path[j0:], vlim[j0:], kap[j0:]
    seg = np.r_[0.0, np.cumsum(np.hypot(np.diff(path[:, 0]), np.diff(path[:, 1])))]
    for q in range(len(vlim) - 2, -1, -1):
        vlim[q] = min(vlim[q], math.sqrt(vlim[q + 1] ** 2 + 2 * float(pl.amax) * max(seg[q + 1] - seg[q], 1e-3)))
    wx, wy = path[:, 0], path[:, 1]
    pl._wp_dbg = dict(k=W.STATS['used'], wx=wx, wy=wy, s_w=seg, d_w=np.zeros(len(wx)), d_hold=plan['d_t'],
                      left=plan['left'], d_start=0.0, s_in=(a_rel, a_rel), s_out=(x_rel, x_rel), v_cap=99.0,
                      obs=(o_s0, o_s1, float('nan'), float('nan')), vlim=vlim, margin=plan['margin'], pts=plan['pts'])
    if NOISE_SCALE != 1.0:
        # the samples of this base-planner cycle are drawn around the clothoid with smaller noise; plan() below puts the
        # planner's sigma back right after the cycle (the warm start and other cycles keep their own noise)
        if not getattr(pl, '_sigma_scaled', False):
            pl._sigma0 = np.array(pl.sigma, copy=True)
            pl.sigma = pl._sigma0 * NOISE_SCALE
            pl._sigma_scaled = True
            STATS['low_noise'] += 1
    lf, lr = float(p[0]), float(p[1])
    L = lf + lr
    x = np.array(x0, float)
    k1, k2, xm = np.empty(7), np.empty(7), np.empty(7)
    jw = 0
    n = len(wx)
    tb = nblk * float(pl.dt)
    for b in range(nb):
        cand_i = np.arange(jw, min(jw + 80, n))
        jw = int(cand_i[np.argmin((wx[cand_i] - x[0]) ** 2 + (wy[cand_i] - x[1]) ** 2)])
        Ld = max(0.6, 0.25 * x[3])
        jt = int(min(np.searchsorted(seg, seg[jw] + Ld), n - 1))
        rx, ry = x[0] - lr * math.cos(x[2]), x[1] - lr * math.sin(x[2])
        alp = math.atan2(wy[jt] - ry, wx[jt] - rx) - x[2]
        alp = (alp + math.pi) % (2 * math.pi) - math.pi
        delta = min(max(math.atan2(2.0 * L * math.sin(alp), Ld), -pl.dmax), pl.dmax)
        jv = int(min(np.searchsorted(seg, seg[jw] + max(x[3], 0.5) * tb), n - 1))
        a = min(max((vlim[jv] - x[3]) / tb, -pl.amax), pl.amax)
        U[b, 0], U[b, 1] = delta, a
        for _ in range(nblk * nsub):
            P._step(x, delta, a, p, h, k1, k2, xm)
    return True


def plan(self, x0, u_prev, i0, mode):
    try:
        return W.plan(self, x0, u_prev, i0, mode)
    finally:
        if getattr(self, '_sigma_scaled', False):          # restore the noise scaled for the clothoid cycle
            self.sigma = self._sigma0
            self._sigma_scaled = False


def install():
    import atexit
    atexit.register(lambda: print(f"wp clothoid: {STATS}", flush=True))
    W._wp_nominal = _wp_nominal
    W.install()
    P.SamplingPlanner.plan = plan                          # passwarm (imported later) wraps this one
