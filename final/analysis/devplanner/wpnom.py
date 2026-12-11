"""Waypoint avoid nominal (user design 2026-12-03, run.py --wp-nominal).

In avoid mode the sampling centre (nominal input) is no longer pure pursuit on the trapezoid-shifted reference line
(nominal_pp / nominal_pp_line) but pure pursuit on avoidance waypoints built every cycle from the known map frame
(the nominal line, or the reference line without a separate nominal) and the observed obstacle cluster of the mode:
  - obstacle = the mode's cluster cells in the nominal-line frame (s, d); unseen back side assumed BOX_LEN long
  - lateral position beside it on the mode's side, only as much as needed:
        obstacle edge +- (car half width + hard clearance + MARGIN); 0 if the line already clears it
  - quintic ramp from the car's current offset, finished when the car front reaches the obstacle; ramp length from the
    lateral-acceleration limit A_LAT at the current speed (max curvature of the quintic = 5.77 dd / L^2), shorter if
    the obstacle is closer -> speed cap sqrt(A_LAT L^2 / (5.77 dd)); held until the rear passed the obstacle end, then
    a quintic ramp back to the line
  - speed target = line profile, capped on the ramp in by the ramp cap; backward braking pass with a_max
  - nominal input: pure pursuit on the waypoints (look-ahead max(0.6, 0.25 v)) rolled out on the planner model, one
    (steer, accel) per input block, exactly like nominal_pp
Everything else (noise, cost, constraints, groups, warm starts) is unchanged.  install() is called by run.py before
passwarm (passwarm then wraps this plan()).
"""
import math

import numpy as np

import planner as P

A_LAT = 7.0
MARGIN = 0.05
BOX_LEN = 0.5
REPLAN = True          # extend the ramp (start earlier / end at the closer obstacle start) before the car reaches it
_ctx = {}
_plan0 = P.SamplingPlanner.plan
_pp0 = P.nominal_pp
_ppl0 = P.nominal_pp_line
STATS = dict(used=0, fallback=0)


def _quintic(u):
    u = np.clip(u, 0.0, 1.0)
    return u ** 3 * (10 - 15 * u + 6 * u ** 2)


def _wp_nominal(pl, mode, x0, p, nb, nblk, nsub, h, U):
    """fill U (nb, 2) with the waypoint pure-pursuit nominal; False -> use the original nominal."""
    cells = mode.get('cells')
    if cells is None or len(cells) == 0:
        return False
    if pl.nom is not None:
        nm = pl.nom
        gx, gy, gyaw = nm['arr'][0], nm['arr'][1], nm['arr'][2]
        vprof, nds, i_hint = nm['vprof'], float(nm['ref'].grid_ds), int(nm['i'])
    else:
        gx, gy, gyaw = pl.refarr[0], pl.refarr[1], pl.refarr[2]
        vprof, nds, i_hint = pl.vprof, float(pl.grid_ds), int(pl.i0)
    M = gx.shape[0]
    X0, Y0 = float(x0[0]), float(x0[1])
    win = (i_hint + np.arange(-30, 60)) % M
    i_car = int(win[np.argmin((gx[win] - X0) ** 2 + (gy[win] - Y0) ** 2)])
    c0, s0 = math.cos(gyaw[i_car]), math.sin(gyaw[i_car])
    ds_car = (X0 - gx[i_car]) * c0 + (Y0 - gy[i_car]) * s0
    d_car = -(X0 - gx[i_car]) * s0 + (Y0 - gy[i_car]) * c0
    # obstacle cells in the nominal frame
    W = (i_car + np.arange(-int(1.0 / nds), int(11.0 / nds))) % M
    cx, cy = cells[:, 0], cells[:, 1]
    k = np.argmin((cx[:, None] - gx[W][None, :]) ** 2 + (cy[:, None] - gy[W][None, :]) ** 2, axis=1)
    j = W[k]
    cj, sj = np.cos(gyaw[j]), np.sin(gyaw[j])
    al = (cx - gx[j]) * cj + (cy - gy[j]) * sj
    dd = -(cx - gx[j]) * sj + (cy - gy[j]) * cj
    dj = ((j - i_car + M // 2) % M) - M // 2
    so = dj * nds + al - ds_car
    o_s0, o_s1 = float(so.min()), max(float(so.max()), float(so.min()) + BOX_LEN)
    o_d0, o_d1 = float(dd.min()), float(dd.max())
    halfw = float(np.abs(pl.body[:, 1]).max())
    halfl = float(np.abs(pl.body[:, 0]).max())
    need = halfw + float(pl.cfgv[4]) + MARGIN
    left = mode.get('side', 'left') == 'left'
    d_hold = max(o_d1 + need, 0.0) if left else min(o_d0 - need, 0.0)
    v0 = max(float(x0[3]), 0.5)
    Ln = M * nds
    s_car_abs = i_car * nds + ds_car

    def rel(sa):                                             # absolute nominal-line s -> relative to the car
        return ((sa - s_car_abs + 0.5 * Ln) % Ln) - 0.5 * Ln
    o0_abs = (s_car_abs + o_s0) % Ln
    # the waypoint plan is made ONCE per obstacle (when first used) and kept until it is passed: ramp start, start offset
    # and speed cap stay fixed (the car is pulled back onto them by the pure pursuit); obstacle size / hold offset follow
    # the cells seen since
    wp = getattr(pl, '_wp', None)
    if wp is not None and abs(rel(wp['o0_abs']) - o_s0) > 0.6:
        wp = None                                            # another obstacle
    if wp is None:
        s_in_end = o_s0 - halfl - 0.01
        dd_in = abs(d_hold - d_car)
        L_des = math.sqrt(5.77 * max(dd_in, 1e-3) * v0 ** 2 / A_LAT) if dd_in > 1e-3 else 0.0
        s_in_start = max(0.0, s_in_end - L_des)
        if s_in_end < s_in_start + 0.3:
            s_in_end = s_in_start + 0.3
        wp = dict(o0_abs=o0_abs, in0=(s_car_abs + s_in_start) % Ln, in1=(s_car_abs + s_in_end) % Ln, d_start=d_car,
                  L_out=max(math.sqrt(5.77 * max(abs(d_hold), 1e-3) * v0 ** 2 / A_LAT), 0.5))
        pl._wp = wp
    wp['o0_abs'] = o0_abs
    # 2026-12-03 fix: the plan made at first sight (often a few cells only) is extended while the car has not reached
    # the ramp start yet: the ramp end follows an obstacle start seen closer, and the ramp start moves towards the car
    # when the shift now needed asks for a longer ramp (d_start = the car's offset then).  Never moved away from the car.
    if REPLAN and rel(wp['in0']) > 0.0:
        s_b_now = o_s0 - halfl - 0.01
        if s_b_now < rel(wp['in1']):
            wp['in1'] = (s_car_abs + max(s_b_now, rel(wp['in0']) + 0.3)) % Ln
        dd_now = abs(d_hold - d_car)
        L_now = math.sqrt(5.77 * max(dd_now, 1e-3) * v0 ** 2 / A_LAT) if dd_now > 1e-3 else 0.0
        s_a_now = max(0.0, rel(wp['in1']) - max(L_now, 0.3))
        if s_a_now < rel(wp['in0']):
            wp['in0'] = (s_car_abs + s_a_now) % Ln
            wp['d_start'] = d_car
    s_in_start, s_in_end = rel(wp['in0']), rel(wp['in1'])
    L_in = s_in_end - s_in_start
    d_start = wp['d_start']
    dd_in = abs(d_hold - d_start)
    v_cap = math.sqrt(A_LAT * L_in ** 2 / (5.77 * dd_in)) if dd_in > 1e-3 else 99.0
    s_out_start = o_s1 + halfl + 0.01
    L_out = wp['L_out']
    s_out_end = s_out_start + L_out
    s_w = np.arange(0.0, max(s_out_end + 2.0, 1.3 * float(np.max(vprof)) + 3.0 if len(vprof) else 10.0), 0.05)
    d_w = np.where(s_w < s_in_start, d_start,
                   np.where(s_w < s_in_end, d_start + (d_hold - d_start) * _quintic((s_w - s_in_start) / L_in),
                            np.where(s_w < s_out_start, d_hold, d_hold * (1 - _quintic((s_w - s_out_start) / L_out)))))
    s_abs = i_car * nds + ds_car + s_w
    idx = np.floor(s_abs / nds).astype(int)
    fr = s_abs / nds - idx
    idx %= M
    i2 = (idx + 1) % M
    px = gx[idx] + fr * (gx[i2] - gx[idx])
    py = gy[idx] + fr * (gy[i2] - gy[idx])
    yaw = np.unwrap(gyaw[idx])
    wx, wy = px - d_w * np.sin(yaw), py + d_w * np.cos(yaw)
    # speed: the line's own profile (already curvature-limited), capped only on the ramp into the offset (where the
    # ramp is shorter than the lateral-acceleration limit wants); the ramp back is sized for the current speed
    vbase = vprof[idx] if len(vprof) else np.full(len(idx), float(pl.cfgv[0]))
    vlim = np.where((s_w >= s_in_start - 0.5) & (s_w <= s_in_end), np.minimum(vbase, v_cap), vbase)
    a_b = float(pl.amax)
    for q in range(len(vlim) - 2, -1, -1):
        vlim[q] = min(vlim[q], math.sqrt(vlim[q + 1] ** 2 + 2 * a_b * 0.05))
    pl._wp_dbg = dict(k=STATS['used'], wx=wx, wy=wy, s_w=s_w, d_w=d_w, d_hold=d_hold, left=left, d_start=d_start,
                      s_in=(s_in_start, s_in_end), s_out=(s_out_start, s_out_end), v_cap=v_cap, obs=(o_s0, o_s1, o_d0, o_d1),
                      vlim=vlim)                        # for analysis/plot_wpnom.py
    # pure pursuit on the waypoints, block-constant inputs, planner model (like nominal_pp)
    lf, lr = float(p[0]), float(p[1])
    L = lf + lr
    x = np.array(x0, float)
    k1, k2, xm = np.empty(7), np.empty(7), np.empty(7)
    jw = 0
    n = len(wx)
    tb = nblk * float(pl.dt)
    for b in range(nb):
        cand = np.arange(jw, min(jw + 80, n))
        jw = int(cand[np.argmin((wx[cand] - x[0]) ** 2 + (wy[cand] - x[1]) ** 2)])
        Ld = max(0.6, 0.25 * x[3])
        jt = min(jw + int(round(Ld / 0.05)), n - 1)
        rx, ry = x[0] - lr * math.cos(x[2]), x[1] - lr * math.sin(x[2])
        alp = math.atan2(wy[jt] - ry, wx[jt] - rx) - x[2]
        alp = (alp + math.pi) % (2 * math.pi) - math.pi
        delta = min(max(math.atan2(2.0 * L * math.sin(alp), Ld), -pl.dmax), pl.dmax)
        jv = min(jw + int(round(max(x[3], 0.5) * tb / 0.05)), n - 1)
        a = min(max((vlim[jv] - x[3]) / tb, -pl.amax), pl.amax)
        U[b, 0], U[b, 1] = delta, a
        for _ in range(nblk * nsub):
            P._step(x, delta, a, p, h, k1, k2, xm)
    return True


def _use(zone, d_t):
    pl, mode = _ctx.get('pl'), _ctx.get('mode')
    return (pl is not None and isinstance(mode, dict) and mode.get('name') == 'avoid'
            and abs(float(d_t) - float(mode['d_target'])) < 1e-9)


def nominal_pp(x0, p, nb, nblk, nsub, h, dt, ref, i0, grid_ds, Lref, v_ref, a_max, d_max, zone, d_t, U, vprof):
    if _use(zone, d_t) and _wp_nominal(_ctx['pl'], _ctx['mode'], x0, p, nb, nblk, nsub, h, U):
        STATS['used'] += 1
        return
    STATS['fallback'] += 1 if _use(zone, d_t) else 0
    _pp0(x0, p, nb, nblk, nsub, h, dt, ref, i0, grid_ds, Lref, v_ref, a_max, d_max, zone, d_t, U, vprof)


def nominal_pp_line(x0, p, nb, nblk, nsub, h, dt, ref, i0, Lref, refn, i0n, grid_dsn, Lrefn, v_ref, a_max,
                    d_max, zone, d_t, U, vprofn):
    if _use(zone, d_t) and _wp_nominal(_ctx['pl'], _ctx['mode'], x0, p, nb, nblk, nsub, h, U):
        STATS['used'] += 1
        return
    STATS['fallback'] += 1 if _use(zone, d_t) else 0
    _ppl0(x0, p, nb, nblk, nsub, h, dt, ref, i0, Lref, refn, i0n, grid_dsn, Lrefn, v_ref, a_max, d_max, zone, d_t, U,
          vprofn)


def plan(self, x0, u_prev, i0, mode):
    _ctx['pl'], _ctx['mode'] = self, mode
    try:
        return _plan0(self, x0, u_prev, i0, mode)
    finally:
        _ctx.clear()


def install():
    import atexit
    atexit.register(lambda: print(f"wp nominal: used in {STATS['used']} avoid plans, fallback to the old nominal in "
                                  f"{STATS['fallback']}", flush=True))
    P.nominal_pp = nominal_pp
    P.nominal_pp_line = nominal_pp_line
    P.SamplingPlanner.plan = plan
