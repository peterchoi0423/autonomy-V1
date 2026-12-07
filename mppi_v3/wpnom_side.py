"""Waypoint avoid nominal with the gap chosen by a wall / obstacle clearance check (run.py --wp-nominal --wp-side-check).

Same waypoints as wpnom.py (with the 2026-12-03 ramp re-plan), but the side is no longer taken from the mode:
  - for a new obstacle both sides' waypoints are built and checked: the car body (12 points, path heading) placed on
    every waypoint from the car to the end of the ramp back, distance field of the planner (walls + observed obstacle
    cells); margin = min clearance - hard clearance (0.05 m)
  - side = the mode's side if its margin >= 0, else the other side if its margin >= 0, else the larger margin
  - kept for that obstacle (the mode may flip sides; the waypoints do not) unless the kept side's margin becomes
    negative while the other side's is >= 0 (then switch)
wpnom.py itself is not changed: install() replaces wpnom._wp_nominal and calls wpnom.install().
"""
import math

import numpy as np

import planner as P
import wpnom as W

STATS = dict(new=0, mode_side=0, other_side=0, both_bad=0, switched=0)
RAMP_SPEED = 'profile'   # ramp lengths sized with the nominal line's speed profile at the ramp ('current' = wpnom.py)
PRE_CONVERGE = True      # before the ramp the waypoints go from the car back onto the nominal line (False = hold d_car)
CORRIDOR = True          # clamp d(s) into the free corridor (walls + observed obstacle cells), smooth, curvature speed
SIDE_CHECK = True        # False (run.py --wp-corridor): the mode's gap, waypoints only clamped into its corridor
CORR_MARGIN = 0.03       # [m] extra centre clearance beyond half width + hard clearance for a corridor point
DGRID = np.arange(-1.6, 1.6001, 0.02)


def _field(pl, X, Y):
    """bilinear distance-field value (walls + observed obstacle cells) minus half a cell at X, Y (any shape)."""
    edt = pl.edt
    ox, oy, res = pl.eo
    fx, fy = (X - ox) / res - 0.5, (Y - oy) / res - 0.5
    i0, j0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
    H, Wd = edt.shape
    ok = (i0 >= 0) & (j0 >= 0) & (i0 + 1 < Wd) & (j0 + 1 < H)
    i0c, j0c = np.clip(i0, 0, Wd - 2), np.clip(j0, 0, H - 2)
    tx, ty = fx - i0, fy - j0
    v = ((1 - tx) * (1 - ty) * edt[j0c, i0c] + tx * (1 - ty) * edt[j0c, i0c + 1]
         + (1 - tx) * ty * edt[j0c + 1, i0c] + tx * ty * edt[j0c + 1, i0c + 1])
    return np.where(ok, v, 0.0) - 0.5 * res


def _margin(pl, wx, wy, upto, start=0):
    """min over waypoints [start, upto) of the body clearance (heading = path heading) minus the hard clearance;
    returns (margin, index of the worst waypoint)."""
    n = max(2, int(upto))
    start = int(min(max(start, 0), n - 2))
    wx, wy = wx[start:n], wy[start:n]
    hd = np.arctan2(np.gradient(wy), np.gradient(wx))
    c, s = np.cos(hd)[:, None], np.sin(hd)[:, None]
    body = pl.body
    X = wx[:, None] + body[None, :, 0] * c - body[None, :, 1] * s
    Y = wy[:, None] + body[None, :, 0] * s + body[None, :, 1] * c
    edt = pl.edt
    ox, oy, res = pl.eo
    fx, fy = (X - ox) / res - 0.5, (Y - oy) / res - 0.5
    i0, j0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
    H, Wd = edt.shape
    ok = (i0 >= 0) & (j0 >= 0) & (i0 + 1 < Wd) & (j0 + 1 < H)
    i0c, j0c = np.clip(i0, 0, Wd - 2), np.clip(j0, 0, H - 2)
    tx, ty = fx - i0, fy - j0
    v = ((1 - tx) * (1 - ty) * edt[j0c, i0c] + tx * (1 - ty) * edt[j0c, i0c + 1]
         + (1 - tx) * ty * edt[j0c + 1, i0c] + tx * ty * edt[j0c + 1, i0c + 1])
    v = np.where(ok, v, 0.0) - 0.5 * res - float(pl.cfgv[4])
    per = v.min(axis=1)
    k = int(np.argmin(per))
    return float(per[k]), k + start


def _wp_nominal(pl, mode, x0, p, nb, nblk, nsub, h, U):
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
    Wn = (i_car + np.arange(-int(1.0 / nds), int(11.0 / nds))) % M
    cx, cy = cells[:, 0], cells[:, 1]
    k = np.argmin((cx[:, None] - gx[Wn][None, :]) ** 2 + (cy[:, None] - gy[Wn][None, :]) ** 2, axis=1)
    j = Wn[k]
    cj, sj = np.cos(gyaw[j]), np.sin(gyaw[j])
    al = (cx - gx[j]) * cj + (cy - gy[j]) * sj
    dd = -(cx - gx[j]) * sj + (cy - gy[j]) * cj
    dj = ((j - i_car + M // 2) % M) - M // 2
    so = dj * nds + al - ds_car
    o_s0, o_s1 = float(so.min()), max(float(so.max()), float(so.min()) + W.BOX_LEN)
    o_d0, o_d1 = float(dd.min()), float(dd.max())
    halfw = float(np.abs(pl.body[:, 1]).max())
    halfl = float(np.abs(pl.body[:, 0]).max())
    need = halfw + float(pl.cfgv[4]) + W.MARGIN
    v0 = max(float(x0[3]), 0.5)
    Ln = M * nds
    s_car_abs = i_car * nds + ds_car

    def rel(sa):
        return ((sa - s_car_abs + 0.5 * Ln) % Ln) - 0.5 * Ln
    o0_abs = (s_car_abs + o_s0) % Ln

    def v_at(s_rel):
        """speed used to size a ramp ending / starting at s_rel (relative to the car): RAMP_SPEED 'profile' = the
        nominal line's speed profile there (what the car will drive at that point, e.g. slowed down in a hairpin),
        'current' = the car's speed now (wpnom.py behaviour)."""
        if RAMP_SPEED != 'profile' or not len(vprof):
            return v0
        i = int(math.floor((s_car_abs + max(s_rel, 0.0)) / nds)) % M
        return max(float(vprof[i]), 0.5)

    def build(left, base):
        """waypoints for one side; base = the latched plan of this obstacle (copied, not changed) or None."""
        d_hold = max(o_d1 + need, 0.0) if left else min(o_d0 - need, 0.0)
        if base is None:
            s_in_end = o_s0 - halfl - 0.01
            dd_in = abs(d_hold - d_car)
            v_r = v_at(s_in_end)
            L_des = math.sqrt(5.77 * max(dd_in, 1e-3) * v_r ** 2 / W.A_LAT) if dd_in > 1e-3 else 0.0
            s_in_start = max(0.0, s_in_end - L_des)
            if s_in_end < s_in_start + 0.3:
                s_in_end = s_in_start + 0.3
            v_o = v_at(o_s1 + halfl + 0.01)
            w = dict(o0_abs=o0_abs, in0=(s_car_abs + s_in_start) % Ln, in1=(s_car_abs + s_in_end) % Ln, d_start=d_car,
                     L_out=max(math.sqrt(5.77 * max(abs(d_hold), 1e-3) * v_o ** 2 / W.A_LAT), 0.5))
        else:
            w = dict(base)
        w['o0_abs'] = o0_abs
        if W.REPLAN and rel(w['in0']) > 0.0:
            s_b_now = o_s0 - halfl - 0.01
            if s_b_now < rel(w['in1']):
                w['in1'] = (s_car_abs + max(s_b_now, rel(w['in0']) + 0.3)) % Ln
            dd_now = abs(d_hold - d_car)
            v_r = v_at(rel(w['in1']))
            L_now = math.sqrt(5.77 * max(dd_now, 1e-3) * v_r ** 2 / W.A_LAT) if dd_now > 1e-3 else 0.0
            s_a_now = max(0.0, rel(w['in1']) - max(L_now, 0.3))
            if s_a_now < rel(w['in0']):
                w['in0'] = (s_car_abs + s_a_now) % Ln
                w['d_start'] = d_car
        s_in_start, s_in_end = rel(w['in0']), rel(w['in1'])
        L_in = s_in_end - s_in_start
        if PRE_CONVERGE and s_in_start > 0.0:
            # before the ramp: from the car's offset back onto the nominal line over L_conv (quintic), so the waypoints
            # do not carry the car's current offset (often the optimal line, far from the nominal one in a hairpin)
            # around the corner; the ramp then starts from the offset reached there (re-latched every cycle until the
            # car reaches the ramp, kept afterwards)
            L_conv = min(max(1.0, 0.3 * v0), s_in_start)
            w['d_start'] = d_car * (1.0 - float(W._quintic(np.array([s_in_start / L_conv]))[0]))
            w['conv'] = (d_car, L_conv)
        d_start = w['d_start']
        dd_in = abs(d_hold - d_start)
        v_cap = math.sqrt(W.A_LAT * L_in ** 2 / (5.77 * dd_in)) if dd_in > 1e-3 else 99.0
        s_out_start = o_s1 + halfl + 0.01
        L_out = w['L_out']
        s_out_end = s_out_start + L_out
        s_w = np.arange(0.0, max(s_out_end + 2.0, 1.3 * float(np.max(vprof)) + 3.0 if len(vprof) else 10.0), 0.05)
        if PRE_CONVERGE and s_in_start > 0.0:
            d_pre = d_car * (1.0 - W._quintic(s_w / w['conv'][1]))
        else:
            d_pre = np.full(len(s_w), d_start)
        d_w = np.where(s_w < s_in_start, d_pre,
                       np.where(s_w < s_in_end, d_start + (d_hold - d_start) * W._quintic((s_w - s_in_start) / L_in),
                                np.where(s_w < s_out_start, d_hold,
                                         d_hold * (1 - W._quintic((s_w - s_out_start) / L_out)))))
        s_abs = i_car * nds + ds_car + s_w
        idx = np.floor(s_abs / nds).astype(int)
        fr = s_abs / nds - idx
        idx %= M
        i2 = (idx + 1) % M
        px = gx[idx] + fr * (gx[i2] - gx[idx])
        py = gy[idx] + fr * (gy[i2] - gy[idx])
        yaw = np.unwrap(gyaw[idx])
        corr = None
        if CORRIDOR:
            # clamp the formula d(s) into the free corridor: at every station the lateral cut of the planner's distance
            # field (walls + observed obstacle cells), free = centre clearance >= half width + hard clearance +
            # CORR_MARGIN; beside the obstacle only the chosen side counts; nearest free d, then a 0.4 m moving
            # average, repeated, ending with a clamp (inside the corridor before smooth)
            n_c = min(len(s_w), int(np.searchsorted(s_w, s_out_end + 1.0)) + 1)
            sn, cs = np.sin(yaw[:n_c]), np.cos(yaw[:n_c])
            Xg = px[:n_c, None] - DGRID[None, :] * sn[:, None]
            Yg = py[:n_c, None] + DGRID[None, :] * cs[:, None]
            free = _field(pl, Xg, Yg) >= halfw + float(pl.cfgv[4]) + CORR_MARGIN
            beside = (s_w[:n_c] >= o_s0 - halfl) & (s_w[:n_c] <= o_s1 + halfl)
            side_ok = (DGRID[None, :] >= o_d1) if left else (DGRID[None, :] <= o_d0)
            free = np.where(beside[:, None], free & side_ok, free)
            d_c = np.array(d_w, float)
            rows = np.arange(n_c)

            def clamp(d):
                dist = np.where(free, np.abs(DGRID[None, :] - d[:n_c, None]), np.inf)
                j = dist.argmin(axis=1)
                dj = dist[rows, j]
                has = np.isfinite(dj)
                d[:n_c] = np.where(has & (dj > 0.011), DGRID[j], d[:n_c])
                return d
            k = 9
            for _ in range(3):
                d_c = clamp(d_c)
                sm = np.convolve(np.pad(d_c, (k // 2, k // 2), mode='edge'), np.ones(k) / k, mode='valid')
                d_c[:n_c] = sm[:n_c]
            d_c = clamp(d_c)
            corr = dict(free=free, n_c=n_c, d_formula=np.array(d_w))
            d_w = d_c
        wx, wy = px - d_w * np.sin(yaw), py + d_w * np.cos(yaw)
        # only the side-specific part (from the ramp start) decides the side: before it both sides share the same
        # waypoints (the car's current offset), so a wall there would mark both sides blocked
        m, km = _margin(pl, wx, wy, np.searchsorted(s_w, s_out_end) + 1, start=np.searchsorted(s_w, max(s_in_start, 0.0)))
        return w, dict(left=left, d_hold=d_hold, s_w=s_w, d_w=d_w, wx=wx, wy=wy, idx=idx, v_cap=v_cap, corr=corr,
                       px=px, py=py, yaw=yaw,
                       s_in=(s_in_start, s_in_end), s_out=(s_out_start, s_out_end), d_start=d_start, margin=m,
                       s_margin=float(s_w[km]))

    wp = getattr(pl, '_wp', None)
    if wp is not None and abs(rel(wp['o0_abs']) - o_s0) > 0.6:
        wp = None                                            # another obstacle
    mode_left = mode.get('side', 'left') == 'left'
    note = ''
    if not SIDE_CHECK:
        # the mode's gap as in wpnom.py (no side check); the waypoints are still clamped into that side's corridor
        if wp is None:
            STATS['new'] += 1
        left = mode_left
        w, prof = build(left, wp)
        prof['other_margin'] = None
    elif wp is None or 'left' not in wp:
        STATS['new'] += 1
        cand = {lf: build(lf, None) for lf in (mode_left, not mode_left)}
        mm, mo = cand[mode_left][1]['margin'], cand[not mode_left][1]['margin']
        if mm >= 0.0:
            left = mode_left
            STATS['mode_side'] += 1
        elif mo >= 0.0:
            left = not mode_left
            STATS['other_side'] += 1
            note = 'other side'
        else:
            left = mode_left if mm >= mo else (not mode_left)
            STATS['both_bad'] += 1
            note = 'both blocked'
        w, prof = cand[left]
        prof['other_margin'] = cand[not left][1]['margin']
    else:
        left = wp['left']
        w, prof = build(left, wp)
        prof['other_margin'] = None
        if prof['margin'] < 0.0:
            w2, prof2 = build(not left, wp)
            prof['other_margin'] = prof2['margin']
            if prof2['margin'] >= 0.0:
                STATS['switched'] += 1
                left, w, prof = (not left), w2, prof2
                prof['other_margin'] = None
                note = 'switched'
    w['left'] = left
    pl._wp = w
    # speed + pure pursuit exactly as wpnom.py
    s_w, idx = prof['s_w'], prof['idx']
    s_in_start, s_in_end = prof['s_in']
    vbase = vprof[idx] if len(vprof) else np.full(len(idx), float(pl.cfgv[0]))
    if CORRIDOR:
        # speed from the curvature of the (clamped) waypoints, in the avoid part only (the line's own profile already
        # covers its curvature elsewhere)
        wx_, wy_ = prof['wx'], prof['wy']
        hd = np.unwrap(np.arctan2(np.gradient(wy_), np.gradient(wx_)))
        kap = np.abs(np.gradient(hd)) / np.maximum(np.hypot(np.gradient(wx_), np.gradient(wy_)), 1e-6)
        kap = np.convolve(np.pad(kap, (2, 2), mode='edge'), np.ones(5) / 5, mode='valid')
        s_o1 = prof['s_out'][1]
        reg = (s_w >= max(s_in_start - 0.5, 0.0)) & (s_w <= s_o1 + 0.5)
        vlim = np.where(reg, np.minimum(vbase, np.sqrt(W.A_LAT / np.maximum(kap, 1e-3))), vbase)
    else:
        vlim = np.where((s_w >= s_in_start - 0.5) & (s_w <= s_in_end), np.minimum(vbase, prof['v_cap']), vbase)
    a_b = float(pl.amax)
    for q in range(len(vlim) - 2, -1, -1):
        vlim[q] = min(vlim[q], math.sqrt(vlim[q + 1] ** 2 + 2 * a_b * 0.05))
    wx, wy = prof['wx'], prof['wy']
    pl._wp_dbg = dict(k=W.STATS['used'], wx=wx, wy=wy, s_w=s_w, d_w=prof['d_w'], d_hold=prof['d_hold'], left=left,
                      d_start=prof['d_start'], s_in=prof['s_in'], s_out=prof['s_out'], v_cap=prof['v_cap'],
                      obs=(o_s0, o_s1, o_d0, o_d1), vlim=vlim, margin=prof['margin'], s_margin=prof['s_margin'],
                      other_margin=prof['other_margin'], mode_left=mode_left, note=note, corr=prof['corr'],
                      px=prof['px'], py=prof['py'], yaw=prof['yaw'])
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


def install():
    import atexit
    atexit.register(lambda: print(f"wp side check: {STATS}", flush=True))
    W._wp_nominal = _wp_nominal
    W.install()
