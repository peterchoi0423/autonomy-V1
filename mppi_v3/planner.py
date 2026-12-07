"""Sampling (MPPI) planner + its prediction model / cost / constraints, in one file.

Part 1 (from examples/sqp_obstacle/sqp_planner.py): vehicle model, rollouts, cost and constraints, SQPPlanner
         (the SQP MPC; SamplingPlanner subclasses it for the model / cost / distance-field set-up).
Part 2 (from examples/sampling_obstacle/sampling_planner.py): SamplingPlanner (MPPI + driving-mode nominal input).
Code unchanged from those two files; their descriptions follow.

----------------------------------------------------------------------------------------------------
Part 1
SQP planner for static-obstacle avoidance (implementation of the reference document).

state  x = (X, Y, psi, v, beta, r, delta_act)      input u = (delta_req, a_req)
prediction: dynamic bicycle (gym single-track equations) with saturating tyres
            F_y = mu * F_z * tanh(C_S * alpha)   (linear slope = gym's mu C_S F_z),
            blended into the kinematic model below ~0.8 m/s;
            actual steering follows the request with |d delta_act/dt| <= 3.2 rad/s.
horizon T = 1 s, dt = 0.025 s (N = 40); inputs = 4 blocks of 0.25 s (8 SQP variables);
integration and collision/clearance checks every 0.005 s.
cost (doc eq. 2, 3) and constraints (doc eq. 4, 5, clearance >= 0.05 m) implemented 1:1.
solver: scipy SLSQP (sequential quadratic programming) with finite-difference gradients.

----------------------------------------------------------------------------------------------------
Part 2
Sampling (MPPI) planner with a driving-mode heuristic for the nominal input.

Identical to examples/sqp_obstacle (it subclasses SQPPlanner): prediction model, cost
(doc eq. 2, 3), constraints (clearance >= 0.05 m, v <= 7.5, input bounds), 4 input blocks,
0.025 s steps, 0.005 s collision checks, the numba rollout and its parallel batch version.
Only the optimiser differs:

  1. nominal input from the driving mode
       normal : pure pursuit on the raceline (lateral target d_ref(s) = 0)
       avoid  : pure pursuit on a shifted line that moves to the centre of the wider gap
                beside the detected obstacle and back (piecewise-linear d_ref(s))
     (pure pursuit is rolled out through the same model, one steering value per block)
  2. M = 1000 samples  U_m = clip(U_nom + eps_m),  eps ~ N(0, diag(sigma^2)); sample 0 = U_nom
  3. all samples rolled out in parallel; cost S_m = J_m + C_hit * 1[violation] + C_viol * sum(violation)
  4. selection = 'mppi': MPPI update (Williams et al. 2017), w_m = exp(-(S_m - min S) / lambda),
                 U = sum w_m U_m, then a safety check of the averaged input with one more rollout
                 (if it violates a constraint: best feasible sample; if none: least-violating sample)
     selection = 'best': no averaging - the lowest-cost feasible sample is applied directly
                 (if none is feasible: the least-violating sample)

Compute-time options (config `sampling:`; all off = behaviour above):
  early_stop  - a sample's rollout stops at its first hard-constraint violation (weight exp(-1e4) = 0,
                never selected); if no sample is feasible the batch is re-run in full
  skip_checks - intermediate 0.005 s collision checks are skipped while
                last exact clearance - sqrt(2) * (|dX| + r_body |dpsi|) >= required clearance
  speed_clip  - sampled accelerations are clipped so that v <= v_profile - margin (clip_speed)
(the whole-map distance field option lives in run_sampling_obstacle.py: planner.distance_field: global)
"""
import math
import time

import numpy as np
from numba import njit, prange
from scipy.ndimage import distance_transform_edt
from scipy.optimize import minimize

G = 9.81


# ----------------------------------------------------------------------------- model (numba)
@njit(cache=True)
def _deriv(x, dreq, areq, p, hctl, out):
    lf, lr, m, I, mu, Csf, Csr, hcg, smax, svmax = p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9]
    L = lf + lr
    psi, v, beta, r, dact = x[2], x[3], x[4], x[5], x[6]
    dd = (dreq - dact) / hctl
    if dd > svmax:
        dd = svmax
    elif dd < -svmax:
        dd = -svmax
    a = areq
    if v <= 0.0 and a < 0.0:
        a = 0.0
    vs = v if v > 0.3 else 0.3
    Fzf = m * (G * lr - a * hcg) / L
    Fzr = m * (G * lf + a * hcg) / L
    af = dact - beta - lf * r / vs
    ar = -beta + lr * r / vs
    Fyf = mu * Fzf * math.tanh(Csf * af)
    Fyr = mu * Fzr * math.tanh(Csr * ar)
    # dynamic single track
    dX_d = v * math.cos(psi + beta)
    dY_d = v * math.sin(psi + beta)
    db_d = (Fyf + Fyr) / (m * vs) - r
    dr_d = (lf * Fyf - lr * Fyr) / I
    # kinematic (low speed): no slip, yaw rate -> v tan(delta)/L
    rk = v * math.tan(dact) / L
    tau = 0.05
    w = (v - 0.3) / 0.5
    w = 0.0 if w < 0.0 else (1.0 if w > 1.0 else w)
    w = w * w * (3.0 - 2.0 * w)
    out[0] = w * dX_d + (1 - w) * v * math.cos(psi)
    out[1] = w * dY_d + (1 - w) * v * math.sin(psi)
    out[2] = w * r + (1 - w) * rk
    out[3] = a
    out[4] = w * db_d + (1 - w) * (-beta / tau)
    out[5] = w * dr_d + (1 - w) * (rk - r) / tau
    out[6] = dd


@njit(cache=True)
def _step(x, dreq, areq, p, h, k1, k2, xm):
    """RK2 (midpoint) step, in place on x; k1, k2, xm are work buffers (no allocation)."""
    _deriv(x, dreq, areq, p, h, k1)
    for i in range(7):
        xm[i] = x[i] + 0.5 * h * k1[i]
    _deriv(xm, dreq, areq, p, h, k2)
    for i in range(7):
        x[i] += h * k2[i]
    if x[6] > p[8]:
        x[6] = p[8]
    elif x[6] < -p[8]:
        x[6] = -p[8]
    if x[3] < 0.0:
        x[3] = 0.0


@njit(cache=True)
def _deriv_kin(x, dreq, areq, p, hctl, out):
    """kinematic bicycle (Ackermann) at the CoG: no tyres, slip beta = atan(lr/L tan delta)."""
    lf, lr, svmax = p[0], p[1], p[9]
    L = lf + lr
    psi, v, dact = x[2], x[3], x[6]
    dd = (dreq - dact) / hctl
    if dd > svmax:
        dd = svmax
    elif dd < -svmax:
        dd = -svmax
    a = areq
    if v <= 0.0 and a < 0.0:
        a = 0.0
    beta = math.atan(lr / L * math.tan(dact))
    out[0] = v * math.cos(psi + beta)
    out[1] = v * math.sin(psi + beta)
    out[2] = v * math.cos(beta) * math.tan(dact) / L
    out[3] = a
    out[4] = 0.0
    out[5] = 0.0
    out[6] = dd


@njit(cache=True)
def _integ(x, dreq, areq, p, h, rk4, kin, k1, k2, k3, k4, xm):
    """one integration step of size h (RK2 midpoint or RK4), dynamic or kinematic model, in place."""
    if kin:
        _deriv_kin(x, dreq, areq, p, h, k1)
    else:
        _deriv(x, dreq, areq, p, h, k1)
    if rk4:
        for i in range(7):
            xm[i] = x[i] + 0.5 * h * k1[i]
        if kin:
            _deriv_kin(xm, dreq, areq, p, h, k2)
        else:
            _deriv(xm, dreq, areq, p, h, k2)
        for i in range(7):
            xm[i] = x[i] + 0.5 * h * k2[i]
        if kin:
            _deriv_kin(xm, dreq, areq, p, h, k3)
        else:
            _deriv(xm, dreq, areq, p, h, k3)
        for i in range(7):
            xm[i] = x[i] + h * k3[i]
        if kin:
            _deriv_kin(xm, dreq, areq, p, h, k4)
        else:
            _deriv(xm, dreq, areq, p, h, k4)
        for i in range(7):
            x[i] += h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
    else:
        for i in range(7):
            xm[i] = x[i] + 0.5 * h * k1[i]
        if kin:
            _deriv_kin(xm, dreq, areq, p, h, k2)
        else:
            _deriv(xm, dreq, areq, p, h, k2)
        for i in range(7):
            x[i] += h * k2[i]
    if x[6] > p[8]:
        x[6] = p[8]
    elif x[6] < -p[8]:
        x[6] = -p[8]
    if x[3] < 0.0:
        x[3] = 0.0
    if kin:                                     # algebraic slip / yaw rate of the kinematic model
        L = p[0] + p[1]
        x[4] = math.atan(p[1] / L * math.tan(x[6]))
        x[5] = x[3] * math.cos(x[4]) * math.tan(x[6]) / L


@njit(cache=True)
def _edt_lookup(edt, ox, oy, res, x, y):
    """bilinear distance-field value at (x, y); 0 (= occupied) outside the window."""
    fx = (x - ox) / res - 0.5
    fy = (y - oy) / res - 0.5
    i0 = int(math.floor(fx))
    j0 = int(math.floor(fy))
    H, W = edt.shape
    if i0 < 0 or j0 < 0 or i0 + 1 >= W or j0 + 1 >= H:
        return 0.0
    tx = fx - i0
    ty = fy - j0
    return ((1 - tx) * (1 - ty) * edt[j0, i0] + tx * (1 - ty) * edt[j0, i0 + 1]
            + (1 - tx) * ty * edt[j0 + 1, i0] + tx * ty * edt[j0 + 1, i0 + 1])


@njit(cache=True)
def _project(gx, gy, gyaw, gs, i_hint, X, Y):
    n = gx.shape[0]
    best = 1e18
    bi = i_hint
    for di in range(-8, 25):
        i = (i_hint + di) % n
        d2 = (gx[i] - X) ** 2 + (gy[i] - Y) ** 2
        if d2 < best:
            best = d2
            bi = i
    c, s = math.cos(gyaw[bi]), math.sin(gyaw[bi])
    ex, ey = X - gx[bi], Y - gy[bi]
    return bi, gs[bi] + ex * c + ey * s, -ex * s + ey * c


@njit(cache=True)
def rollout(x0, U, u_prev, p, N, nsub, h, nblk, ref, i0, edt, ox, oy, eres, body, cfgv, traj, g, vprof, opt, opp):
    """Simulate the input blocks, fill traj (N+1, 7) and constraints g (2N), return cost J.

    ref  = (gx, gy, gyaw, gs) stacked (4, M);  cfgv = [v_ref, v_max, T, delta_max, clearance, alpha0, Lref]
    vprof = speed profile on the ref grid (len M) or empty: if given, the speed-error terms use
            v_ref(s_k) = vprof and the speed constraint becomes v_k <= vprof(s_k) (else the constants).
    opp  = predicted opponent poses (x, y, psi) at every collision-check time (row j = j * check_dt), or
           empty (0, 3) = no opponent (original behaviour). Both cars = 3 covering circles
           (opt[9:14] = ego radius, ego circle offset, opp radius, opp offset, required clearance);
           the opponent clearance is merged into the clearance constraint g[k] (min over both).
    """
    gx, gy, gyaw, gs = ref[0], ref[1], ref[2], ref[3]
    v_ref, v_max, T, dmax, clr_req, alpha0, Lref = cfgv[0], cfgv[1], cfgv[2], cfgv[3], cfgv[4], cfgv[5], cfgv[6]
    lf, lr = p[0], p[1]
    x = x0.copy()
    k1 = np.empty(7)
    k2 = np.empty(7)
    k3 = np.empty(7)
    k4 = np.empty(7)
    xm = np.empty(7)
    xprev = np.empty(7)
    traj[0] = x
    i = i0
    i, s_prev, _ = _project(gx, gy, gyaw, gs, i, x[0], x[1])
    s_unw = 0.0
    J_ey = 0.0
    J_v = 0.0
    J_chi = 0.0
    J_slip = 0.0
    J_du = 0.0
    pd = u_prev[0]
    pa = u_prev[1]
    nb = body.shape[0]
    echi = 0.0
    # opt = [early_stop, stop_tol, skip_checks, lipschitz, body_radius]  (all off = original behaviour)
    early = opt[0] > 0.5
    stop_tol = opt[1]
    skip = opt[2] > 0.5
    lip = opt[3]
    bmax = opt[4]
    # opt[5:9] = [integration substeps per prediction step (0 -> nsub, i.e. step = check_dt),
    #             method (4 -> RK4, else RK2), model (1 -> kinematic, else dynamic),
    #             speed below which the dynamic model falls back to the check_dt step (stiff tyre terms)]
    n_int = nsub if opt[5] < 0.5 else int(opt[5] + 0.5)
    rk4 = opt[6] > 3.5
    kin = opt[7] > 0.5
    fine_below = opt[8]
    default_path = (n_int == nsub) and (not rk4) and (not kin)
    n_opp = opp.shape[0]
    e_r = e_off = o_r = o_off = o_clr = o_far = 0.0
    if n_opp > 0:
        e_r, e_off, o_r, o_off, o_clr = opt[9], opt[10], opt[11], opt[12], opt[13]
        o_far = e_off + e_r + o_off + o_r + o_clr      # centres farther apart -> provably clear
    # opt[14] (optional) = steering command delay [s] of the simulator (f1tenth_gym: 2 x 5 ms steer_buffer): during the
    # first sdel of every prediction step the previous step's steering request still acts (0 = no delay, original)
    sdel = opt[14] if opt.shape[0] > 14 else 0.0
    # opt[15] (optional) = weight of the speed-tracking terms (J_v / N and the end-speed term); 1 = original cost
    wv = opt[15] if opt.shape[0] > 15 else 1.0
    # opt[16] (optional) = 1: lateral and heading errors are taken relative to the guide path stored in ref rows 4-6
    # (where row 6 = 1), elsewhere relative to the reference line (original)
    gflag = opt[16] if opt.shape[0] > 16 else 0.0
    # opt[17], opt[18] (optional, run.py --allow-cur-viol): static clearance allowance = the current pose's violation
    # opt[17] at t = 0, shrinking linearly to 0 at t = opt[18] (the plan must get back to the full clearance)
    a_cur = opt[17] if opt.shape[0] > 18 else 0.0
    t_rec = opt[18] if opt.shape[0] > 18 else 1.0
    has_last = False
    c_last = 0.0
    d_acc = 0.0
    k_stop = -1
    cpx, cpy, cpp = x[0], x[1], x[2]            # pose at the previous collision-check time
    for k in range(N):
        b = k // nblk
        dreq, areq = U[b, 0], U[b, 1]
        J_du += ((dreq - pd) / dmax) ** 2 + ((areq - pa) / 6.0) ** 2
        d_old = pd                              # steering request of the previous step (k = 0: u_prev)
        pd, pa = dreq, areq
        cmin = 1e9
        nk = n_int
        if (not kin) and x[3] < fine_below:
            nk = nsub                           # low speed: dynamic model needs the small step
        hk = h if nk == nsub else (h * nsub) / nk
        ii = 0
        for j in range(1, nsub + 1):
            # integrate until the integration grid reaches the check time j*h
            i_need = (j * nk + nsub - 1) // nsub
            while ii < i_need:
                for q in range(7):
                    xprev[q] = x[q]
                de = d_old if (ii + 0.5) * hk <= sdel else dreq   # delayed steering request (sdel = 0: dreq)
                if default_path or (nk == nsub and not rk4 and not kin):
                    _step(x, de, areq, p, hk, k1, k2, xm)
                else:
                    _integ(x, de, areq, p, hk, rk4, kin, k1, k2, k3, k4, xm)
                ii += 1
            wf = j * nk / nsub - (ii - 1)       # position of the check time inside the last step, (0, 1]
            if wf >= 1.0 - 1e-9:
                Xc, Yc, Pc = x[0], x[1], x[2]
            else:                               # collision check between integration points: interpolate
                Xc = xprev[0] + wf * (x[0] - xprev[0])
                Yc = xprev[1] + wf * (x[1] - xprev[1])
                Pc = xprev[2] + wf * (x[2] - xprev[2])
            if n_opp > 0:                       # moving opponent: checked at every check time (never skipped)
                jg = k * nsub + j
                if jg >= n_opp:
                    jg = n_opp - 1
                qx0, qy0, qp0 = opp[jg, 0], opp[jg, 1], opp[jg, 2]
                if (Xc - qx0) ** 2 + (Yc - qy0) ** 2 < o_far * o_far:
                    ce, se = math.cos(Pc), math.sin(Pc)
                    co_, so_ = math.cos(qp0), math.sin(qp0)
                    dmin = 1e9
                    for ia in range(3):
                        ex_ = Xc + (ia - 1) * e_off * ce
                        ey_ = Yc + (ia - 1) * e_off * se
                        for ib in range(3):
                            dd = math.sqrt((ex_ - qx0 - (ib - 1) * o_off * co_) ** 2
                                           + (ey_ - qy0 - (ib - 1) * o_off * so_) ** 2)
                            if dd < dmin:
                                dmin = dd
                    co = dmin - e_r - o_r - o_clr + clr_req     # >= clr_req  <=>  opponent clearance met
                    if co < cmin:
                        cmin = co
            if skip and has_last:
                # every body point moved at most |dX| + r_body |dpsi| since the last exact check, and the
                # distance field changes at most lip x displacement -> lower bound of the clearance now
                d_acc += math.sqrt((Xc - cpx) ** 2 + (Yc - cpy) ** 2) + bmax * abs(Pc - cpp)
                cpx, cpy, cpp = Xc, Yc, Pc
                bound = c_last - lip * d_acc
                if bound >= clr_req:            # provably clear: skip the 12 lookups of this substep
                    if bound < cmin:
                        cmin = bound
                    continue
            cpx, cpy, cpp = Xc, Yc, Pc
            c, s_ = math.cos(Pc), math.sin(Pc)
            cq = 1e9
            for q in range(nb):
                wx = Xc + body[q, 0] * c - body[q, 1] * s_
                wy = Yc + body[q, 0] * s_ + body[q, 1] * c
                dq = _edt_lookup(edt, ox, oy, eres, wx, wy) - 0.5 * eres
                if dq < cq:
                    cq = dq
            if cq < cmin:
                cmin = cq
            has_last = True
            c_last = cq
            d_acc = 0.0
        traj[k + 1] = x
        i, s_new, ey = _project(gx, gy, gyaw, gs, i, x[0], x[1])
        ds = s_new - s_prev
        if ds > 0.5 * Lref:
            ds -= Lref
        elif ds < -0.5 * Lref:
            ds += Lref
        s_unw += ds
        s_prev = s_new
        echi = x[2] + x[4] - gyaw[i]
        if gflag > 1.5:                            # opt[16] = 2: no lateral-offset cost (pass-warm cycles)
            ey = 0.0
        elif gflag > 0.5 and ref[6, i] > 0.5:
            ey = ey - ref[4, i]
            echi = echi - ref[5, i]
        echi = (echi + math.pi) % (2 * math.pi) - math.pi
        if vprof.shape[0] > 0:
            v_ref = vprof[i]
            v_max = vprof[i]
        J_ey += (ey / 0.5) ** 2
        J_v += ((x[3] - v_ref) / 2.0) ** 2
        J_chi += (echi / (math.pi / 6)) ** 2
        # tyre slip cost (dynamic region only, same blend weight as the model)
        v = x[3]
        w = (v - 0.3) / 0.5
        w = 0.0 if w < 0.0 else (1.0 if w > 1.0 else w)
        w = w * w * (3.0 - 2.0 * w)
        if w > 0.0 and not kin:                 # kinematic model: tyres do not slip -> no slip cost
            vs = v if v > 0.3 else 0.3
            af = x[6] - x[4] - lf * x[5] / vs
            ar = -x[4] + lr * x[5] / vs
            for al in (af, ar):
                qn = abs(al) / alpha0
                ex = qn - 2.0
                ex = ex if ex > 0.0 else 0.0
                J_slip += w * (0.2 * qn ** 2 + 0.05 * qn ** 4 + 4.0 * ex ** 4)
        g[k] = cmin - clr_req
        if a_cur > 0.0:
            fr = 1.0 - (k + 1) * nsub * h / t_rec
            if fr > 0.0:
                g[k] += a_cur * fr
        g[N + k] = v_max - x[3]
        if early and (g[k] < -stop_tol or g[N + k] < -stop_tol):
            k_stop = k                          # first hard-constraint violation: stop this rollout
            break
    if k_stop >= 0:                             # fill the rest so callers see a consistent violation
        for kk in range(k_stop + 1, N):
            g[kk] = g[k_stop]
            g[N + kk] = g[N + k_stop]
            traj[kk + 1] = x
    # progress normalisation keeps the document's constant v_ref (cfgv[0]) even with a profile
    if wv == 1.0:                                  # original expression (bit-identical results)
        J = (0.2 / N * J_ey + J_v / N + ((x[3] - v_ref) / 2.0) ** 2 + 0.1 / N * J_du
             - 4.0 * s_unw / (cfgv[0] * T) + 0.5 / N * J_chi + 0.5 * (echi / (math.pi / 6)) ** 2
             + J_slip / (2.0 * N))
    else:
        J = (0.2 / N * J_ey + wv * (J_v / N + ((x[3] - v_ref) / 2.0) ** 2) + 0.1 / N * J_du
             - 4.0 * s_unw / (cfgv[0] * T) + 0.5 / N * J_chi + 0.5 * (echi / (math.pi / 6)) ** 2
             + J_slip / (2.0 * N))
    return J


@njit(parallel=True, cache=True)
def rollout_batch(x0, Us, u_prev, p, N, nsub, h, nblk, ref, i0, edt, ox, oy, eres, body, cfgv, Js, Gs, TRs, vprof,
                  opt, opp):
    """rollout() for M input sequences in parallel (finite-difference gradient = one batch)."""
    for m in prange(Us.shape[0]):
        Js[m] = rollout(x0, Us[m], u_prev, p, N, nsub, h, nblk, ref, i0, edt, ox, oy, eres, body, cfgv, TRs[m], Gs[m],
                        vprof, opt, opp)


# ----------------------------------------------------------------------------- planner
class SQPPlanner:
    def __init__(self, cfg, ref):
        veh, pl = cfg['vehicle'], cfg['planner']
        self.ref = ref
        self.p = np.array([veh['lf'], veh['lr'], veh['m'], veh['I'], veh['mu'], veh['C_Sf'], veh['C_Sr'],
                           veh['h'], veh['s_max'], veh['sv_max']], float)
        self.T, self.dt = float(pl['T']), float(pl['dt'])
        self.N = int(round(self.T / self.dt))
        self.nb = int(pl['n_blocks'])
        self.nblk = self.N // self.nb
        self.h = float(pl['check_dt'])
        self.nsub = int(round(self.dt / self.h))
        self.dmax = min(math.radians(pl['delta_max_deg']), veh['s_max'])
        self.amax = float(pl['a_max'])
        self.cfgv = np.array([pl['v_ref'], pl['v_max'], self.T, self.dmax, pl['clearance'],
                              math.radians(pl['alpha0_deg']), ref.length], float)
        self.maxiter, self.ftol, self.feas_tol = int(pl['slsqp_maxiter']), float(pl['slsqp_ftol']), float(pl['feas_tol'])
        self.win = float(pl['local_window'])
        self.n_starts = int(pl.get('sqp_starts', 2))
        self.refarr = np.vstack([ref.gx, ref.gy, ref.gyaw, ref.gs]).astype(float)
        # rows 4-6 (read by rollout only when opt[16] = 1): guide path on the ref grid = lateral offset, heading offset,
        # 1 where the guide is defined (wpsimple --wp-cost: avoid-mode waypoints); zeros = unused
        self.refarr = np.vstack([self.refarr, np.zeros((3, self.refarr.shape[1]))])
        # optional speed profile (csv in the example_waypoints format, column vx) -> on the ref grid
        self.vprof = np.zeros(0)
        prof = pl.get('speed_profile')
        if prof:
            d = np.loadtxt(prof, delimiter=';', comments='#')
            s_csv = d[:, 0] * ref.length / d[-1, 0]
            self.vprof = np.interp(ref.gs, s_csv, d[:, 5]).astype(float)
        # body rectangle sample points (centred on the CoG pose, like the gym footprint)
        Lc, Wc = veh['length'] / 2, veh['width'] / 2
        pts = [(xx, sy * Wc) for xx in np.linspace(-Lc, Lc, 5) for sy in (-1, 1)]
        pts += [(sx * Lc, yy) for yy in np.linspace(-Wc, Wc, 3)[1:-1] for sx in (-1, 1)]
        self.body = np.array(pts, float)
        self.prev = None
        self.traj = np.zeros((self.N + 1, 7))
        self.g = np.zeros(2 * self.N)
        # rollout options [early_stop, stop_tol, skip_checks, lipschitz, body_radius]; SQP needs exact
        # constraint values for its gradients, so everything stays off here (sampling turns them on)
        self.opt = np.zeros(14)                # [5:9] integration options: 0 = original (check_dt RK2, dynamic)
        # [9:14] opponent geometry (3 covering circles per car, see rollout); used only when self.opp is set
        r_c, off_c = math.hypot(veh['length'] / 6, veh['width'] / 2), veh['length'] / 3
        self.opp_geom = np.array([r_c, off_c, r_c, off_c, float(pl['clearance'])])
        self.opt[9:14] = self.opp_geom
        self.opp = np.zeros((0, 3))            # predicted opponent poses at the check times (empty = none)
        nv = 2 * self.nb
        self.fd_eps = np.tile([1e-4, 1e-3], self.nb)          # finite-difference steps (delta [rad], a [m/s2])
        self.bJ = np.zeros(nv + 1)
        self.bG = np.zeros((nv + 1, 2 * self.N))
        self.bT = np.zeros((nv + 1, self.N + 1, 7))

    # ---------------------------------------------------------------- distance field
    def build_local_edt(self, X, Y, occ, res, ox, oy):
        """occ = planner's occupancy (known walls + observed obstacles), whole map."""
        H, W = occ.shape
        n = int(self.win / res)
        ci, cj = int((X - ox) / res), int((Y - oy) / res)
        i0, j0 = ci - n, cj - n
        win = np.ones((2 * n, 2 * n), bool)                     # outside the map = occupied
        a0, a1 = max(i0, 0), min(i0 + 2 * n, W)
        b0, b1 = max(j0, 0), min(j0 + 2 * n, H)
        if a1 > a0 and b1 > b0:
            win[b0 - j0:b1 - j0, a0 - i0:a1 - i0] = occ[b0:b1, a0:a1]
        edt = distance_transform_edt(~win) * res if win.any() else np.full(win.shape, 1e3)
        self.edt = np.ascontiguousarray(edt, dtype=float)
        self.eo = (ox + i0 * res, oy + j0 * res, res)

    def set_distance_field(self, edt, ox, oy, res):
        """use a precomputed distance field (e.g. whole map, kept up to date incrementally) instead
        of rebuilding a local window every cycle. edt[j, i] = distance of cell (i, j) centre [m]."""
        self.edt = edt
        self.eo = (ox, oy, res)

    # ---------------------------------------------------------------- evaluation
    def _eval(self, u_flat):
        key = u_flat.tobytes()
        if key != self._ckey:
            t0 = time.perf_counter()
            U = u_flat.reshape(self.nb, 2)
            self._cJ = rollout(self.x0, U, self.u_prev, self.p, self.N, self.nsub, self.h, self.nblk,
                               self.refarr, self.i0, self.edt, self.eo[0], self.eo[1], self.eo[2],
                               self.body, self.cfgv, self.traj, self.g, self.vprof, self.opt, self.opp)
            self._cg = self.g.copy()
            self._ctraj = self.traj.copy()
            self._ckey = key
            self.n_rollouts += 1
            self.tm['single_rollout_ms'] += (time.perf_counter() - t0) * 1e3
            self.tm['n_single'] += 1
        return self._cJ, self._cg

    def evaluate(self, u_flat):
        J, g = self._eval(np.asarray(u_flat, float))
        return J, g, self._ctraj

    def _batch(self, u_flat):
        """forward-difference gradient of J and Jacobian of g from ONE parallel batch of rollouts."""
        u_flat = np.asarray(u_flat, float)
        key = u_flat.tobytes()
        if key == self._gkey:
            return
        nv = u_flat.size
        t0 = time.perf_counter()
        Us = np.repeat(u_flat[None], nv + 1, axis=0)
        Us[1:] += np.diag(self.fd_eps)
        rollout_batch(self.x0, Us.reshape(nv + 1, self.nb, 2), self.u_prev, self.p, self.N, self.nsub, self.h,
                      self.nblk, self.refarr, self.i0, self.edt, self.eo[0], self.eo[1], self.eo[2], self.body,
                      self.cfgv, self.bJ, self.bG, self.bT, self.vprof, self.opt, self.opp)
        self.tm['grad_batch_ms'] += (time.perf_counter() - t0) * 1e3
        self.tm['n_batch'] += 1
        self._gJ = (self.bJ[1:] - self.bJ[0]) / self.fd_eps
        self._gG = ((self.bG[1:] - self.bG[0]) / self.fd_eps[:, None]).T
        self._ckey, self._cJ, self._cg, self._ctraj = key, self.bJ[0], self.bG[0].copy(), self.bT[0].copy()
        self._gkey = key
        self.n_rollouts += nv + 1

    def _grad_J(self, u):
        self._batch(u)
        return self._gJ

    def _jac_g(self, u):
        self._batch(u)
        return self._gG

    # ---------------------------------------------------------------- candidates
    def candidates(self, pp_delta):
        """Initial guesses for SQP. (The document's BC policy is not available here, so
        simple hand-made candidates stand in for it: previous plan, pure pursuit, swerves, brake.)"""
        d, A = self.dmax, self.amax
        tb = self.nblk * self.dt                       # block length [s]
        # per-block acceleration that reaches v_ref and then holds it (never exceeds the speed limit)
        v = float(self.x0[3])
        a_ramp = []
        for _ in range(self.nb):
            a_b = float(np.clip((self.cfgv[0] - v) / tb, -A, A))
            a_ramp.append(a_b)
            v += a_b * tb
        C = {}
        if self.prev is not None:
            C['previous'] = self.prev.copy()
        C['pure_pursuit'] = np.array([[pp_delta, a_] for a_ in a_ramp]).ravel()
        for name, sg in (('swerve_left', 1.0), ('swerve_right', -1.0)):
            dl = [sg * 0.6 * d, sg * 0.2 * d, -sg * 0.3 * d, pp_delta]
            C[name] = np.array([[dl[b], a_ramp[b]] for b in range(self.nb)]).ravel()
        C['brake'] = np.tile([pp_delta, -A], self.nb)
        return {k: np.clip(v_, self.lb, self.ub) for k, v_ in C.items()}

    # ---------------------------------------------------------------- main
    def plan(self, x0, u_prev, i0, pp_delta, extra=None):
        """extra: optional {name: input sequence (nb x 2)} added to the initial-guess candidates
        (e.g. the sampling planner's mode-based nominal input); None = original candidates only."""
        t0 = time.perf_counter()
        self.x0 = np.asarray(x0, float)
        self.u_prev = np.asarray(u_prev, float)
        self.i0 = int(i0)
        self._ckey = None
        self._gkey = None
        self.n_rollouts = 0
        self.tm = dict(single_rollout_ms=0.0, grad_batch_ms=0.0, candidates_ms=0.0, n_single=0, n_batch=0)
        self.lb = np.tile([-self.dmax, -self.amax], self.nb)
        self.ub = np.tile([self.dmax, self.amax], self.nb)

        def viol(g):
            return float(np.max(np.maximum(0.0, -g)))

        tc = time.perf_counter()
        cands = self.candidates(pp_delta)
        if extra:
            for k_, u_ in extra.items():
                cands[k_] = np.clip(np.ravel(np.asarray(u_, float)), self.lb, self.ub)
        scored = {}
        for k, u in cands.items():
            J, g = self._eval(u)
            scored[k] = (J + 1e3 * float(np.sum(np.maximum(0.0, -g))), J, viol(g), u)
        self.tm['candidates_ms'] = (time.perf_counter() - tc) * 1e3
        # SQP from the two best-scoring candidates (non-convex problem: one start can sit in a poor
        # local minimum such as 'keep braking'); keep the better result (feasible first, then cost)
        starts = sorted(scored, key=lambda k: scored[k][0])[:self.n_starts]
        best = None
        for st_name in starts:
            res = minimize(lambda u: self._eval(u)[0], scored[st_name][3], jac=self._grad_J, method='SLSQP',
                           bounds=list(zip(self.lb, self.ub)),
                           constraints=[{'type': 'ineq', 'fun': lambda u: self._eval(u)[1], 'jac': self._jac_g}],
                           options={'maxiter': self.maxiter, 'ftol': self.ftol})
            u_try = np.clip(res.x, self.lb, self.ub)
            J_t, g_t = self._eval(u_try)
            key = (viol(g_t) > self.feas_tol, J_t)
            if best is None or key < best[0]:
                best = (key, u_try, st_name, res.nit)
        _, u_sol, start, nit = best
        res = type('R', (), {'nit': nit})
        J, g = self._eval(u_sol)
        status = 'sqp'
        if viol(g) > self.feas_tol:
            feas = [k for k in scored if scored[k][2] <= self.feas_tol]
            if feas:                                   # SQP did not reach feasibility: best feasible candidate
                kbest = min(feas, key=lambda k: scored[k][1])
                u_sol, status = scored[kbest][3], 'candidate:' + kbest
            else:                                      # nothing feasible: least-violating input (SQP result or candidate)
                pool = dict(scored, sqp=(None, J, viol(g), u_sol))
                kbest = min(pool, key=lambda k: (pool[k][2], pool[k][1]))
                u_sol, status = pool[kbest][3], 'infeasible:' + kbest
            J, g = self._eval(u_sol)
        _, g, traj = self.evaluate(u_sol)
        kv = int(np.argmin(g[:self.N]))
        self.prev = u_sol.copy()
        self.last_viol_xy = (float(traj[kv + 1, 0]), float(traj[kv + 1, 1]), kv + 1)
        return dict(u=u_sol.reshape(self.nb, 2), J=J, viol=viol(g), clear_min=float(np.min(g[:self.N]) + self.cfgv[4]),
                    traj=traj, status=status, start=start, iters=int(res.nit), rollouts=self.n_rollouts,
                    ms=(time.perf_counter() - t0) * 1e3, cand_traj=None, timing=dict(self.tm))


# ==================================================================================================
# Part 2: sampling (MPPI) planner
# ==================================================================================================
@njit(cache=True)
def _d_ref(s, z0, z1, z2, z3, dt_):
    """piecewise-linear lateral target: 0 -> dt_ on [z0, z1], dt_ on [z1, z2], dt_ -> 0 on [z2, z3]."""
    if s <= z0 or s >= z3:
        return 0.0
    if s < z1:
        return dt_ * (s - z0) / max(z1 - z0, 1e-6)
    if s <= z2:
        return dt_
    return dt_ * (z3 - s) / max(z3 - z2, 1e-6)


@njit(cache=True)
def nominal_pp(x0, p, nb, nblk, nsub, h, dt, ref, i0, grid_ds, Lref, v_ref, a_max, d_max, zone, d_t, U, vprof):
    """Pure pursuit closed-loop rollout on the planner model -> one (delta, a) per input block.
    zone = (z0, z1, z2, z3) in s relative to the start (d_t = 0 -> follow the raceline).
    speed target: constant v_ref, or (if vprof is given) the profile speed where the block ends."""
    gx, gy, gyaw, gs = ref[0], ref[1], ref[2], ref[3]
    M = gx.shape[0]
    lf, lr = p[0], p[1]
    L = lf + lr
    x = x0.copy()
    k1 = np.empty(7)
    k2 = np.empty(7)
    xm = np.empty(7)
    i, s_prev, _ = _project(gx, gy, gyaw, gs, i0, x[0], x[1])
    s_rel = 0.0
    tb = nblk * dt
    for b in range(nb):
        i, s_new, _ = _project(gx, gy, gyaw, gs, i, x[0], x[1])
        ds = s_new - s_prev
        if ds > 0.5 * Lref:
            ds -= Lref
        elif ds < -0.5 * Lref:
            ds += Lref
        s_rel += ds
        s_prev = s_new
        v = x[3]
        Ld = 0.3 * v
        if Ld < 1.0:
            Ld = 1.0
        j = (i + int(round(Ld / grid_ds))) % M
        dl = _d_ref(s_rel + Ld, zone[0], zone[1], zone[2], zone[3], d_t)
        tx = gx[j] - dl * math.sin(gyaw[j])
        ty = gy[j] + dl * math.cos(gyaw[j])
        rx = x[0] - lr * math.cos(x[2])
        ry = x[1] - lr * math.sin(x[2])
        alpha = math.atan2(ty - ry, tx - rx) - x[2]
        alpha = (alpha + math.pi) % (2 * math.pi) - math.pi
        delta = math.atan2(2.0 * L * math.sin(alpha), Ld)
        delta = min(max(delta, -d_max), d_max)
        v_tgt = v_ref
        if vprof.shape[0] > 0:
            v_tgt = vprof[(i + int(v * tb / grid_ds)) % M]
        a = min(max((v_tgt - v) / tb, -a_max), a_max)
        U[b, 0] = delta
        U[b, 1] = a
        for _ in range(nblk * nsub):
            _step(x, delta, a, p, h, k1, k2, xm)


@njit(cache=True)
def nominal_pp_line(x0, p, nb, nblk, nsub, h, dt, ref, i0, Lref, refn, i0n, grid_dsn, Lrefn, v_ref, a_max,
                    d_max, zone, d_t, U, vprofn):
    """nominal_pp with a separate NOMINAL line (refn, its speed profile vprofn on its own grid):
    the look-ahead target is the nominal line's point, blended inside the avoid zone towards the cost line's
    point shifted by d_t (zone and d_t stay in the cost line's frame = the mode decision's frame):
        target = (1 - w) P_nom(i_n + Ld) + w (P_cost(i_c + Ld) + d_t n_cost),  w = ramp of the zone.
    With refn == ref this is nominal_pp (target = P + w d_t n)."""
    gx, gy, gyaw, gs = ref[0], ref[1], ref[2], ref[3]
    nx_, ny_, nyaw, ns = refn[0], refn[1], refn[2], refn[3]
    M = gx.shape[0]
    Mn = nx_.shape[0]
    grid_ds = gs[1] - gs[0]
    lf, lr = p[0], p[1]
    L = lf + lr
    x = x0.copy()
    k1 = np.empty(7)
    k2 = np.empty(7)
    xm = np.empty(7)
    i, s_prev, _ = _project(gx, gy, gyaw, gs, i0, x[0], x[1])
    i_n, _, _ = _project(nx_, ny_, nyaw, ns, i0n, x[0], x[1])
    s_rel = 0.0
    tb = nblk * dt
    for b in range(nb):
        i, s_new, _ = _project(gx, gy, gyaw, gs, i, x[0], x[1])
        ds = s_new - s_prev
        if ds > 0.5 * Lref:
            ds -= Lref
        elif ds < -0.5 * Lref:
            ds += Lref
        s_rel += ds
        s_prev = s_new
        i_n, _, _ = _project(nx_, ny_, nyaw, ns, i_n, x[0], x[1])
        v = x[3]
        Ld = 0.3 * v
        if Ld < 1.0:
            Ld = 1.0
        w = _d_ref(s_rel + Ld, zone[0], zone[1], zone[2], zone[3], 1.0)
        j = (i + int(round(Ld / grid_ds))) % M
        jn = (i_n + int(round(Ld / grid_dsn))) % Mn
        tx = (1.0 - w) * nx_[jn] + w * (gx[j] - d_t * math.sin(gyaw[j]))
        ty = (1.0 - w) * ny_[jn] + w * (gy[j] + d_t * math.cos(gyaw[j]))
        rx = x[0] - lr * math.cos(x[2])
        ry = x[1] - lr * math.sin(x[2])
        alpha = math.atan2(ty - ry, tx - rx) - x[2]
        alpha = (alpha + math.pi) % (2 * math.pi) - math.pi
        delta = math.atan2(2.0 * L * math.sin(alpha), Ld)
        delta = min(max(delta, -d_max), d_max)
        v_tgt = v_ref
        if vprofn.shape[0] > 0:
            v_tgt = vprofn[(i_n + int(v * tb / grid_dsn)) % Mn]
        a = min(max((v_tgt - v) / tb, -a_max), a_max)
        U[b, 0] = delta
        U[b, 1] = a
        for _ in range(nblk * nsub):
            _step(x, delta, a, p, h, k1, k2, xm)


@njit(cache=True)
def clip_speed(Us, v0, s0, gs_len, grid_ds, vprof, v_const, tb, a_min, margin, nchk):
    """Speed upper bound by construction: lower each block's acceleration so that the speed
    v0 + a t stays <= v_profile(s(t)) - margin at nchk points per block.
    s(t) ~ s + v t + a+ t^2 / 2 along the raceline (approximation of the rollout's progress)."""
    M = vprof.shape[0]
    for m in range(Us.shape[0]):
        v = v0
        s = s0
        for b in range(Us.shape[1]):
            a = Us[m, b, 1]
            for j in range(1, nchk + 1):
                t = tb * j / nchk
                sj = s + v * t + 0.5 * max(a, 0.0) * t * t
                vp = v_const
                if M > 0:
                    vp = vprof[int(sj / grid_ds) % M]
                cap = (vp - margin - v) / t
                if cap < a:
                    a = cap
            if a < a_min:
                a = a_min
            Us[m, b, 1] = a
            s += v * tb + 0.5 * a * tb * tb
            v = v + a * tb
            if v < 0.0:
                v = 0.0


class SamplingPlanner(SQPPlanner):
    def __init__(self, cfg, ref):
        super().__init__(cfg, ref)
        sm = cfg['sampling']
        self.M = int(sm['n_samples'])
        self.sigma = np.tile([sm['sigma_delta'], sm['sigma_a']], self.nb)
        self.lam = float(sm['lambda'])
        self.c_hit, self.c_viol = float(sm['c_hit']), float(sm['c_viol'])
        self.selection = sm.get('selection', 'mppi')      # 'mppi' = weighted average, 'best' = single best sample
        assert self.selection in ('mppi', 'best')
        # compute-time options (all off = previous behaviour)
        self.early_stop = bool(sm.get('early_stop', False))         # 1) stop a rollout at its first violation
        self.skip_checks = bool(sm.get('skip_checks', False))       # 2) Lipschitz skip of intermediate checks
        self.speed_clip = bool(sm.get('speed_clip', False))         # 3) v <= profile by construction
        self.speed_clip_margin = float(sm.get('speed_clip_margin', 0.1))
        bmax = float(np.max(np.hypot(self.body[:, 0], self.body[:, 1])))
        # bilinear interpolation of a grid distance field is sqrt(2)-Lipschitz (each axis derivative <= 1)
        # integration (planner.integration): step, method, model; defaults = check_dt, RK2, dynamic
        it = cfg['planner'].get('integration', {}) or {}
        dt_int = float(it.get('dt', self.h))
        n_int = max(1, int(round(self.dt / dt_int)))
        self.integration = dict(dt=self.dt / n_int, method=str(it.get('method', 'rk2')).lower(),
                                model=str(it.get('model', 'dynamic')).lower(), fine_below=float(it.get('fine_below', 2.0)))
        self.opt_batch = np.array([1.0 if self.early_stop else 0.0, self.feas_tol,
                                   1.0 if self.skip_checks else 0.0, math.sqrt(2.0), bmax,
                                   float(n_int), 4.0 if self.integration['method'] == 'rk4' else 2.0,
                                   1.0 if self.integration['model'] == 'kinematic' else 0.0,
                                   self.integration['fine_below']] + list(self.opp_geom)
                                  + [float(cfg['planner'].get('steer_delay', 0.0))]
                                  + [float(sm.get('v_weight', 1.0))]           # opt[15]: speed-tracking cost weight
                                  + [0.0]                                      # opt[16]: guide-path errors (off)
                                  + [0.0, float(sm.get('cur_viol_recover', 0.5))])   # opt[17:19]: allowance, its time
        self.opt_full = self.opt_batch.copy()
        self.opt_full[0] = 0.0                                      # same, but never stop early
        self.opt = self.opt_full.copy()                             # single rollouts (check of the average)
        self.rng = np.random.default_rng(int(sm['seed']))
        self.grid_ds = float(ref.grid_ds)
        self.sJ = np.zeros(self.M)
        self.sG = np.zeros((self.M, 2 * self.N))
        self.sT = np.zeros((self.M, self.N + 1, 7))
        self.lb = np.tile([-self.dmax, -self.amax], self.nb)
        self.ub = -self.lb
        self.group_hysteresis = float(sm.get('group_hysteresis', 0.0))
        self.prev_group = None
        # optional separate NOMINAL line (planner.nominal_line, csv like the speed profile): the nominal input
        # follows it with its own speed profile; cost, speed bound and mode frame stay on the reference line.
        self.nom = None
        nl = cfg['planner'].get('nominal_line')
        if nl:
            from reference_line import ReferenceLine
            rn = ReferenceLine(nl)
            dn = np.loadtxt(nl, delimiter=';', comments='#')
            vpn = np.interp(rn.gs, dn[:, 0] * rn.length / dn[-1, 0], dn[:, 5]).astype(float)
            self.nom = dict(file=nl, ref=rn, arr=np.vstack([rn.gx, rn.gy, rn.gyaw, rn.gs]).astype(float),
                            vprof=vpn, i=None)
        self.n_clip_hist = []
        # fallback when no sample is feasible (both off = the least-violating sample, previous behaviour)
        self.fallback_prev = bool(sm.get('fallback_prev', False))    # continue the last applied plan, shifted 1 step
        self.fallback_brake = bool(sm.get('fallback_brake', False))  # full braking (current / nominal steering)
        self.plan_steps = None                                       # last applied plan, one input per step (N, 2)

    def _eval_steps(self, Ust):
        """full rollout (no early stop) of a per-step input sequence (N, 2) -> J, g, traj."""
        traj, g = np.zeros((self.N + 1, 7)), np.zeros(2 * self.N)
        J = rollout(self.x0, np.ascontiguousarray(Ust, dtype=float), self.u_prev, self.p, self.N, self.nsub, self.h, 1,
                    self.refarr, self.i0, self.edt, self.eo[0], self.eo[1], self.eo[2], self.body, self.cfgv,
                    traj, g, self.vprof, self.opt, self.opp)
        return float(J), g, traj

    def set_opponent(self, pred):
        """predicted opponent poses (x, y, psi) at the check times 0, check_dt, ... (None / empty = no opponent)."""
        self.opp = np.zeros((0, 3)) if pred is None or len(pred) == 0 else np.ascontiguousarray(pred, dtype=float)

    def cur_static_violation(self, x0):
        """how far the CURRENT pose is already inside the static clearance (body points vs distance field) [m], >= 0"""
        x0 = np.asarray(x0, float)
        c, s_ = math.cos(x0[2]), math.sin(x0[2])
        ox_, oy_, res_ = float(self.eo[0]), float(self.eo[1]), float(self.eo[2])
        cq = 1e9
        for bx_, by_ in self.body:
            d_ = _edt_lookup(self.edt, ox_, oy_, res_, x0[0] + bx_ * c - by_ * s_, x0[1] + bx_ * s_ + by_ * c) - 0.5 * res_
            cq = min(cq, d_)
        return max(0.0, float(self.cfgv[4]) - cq)

    def with_allowance(self, x0, fn):
        """run fn() with a static clearance allowance (run.py --allow-cur-viol): the current pose's violation v0 is
        allowed at t = 0 and the allowance shrinks linearly to 0 at sampling.cur_viol_recover (0.5 s), so an
        unavoidable violation that already exists does not make every plan infeasible, but a plan must get back to
        the full clearance (standing still at the violation, or going deeper, is infeasible). -> (fn(), v0 used)
        2026-12-07: a constant allowance (not deeper than v0) let set A L1 stand still for 22 s at a box."""
        v0 = self.cur_static_violation(x0) if getattr(self, 'allow_cur_viol', False) else 0.0
        if v0 <= self.feas_tol:
            return fn(), 0.0
        arrs = [a for a in (self.opt_batch, self.opt_full, self.opt) if a.shape[0] > 18]
        for a in arrs:
            a[17] = v0
        try:
            return fn(), v0
        finally:
            for a in arrs:
                a[17] = 0.0

    def plan(self, x0, u_prev, i0, mode):
        """see _plan_core; with allow_cur_viol the clearance is relaxed to the current pose's violation (if any)."""
        out, v0 = self.with_allowance(x0, lambda: self._plan_core(x0, u_prev, i0, mode))
        if v0 > 0.0:
            out['cur_viol'] = v0
            self.n_cur_viol = getattr(self, 'n_cur_viol', 0) + 1
        return out

    def _plan_core(self, x0, u_prev, i0, mode):
        """mode = dict(name='normal'|'avoid', zone=(z0,z1,z2,z3), d_target=float)
        or a list of such dicts (sample groups, each optionally with 'vcap' = nominal speed cap [m/s]):
        the M samples are split evenly, each group is drawn around its own nominal input and averaged
        with its own MPPI weights; the group whose averaged input is feasible with the lowest cost wins
        (cost - group_hysteresis for the group chosen in the previous cycle). One group = original planner."""
        groups = mode if isinstance(mode, (list, tuple)) else [mode]
        G = len(groups)
        tm = {}
        t0 = time.perf_counter()
        self.x0 = np.asarray(x0, float)
        self.u_prev = np.asarray(u_prev, float)
        self.i0 = int(i0)
        self._ckey = self._gkey = None
        self.n_rollouts = 0
        self.tm = dict(single_rollout_ms=0.0, grad_batch_ms=0.0, candidates_ms=0.0, n_single=0, n_batch=0)

        # 1) nominal input per group from the mode heuristic
        t = time.perf_counter()
        noms = []
        if self.nom is not None:                        # index of the car on the nominal line (windowed search)
            nm = self.nom
            arr = nm['arr']
            if nm['i'] is None:
                cand = np.arange(arr.shape[1])
            else:
                cand = (nm['i'] + np.arange(-60, 61)) % arr.shape[1]
            nm['i'] = int(cand[np.argmin((arr[0, cand] - self.x0[0]) ** 2 + (arr[1, cand] - self.x0[1]) ** 2)])
        for gr in groups:
            U_nom = np.zeros((self.nb, 2))
            v_ref_g = (self.cfgv[0] if gr.get('vcap') is None or self.vprof.size
                       else min(self.cfgv[0], float(gr['vcap'])))
            if self.nom is None:
                vp = self.vprof if gr.get('vcap') is None else np.minimum(self.vprof, float(gr['vcap']))
                nominal_pp(self.x0, self.p, self.nb, self.nblk, self.nsub, self.h, self.dt, self.refarr, self.i0,
                           self.grid_ds, self.ref.length, v_ref_g, self.amax, self.dmax,
                           np.asarray(gr['zone'], float), float(gr['d_target']), U_nom, vp)
            else:
                vp = nm['vprof'] if gr.get('vcap') is None else np.minimum(nm['vprof'], float(gr['vcap']))
                nominal_pp_line(self.x0, self.p, self.nb, self.nblk, self.nsub, self.h, self.dt, self.refarr, self.i0,
                                self.ref.length, nm['arr'], nm['i'], float(nm['ref'].grid_ds), nm['ref'].length,
                                v_ref_g, self.amax, self.dmax, np.asarray(gr['zone'], float), float(gr['d_target']),
                                U_nom, vp)
            noms.append(U_nom.ravel())
        tm['nominal_ms'] = (time.perf_counter() - t) * 1e3

        # 2) samples (group g owns rows idx[g]; its first row is its nominal input)
        t = time.perf_counter()
        idx = np.array_split(np.arange(self.M), G)
        eps = self.rng.standard_normal((self.M, noms[0].size)) * self.sigma
        u_base = np.empty((self.M, noms[0].size))
        gid = np.empty(self.M, int)
        for g_, ii in enumerate(idx):
            eps[ii[0]] = 0.0
            u_base[ii] = noms[g_]
            gid[ii] = g_
        Us = np.clip(u_base + eps, self.lb, self.ub)
        n_inclip = int(np.any(Us != u_base + eps, axis=1).sum())     # samples touching an input bound
        wu = getattr(self, 'warm_U', None)          # optional warm-start samples (wpsimple --wp-warm): the last rows
        if wu is not None and G == 1:               # of the sample set around the shifted last plan, small noise
            m = int(round(float(getattr(self, 'warm_frac', 0.0)) * self.M))
            if m > 0:
                rows = np.arange(self.M - m, self.M)
                epw = self.rng.standard_normal((m, noms[0].size)) * self.warm_sigma
                epw[0] = 0.0
                Us[rows] = np.clip(np.ravel(wu)[None, :] + epw, self.lb, self.ub)
        n_vclip = 0
        if self.speed_clip:
            Us3 = Us.reshape(self.M, self.nb, 2)
            a_before = Us3[:, :, 1].copy()
            clip_speed(Us3, float(self.x0[3]), float(self.ref.gs[self.i0]), self.ref.length, self.grid_ds,
                       self.vprof, float(self.cfgv[1]), self.nblk * self.dt, -self.amax, self.speed_clip_margin, 5)
            n_vclip = int(np.any(Us3[:, :, 1] != a_before, axis=1).sum())   # samples changed by the speed clip
            Us = Us3.reshape(self.M, -1)
        tm['sample_ms'] = (time.perf_counter() - t) * 1e3

        # 3) parallel rollouts
        t = time.perf_counter()
        rollout_batch(self.x0, Us.reshape(self.M, self.nb, 2), self.u_prev, self.p, self.N, self.nsub, self.h,
                      self.nblk, self.refarr, self.i0, self.edt, self.eo[0], self.eo[1], self.eo[2], self.body,
                      self.cfgv, self.sJ, self.sG, self.sT, self.vprof, self.opt_batch, self.opp)
        tm['rollouts_ms'] = (time.perf_counter() - t) * 1e3
        self.n_rollouts += self.M

        # 4) MPPI weights
        t = time.perf_counter()
        vmax = np.maximum(0.0, -self.sG).max(axis=1)
        feas = vmax <= self.feas_tol
        tm['rerun_ms'] = 0.0
        if self.early_stop and not feas.any():
            # no feasible sample: the least-violating choice needs complete violations -> full re-run
            # (rare; keeps the result identical to the version without early stopping)
            tr = time.perf_counter()
            rollout_batch(self.x0, Us.reshape(self.M, self.nb, 2), self.u_prev, self.p, self.N, self.nsub, self.h,
                          self.nblk, self.refarr, self.i0, self.edt, self.eo[0], self.eo[1], self.eo[2], self.body,
                          self.cfgv, self.sJ, self.sG, self.sT, self.vprof, self.opt_full, self.opp)
            tm['rerun_ms'] = (time.perf_counter() - tr) * 1e3
            vmax = np.maximum(0.0, -self.sG).max(axis=1)
            feas = vmax <= self.feas_tol
        vsum = np.maximum(0.0, -self.sG).sum(axis=1)
        # which constraint killed the samples (early stop: the first violated one; both can be counted)
        n_vviol = int((self.sG[:, self.N:] < -self.feas_tol).any(axis=1).sum())
        n_wviol = int((self.sG[:, :self.N] < -self.feas_tol).any(axis=1).sum())
        S = self.sJ + self.c_hit * (~feas) + self.c_viol * vsum
        u_avg, ess_g = [], []
        for ii in idx:                                  # MPPI weights inside each group
            w = np.exp(-(S[ii] - S[ii].min()) / self.lam)
            w /= w.sum()
            u_avg.append(w @ Us[ii])
            ess_g.append(float(1.0 / np.sum(w ** 2)))
        tm['weights_ms'] = (time.perf_counter() - t) * 1e3

        # 5) output: weighted average (+ safety check) or the single best sample
        t = time.perf_counter()
        hyst = np.array([self.group_hysteresis if gr['name'] == self.prev_group else 0.0 for gr in groups])
        g_sel = 0
        if self.selection == 'best':
            if feas.any():                              # lowest cost among the constraint-satisfying samples
                m = int(np.argmin(np.where(feas, self.sJ - hyst[gid], np.inf)))
                status = 'best'
            else:                                       # none feasible: least-violating sample
                m = int(np.argmin(vmax))
                status = 'infeasible'
            u_sol, g_sel = Us[m], int(gid[m])
            J, g, traj = self.sJ[m], self.sG[m].copy(), self.sT[m].copy()
        else:
            res = []
            for g_ in range(G):                         # safety check of every group's average
                Jg, gg, tg = self.evaluate(u_avg[g_])
                res.append((Jg, gg.copy(), tg.copy()))
            ok = [g_ for g_ in range(G) if float(np.max(np.maximum(0.0, -res[g_][1]))) <= self.feas_tol]
            g_sel = min(ok, key=lambda g_: res[g_][0] - hyst[g_]) if ok else 0
            J, g, traj = res[g_sel]
            u_sol, status = u_avg[g_sel], 'mppi'
        if self.selection == 'mppi' and float(np.max(np.maximum(0.0, -g))) > self.feas_tol:
            if feas.any():
                m = int(np.argmin(np.where(feas, self.sJ - hyst[gid], np.inf)))
                status = 'best_sample'
            else:
                m = int(np.argmin(vmax))
                status = 'infeasible'
            u_sol, g_sel = Us[m], int(gid[m])
            J, g, traj = self.sJ[m], self.sG[m].copy(), self.sT[m].copy()
        u_out = np.asarray(u_sol).reshape(self.nb, 2)
        steps = np.repeat(u_out, self.nblk, axis=0)     # the chosen plan, one input per prediction step
        if status == 'infeasible' and (self.fallback_prev or self.fallback_brake):
            # no feasible sample: plans that need no sampling luck, checked on the current distance field
            cands = []
            if self.fallback_prev and self.plan_steps is not None:      # last applied plan, 1 step later + brake tail
                cands.append(('prev_plan', np.vstack([self.plan_steps[1:], [[self.plan_steps[-1, 0], -self.amax]]])))
            if self.fallback_brake:
                cands.append(('brake', np.tile([float(self.x0[6]), -self.amax], (self.N, 1))))
                ub = np.repeat(noms[g_sel].reshape(self.nb, 2), self.nblk, axis=0)
                ub[:, 1] = -self.amax
                cands.append(('brake_nominal', ub))
            ev = []
            for name, Uc in cands:
                Jc, gc, tc = self._eval_steps(Uc)
                ev.append((name, Jc, float(np.max(np.maximum(0.0, -gc))), Uc, gc, tc))
            ok = [e for e in ev if e[2] <= self.feas_tol]
            pick = min(ok, key=lambda e: e[1]) if ok else None
            if pick is None and ev:                     # still none feasible: keep the least violating of all
                e = min(ev, key=lambda e: e[2])
                if e[2] < float(np.max(np.maximum(0.0, -g))):
                    pick = e
            if pick is not None:
                status = pick[0] if pick[2] <= self.feas_tol else 'infeasible'
                J, g, traj, steps = pick[1], pick[4].copy(), pick[5].copy(), np.asarray(pick[3], float)
                u_out = steps
        tm['check_ms'] = (time.perf_counter() - t) * 1e3

        self.prev = u_sol.copy()
        self.plan_steps = steps
        self.prev_group = groups[g_sel]['name']
        show = self.rng.choice(self.M, size=min(40, self.M), replace=False)
        return dict(u=u_out, J=float(J), viol=float(np.max(np.maximum(0.0, -g))),
                    clear_min=float(np.min(g[:self.N]) + self.cfgv[4]), traj=traj, status=status,
                    start=groups[g_sel]['name'], group=groups[g_sel]['name'], iters=0, rollouts=self.n_rollouts,
                    ms=(time.perf_counter() - t0) * 1e3, timing=tm, ess=ess_g[g_sel], n_feasible=int(feas.sum()),
                    nominal_traj=self.sT[idx[g_sel][0]].copy(), sample_trajs=self.sT[show, :, :2].copy(),
                    nominal_u=noms[g_sel].reshape(self.nb, 2).copy(),
                    n_inclip=n_inclip, n_vclip=n_vclip, n_vviol=n_vviol, n_wviol=n_wviol)
