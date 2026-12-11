"""Lap-time loss decomposition for one set A layout (analysis only, planner code untouched).

  python lossdec.py normal 97      closed loop, final static variant (x08_wpsfg2vw4wacA), 1 lap -> lap time; then the
                                   cost-alignment test at the obstacle-OCP states (needs ocp_obs_L97.npy)
  python lossdec.py oracle 97      closed loop where every cycle the planner's output is REPLACED by the oracle's
                                   lowest-cost feasible sample (same state / cost / constraints / allowance as the planner)

Cost-alignment test: along the standing-start obstacle OCP (same vehicle model and constraints, speed bound = the
planner's profile), every 0.25 s the OCP state is given to the planner's cost (rollout_batch):
  OCP-fit = the planner input (4 blocks x [steer, accel]) whose 1 s rollout follows the OCP path best
  oracle  = lowest-J feasible sample of ~40 k (around OCP-fit, sweep of both sides / S-curves)
  fastest = feasible sample with the largest 1 s progress along the reference line
-> does J rank the time-optimal (OCP) motion best?  J terms are recomputed in numpy to attribute the difference.
"""
import os  # noqa: E402
_A = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # final/analysis
import ast
import math
import os
import pickle
import runpy
import sys
import tempfile
import time

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.join(_A, 'devplanner')
sys.path.insert(0, SO)
sys.path.insert(0, os.path.join(SO, 'analysis'))
MODE, L_ID = sys.argv[1], int(sys.argv[2])
VAR = os.environ.get('VARIANT', 'x08_wpsfg2vw4wacA')
rng = np.random.default_rng(7)


def build_cmd():
    import bench_set_A as B
    from compare_fallback import VARIANTS
    row = next(r for r in B.load() if int(r['layout']) == L_ID)
    obstacles = [(float(b[0]), float(b[1])) for b in ast.literal_eval(row['obstacles_config'])]
    cfg = yaml.safe_load(open(os.path.join(SO, 'config.yaml'), encoding='utf-8'))
    upd = dict(VARIANTS[VAR])
    cfg['mode'].update(upd.pop('_mode', {}))
    waypoint = upd.pop('_waypoint')
    extra = list(upd.pop('_args', []))
    cfg['sampling'].update(upd)
    if os.environ.get('ALPHA0_DEG'):                       # slip-cost normalisation (only used by the slip cost)
        for sec in cfg.values():
            if isinstance(sec, dict) and 'alpha0_deg' in sec:
                sec['alpha0_deg'] = float(os.environ['ALPHA0_DEG'])
    tmp = os.path.join(tempfile.gettempdir(), f'cfg_lossdec_{MODE}_L{L_ID}{os.environ.get("ALIGN_TAG", "")}.yaml')
    yaml.safe_dump(cfg, open(tmp, 'w', encoding='utf-8'))
    obs = ';'.join(f'{s},{d}' for s, d in obstacles)
    return [os.path.join(SO, 'run.py'), '--config', tmp, '--map', 'ifac_2026', '--waypoint', waypoint, '--obstacles', obs,
            '--seed', '0', '--no-plot', '--no-render', '--sim-time', '20', '--stop-after-lap', '0.05',
            '--tag', f'lossdec_{MODE}_L{L_ID}{os.environ.get("ALIGN_TAG", "")}'] + extra


os.chdir(SO)
import driver as DRV  # noqa: E402
import planner as PLm  # noqa: E402
rb0 = PLm.rollout_batch
CAP = dict(on=False, M=None, Us=None)


SLIP_HARD = os.environ.get('SLIP_HARD')                     # e.g. '10': tyre slip |alpha_f|, |alpha_r| <= 10 deg as a
SLIP_LIM = math.radians(float(SLIP_HARD)) if SLIP_HARD else None   # hard constraint (added to the clearance rows g[:N])
SLIP_VMIN = 0.8                                             # only where the model is fully dynamic (v >= 0.8 m/s)
ro0 = PLm.rollout


def slip_constrain(TR, G, p, N):
    """TR (M, N+1, 7) states [X, Y, psi, v, beta, r, delta], G (M, 2N): where a tyre slip angle exceeds the limit,
    g[k] := min(g[k], -(excess in rad)) -> the planner / oracle treat the sample as infeasible (violation = excess)."""
    if SLIP_LIM is None:
        return
    lf, lr = float(p[0]), float(p[1])
    x = TR[:, 1:, :]
    v = x[..., 3]
    vs = np.maximum(v, 0.3)
    af = x[..., 6] - x[..., 4] - lf * x[..., 5] / vs
    ar = -x[..., 4] + lr * x[..., 5] / vs
    ex = np.maximum(np.abs(af), np.abs(ar)) - SLIP_LIM
    ex = np.where(v >= SLIP_VMIN, ex, -1.0)
    np.minimum(G[:, :N], np.where(ex > 0, -ex, np.inf), out=G[:, :N])
    SLIPST['viol'] += int((ex > 0).any(axis=1).sum()); SLIPST['n'] += TR.shape[0]


SLIPST = dict(viol=0, n=0)


def ro(*a):                                                 # single rollouts (check of the averaged plan etc.)
    J = ro0(*a)
    slip_constrain(a[16][None], a[17][None], a[3], a[4])
    return J


def rb(x0, Us, *args):
    rb0(x0, Us, *args)
    slip_constrain(args[16], args[15], args[1], args[2])
    if CAP['on'] and CAP['M'] is not None and Us.shape[0] == CAP['M'] and CAP['Us'] is None:
        CAP['Us'] = np.array(Us)
PLm.rollout_batch = rb
if SLIP_LIM is not None:
    PLm.rollout = ro
SIG = np.array([0.20, 4.0])


def run_batch(pl, x0, u_prev, i0, U, full=False, ret_g=False):
    M = U.shape[0]
    sJ, sG, sT = np.zeros(M), np.zeros((M, 2 * pl.N)), np.zeros((M, pl.N + 1, 7))
    rb0(x0, np.ascontiguousarray(U), u_prev, pl.p, pl.N, pl.nsub, pl.h, pl.nblk, pl.refarr, i0, pl.edt,
        pl.eo[0], pl.eo[1], pl.eo[2], pl.body, pl.cfgv, sJ, sG, sT, pl.vprof, pl.opt_full if full else pl.opt_batch,
        pl.opp)
    slip_constrain(sT, sG, pl.p, pl.N)
    feas = np.maximum(0.0, -sG).max(axis=1) <= pl.feas_tol
    return (sJ, feas, sT, sG) if ret_g else (sJ, feas, sT)


SQP = bool(os.environ.get('SQP_REFINE'))
SQPST = dict(n=0, improved=0, nit=0, ms=0.0, dJ=0.0)


def sqp_refine(pl, x0, u_prev, i0, U0, maxiter=int(os.environ.get('SQP_MAXIT', 60))):
    """SLSQP on the 4 x [steer, accel] block inputs from the oracle's best sample: planner cost J, planner constraints
    (clearance, speed bound, + slip hard limit if on) as g >= 0, forward-difference gradients from one batch of 9 rollouts
    (no early stop, allowance as set by the caller). Returns (J, U, traj, feasible, nit)."""
    from scipy.optimize import minimize
    nb, nv = pl.nb, 2 * pl.nb
    eps = np.tile([1e-4, 1e-3], nb)
    lb, ub = np.asarray(pl.lb, float), np.asarray(pl.ub, float)
    cache = {}

    def batch(u):
        k = u.tobytes()
        if k in cache:
            return cache[k]
        Us = np.repeat(u[None], nv + 1, axis=0)
        Us[1:] += np.diag(eps)
        J, G, T = np.zeros(nv + 1), np.zeros((nv + 1, 2 * pl.N)), np.zeros((nv + 1, pl.N + 1, 7))
        rb0(x0, np.ascontiguousarray(Us.reshape(nv + 1, nb, 2)), u_prev, pl.p, pl.N, pl.nsub, pl.h, pl.nblk, pl.refarr,
            i0, pl.edt, pl.eo[0], pl.eo[1], pl.eo[2], pl.body, pl.cfgv, J, G, T, pl.vprof, pl.opt_full, pl.opp)
        slip_constrain(T, G, pl.p, pl.N)
        out = (J[0], G[0].copy(), T[0].copy(), (J[1:] - J[0]) / eps, ((G[1:] - G[0]) / eps[:, None]).T)
        cache[k] = out
        return out
    t0 = time.perf_counter()
    u0 = np.clip(np.asarray(U0, float).ravel(), lb, ub)
    try:
        res = minimize(lambda u: batch(u)[0], u0, jac=lambda u: batch(u)[3], method='SLSQP', bounds=list(zip(lb, ub)),
                       constraints=[{'type': 'ineq', 'fun': lambda u: batch(u)[1], 'jac': lambda u: batch(u)[4]}],
                       options={'maxiter': maxiter, 'ftol': 1e-5})
        u = np.clip(res.x, lb, ub); nit = int(res.nit)
    except Exception:
        u, nit = u0, 0
    J, G, T = batch(u)[:3]
    SQPST['ms'] += (time.perf_counter() - t0) * 1e3
    feas = float(np.maximum(0.0, -G).max()) <= pl.feas_tol
    return float(J), u.reshape(nb, 2), T, feas, nit


def around(pl, c, n, s):
    nb = pl.nb
    lb, ub = pl.lb.reshape(nb, 2), pl.ub.reshape(nb, 2)
    e = rng.standard_normal((n, nb, 2)) * s
    e[0] = 0.0
    return np.clip(c[None] + e, lb, ub)


def sweep(pl, each=40):
    nb, dmax, amax = pl.nb, float(pl.dmax), float(pl.amax)
    out = []
    for d1 in np.linspace(-dmax, dmax, 9):
        for d2 in np.linspace(-dmax, dmax, 9):
            for acc in (-amax, -2.0, 2.0, amax):
                c = np.empty((nb, 2))
                c[: nb // 2, 0], c[nb // 2:, 0], c[:, 1] = d1, d2, acc
                out.append(around(pl, c, each, 0.5 * SIG))
    return np.concatenate(out)


# ------------------------------------------------------------------------------------------------ oracle closed loop
ORC = dict(prev=None, n=0, nofeas=0, ms=0.0)
PLS = dict(ms=[], plan_ms=[], nit=[])
step0 = DRV.Driver.step
INST = {}


WPCAP = {}
import wpsimple as _WPS  # noqa: E402
_sc0 = _WPS._side_check


def _sc(pl, x0, mode):
    r = _sc0(pl, x0, mode)
    WPCAP['path'] = None if r is None else tuple(np.array(q, float).copy() for q in r[:3])
    WPCAP['side'] = str(mode.get('side', mode.get('info', ''))) if isinstance(mode, dict) else None
    return r
_WPS._side_check = _sc
_ws0 = _WPS._warm_setup


def _ws(pl, x0, *a, **k):
    r = _ws0(pl, x0, *a, **k)
    WPCAP['warm'] = None if getattr(pl, 'warm_U', None) is None else np.array(pl.warm_U, float).copy()
    return r
_WPS._warm_setup = _ws


def step(self, t, x_pl, scan, u_prev, opp_pose=None):
    INST['drv'] = self
    WPCAP.clear()
    pl = self.planner
    CAP.update(on=True, M=pl.M, Us=None)
    out, info = step0(self, t, x_pl, scan, u_prev, opp_pose)
    CAP['on'] = False
    if MODE == 'plsqp':                                    # planner + SQP refinement of its own output
        u0 = np.asarray(out.get('u'))
        if u0.shape != (pl.nb, 2):
            return out, info
        x0, up, i0 = np.array(pl.x0), np.array(pl.u_prev), int(pl.i0)
        t0 = time.perf_counter()

        def go3():
            J0, f0, _ = run_batch(pl, x0, up, i0, u0[None], full=True)
            return (float(J0[0]), bool(f0[0])), sqp_refine(pl, x0, up, i0, u0)
        ((J0, f0), (Jq, Uq, Tq, fq, nit)), _ = pl.with_allowance(x0, go3)
        PLS['ms'].append((time.perf_counter() - t0) * 1e3); PLS['plan_ms'].append(float(out.get('ms', np.nan)) if 'ms' in out else np.nan)
        SQPST['n'] += 1; SQPST['nit'] += nit; PLS['nit'].append(nit)
        if fq and (Jq < J0 - 1e-9 or not f0):
            SQPST['improved'] += 1; SQPST['dJ'] += (J0 - Jq) if f0 else 0.0
            out = dict(out, u=Uq, J=Jq, traj=Tq, status=out.get('status', 'mppi'))
        return out, info
    if MODE not in ('oracle', 'shadow') or CAP['Us'] is None:
        return out, info
    if MODE == 'shadow' and not (SH_T0 <= t <= SH_T1):
        return out, info
    t0 = time.perf_counter()
    x0, up, i0 = np.array(pl.x0), np.array(pl.u_prev), int(pl.i0)
    nb = pl.nb
    own = CAP['Us'].reshape(-1, nb, 2)
    sets = [own, around(pl, own[0], 10000, SIG), around(pl, own[0], 10000, 2 * SIG), sweep(pl, 30)]
    if ORC['prev'] is not None:
        sets.append(around(pl, ORC['prev'], 10000, 0.5 * SIG))
    best = None

    def go():
        nonlocal best
        for U in sets:
            sJ, feas, sT = run_batch(pl, x0, up, i0, U)
            if feas.any():
                k = int(np.argmin(np.where(feas, sJ, np.inf)))
                if best is None or sJ[k] < best[0]:
                    best = (float(sJ[k]), U[k].copy(), sT[k].copy())
        return None, 0.0
    pl.with_allowance(x0, go)
    if SQP and best is not None:
        def go2():
            return sqp_refine(pl, x0, up, i0, best[1])
        (Jq, Uq, Tq, fq, nit), _ = pl.with_allowance(x0, go2)
        SQPST['n'] += 1; SQPST['nit'] += nit
        if fq and Jq < best[0] - 1e-9:
            SQPST['improved'] += 1; SQPST['dJ'] += best[0] - Jq
            best = (Jq, Uq.copy(), Tq.copy())
    ORC['n'] += 1
    ORC['ms'] += (time.perf_counter() - t0) * 1e3
    if best is None:
        ORC['nofeas'] += 1                     # keep the planner's own fallback output
        ORC['prev'] = None
        return out, info
    if MODE == 'shadow':                       # keep the planner's output; record both plans at the planner's state
        tp = out.get('traj')
        drv = self
        obs = np.argwhere(drv.observed)
        side_terms = None
        if os.environ.get('SH_TERMS'):
            side_terms = side_term_split(pl, np.array(pl.x0), np.array(pl.u_prev), np.array(CAP['Us']).reshape(pl.M, -1),
                                         np.array(pl.sJ), np.array(pl.sG), np.array(pl.sT))
        SHADOW.append(dict(side_terms=side_terms, wp=WPCAP.get('path'), wp_side=WPCAP.get('side'), info={k: v for k, v in info.items()
                           if isinstance(v, (str, int, float, bool, tuple))} if isinstance(info, dict) else str(info),
                           out_keys={k: v for k, v in out.items() if isinstance(v, (str, int, float, bool))},
                           obs_ij=obs, field_meta=(drv.ox, drv.oy, drv.res, drv.occ_static.shape),
                           pl_samples=None if not os.environ.get('SH_SAMPLES') else dict(
                               Us=np.array(CAP['Us']).reshape(pl.M, -1), sJ=np.array(pl.sJ),
                               vmax=np.maximum(0.0, -np.array(pl.sG)).max(axis=1), vsum=np.maximum(0.0, -np.array(pl.sG)).sum(axis=1),
                               xy=np.array(pl.sT)[:, :, :2].astype(np.float32), feas_tol=pl.feas_tol, c_hit=pl.c_hit,
                               c_viol=pl.c_viol, lam=pl.lam, warm_m=int(round(float(getattr(pl, 'warm_frac', 0.0)) * pl.M))
                               if WPCAP.get('warm') is not None else 0, warm_U=WPCAP.get('warm')),
                           t=float(t), x0=x0.copy(), J_pl=float(out.get('J', np.nan)), status=out.get('status'),
                           tr_pl=None if tp is None else np.array(tp)[:, :4].copy(), J_or=best[0],
                           tr_or=best[2][:, :4].copy(), U_or=best[1].copy(), U_pl=np.array(out.get('u')),
                           mode=getattr(self, 'last_mode', None)))
        ORC['prev'] = best[1]
        return out, info
    out = dict(out, u=best[1], J=best[0], traj=best[2], status='oracle')
    ORC['prev'] = best[1]
    return out, info
DRV.Driver.step = step
SHADOW = []
SH_T0, SH_T1 = float(os.environ.get('SH_T0', 0)), float(os.environ.get('SH_T1', 99))


# ------------------------------------------------------------------------------------------------ cost terms (numpy)
def cost_terms(pl, x0, u_prev, U, tr):
    """re-computation of rollout()'s J from the 1 s trajectory, split into its terms."""
    ref = pl.ref
    N, nblk = pl.N, pl.nblk
    dmax = float(pl.cfgv[3])
    wv = float(pl.opt_batch[15]) if pl.opt_batch.shape[0] > 15 else 1.0
    s_prev, _ = ref.to_frenet(float(x0[0]), float(x0[1]))
    Lr = ref.length
    J_ey = J_v = J_chi = J_slip = J_du = 0.0
    pd, pa = u_prev
    s_unw, sh = 0.0, s_prev
    lf, lr = float(pl.p[0]), float(pl.p[1])
    alpha0 = float(pl.cfgv[5])
    for k in range(N):
        dreq, areq = U[k // nblk]
        J_du += ((dreq - pd) / dmax) ** 2 + ((areq - pa) / 6.0) ** 2
        pd, pa = dreq, areq
        x = tr[k + 1]
        s_new, ey = ref.to_frenet(float(x[0]), float(x[1]), s_hint=sh)
        sh = s_new
        ds = (s_new - s_prev + Lr / 2) % Lr - Lr / 2
        s_unw += ds
        s_prev = s_new
        i = int(round(s_new / ref.grid_ds)) % len(ref.gs)
        echi = (x[2] + x[4] - ref.gyaw[i] + math.pi) % (2 * math.pi) - math.pi
        v_ref = pl.vprof[i]
        J_ey += (ey / 0.5) ** 2
        J_v += ((x[3] - v_ref) / 2.0) ** 2
        J_chi += (echi / (math.pi / 6)) ** 2
        v = x[3]
        w = min(max((v - 0.3) / 0.5, 0.0), 1.0)
        w = w * w * (3 - 2 * w)
        if w > 0:
            vs = max(v, 0.3)
            for al in (x[6] - x[4] - lf * x[5] / vs, -x[4] + lr * x[5] / vs):
                qn = abs(al) / alpha0
                J_slip += w * (0.2 * qn ** 2 + 0.05 * qn ** 4 + 4.0 * max(qn - 2.0, 0.0) ** 4)
    vend = tr[-1, 3]
    T = float(pl.cfgv[2])
    terms = dict(ey=0.2 / N * J_ey, v=wv * J_v / N, v_end=wv * ((vend - v_ref) / 2.0) ** 2, du=0.1 / N * J_du,
                 progress=-4.0 * s_unw / (float(pl.cfgv[0]) * T), chi=0.5 / N * J_chi + 0.5 * (echi / (math.pi / 6)) ** 2,
                 slip=J_slip / (2.0 * N))
    return terms, s_unw


_B2 = {}


def side_term_split(pl, x0, u_prev, Us, sJ, sG, sT, topk=10):
    """samples split by the side of box SH_BOX (index in the layout) they pass; per side: count, feasible count and the
    cost terms (cost_terms) of the best feasible sample and the mean over the topk feasible ones."""
    if not _B2:
        import bench_set_A as B
        from reference_line import ReferenceLine
        row = next(r for r in B.load() if int(r['layout']) == L_ID)
        b = ast.literal_eval(row['obstacles_config'])[int(os.environ.get('SH_BOX', 1))]
        oref = ReferenceLine(os.path.join(os.path.join(_A, 'map', 'ifac_2026'), 'waypoint_raceline.csv'))
        yaw = oref.gyaw[int(round(b[0] / oref.grid_ds)) % len(oref.gs)]
        _B2.update(c=np.array(oref.to_cartesian(b[0], b[1]), float), tv=np.array([math.cos(yaw), math.sin(yaw)]),
                   nv=np.array([-math.sin(yaw), math.cos(yaw)]))
    rel = sT[:, :, :2] - _B2['c']
    al, la = rel @ _B2['tv'], rel @ _B2['nv']
    near = np.abs(al) < 0.5
    with np.errstate(invalid='ignore'):
        lat = np.where(near.any(1), np.nanmean(np.where(near, la, np.nan), 1), la[:, -1])
    side = np.where(lat > 0, 'L', 'R')
    feas = np.maximum(0.0, -sG).max(axis=1) <= pl.feas_tol
    nb = pl.nb
    res = {}
    for sd in 'LR':
        idx = np.flatnonzero(feas & (side == sd))
        r = dict(n=int((side == sd).sum()), n_feas=int(idx.size))
        if idx.size:
            idx = idx[np.argsort(sJ[idx])][:topk]
            T = [cost_terms(pl, x0, u_prev, Us[k].reshape(nb, 2), sT[k]) for k in idx]
            r.update(J=float(sJ[idx[0]]), terms=T[0][0], prog=T[0][1], vend=float(sT[idx[0], -1, 3]),
                     J_top=float(sJ[idx].mean()), terms_top={k: float(np.mean([t[0][k] for t in T])) for k in T[0][0]},
                     U=Us[idx[0]].reshape(nb, 2).copy(), xy=sT[idx[0], :, :2].copy(), vmin=float(sT[idx[0], :, 3].min()))
        res[sd] = r
    return res


def ocp_time_axis(o):
    X, s = o['X'], o['s']
    import make_raceline as MR  # noqa: F401
    return X


def alignment(pl):
    sys.path.insert(0, os.path.join(_A, '..', '..', 'raceline'))
    import make_raceline as MR
    o = np.load(os.path.join(HERE, f'ocp_obs_L{L_ID}.npy'), allow_pickle=True).item()
    X, Uo, s = o['X'], o['U'], o['s']
    Wl = np.loadtxt(os.path.join(os.path.join(_A, 'map', 'ifac_2026'), 'waypoint.csv'), delimiter=';', comments='#')
    fr = MR.Frame(Wl[:-1, 1:3] if np.hypot(*(Wl[0, 1:3] - Wl[-1, 1:3])) < 1e-6 else Wl[:, 1:3])
    kap = np.asarray(fr.kappa(s))
    sdot = X[2] * np.cos(X[1] + X[3]) / (1 - X[0] * kap)
    dt = np.diff(s) / (0.5 * (sdot[:-1] + sdot[1:]))
    tn = np.r_[0.0, np.cumsum(dt)] + o['extra']         # time at each node (0 -> 1 m/s offset included)
    xs, ys = o['x'], o['y']
    psi = o['th'] + X[1]
    acc = np.r_[Uo[1], Uo[1, -1]]
    N, nb, nblk, h = pl.N, pl.nb, pl.nblk, pl.dt
    tg = np.arange(N + 1) * h
    from scipy.spatial import cKDTree
    TRUE_FIELD = None
    if os.environ.get('ALIGN_TRUE_OCC'):
        import run as RUNM
        from reference_line import ReferenceLine
        from scipy.ndimage import distance_transform_edt
        import bench_set_A as B
        row = next(r for r in B.load() if int(r['layout']) == L_ID)
        obst = [tuple(map(float, b)) for b in ast.literal_eval(row['obstacles_config'])]
        oref = ReferenceLine(os.path.join(os.path.join(_A, 'map', 'ifac_2026'), 'waypoint_raceline.csv'))
        img_obs, _, meta = RUNM.make_obstacle_map(oref, obst, os.path.join(tempfile.mkdtemp(), 'obs'))
        occ_true = np.flipud(img_obs <= 128)
        drv = INST['drv']
        TRUE_FIELD = np.ascontiguousarray(distance_transform_edt(~occ_true) * drv.res, dtype=float)
        print('alignment: distance field from the true box occupancy', flush=True)
    rows = []
    DT = float(os.environ.get('ALIGN_DT', 0.25)); T0 = float(os.environ.get('ALIGN_T0', 0.5))
    tlist = np.arange(T0, tn[-1] - 1.0 + 1e-9, DT)
    print(f'alignment: {len(tlist)} OCP states, dt {DT} s', flush=True)
    for tk in tlist:
        st = np.array([np.interp(tk, tn, q) for q in (xs, ys, psi, X[2], X[3], X[4], X[5])])
        pth = np.array([[np.interp(tk + t, tn, xs), np.interp(tk + t, tn, ys)] for t in tg])
        x0 = st.copy()
        u_prev = np.array([st[6], float(np.interp(tk, tn, acc))])
        s_e, _ = pl.ref.to_frenet(float(x0[0]), float(x0[1]))
        i0 = int(round(s_e / pl.ref.grid_ds)) % len(pl.ref.gs)
        drv = INST['drv']                    # distance field at this state: walls + every box cell observed in the lap
        if TRUE_FIELD is not None:           # ALIGN_TRUE_OCC: all boxes in full (run stopped before seeing them all)
            pl.set_distance_field(TRUE_FIELD, drv.ox, drv.oy, drv.res)
        elif drv.global_field:
            pl.set_distance_field(drv.field, drv.ox, drv.oy, drv.res)
        else:
            pl.build_local_edt(float(x0[0]), float(x0[1]), drv.occ_static | drv.observed, drv.res, drv.ox, drv.oy)
        def ev():
            # OCP-fit input: block averages of the OCP steering angle / acceleration, refined by sampling for path fit
            c = np.array([[np.mean(np.interp(tk + (b * nblk + np.arange(nblk)) * h, tn, X[5])),
                           np.mean(np.interp(tk + (b * nblk + np.arange(nblk)) * h, tn, acc))] for b in range(nb)])
            fit = c
            for sc in (0.5, 0.15, 0.05):
                U = around(pl, fit, 6000, sc * np.array([0.1, 1.5]))
                sJ, feas, sT = run_batch(pl, x0, u_prev, i0, U, full=True)
                err = np.hypot(sT[:, :, 0] - pth[None, :, 0], sT[:, :, 1] - pth[None, :, 1]).mean(axis=1)
                k = int(np.argmin(err))
                fit = U[k]
            sJ, feas, sT, sG = run_batch(pl, x0, u_prev, i0, fit[None], full=True, ret_g=True)
            fit_J, fit_feas, fit_tr = float(sJ[0]), bool(feas[0]), sT[0]
            fit_wall, fit_vb = float(-sG[0, :N].min()), float(-sG[0, N:].min())   # >0 = violation (m / m/s)
            fit_err = np.hypot(*(fit_tr[:, :2] - pth).T)
            # oracle + fastest feasible
            U = np.concatenate([fit[None], around(pl, fit, 12000, SIG), around(pl, fit, 12000, 0.4 * SIG),
                                around(pl, fit, 12000, np.array([0.02, 0.6])), sweep(pl, 40)])
            sJ, feas, sT = run_batch(pl, x0, u_prev, i0, U)
            if not feas.any():
                return dict(t=tk, ok=False, s=s_e, v=float(x0[3]), fit_J=fit_J, fit_wall=fit_wall, fit_vb=fit_vb,
                            fit_err_mean=float(fit_err.mean()))
            k_or = int(np.argmin(np.where(feas, sJ, np.inf)))
            # feasible OCP: the feasible sample whose 1 s trajectory is closest (same times) to the OCP's
            fe = np.flatnonzero(feas)
            perr = np.hypot(sT[fe, :, 0] - pth[None, :, 0], sT[fe, :, 1] - pth[None, :, 1]).mean(axis=1)
            k_ff = int(fe[int(np.argmin(perr))])
            ff_err = float(perr.min())
            # progress of every feasible sample: end point -> nearest reference grid point (vectorised), relative to start
            # 'fastest' = largest 1 s progress among feasible samples that also respect the OCP's slip limit (|beta| <= 10 deg)
            slip_ok = np.abs(sT[:, :, 4]).max(axis=1) <= math.radians(10.0)
            sf = np.flatnonzero(feas & slip_ok)
            if sf.size == 0:
                sf = np.flatnonzero(feas)
            g0 = int(round(s_e / pl.ref.grid_ds))
            win = (g0 + np.arange(-int(1.0 / pl.ref.grid_ds), int(16.0 / pl.ref.grid_ds))) % len(pl.ref.gs)
            kd = cKDTree(np.column_stack([pl.ref.gx[win], pl.ref.gy[win]]))   # only the track ahead: no jumps across walls
            _, gi = kd.query(sT[sf, -1, :2])
            p_end = (pl.ref.gs[win[gi]] - s_e + 1.0) % pl.ref.length - 1.0
            k_fast = int(sf[int(np.argmax(p_end))])
            from scipy.stats import spearmanr
            rho = float(spearmanr(sJ[sf], -p_end).correlation) if sf.size > 10 else np.nan
            T_fit, pr_fit = cost_terms(pl, x0, u_prev, fit, fit_tr)
            T_or, pr_or = cost_terms(pl, x0, u_prev, U[k_or], sT[k_or])
            T_fa, pr_fa = cost_terms(pl, x0, u_prev, U[k_fast], sT[k_fast])
            T_ff, pr_ff = cost_terms(pl, x0, u_prev, U[k_ff], sT[k_ff])
            sq = None
            if SQP:
                Jq, Uq, Tq, fq, nit = sqp_refine(pl, x0, u_prev, i0, U[k_or])
                if fq and Jq < sJ[k_or]:
                    T_q, pr_q = cost_terms(pl, x0, u_prev, Uq, Tq)
                    eq = float(np.hypot(Tq[:, 0] - pth[:, 0], Tq[:, 1] - pth[:, 1]).mean())
                    sq = dict(J=Jq, prog=pr_q, err=eq, nit=nit, terms=T_q, tr=Tq[:, :4].copy())
                else:
                    sq = dict(J=float(sJ[k_or]), prog=None, err=None, nit=nit, failed=True)
            err_or = float(np.hypot(sT[k_or, :, 0] - pth[:, 0], sT[k_or, :, 1] - pth[:, 1]).mean())
            r = dict(t=tk, ok=True, sqp=sq, err_or=err_or, J_ff=float(sJ[k_ff]), ff_err=ff_err, prog_ff=pr_ff, terms_ff=T_ff,
                     vend_ff=float(sT[k_ff, -1, 3]), tr_ff=sT[k_ff, :, :4].copy(), rank_ff=int((sJ[fe] < sJ[k_ff]).sum()), s=s_e, v=float(x0[3]), fit_J=fit_J, fit_feas=fit_feas, fit_wall=fit_wall,
                             fit_vb=fit_vb, rank_fit=int((sJ[np.flatnonzero(feas)] < fit_J).sum()),
                             fit_err_mean=float(fit_err.mean()), fit_err_max=float(fit_err.max()),
                             J_or=float(sJ[k_or]), J_fast=float(sJ[k_fast]), n_feas=int(sf.size), rho=rho,
                             prog_fit=pr_fit, prog_or=pr_or, prog_fast=pr_fa,
                             vend_fit=float(fit_tr[-1, 3]), vend_or=float(sT[k_or, -1, 3]), vend_fast=float(sT[k_fast, -1, 3]),
                             terms_fit=T_fit, terms_or=T_or, terms_fast=T_fa, Jsum_fit=sum(T_fit.values()),
                             tr_fit=fit_tr[:, :4].copy(), tr_or=sT[k_or, :, :4].copy(), tr_fast=sT[k_fast, :, :4].copy(),
                             path_ocp=pth)
            print(f"t {tk:5.2f} s {s_e:5.1f} v {x0[3]:4.1f} | fit J {fit_J:+.3f} ({'F' if fit_feas else 'inf'}, path err "
                  f"{fit_err.mean()*100:.1f}/{fit_err.max()*100:.1f} cm, viol wall {fit_wall*100:+.1f} cm v {fit_vb:+.2f}) prog {pr_fit:.2f} | feasOCP J {r['J_ff']:+.3f} err {ff_err*100:.1f} cm prog {pr_ff:.2f} | oracle J {r['J_or']:+.3f} prog "
                  f"{pr_or:.2f} | fastest J {r['J_fast']:+.3f} prog {pr_fa:.2f} | rho {rho:+.2f}" + (f" | SQP J {sq['J']:+.3f} prog {sq['prog']:.2f} err {sq['err']*100:.0f} cm (checker err {err_or*100:.0f} cm)" if sq and sq.get('prog') is not None else (' | SQP no gain' if sq else '')), flush=True)
            return r
        r, v0 = pl.with_allowance(x0, ev)
        r['v0'] = v0
        if not r['ok']:
            print(f"t {tk:5.2f} s {s_e:5.1f} v {x0[3]:4.1f} | NO feasible sample (allowance {v0*100:.1f} cm) | fit J "
                  f"{r['fit_J']:+.3f} viol wall {r['fit_wall']*100:+.1f} cm v {r['fit_vb']:+.2f} path err "
                  f"{r['fit_err_mean']*100:.1f} cm", flush=True)
        rows.append(r)
    return rows


if os.environ.get('WPLOG'):
    import wpsimple as WPS
    WPS.LOG = []
cmd = build_cmd()
sys.argv = cmd
t0 = time.time()
lap = None
import io  # noqa: E402
import contextlib  # noqa: E402
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    try:
        runpy.run_path(cmd[0], run_name='__main__')
    except SystemExit:
        pass
txt = buf.getvalue()
for line in txt.splitlines():
    if 'first lap' in line or 'gym collision' in line or 'min clearance' in line or line.startswith('plans '):
        print(line, flush=True)
if SLIP_LIM is not None:
    print(f'slip hard limit {SLIP_HARD} deg: {SLIPST["viol"]} of {SLIPST["n"]} rollouts violated it', flush=True)
if PLS['ms']:
    a = np.array(PLS['ms'])
    print(f"planner+SQP: SQP step mean {a.mean():.1f} ms, p50 {np.median(a):.1f}, p95 {np.percentile(a, 95):.1f}, max {a.max():.1f} ms "
          f"over {a.size} cycles", flush=True)
    ni = np.array(PLS['nit']); pm = np.array(PLS['plan_ms'], float)
    print(f"planner+SQP: maxiter {os.environ.get('SQP_MAXIT', 60)}, nit mean {ni.mean():.1f} p95 {np.percentile(ni, 95):.0f} max {ni.max()}, "
          f"ms per iteration {a.sum() / max(ni.sum(), 1):.1f}, planner own ms median {np.nanmedian(pm):.1f}, "
          f"SQP improved {SQPST['improved']} of {SQPST['n']}", flush=True)
    res_pls = a
if SQP:
    print(f"SQP refine: {SQPST['n']} calls, improved {SQPST['improved']}, mean nit {SQPST['nit'] / max(SQPST['n'], 1):.1f}, "
          f"mean dJ {SQPST['dJ'] / max(SQPST['improved'], 1):.3f}, {SQPST['ms'] / max(SQPST['n'], 1):.0f} ms/call", flush=True)
print(f'{MODE}: wall {time.time() - t0:.0f} s; oracle cycles {ORC["n"]} (no feasible {ORC["nofeas"]}), '
      f'{ORC["ms"] / max(ORC["n"], 1):.0f} ms/cycle', flush=True)
res = dict(mode=MODE, layout=L_ID, out=txt, shadow=SHADOW)
if os.environ.get('WPLOG'):
    res['wplog'] = list(WPS.LOG)
if MODE == 'normal' and not os.environ.get('NO_ALIGN') and os.path.exists(os.path.join(HERE, f'ocp_obs_L{L_ID}.npy')):
    pl = INST['drv'].planner
    pl.opt_batch[16] = 0.0
    if pl.opt_batch.shape[0] > 17:
        pl.opt_batch[17] = 0.0
    res['align'] = alignment(pl)
pickle.dump(res, open(os.path.join(HERE, f'lossdec_{MODE}_L{L_ID}{os.environ.get("ALIGN_TAG", "")}.pkl'), 'wb'))
print('saved', flush=True)
