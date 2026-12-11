"""Busan minimum-time OCP from a standing start (analysis only; team repo make_raceline.py imported, not modified).

Same vehicle model / limits / clearance as make_raceline.py (vehicle.yaml), frame = maps/busan/waypoint_ocp.csv (s = 0 =
ego start of run.py, ego_s0 0). Flying lap (periodic) is solved first as a check (README: 6.706 s), then the
standing-start lap: x(0) = [n 0, mu 0, v V0, beta 0, r 0, delta 0], end state free at s = L (one full lap of the line).
The model is singular at v = 0 (vehicle.yaml v_min 1.0), so the OCP starts at V0 and 0 -> V0 at a_max is added
analytically: t_extra = V0 / a - (distance V0^2 / (2 a) covered at the OCP's initial speeds).
"""
import os  # noqa: E402
_A = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # final/analysis
import math
import os
import sys
import time

import casadi as ca
import numpy as np
from scipy import ndimage

RL = os.path.join(_A, '..', '..', 'raceline')
sys.path.insert(0, RL)
import make_raceline as MR  # noqa: E402

ROOT = os.path.dirname(RL)
MD = os.path.join(ROOT, 'maps', 'busan')
DS = float(sys.argv[1]) if len(sys.argv) > 1 else 0.1
V0S = [float(v) for v in (sys.argv[2] if len(sys.argv) > 2 else '1.0').split(',')]

p = MR.load_vehicle(os.path.join(RL, 'vehicle.yaml'))
img, meta = MR.load_map(os.path.join(MD, 'map.yaml'))
res, ox, oy = float(meta['resolution']), float(meta['origin'][0]), float(meta['origin'][1])
occ = np.flipud(img <= MR.OCC_PIXEL)
W_ = np.loadtxt(os.path.join(MD, 'waypoint_ocp.csv'), delimiter=';', comments='#')
fr = MR.Frame(W_[:-1, 1:3] if np.hypot(*(W_[0, 1:3] - W_[-1, 1:3])) < 1e-6 else W_[:, 1:3])
edt_full = ndimage.distance_transform_edt(~occ) * res
pad, (H, W) = 1.5, occ.shape
i0 = max(int((fr.sx(fr.gs).min() - pad - ox) / res), 0)
i1 = min(int((fr.sx(fr.gs).max() + pad - ox) / res) + 1, W)
j0 = max(int((fr.sy(fr.gs).min() - pad - oy) / res), 0)
j1 = min(int((fr.sy(fr.gs).max() + pad - oy) / res) + 1, H)
field = (np.ascontiguousarray(edt_full[j0:j1, i0:i1]), res, ox + i0 * res, oy + j0 * res)
print(f'frame = waypoint_ocp.csv, {fr.length:.2f} m; ds {DS}', flush=True)

ocp = MR.LapOCP(fr, field, p, DS)
v_csv = np.interp(ocp.s, W_[:, 0], W_[:, 5])
t0 = time.perf_counter()
fly = ocp.solve(ocp.initial(np.zeros(ocp.N), v_csv))
print(f'flying lap {fly["T"]:.3f} s  {fly["status"]}  clearance {fly["clear_min"]:.3f}  slip {fly["slip_max_deg"]:.1f}  '
      f'({time.perf_counter() - t0:.0f} s)', flush=True)


def solve_standing(o, init, v0, max_iter=3000):
    """= LapOCP.solve with N + 1 nodes, fixed start state, free end (no periodicity)."""
    N, ds = o.N, o.ds
    opti = ca.Opti()
    X, U = opti.variable(6, N + 1), opti.variable(2, N)
    sN = np.arange(N + 1) * ds
    k0, km, k1 = (np.asarray(o.fr.kappa(o.s + off), float) for off in (0.0, ds / 2, ds))
    T = 0
    for k in range(N):
        xn, dt = o.rk4(X[:, k], U[:, k], k0[k], km[k], k1[k], ds)
        opti.subject_to(X[:, k + 1] == xn)
        T = T + dt
    opti.subject_to(X[:, 0] == ca.DM([0.0, 0.0, v0, 0.0, 0.0, 0.0]))
    n, mu, v, beta, r, delta = X[0, :], X[1, :], X[2, :], X[3, :], X[4, :], X[5, :]
    opti.subject_to(opti.bounded(-p['s_max'], delta, p['s_max']))
    opti.subject_to(opti.bounded(-p['sv_max'], U[0, :], p['sv_max']))
    opti.subject_to(opti.bounded(-p['a_max'], U[1, :], p['a_max']))
    opti.subject_to(U[1, :] * v[:N] <= p['a_motor'] * p['v_switch'])
    opti.subject_to(opti.bounded(min(p['v_min'], v0), v, p['v_max']))
    opti.subject_to(opti.bounded(-1.0, mu, 1.0))
    row = lambda a_: ca.DM(np.asarray(a_, float).reshape(1, -1))  # noqa: E731
    kN = np.asarray(o.fr.kappa(sN), float)
    opti.subject_to(n * row(kN) <= MR.NK_MAX)
    sl = math.radians(p['slip_max_deg'])
    opti.subject_to(opti.bounded(-sl, delta - beta - p['lf'] * r / v, sl))
    opti.subject_to(opti.bounded(-sl, -beta + p['lr'] * r / v, sl))
    th = np.asarray(o.fr.yaw(sN), float)
    px, py = np.asarray(o.fr.sx(np.mod(sN, o.fr.length))), np.asarray(o.fr.sy(np.mod(sN, o.fr.length)))
    cx = row(px) - row(np.sin(th)) * n
    cy = row(py) + row(np.cos(th)) * n
    psi = row(th) + mu
    for bx, by in o.body:
        qx = cx + bx * ca.cos(psi) - by * ca.sin(psi)
        qy = cy + bx * ca.sin(psi) + by * ca.cos(psi)
        opti.subject_to(o.edt_fun(ca.vertcat(qx, qy)) >= p['clearance'] + 0.5 * o.res + o.margin)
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
    Xs = np.array(sol.value(X))
    return dict(status=st.get('return_status'), iters=st.get('iter_count'), wall=time.perf_counter() - t0, X=Xs,
                U=np.array(sol.value(U)), T=float(sol.value(T)))


for V0 in V0S:
    Xi = np.hstack([fly['X'], fly['X'][:, :1]])
    sN = np.arange(ocp.N + 1) * ocp.ds
    ramp = np.sqrt(V0 ** 2 + 2 * p['a_max'] * sN)
    Xi[2] = np.minimum(Xi[2], ramp)
    Xi[:, 0] = [0, 0, V0, 0, 0, 0]
    st = solve_standing(ocp, dict(X=Xi, U=fly['U']), V0)
    X = st['X']
    # 0 -> V0 at a_max: time V0/a over distance V0^2/(2a); the OCP covers that first distance at its own speeds
    a = p['a_max']
    d0 = V0 ** 2 / (2 * a)
    vs = np.interp(np.linspace(0, d0, 50), sN, X[2])
    t_ocp_d0 = float(np.trapz(1.0 / vs, np.linspace(0, d0, 50)))
    extra = V0 / a - t_ocp_d0
    # verify clearance on the solution (fine grid, as make_raceline.verify) with the end column dropped
    chk = ocp.verify(dict(X=X[:, :-1], U=st['U']))
    print(f'standing start (OCP from v0 {V0} m/s): {st["T"]:.3f} s  {st["status"]}  {st["iters"]} it  {st["wall"]:.0f} s; '
          f'+ 0->{V0} m/s correction {extra:+.3f} s => {st["T"] + extra:.3f} s;  v end {X[2, -1]:.2f}, '
          f'v max {X[2].max():.2f}, clearance {chk["clear_min"]:.3f}, slip {chk["slip_max_deg"]:.1f}', flush=True)
    np.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), f'ocp_standing_v{V0}_ds{DS}.npy'),
            dict(X=X, U=st['U'], T=st['T'], extra=extra, s=sN, fly_T=fly['T']), allow_pickle=True)
