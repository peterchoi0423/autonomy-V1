"""Standing-start minimum-time OCP on busan (= ifac_2026) WITH the boxes of one set A layout (analysis only).

Same as ocp_standing.py (team repo make_raceline.py model / limits / clearance, frame = OCP line waypoint.csv, start at
rest at s = 0 (OCP from 1 m/s + analytic 0 -> 1 m/s), end free at s = L) plus
  * the layout's 0.5 x 0.5 m boxes drawn into the occupancy grid exactly like run.py make_obstacle_map
    (box centre / orientation from (s, d) on waypoint_raceline.csv)
  * the planner's speed bound v <= v_profile(s) (= free OCP profile of the reference line)
Every left / right combination of the boxes is tried (initial guess shifted past each box on that side); the
fastest converged solution is re-solved at ds 0.05.
    python ocp_obs.py 97
"""
import os  # noqa: E402
_A = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # final/analysis
import itertools
import math
import os
import sys
import time

import casadi as ca
import numpy as np
from scipy import ndimage

RL = os.path.join(_A, '..', '..', 'raceline')
SO = os.path.join(_A, 'devplanner')
sys.path.insert(0, RL)
sys.path.insert(0, SO)
sys.path.insert(0, os.path.join(SO, 'analysis'))
import make_raceline as MR  # noqa: E402
from reference_line import ReferenceLine  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MD = os.path.join(_A, 'map', 'ifac_2026')
L_ID = int(sys.argv[1]) if len(sys.argv) > 1 else 97
V0 = 1.0

import ast  # noqa: E402
import bench_set_A as B  # noqa: E402
row = next(r for r in B.load() if int(r['layout']) == L_ID)
boxes = [tuple(map(float, b)) for b in ast.literal_eval(row['obstacles_config'])]

p = MR.load_vehicle(os.path.join(RL, 'vehicle.yaml'))
img, meta = MR.load_map(os.path.join(MD, 'map.yaml'))
res, ox, oy = float(meta['resolution']), float(meta['origin'][0]), float(meta['origin'][1])
occ = np.flipud(img <= MR.OCC_PIXEL)                       # row 0 = bottom
H, W = occ.shape
oref = ReferenceLine(os.path.join(MD, 'waypoint_raceline.csv'))
cols, rows_ = np.meshgrid(np.arange(W), np.arange(H))
wx, wy = ox + (cols + 0.5) * res, oy + (rows_ + 0.5) * res       # occ row 0 = bottom -> y = oy + (row + 0.5) res
box_xy = []
for s, d, ln, wd in boxes:                                 # = run.make_obstacle_map
    cx, cy = oref.to_cartesian(s, d)
    th = float(oref.yaw(s))
    dx, dy = wx - float(cx), wy - float(cy)
    along = dx * math.cos(th) + dy * math.sin(th)
    lat = -dx * math.sin(th) + dy * math.cos(th)
    occ[(np.abs(along) <= ln / 2) & (np.abs(lat) <= wd / 2)] = True
    box_xy.append((float(cx), float(cy)))

Wl = np.loadtxt(os.path.join(MD, 'waypoint.csv'), delimiter=';', comments='#')
fr = MR.Frame(Wl[:-1, 1:3] if np.hypot(*(Wl[0, 1:3] - Wl[-1, 1:3])) < 1e-6 else Wl[:, 1:3])
edt_full = ndimage.distance_transform_edt(~occ) * res
pad = 1.5
i0 = max(int((fr.sx(fr.gs).min() - pad - ox) / res), 0)
i1 = min(int((fr.sx(fr.gs).max() + pad - ox) / res) + 1, W)
j0 = max(int((fr.sy(fr.gs).min() - pad - oy) / res), 0)
j1 = min(int((fr.sy(fr.gs).max() + pad - oy) / res) + 1, H)
field = (np.ascontiguousarray(edt_full[j0:j1, i0:i1]), res, ox + i0 * res, oy + j0 * res)

# box centres in the OCP frame
fs = np.linspace(0, fr.length, 20001)[:-1]
fx, fy = fr.sx(fs), fr.sy(fs)
bsn = []
for bx, by in box_xy:
    k = int(np.argmin((fx - bx) ** 2 + (fy - by) ** 2))
    th = float(fr.yaw(fs[k]))
    bsn.append((float(fs[k]), float(-(bx - fx[k]) * math.sin(th) + (by - fy[k]) * math.cos(th))))
print(f'L{L_ID}: boxes (s, n) in the OCP frame ' + ', '.join(f'({s:.2f}, {n:+.2f})' for s, n in bsn), flush=True)

free = np.load(os.path.join(HERE, 'ocp_standing_v1.0_ds0.1.npy'), allow_pickle=True).item()


def vprof_at(s):
    return np.interp(np.mod(s, Wl[-1, 0]), Wl[:, 0], Wl[:, 5])


def solve(o, init, max_iter=3000):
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
    opti.subject_to(X[:, 0] == ca.DM([0.0, 0.0, V0, 0.0, 0.0, 0.0]))
    n, mu, v, beta, r, delta = X[0, :], X[1, :], X[2, :], X[3, :], X[4, :], X[5, :]
    row = lambda a_: ca.DM(np.asarray(a_, float).reshape(1, -1))  # noqa: E731
    opti.subject_to(opti.bounded(-p['s_max'], delta, p['s_max']))
    opti.subject_to(opti.bounded(-p['sv_max'], U[0, :], p['sv_max']))
    opti.subject_to(opti.bounded(-p['a_max'], U[1, :], p['a_max']))
    opti.subject_to(U[1, :] * v[:N] <= p['a_motor'] * p['v_switch'])
    opti.subject_to(opti.bounded(V0, v, p['v_max']))
    opti.subject_to(v[1:] <= row(vprof_at(sN[1:])))          # planner speed bound (reference profile)
    opti.subject_to(opti.bounded(-1.0, mu, 1.0))
    opti.subject_to(n * row(o.fr.kappa(sN)) <= MR.NK_MAX)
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
    return dict(status=st.get('return_status'), iters=st.get('iter_count'), wall=time.perf_counter() - t0,
                X=np.array(sol.value(X)), U=np.array(sol.value(U)), T=float(sol.value(T)), s=sN)


def init_for(o, sides):
    sN = np.arange(o.N + 1) * o.ds
    Xf = np.array([np.interp(sN, free['s'], q) for q in free['X']])
    Uf = np.array([np.interp(sN[:-1], free['s'][:-1], q) for q in free['U']])
    n = Xf[0].copy()
    vcap = np.full_like(sN, 99.0)
    for (sb, nb), side in zip(bsn, sides):
        tgt = nb + (0.62 if side == 'L' else -0.62)
        dd = (sN - sb + o.fr.length / 2) % o.fr.length - o.fr.length / 2
        w = np.where(np.abs(dd) < 2.5, 0.5 * (1 + np.cos(np.pi * dd / 2.5)), 0.0)
        n = n * (1 - w) + tgt * w
        vcap = np.minimum(vcap, np.where(np.abs(dd) < 3.0, 4.0, 99.0))
    X = Xf.copy()
    X[0] = n
    X[1] = np.arctan(np.gradient(n, o.ds))
    X[2] = np.maximum(np.minimum(Xf[2], vcap), V0)
    X[:, 0] = [0, 0, V0, 0, 0, 0]
    return dict(X=X, U=Uf)


def extra_time(X, sN):
    a = p['a_max']
    d0 = V0 ** 2 / (2 * a)
    ss = np.linspace(0, d0, 50)
    return V0 / a - float(np.trapz(1.0 / np.interp(ss, sN, X[2]), ss))


def refine_save(best, suffix):
    # mesh check at ds 0.05 from the best solution
    o2 = MR.LapOCP(fr, field, p, 0.05)
    sN2 = np.arange(o2.N + 1) * o2.ds
    r1 = best[4]
    init2 = dict(X=np.array([np.interp(sN2, r1['s'], q) for q in r1['X']]),
                 U=np.array([np.interp(sN2[:-1], r1['s'][:-1], q) for q in r1['U']]))
    r2 = solve(o2, init2)
    chk2 = o2.verify(dict(X=r2['X'][:, :-1], U=r2['U']))
    T2 = r2['T'] + extra_time(r2['X'], r2['s'])
    print(f"{best[2]} ds 0.05: {T2:.3f} s  {r2['status']}  clearance {chk2['clear_min']:.3f}  (free standing 7.05 s)", flush=True)
    x, y = fr.to_cartesian(r2['s'], r2['X'][0])
    np.save(os.path.join(HERE, f'ocp_obs_L{L_ID}{suffix}.npy'),
            dict(X=r2['X'], U=r2['U'], s=r2['s'], T=r2['T'], T_total=T2, extra=extra_time(r2['X'], r2['s']), x=x, y=y,
                 th=np.asarray(fr.yaw(r2['s'])), sides=best[3], boxes=boxes, box_xy=box_xy, bsn=bsn,
                 all=[(q[0], q[1], q[2], q[3]) for q in results]), allow_pickle=True)


results = []
ocp = MR.LapOCP(fr, field, p, 0.1)
SIDES = os.environ.get('SIDES')          # e.g. 'LRL,LRR': only these combinations, each refined at ds 0.05 and saved
combos = [tuple(c) for c in SIDES.split(',')] if SIDES else list(itertools.product('LR', repeat=len(bsn)))
for sides in combos:
    r = solve(ocp, init_for(ocp, sides))
    chk = ocp.verify(dict(X=r['X'][:, :-1], U=r['U']))
    ok = r['status'] in MR.OK_STATUS and chk['clear_min'] >= p['clearance'] - 0.005
    Tt = r['T'] + extra_time(r['X'], r['s'])
    # which side of each box the solution actually passes
    act = ''.join('L' if np.interp(sb, r['s'], r['X'][0]) > nb else 'R' for sb, nb in bsn)
    print(f"sides {''.join(sides)} (actual {act}): {Tt:.3f} s  {r['status']}  {r['iters']} it  {r['wall']:.0f} s  "
          f"clearance {chk['clear_min']:.3f}", flush=True)
    results.append((Tt, ok, ''.join(sides), act, r))
good = [q for q in results if q[1]]
best = min(good, key=lambda q: q[0])
print(f'best (ds 0.1): {best[2]} -> actual {best[3]}, {best[0]:.3f} s', flush=True)
for q in (good if SIDES else [best]):
    refine_save(q, '_' + q[2] if SIDES else '')
print('saved', flush=True)
