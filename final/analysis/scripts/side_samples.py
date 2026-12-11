import os  # noqa: E402
_A = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # final/analysis
import pickle, numpy as np, sys, os, ast
sys.path.insert(0, os.path.join(_A, 'devplanner')); sys.path.insert(0, os.path.join(_A, 'devplanner', 'analysis'))
from reference_line import ReferenceLine
import bench_set_A as B
MAPD = os.path.join(_A, 'map', 'ifac_2026')
oref = ReferenceLine(os.path.join(MAPD, 'waypoint_raceline.csv'))
row = next(r for r in B.load() if int(r['layout']) == 112)
b = ast.literal_eval(row['obstacles_config'])[1]
c = np.array(oref.to_cartesian(b[0], b[1]), float); yaw = oref.gyaw[int(round(b[0] / oref.grid_ds)) % len(oref.gs)]
tv, nv = np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])
S = pickle.load(open('lossdec_shadow_L112_wac_samples.pkl', 'rb'))['shadow']
LOG = np.load(os.path.join(_A, 'devplanner', 'out', 'log', 'out_log_lossdec_shadow_L112_wac_samples.npy'), allow_pickle=True)
tl = np.array([q['t'] for q in LOG])
def sides(xy):
    rel = xy - c
    al, la = rel @ tv, rel @ nv                         # along / lateral in the box frame (lateral + = left)
    # lateral where the trajectory is alongside the box (|along| < 0.5); else at its last point (did not reach it)
    alongside = np.abs(al) < 0.5
    lat = np.where(alongside.any(1), np.nanmean(np.where(alongside, la, np.nan), 1), la[:, -1])
    reach = al.max(1)
    return np.where(lat > 0, 'L', 'R'), reach
print(' t     side | nominal: L/R feas | warm: L/R feas | all feasible L/R | minJ L / R  | weight L | avg-plan side | wp side')
for q in S:
    P = q['pl_samples']
    if P is None: continue
    M = len(P['sJ']); m = P['warm_m']
    sd, reach = sides(P['xy'].astype(float))
    feas = P['vmax'] <= P['feas_tol']
    Sc = P['sJ'] + P['c_hit'] * (~feas) + P['c_viol'] * P['vsum']
    w = np.exp(-(Sc - Sc.min()) / P['lam']); w /= w.sum()
    nom = np.arange(M) < M - m; wrm = ~nom
    f = lambda msk, s: int((msk & (sd == s) & feas).sum())
    n = lambda msk, s: int((msk & (sd == s)).sum())
    mj = lambda s: np.min(np.where(feas & (sd == s), P['sJ'], np.inf))
    pls, _ = sides(q['tr_pl'][None, :, :2]) if q['tr_pl'] is not None else (['-'], 0)
    lg = LOG[int(np.argmin(np.abs(tl - q['t'])))]
    side = str(lg['mode_info']).split(' gap')[0]
    if int(round(q['t'] / 0.025)) % 2 == 0:
        print(f"{q['t']:.3f} {side:5s} | {n(nom,'L'):3d}/{n(nom,'R'):3d} {f(nom,'L'):3d}/{f(nom,'R'):3d} | {n(wrm,'L'):3d}/{n(wrm,'R'):3d} {f(wrm,'L'):3d}/{f(wrm,'R'):3d} "
              f"| {f(np.ones(M,bool),'L'):3d}/{f(np.ones(M,bool),'R'):3d} | {mj('L'):6.2f} / {mj('R'):6.2f} | {w[sd=='L'].sum():.2f} | {pls[0]} | nominal(row0) {sd[0]} feas {feas[0]} J {P['sJ'][0]:.2f} viol {P['vmax'][0]*100:.1f}cm")
print('--- best feasible left vs right sample: 1 s path length, steering/accel blocks')
for q in S:
    P = q['pl_samples']
    if P is None or not (2.6 <= q['t'] <= 3.2) or int(round(q['t'] / 0.025)) % 4: continue
    sd, _ = sides(P['xy'].astype(float)); feas = P['vmax'] <= P['feas_tol']
    out = []
    for s_ in 'LR':
        J = np.where(feas & (sd == s_), P['sJ'], np.inf); k = int(np.argmin(J))
        if np.isinf(J[k]): out.append(f'{s_}: none'); continue
        xy = P['xy'][k].astype(float); L = np.hypot(*np.diff(xy, axis=0).T).sum()
        U = P['Us'][k].reshape(-1, 2)
        out.append(f"{s_}: J {J[k]:6.2f} len {L:.2f} m steer {np.round(U[:,0],2).tolist()} acc {np.round(U[:,1],1).tolist()}")
    print(f"{q['t']:.2f} | " + ' | '.join(out))
