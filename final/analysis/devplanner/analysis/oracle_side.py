#!/usr/bin/env python3
"""Is the gap the stalled run chose really impassable?  Oracle with the side FORCED, in the ts_x08 setting
(reference / cost / bound = optimal OCP line waypoint.csv, nominal = waypoint_nominal_x08.csv, no speed clip, boxes
on the FMTC line, TwoScale planner).

Until the target box (the first box ahead of where the ts_x08 run stopped) is observed and ahead, the car drives
exactly as the ts_x08 run (TwoScale, seed 0). From then on every cycle the input comes from the best of
  big  : n samples, plain MPPI (SamplingPlanner.plan), avoid mode FORCED to --side
  wide : n samples, noise x2, same forced mode
  brake_keep : full braking with the current steering
best = feasible (max violation <= feas_tol) with the lowest cost J, else the least violating.
Result: passed the box (1 m beyond it) on which side, collision, true min clearance, time; picture of the path.

    cd sampling_obstacle/analysis
    python oracle_side.py --layout 97 --side left [--n 10000]
"""
import argparse
import ast
import copy
import csv
import math
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.dirname(HERE)
ROOT = os.path.dirname(SO)
OUTA = os.path.join(SO, 'out', 'analysis')
MDIR = os.path.join(ROOT, 'map', 'ifac_2026')
sys.path.insert(0, SO)
sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layout', type=int, required=True)
    ap.add_argument('--side', choices=['left', 'right'], required=True)
    ap.add_argument('--n', type=int, default=10000)
    ap.add_argument('--t-max', type=float, default=6.0, help='oracle time limit after the take-over [s]')
    ap.add_argument('--s-stop', type=float, default=None,
                    help='target = first box ahead of this s (optimal-line frame); default: where the base run stopped')
    ap.add_argument('--base', choices=['ts_x08', 'ocp_x08'], default='ts_x08',
                    help='planner driving until the take-over: TwoScale (ts_x08) or the plain MPPI (ocp_x08)')
    ap.add_argument('--t-from', type=float, default=0.0, help='no take-over before this time (e.g. a lap-2 failure)')
    ap.add_argument('--takeover-dist', type=float, default=None,
                    help='take over once the observed target box is this close ahead (default: mode detect range)')
    a = ap.parse_args()
    import numpy as np
    import yaml
    import gym
    from scipy.ndimage import distance_transform_edt
    from f110_gym.envs.base_classes import Integrator
    import planner as P
    import run as R
    from driver import Driver
    from gym_accel_input import enable_accel_input
    from reference_line import ReferenceLine
    from analyze_failures import forced_side
    plan_plain = P.SamplingPlanner.plan                   # plain MPPI for the oracle planners
    if a.base == 'ts_x08':
        import twoscale_nom
        twoscale_nom.install()                            # the driven planner = TwoScale (as the ts_x08 run)

    rows = {int(r['layout']): r for r in csv.DictReader(open(os.path.join(ROOT, 'others', 'docs', 'ifac_set_A_layouts.csv')))}
    boxes = ast.literal_eval(rows[a.layout]['obstacles_config'])
    base = os.path.join(MDIR, 'map')
    R.BASE_MAP = base
    cfg = yaml.safe_load(open(os.path.join(SO, 'config.yaml'), encoding='utf-8'))
    wp = os.path.join(MDIR, 'waypoint.csv')
    cfg['planner']['speed_profile'] = wp
    cfg['planner']['nominal_line'] = os.path.join(MDIR, 'waypoint_nominal_x08.csv')
    cfg['sampling'].update(speed_clip=False, fallback_prev=True, fallback_brake=False, seed=0)
    cfg['mode']['side_rule'] = 'ego'
    ref = ReferenceLine(wp, base)
    oref = ReferenceLine(os.path.join(MDIR, 'waypoint_raceline.csv'))
    cfg['scenario']['obstacles'] = [list(b) for b in boxes]
    sc = cfg['scenario']
    # target box: the first box ahead of where the ts_x08 run stopped
    log = np.load(os.path.join(SO, 'out', 'log', f'out_log_fb_{a.base}_L{a.layout}.npy'), allow_pickle=True)
    k = next((i for i in range(len(log)) if log[i]['t'] > 0.5 and all(abs(q['v']) < 0.05 for q in log[i:i + 40])),
             len(log) - 1)
    s_stop = float(log[k]['s']) if a.s_stop is None else a.s_stop
    bs = [ref.to_frenet(*(float(q) for q in oref.to_cartesian(b[0], b[1]))) for b in boxes]
    tb = min(range(len(boxes)), key=lambda i: ref.ds_wrap(bs[i][0], s_stop) if ref.ds_wrap(bs[i][0], s_stop) > 0 else 99)
    s_b, d_b = float(bs[tb][0]), float(bs[tb][1])
    bx, by = (float(q) for q in oref.to_cartesian(boxes[tb][0], boxes[tb][1]))
    bth = float(oref.yaw(boxes[tb][0]))
    print(f'L{a.layout}: base {a.base}, reference s {s_stop:.2f} (base run end / stop t {log[k]["t"]:.2f}); '
          f'target box {tb} at s {s_b:.2f} d {d_b:+.2f} '
          f'(optimal-line frame); oracle forced {a.side}, {a.n} samples x2 (noise x1, x2)', flush=True)

    map_dir = tempfile.mkdtemp(prefix='obstacle_map_')
    omap = os.path.join(map_dir, 'obstacle_map')
    img_obs, img0, meta = R.make_obstacle_map(oref, sc['obstacles'], omap)
    res, ox, oy = float(meta['resolution']), float(meta['origin'][0]), float(meta['origin'][1])
    occ_static = np.flipud(img0 <= 128)
    occ_true = np.flipud(img_obs <= 128)
    wall_dist = np.ascontiguousarray(distance_transform_edt(~occ_static) * res, dtype=float)
    true_edt = np.ascontiguousarray(distance_transform_edt(~occ_true) * res, dtype=float)
    planner = P.SamplingPlanner(cfg, ref)

    def mk(mult):
        c = copy.deepcopy(cfg)
        c['sampling'].update(n_samples=a.n, seed=1000, sigma_delta=cfg['sampling']['sigma_delta'] * mult,
                             sigma_a=cfg['sampling']['sigma_a'] * mult)
        return P.SamplingPlanner(c, ref)
    orc = [('big', mk(1.0)), ('wide', mk(2.0))]
    env = gym.make('f110_gym:f110-v0', map=omap, map_ext='.png', num_agents=1, timestep=sc['gym_timestep'],
                   integrator=Integrator.RK4)
    shutil.rmtree(map_dir, ignore_errors=True)
    angles = env.sim.agents[0].scan_angles
    enable_accel_input(env, agent_idx=0)
    driver = Driver(cfg, ref, planner, occ_static, wall_dist, res, ox, oy, angles)
    x0, y0 = ref.to_cartesian(sc['ego_s0'], 0.0)
    obs, _, done, _ = env.reset(np.array([[float(x0), float(y0), float(ref.yaw(sc['ego_s0']))]]))
    tol = planner.feas_tol

    def body_clear(X, Y, psi):
        c, s_ = math.cos(psi), math.sin(psi)
        return min(P._edt_lookup(true_edt, ox, oy, res, X + qx * c - qy * s_, Y + qx * s_ + qy * c) - 0.5 * res
                   for qx, qy in planner.body)
    ctrl_every = int(round(cfg['planner']['control_dt'] / sc['gym_timestep']))
    t, step, u_req = 0.0, 0, np.zeros(2)
    recs, t_det, t_pass, side_pass = [], None, None, None
    while not done and t < 60.0:
        st = env.sim.agents[0].state
        X, Y, psi, v = float(st[0]), float(st[1]), float(st[4]), float(st[3])
        if step % ctrl_every == 0:
            x_pl = np.array([X, Y, psi, v, float(st[6]), float(st[5]), float(st[2])])
            u_prev = u_req.copy()
            out, info = driver.step(t, x_pl, obs['scans'][0], u_req)
            s_e, d_e, i0 = info['s'], info['d'], info['i0']
            ds_b = float(ref.ds_wrap(s_b, s_e))
            pts = driver.modes.pts
            if t_det is None and t >= a.t_from and len(pts) and -1.0 < ds_b < (a.takeover_dist or cfg['mode']['detect_range']):
                dx, dy = pts[:, 0] - bx, pts[:, 1] - by
                al, la = dx * math.cos(bth) + dy * math.sin(bth), -dx * math.sin(bth) + dy * math.cos(bth)
                if np.any((np.abs(al) <= 0.35) & (np.abs(la) <= 0.35)):
                    t_det = t
                    print(f'  take-over at t {t:.2f} (s {s_e:.2f}, d {d_e:+.2f}, v {v:.2f}, box {ds_b:.2f} m ahead)', flush=True)
            choice, n_ok, u_new = 'ts_x08', None, out['u'][0].copy()
            if t_det is not None and t_pass is None:
                m_ = forced_side(driver.modes, s_e, a.side)
                cands = []
                if m_ is not None:
                    for name, p_ in orc:
                        p_.edt, p_.eo = planner.edt, planner.eo
                        o = plan_plain(p_, x_pl, u_prev, i0, m_)
                        cands.append((name, o['J'], o['viol'], np.asarray(o['u'])[0]))
                U = np.tile([float(st[2]), -planner.amax], planner.nb)
                J, g, _ = orc[0][1].evaluate(U)
                cands.append(('brake_keep', float(J), float(np.max(np.maximum(0.0, -g))), U[:2]))
                ok = [c_ for c_ in cands if c_[2] <= tol]
                n_ok = len(ok)
                best = min(ok, key=lambda c_: c_[1]) if ok else min(cands, key=lambda c_: c_[2])
                choice, u_new = best[0], np.asarray(best[3]).copy()
            u_req = u_new
            recs.append(dict(t=t, x=X, y=Y, s=s_e, d=d_e, v=v, choice=choice, n_ok=n_ok, clear=body_clear(X, Y, psi)))
            if t_det is not None and t_pass is None and ds_b < -1.0:
                t_pass = t
                side_pass = 'left' if np.mean([r['d'] for r in recs if abs(ref.ds_wrap(s_b, r['s'])) < 0.3]) > d_b else 'right'
            if (t_pass is not None and t > t_pass + 0.5) or (t_det is not None and t > t_det + a.t_max):
                break
        obs, rr, done, _ = env.step(np.array([[u_req[0], u_req[1]]]))
        t += rr
        step += 1
    coll = bool(obs['collisions'][0])
    after = [r for r in recs if t_det is not None and r['t'] >= t_det]
    print(f"RESULT L{a.layout} forced {a.side}: {'PASSED on the ' + side_pass if t_pass else 'NOT passed'}"
          f"{' (t %.2f, %.2f s after take-over)' % (t_pass, t_pass - t_det) if t_pass else ''}; collision {coll}; "
          f"true min clearance after take-over {min(r['clear'] for r in after):.3f} m; "
          f"v min {min(r['v'] for r in after):.2f}; choices {dict((c, sum(r['choice'] == c for r in after)) for c in set(r['choice'] for r in after))}",
          flush=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    mm = yaml.safe_load(open(os.path.join(MDIR, 'map.yaml')))
    img = np.array(Image.open(os.path.join(MDIR, 'map.png')).convert('L'))
    H, W = img.shape
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(np.where(img[::-1] <= 128, 0.35, 1.0), cmap='gray', vmin=0, vmax=1, origin='lower',
              extent=[mm['origin'][0], mm['origin'][0] + W * res, mm['origin'][1], mm['origin'][1] + H * res])
    for s, d, ln, wd in boxes:
        cx, cy = (float(q) for q in oref.to_cartesian(s, d))
        th = float(oref.yaw(s))
        cs, sn = math.cos(th), math.sin(th)
        P_ = np.array([(cx + al * cs - la * sn, cy + al * sn + la * cs) for al, la in
                       ((-ln / 2, wd / 2), (-ln / 2, -wd / 2), (ln / 2, -wd / 2), (ln / 2, wd / 2), (-ln / 2, wd / 2))])
        ax.fill(P_[:, 0], P_[:, 1], color='#555555')
    xs, ys = [r['x'] for r in recs], [r['y'] for r in recs]
    ax.plot(xs, ys, '-', color='#257de0', lw=1.5, label='driven (ts_x08 until take-over, then oracle)')
    if t_det is not None:
        kk = next(i for i, r in enumerate(recs) if r['t'] >= t_det)
        ax.plot(xs[kk], ys[kk], 'o', color='#f47230', label='take-over')
    ax.set_xlim(bx - 2.5, bx + 2.5)
    ax.set_ylim(by - 2.5, by + 2.5)
    ax.set_aspect('equal')
    ax.legend(fontsize=7, loc='lower left')
    ax.set_title(f"L{a.layout} oracle forced {a.side}: {'passed ' + side_pass if t_pass else 'not passed'}", fontsize=9)
    p = os.path.join(OUTA, f'oracle_side_{a.base}_L{a.layout}_{a.side}.png')
    fig.savefig(p, dpi=110)
    print('->', p)


if __name__ == '__main__':
    main()
