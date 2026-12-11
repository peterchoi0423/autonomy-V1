#!/usr/bin/env python3
"""Counterfactual: the failure layouts driven by the oracle from the first LiDAR return of the hit box on.

Until the hit box is first seen the car drives exactly as run.py (Driver.step, config.yaml, seed 0), so it is
identical to the failed run. From that cycle on, every cycle the input comes from the best of these plans for the
same state / previous input / distance field / mode:
  mppi500   : the normal planner's own plan (500 samples)
  big       : 20000 samples, same mode          wide  : 20000 samples, noise x2, same mode
  avoid_L/R : 10000 samples, avoid forced left / right of the nearest observed cluster
  normal    : 10000 samples, no avoidance
  brake_keep / brake_nom : full braking with the current steering / with the mode's nominal steering
best = feasible (max violation <= feas_tol) with the lowest cost J (same cost function for all), else least violating.
The failed run (analyze_failures.py, out/analysis/fail_L<n>.npy) is drawn as a ghost.

    cd sampling_obstacle/analysis
    python oracle_drive.py                 # all layouts -> ../out/analysis/oracle_L<n>.gif (+ .npy), needs fail_L<n>.npy
    python oracle_drive.py --layouts 8 --fps 20
"""
import argparse
import copy
import math
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.dirname(HERE)
ROOT = os.path.dirname(SO)
OUTA = os.path.join(SO, 'out', 'analysis')
MDIR = os.path.join(ROOT, 'map', 'ifac_2026')
sys.path.insert(0, SO)
sys.path.insert(0, HERE)
from analyze_failures import forced_side, load_layouts  # noqa: E402


def drive(L, obstacles, seed, n_big, n_alt, out_npy, t_after=1.5, t_max=8.0, t_from=0.0, fallback_prev=False,
          s_last=None):
    """t_from: the oracle may take over only from this time on (e.g. the lap of a stall); fallback_prev: the
    normal planner as in the run being reproduced; s_last: 'passed' = 1 m beyond this s (default: the hit box)."""
    import numpy as np
    import yaml
    import gym
    from scipy.ndimage import distance_transform_edt
    from f110_gym.envs.base_classes import Integrator
    import run as R
    from driver import Driver
    from gym_accel_input import enable_accel_input
    from planner import SamplingPlanner, _edt_lookup
    from reference_line import ReferenceLine

    base, wp = os.path.join(MDIR, 'map'), os.path.join(MDIR, 'waypoint_raceline.csv')
    R.BASE_MAP = base
    with open(os.path.join(SO, 'config.yaml'), encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    cfg['planner']['speed_profile'] = wp
    cfg['scenario']['obstacles'] = [[s, d, 0.5, 0.5] for s, d, _ in obstacles]
    cfg['sampling']['seed'] = seed
    cfg['sampling']['fallback_prev'] = bool(fallback_prev)
    pl, sc = cfg['planner'], cfg['scenario']
    ref = ReferenceLine(wp, base)
    map_dir = tempfile.mkdtemp(prefix='obstacle_map_')          # temporary, deleted after gym.make
    omap = os.path.join(map_dir, 'obstacle_map')
    img_obs, img0, meta = R.make_obstacle_map(ref, sc['obstacles'], omap)
    res, ox, oy = float(meta['resolution']), float(meta['origin'][0]), float(meta['origin'][1])
    occ_static = np.flipud(img0 <= 128)
    occ_true = np.flipud(img_obs <= 128)
    wall_dist = np.ascontiguousarray(distance_transform_edt(~occ_static) * res, dtype=float)
    true_edt = np.ascontiguousarray(distance_transform_edt(~occ_true) * res, dtype=float)
    planner = SamplingPlanner(cfg, ref)

    def mk(n, mult):
        c = copy.deepcopy(cfg)
        c['sampling'].update(n_samples=n, seed=1000 + seed, sigma_delta=cfg['sampling']['sigma_delta'] * mult,
                             sigma_a=cfg['sampling']['sigma_a'] * mult)
        return SamplingPlanner(c, ref)
    orc_big, orc_wide, orc_alt = mk(n_big, 1.0), mk(n_big, 2.0), mk(n_alt, 1.0)

    env = gym.make('f110_gym:f110-v0', map=omap, map_ext='.png', num_agents=1, timestep=sc['gym_timestep'],
                   integrator=Integrator.RK4)
    shutil.rmtree(map_dir, ignore_errors=True)
    angles = env.sim.agents[0].scan_angles
    enable_accel_input(env, agent_idx=0)
    driver = Driver(cfg, ref, planner, occ_static, wall_dist, res, ox, oy, angles)
    x0, y0 = ref.to_cartesian(sc['ego_s0'], 0.0)
    obs, _, done, _ = env.reset(np.array([[float(x0), float(y0), float(ref.yaw(sc['ego_s0']))]]))
    hit_i = [k for k, o in enumerate(obstacles) if o[2]][0]
    s_h, d_h = obstacles[hit_i][0], obstacles[hit_i][1]
    hx, hy = (float(q) for q in ref.to_cartesian(s_h, d_h))
    hth = float(ref.yaw(s_h))
    tol = planner.feas_tol

    def body_clear(field, X, Y, psi):
        c, s_ = math.cos(psi), math.sin(psi)
        return min(_edt_lookup(field, ox, oy, res, X + bx * c - by * s_, Y + bx * s_ + by * c) - 0.5 * res
                   for bx, by in planner.body)

    ctrl_every = int(round(pl['control_dt'] / sc['gym_timestep']))
    t, step, u_req = 0.0, 0, np.zeros(2)
    recs, t_det, t_pass = [], None, None
    while not done and t < 60.0:
        st = env.sim.agents[0].state
        X, Y, psi, v = float(st[0]), float(st[1]), float(st[4]), float(st[3])
        if step % ctrl_every == 0:
            x_pl = np.array([X, Y, psi, v, float(st[6]), float(st[5]), float(st[2])])
            u_prev = u_req.copy()
            out, info = driver.step(t, x_pl, obs['scans'][0], u_req)
            s_e, mode, i0 = info['s'], info['mode'], info['i0']
            ds_h = float(ref.ds_wrap(s_h, s_e))
            pts = driver.modes.pts
            # take over when the hit box is known (cells seen) and ahead within the mode's detect range
            # (= analyze_failures; a box seen behind at the start does not count)
            if t_det is None and t >= t_from and len(pts) and -1.0 < ds_h < cfg['mode']['detect_range']:
                dx, dy = pts[:, 0] - hx, pts[:, 1] - hy
                al, la = dx * math.cos(hth) + dy * math.sin(hth), -dx * math.sin(hth) + dy * math.cos(hth)
                if np.any((np.abs(al) <= 0.35) & (np.abs(la) <= 0.35)):
                    t_det = t
            choice, n_ok = 'mppi500', None
            u_new, traj = out['u'][0].copy(), out['traj'][:, :2].copy()
            if t_det is not None:                         # ---- oracle drives
                cands = [('mppi500', out['J'], out['viol'], out['u'], out['traj'])]
                for p_ in (orc_big, orc_wide, orc_alt):
                    p_.edt, p_.eo = planner.edt, planner.eo
                for name, p_, m_ in (('big', orc_big, mode), ('wide', orc_wide, mode)):
                    o = p_.plan(x_pl, u_prev, i0, m_)
                    cands.append((name, o['J'], o['viol'], o['u'], o['traj']))
                for side in ('left', 'right'):
                    m_ = forced_side(driver.modes, s_e, side)
                    if m_ is not None:
                        o = orc_alt.plan(x_pl, u_prev, i0, m_)
                        cands.append((f'avoid_{side[0].upper()}', o['J'], o['viol'], o['u'], o['traj']))
                o = orc_alt.plan(x_pl, u_prev, i0, dict(name='normal', zone=(0.0, 0.0, 0.0, 0.0), d_target=0.0, info=''))
                cands.append(('normal', o['J'], o['viol'], o['u'], o['traj']))
                for name, U in (('brake_keep', np.tile([float(st[2]), -planner.amax], planner.nb)),
                                ('brake_nom', np.c_[out['nominal_u'][:, 0], np.full(planner.nb, -planner.amax)].ravel())):
                    J, g, tr = orc_big.evaluate(np.ravel(U))
                    cands.append((name, float(J), float(np.max(np.maximum(0.0, -g))), np.reshape(U, (planner.nb, 2)), tr.copy()))
                ok = [c_ for c_ in cands if c_[2] <= tol]
                n_ok = len(ok)
                best = min(ok, key=lambda c_: c_[1]) if ok else min(cands, key=lambda c_: c_[2])
                choice, u_new, traj = best[0], np.asarray(best[3])[0].copy(), np.asarray(best[4])[:, :2].copy()
            u_req = u_new
            recs.append(dict(t=t, x=X, y=Y, psi=psi, v=v, ds_hit=ds_h, choice=choice, n_ok=n_ok, mode=mode['name'],
                             n_feas500=int(out['n_feasible']), traj=traj, pts_n=len(pts),
                             clear_true=body_clear(true_edt, X, Y, psi)))
            ds_pass = ds_h if s_last is None else float(ref.ds_wrap(s_last, s_e))
            if t_det is not None and t_pass is None and ds_pass < -1.0:
                t_pass = t
            if (t_pass is not None and t > t_pass + t_after) or (t_det is not None and t > t_det + t_max):
                break
        obs, rr, done, _ = env.step(np.array([[u_req[0], u_req[1]]]))
        t += rr
        step += 1
    np.save(out_npy, dict(recs=recs, pts=driver.modes.pts.copy(), t_det=t_det, t_pass=t_pass,
                          collision=bool(obs['collisions'][0]), box=(hx, hy, hth), occ_static=occ_static,
                          occ_true=occ_true, map=(res, ox, oy)), allow_pickle=True)


def car_poly(x, y, psi, Lc=0.29, Wc=0.155):
    import numpy as np
    c, s = math.cos(psi), math.sin(psi)
    loc = np.array([[Lc, Wc], [Lc, -Wc], [-Lc, -Wc], [-Lc, Wc]])
    return np.column_stack([x + loc[:, 0] * c - loc[:, 1] * s, y + loc[:, 0] * s + loc[:, 1] * c])


def make_gif(L, O, F, gif, fps, view=None, margin=1.5, ghost_label='ghost: failed run (MPPI 500)', extra=()):
    """view = half-size [m] of a fixed square window around the hit box; None = automatic window that keeps
    the oracle car, the ghost and the hit box inside for the whole gif (+ margin).
    extra = further ghosts [(F2, label, colour), ...] (F2 like F: recs with t, x, y, psi, v + summ); the main ghost
    is drawn in colour ghost_color if F has one, else grey."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    import numpy as np
    from PIL import Image
    ro, rf = O['recs'], F['recs']
    res, ox, oy = O['map']
    hx, hy, _ = O['box']
    to = np.array([r['t'] for r in ro])
    tf = np.array([r['t'] for r in rf])
    t0 = O['t_det'] - 0.4
    k0 = int(np.searchsorted(to, t0))
    H, W = O['occ_static'].shape
    img = np.ones((H, W, 3))
    img[O['occ_static']] = (0.35, 0.35, 0.35)
    img[O['occ_true'] & ~O['occ_static']] = (1.0, 0.72, 0.5)
    pts = O['pts']
    f_end = rf[-1]
    # gif ends 0.7 s after the oracle car passed the hit box or the ghost ended, whichever is later
    t_last = max(O['t_pass'] if O['t_pass'] is not None else to[-1], tf[-1]) + 0.7
    k1 = int(np.searchsorted(to, t_last, side='right'))
    ks = list(range(k0, min(k1, len(ro))))

    ghosts = [(F, ghost_label, F.get('color', 'gray'))] + list(extra)
    gts = [np.array([q['t'] for q in G_['recs']]) for G_, _, _ in ghosts]

    def ghost_at(i, t_):
        return ghosts[i][0]['recs'][min(int(np.searchsorted(gts[i], t_)), len(gts[i]) - 1)]

    def ghost(t_):
        return ghost_at(0, t_)

    def centre(k):                                # bounding-box centre of the oracle car and all ghosts
        xs = [ro[k]['x']] + [ghost_at(i, ro[k]['t'])['x'] for i in range(len(ghosts))]
        ys = [ro[k]['y']] + [ghost_at(i, ro[k]['t'])['y'] for i in range(len(ghosts))]
        return 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys)), 0.5 * max(max(xs) - min(xs), max(ys) - min(ys))
    if not view:                                  # follow all cars: centre of their box, size fixed for the gif
        sep = max(centre(k)[2] for k in ks)
        half = max(4.5, sep + margin + 0.5)
    frames = []
    fig, ax = plt.subplots(figsize=(7.2, 7.6))
    for k in ks:
        r = ro[k]
        g_ = ghost(r['t'])
        if view:
            cx, cy, half = hx, hy, float(view)
        else:
            cx, cy, _ = centre(k)
        ax.clear()
        ax.imshow(img, origin='lower', extent=[ox, ox + W * res, oy, oy + H * res], interpolation='nearest')
        seen = pts[:r['pts_n']]
        if len(seen):
            ax.plot(seen[:, 0], seen[:, 1], 's', color='crimson', ms=2.5, label='observed obstacle cells')
        # ghosts = the reproduced runs at the same time
        for i, (G_, lab, col) in enumerate(ghosts):
            rg, tg = G_['recs'], gts[i]
            kf = min(int(np.searchsorted(tg, r['t'])), len(rg) - 1)
            g = rg[kf]
            ax.plot([q['x'] for q in rg[:kf + 1] if q['t'] >= t0], [q['y'] for q in rg[:kf + 1] if q['t'] >= t0], '--',
                    color=col, lw=1.2)
            ax.add_patch(Polygon(car_poly(g['x'], g['y'], g['psi']), closed=True, fc=col, ec='k',
                                 alpha=0.35 if i == 0 and col == 'gray' else 0.75, label=lab))
            if r['t'] >= tg[-1] - 1e-9 and G_['summ']['collision']:
                ax.plot(rg[-1]['x'], rg[-1]['y'], 'x', color='red', ms=16, mew=3)
                ax.text(rg[-1]['x'], rg[-1]['y'] + 0.35, f"collided t={tg[-1]:.2f}s", color='red', fontsize=9,
                        ha='center')
        g = ghost(r['t'])
        # oracle run
        ax.plot([q['x'] for q in ro[k0:k + 1]], [q['y'] for q in ro[k0:k + 1]], '-', color='tab:blue', lw=1.5)
        ax.plot(r['traj'][:, 0], r['traj'][:, 1], '-', color='limegreen', lw=2, label='chosen plan (1 s)')
        ax.add_patch(Polygon(car_poly(r['x'], r['y'], r['psi']), closed=True, fc='tab:blue', ec='k', alpha=0.9,
                             label='oracle-driven car'))
        ax.set_xlim(cx - half, cx + half); ax.set_ylim(cy - half, cy + half); ax.set_aspect('equal')
        ax.legend(loc='lower left', fontsize=7)
        drv = 'oracle' if r['t'] >= O['t_det'] - 1e-9 else 'MPPI 500 (same as ghost)'
        ax.set_title(f"layout {L}  t={r['t']:.2f}s  driving: {drv}\n"
                     f"oracle car v={r['v']:.2f} m/s, plan={r['choice']}, feasible options={r['n_ok'] if r['n_ok'] is not None else '-'}"
                     f", clearance {r['clear_true']:.3f} m | ghost v="
                     + ' / '.join(f"{ghost_at(i, r['t'])['v']:.2f}" for i in range(len(ghosts))), fontsize=9)
        fig.canvas.draw()
        im = Image.frombuffer('RGBA', fig.canvas.get_width_height(), fig.canvas.buffer_rgba(), 'raw', 'RGBA', 0, 1)
        frames.append(im.convert('RGB').convert('P', palette=Image.ADAPTIVE, colors=96))
    plt.close(fig)
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0, optimize=True)
    return len(frames)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', default=os.path.join(HERE, 'failures_full_obstacles.csv'))
    ap.add_argument('--layouts', type=int, nargs='*')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-big', type=int, default=20000)
    ap.add_argument('--n-alt', type=int, default=10000)
    ap.add_argument('--fps', type=float, default=20.0, help='gif frame rate (one frame = 25 ms sim -> 20 fps = half speed)')
    ap.add_argument('--view', type=float, default=None,
                    help='fixed window half-size [m] around the hit box (default: window follows both cars, '
                         'size fixed so that both stay in view)')
    ap.add_argument('--one', type=int, help=argparse.SUPPRESS)
    ap.add_argument('--reuse', action='store_true', help='only redraw the gifs from existing oracle_L<n>.npy')
    a = ap.parse_args()
    lay = load_layouts(a.csv)
    if a.one is not None:
        drive(a.one, lay[a.one], a.seed, a.n_big, a.n_alt, os.path.join(OUTA, f'oracle_L{a.one}.npy'))
        return
    import numpy as np
    from collections import Counter
    for L in (a.layouts or sorted(lay)):
        fnpy, onpy = os.path.join(OUTA, f'fail_L{L}.npy'), os.path.join(OUTA, f'oracle_L{L}.npy')
        if not os.path.exists(fnpy):
            print(f'layout {L}: {fnpy} missing (run analyze_failures.py first)', flush=True)
            continue
        if not a.reuse:
            p = subprocess.run([sys.executable, os.path.abspath(__file__), '--csv', a.csv, '--one', str(L), '--seed', str(a.seed),
                                '--n-big', str(a.n_big), '--n-alt', str(a.n_alt)], capture_output=True, text=True)
            if p.returncode != 0:
                print(f'layout {L}: oracle run failed\n{p.stderr[-1500:]}', flush=True)
                continue
        O = np.load(onpy, allow_pickle=True).item()
        F = np.load(fnpy, allow_pickle=True).item()
        gif = os.path.join(OUTA, f'oracle_L{L}.gif')
        n = make_gif(L, O, F, gif, a.fps, a.view)
        ro = [r for r in O['recs'] if r['t'] >= O['t_det'] - 1e-9]
        use = Counter(r['choice'] for r in ro)
        passed = '' if O['t_pass'] is None else f", passed the hit box at t {O['t_pass']:.2f}"
        print(f"L{L:3d} oracle-driven: {'COLLISION' if O['collision'] else 'no collision'}{passed}"
              f", min clearance after detection {min(r['clear_true'] for r in ro):.3f} m, plans used {dict(use)}, "
              f"cycles without any feasible option {sum(1 for r in ro if r['n_ok'] == 0)} | ghost (failed run) collided t "
              f"{F['summ']['t_end']:.2f} | gif {n} frames, {os.path.getsize(gif) / 1e6:.1f} MB", flush=True)
    print(f'-> {OUTA}', flush=True)


if __name__ == '__main__':
    main()
