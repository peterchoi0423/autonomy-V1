#!/usr/bin/env python3
"""Why do the failure layouts collide?  Closed-loop re-run + per-cycle feasibility oracle.

Each layout (failures_full_obstacles.csv: 3 boxes 0.5 x 0.5 m at (s, d) on the FMTC map0824 raceline = map/ifac_2026/
waypoint_raceline.csv; hit = the box the car hit) is driven exactly as run.py does (config.yaml, seed 0, Driver.step).
Logged every control cycle: ego state, mode (side, target offset), planner status, feasible samples, ESS, what the
LiDAR has seen of the hit box, the planner's believed clearance vs the true clearance.

Oracle (separate planner objects, the driven car is not affected): from the first LiDAR return of the hit box until
it is passed / hit, the SAME state, previous input and distance field are given to
  big      : the same mode, 20000 samples (40 x)
  big_wide : the same mode, 20000 samples, noise x2
  other    : avoid on the other side of the observed cluster (10000 samples)
  normal   : no avoidance (10000 samples)
  brake_*  : full braking with the current steering / with the mode's nominal steering
-> 'any feasible' per cycle. Point of no return = last cycle with a feasible oracle plan before the impact.
Reading: planner infeasible while the oracle still finds plans -> exploration (sampling) failure;
oracle infeasible too -> the state was already unrecoverable -> look earlier (detection, decision, speed);
planner believed clearance >= required at the impact -> perception (the part of the box it hit was not observed).

    cd sampling_obstacle/analysis
    python analyze_failures.py                     # all layouts -> ../out/analysis/ (fail_L<n>.png, summary)
    python analyze_failures.py --layouts 8 28
"""
import argparse
import copy
import csv
import json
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


def load_layouts(path):
    lay = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            lay.setdefault(int(r['layout']), []).append((float(r['s']), float(r['d']), r['hit'].strip() == 'True'))
    return lay


def forced_side(modes, s_ego, side):
    """ModeSelector.select with the side forced (same cluster / zone / target rule)."""
    import numpy as np
    c, ref = modes.c, modes.ref
    if len(modes.pts) == 0:
        return None
    _, idx = modes.tree.query(modes.pts)
    dx, dy = modes.pts[:, 0] - ref.gx[idx], modes.pts[:, 1] - ref.gy[idx]
    cy, sy = np.cos(ref.gyaw[idx]), np.sin(ref.gyaw[idx])
    s = ref.gs[idx] + dx * cy + dy * sy
    d = -dx * sy + dy * cy
    s_rel = ref.ds_wrap(s, s_ego)
    ahead = (s_rel > -c['behind_margin']) & (s_rel < c['detect_range'])
    if not ahead.any():
        return None
    s_rel, d = s_rel[ahead], d[ahead]
    cl = s_rel <= s_rel.min() + c['cluster_len']
    s_lo, s_hi, d_lo, d_hi = s_rel[cl].min(), s_rel[cl].max(), d[cl].min(), d[cl].max()
    wall_r, wall_l = ref.d_bounds(s_ego + 0.5 * (s_lo + s_hi))
    d_t = 0.5 * (d_hi + float(wall_l)) if side == 'left' else 0.5 * (d_lo + float(wall_r))
    z1, z2 = s_lo - c['s_margin'], s_hi + c['s_margin']
    return dict(name='avoid', zone=(z1 - c['ramp_len'], z1, z2, z2 + c['ramp_len']), d_target=d_t, info=f'forced {side}')


def run_one(L, obstacles, seed, n_big, n_alt, out_npy):
    import numpy as np
    import yaml
    import gym
    from scipy.ndimage import distance_transform_edt
    from f110_gym.envs.base_classes import Integrator
    import run as R                                   # make_obstacle_map (run.py chdirs to out/)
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
    veh, pl, sc = cfg['vehicle'], cfg['planner'], cfg['scenario']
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

    def box_local(xy):
        dx, dy = xy[:, 0] - hx, xy[:, 1] - hy
        return dx * math.cos(hth) + dy * math.sin(hth), -dx * math.sin(hth) + dy * math.cos(hth)

    def body_clear(field, X, Y, psi):
        c, s_ = math.cos(psi), math.sin(psi)
        return min(_edt_lookup(field, ox, oy, res, X + bx * c - by * s_, Y + bx * s_ + by * c) - 0.5 * res
                   for bx, by in planner.body)

    def feas_n(o):
        return int(o['n_feasible'])

    def brake_ok(pl_, U):
        _, g, _ = pl_.evaluate(np.ravel(U))
        return bool(np.max(np.maximum(0.0, -g)) <= tol)

    ctrl_every = int(round(pl['control_dt'] / sc['gym_timestep']))
    t, step, u_req = 0.0, 0, np.zeros(2)
    recs, active, passed_t = [], False, None
    while not done and t < 60.0:
        st = env.sim.agents[0].state
        X, Y, psi, v = float(st[0]), float(st[1]), float(st[4]), float(st[3])
        if step % ctrl_every == 0:
            x_pl = np.array([X, Y, psi, v, float(st[6]), float(st[5]), float(st[2])])
            u_prev = u_req.copy()
            out, info = driver.step(t, x_pl, obs['scans'][0], u_req)
            u_req = out['u'][0].copy()
            s_e, mode = info['s'], info['mode']
            ds_h = float(ref.ds_wrap(s_h, s_e))
            pts = driver.modes.pts
            hit_pts = np.zeros((0, 2))
            if len(pts):
                al, la = box_local(pts)
                hit_pts = pts[(np.abs(al) <= 0.35) & (np.abs(la) <= 0.35)]
            r = dict(t=t, x=X, y=Y, psi=psi, v=v, s=s_e, d=info['d'], ds_hit=ds_h, mode=mode['name'],
                     d_target=float(mode['d_target']), info=mode['info'],
                     mode_obs_s=(float(ref.wrap(s_e + mode['zone'][1] + cfg['mode']['s_margin']))
                                 if mode['name'] == 'avoid' else None),
                     status=out['status'], n_feas=int(out['n_feasible']), ess=float(out['ess']), viol=float(out['viol']),
                     dreq=float(u_req[0]), areq=float(u_req[1]), delta=float(st[2]),
                     vprof=float(planner.vprof[info['i0']]), hit_cells=len(hit_pts),
                     clear_true=body_clear(true_edt, X, Y, psi), clear_believed=body_clear(driver.field, X, Y, psi),
                     traj=out['traj'][:, :2].copy(), nominal=out['nominal_traj'][:, :2].copy())
            if len(hit_pts):
                al, la = box_local(hit_pts)
                r.update(seen_al=(float(al.min()), float(al.max())), seen_la=(float(la.min()), float(la.max())))
            if not active and len(hit_pts) and ds_h > -1.0:
                active = True
            if active and ds_h < -1.0:
                active, passed_t = False, t
            if active:                                    # ---- oracle on the identical problem
                for p_ in (orc_big, orc_wide, orc_alt):
                    p_.edt, p_.eo = planner.edt, planner.eo
                o_big = orc_big.plan(x_pl, u_prev, info['i0'], mode)
                U_brake_keep = np.tile([float(st[2]), -planner.amax], planner.nb)
                U_brake_nom = out['nominal_u'].copy()
                U_brake_nom[:, 1] = -planner.amax
                r.update(or_big=feas_n(o_big), or_brake_keep=brake_ok(orc_big, U_brake_keep),
                         or_brake_nom=brake_ok(orc_big, U_brake_nom))
                r['or_wide'] = feas_n(orc_wide.plan(x_pl, u_prev, info['i0'], mode))
                alt = {}
                for name in ('left', 'right'):
                    m_ = forced_side(driver.modes, s_e, name)
                    if m_ is not None:
                        alt[name] = feas_n(orc_alt.plan(x_pl, u_prev, info['i0'], m_))
                alt['normal'] = feas_n(orc_alt.plan(x_pl, u_prev, info['i0'],
                                                    dict(name='normal', zone=(0.0, 0.0, 0.0, 0.0), d_target=0.0, info='')))
                r['or_alt'] = alt
                r['or_any'] = (r['or_big'] > 0 or r['or_wide'] > 0 or any(vv > 0 for vv in alt.values())
                               or r['or_brake_keep'] or r['or_brake_nom'])
            recs.append(r)
        obs, rr, done, _ = env.step(np.array([[u_req[0], u_req[1]]]))
        t += rr
        step += 1
    summ = dict(layout=L, collision=bool(obs['collisions'][0]), t_end=t, hit_index=hit_i, s_hit=s_h, d_hit=d_h,
                passed_t=passed_t, L=ref.length)
    np.save(out_npy, dict(recs=recs, summ=summ, obstacles=obstacles, box=(hx, hy, hth),
                          occ_static=occ_static, occ_true=occ_true, observed=driver.observed.copy(),
                          map=(res, ox, oy), cfg_mode=cfg['mode'], clearance=pl['clearance']), allow_pickle=True)


# ============================================================================ evaluation + plots
def evaluate(path):
    import numpy as np
    D = np.load(path, allow_pickle=True).item()
    R_, S = D['recs'], D['summ']
    t = np.array([r['t'] for r in R_])
    k_imp = len(R_) - 1
    rng_ = D['cfg_mode']['detect_range']          # known (cells seen) AND ahead within the mode's detect range
    det = [k for k, r in enumerate(R_) if r['hit_cells'] > 0 and -1.0 < r['ds_hit'] < rng_]
    k_det = det[0] if det else None
    Lr = S['L']                                   # avoid cluster front (s_lo) at the hit box front face (s_hit - 0.25)
    on_hit = [k for k, r in enumerate(R_) if r['mode'] == 'avoid' and r['mode_obs_s'] is not None
              and abs((r['mode_obs_s'] - S['s_hit'] + 0.25 + Lr / 2) % Lr - Lr / 2) < 0.6]
    k_av = on_hit[0] if on_hit else None
    sides = [('left' if r['info'].startswith('left') else 'right') for k, r in enumerate(R_) if k in set(on_hit)]
    flips = sum(1 for a_, b_ in zip(sides[:-1], sides[1:]) if a_ != b_)
    win = [k for k in range(len(R_)) if 'or_any' in R_[k]]
    k_inf = next((k for k in win if R_[k]['n_feas'] == 0), None)
    k_nr = None                                   # point of no return: after it, no oracle plan until the end
    for k in win:
        if R_[k]['or_any']:
            k_nr = k
    sampling_miss = [k for k in win if R_[k]['n_feas'] == 0 and R_[k]['or_any']]
    last = R_[k_imp]
    seen = last.get('seen_la')
    out = dict(layout=S['layout'], collision=S['collision'], t_impact=float(t[k_imp]), v_impact=last['v'],
               clear_true=last['clear_true'], clear_believed=last['clear_believed'],
               t_detect=None if k_det is None else float(t[k_det]), ds_detect=None if k_det is None else R_[k_det]['ds_hit'],
               v_detect=None if k_det is None else R_[k_det]['v'],
               t_avoid=None if k_av is None else float(t[k_av]), ds_avoid=None if k_av is None else R_[k_av]['ds_hit'],
               side_first=sides[0] if sides else None, side_last=sides[-1] if sides else None, side_flips=flips,
               t_first_infeasible=None if k_inf is None else float(t[k_inf]),
               t_no_return=None if k_nr is None else float(t[k_nr]),
               ds_no_return=None if k_nr is None else R_[k_nr]['ds_hit'],
               v_no_return=None if k_nr is None else R_[k_nr]['v'],
               cycles_window=len(win), cycles_planner_infeasible=sum(1 for k in win if R_[k]['n_feas'] == 0),
               cycles_sampling_miss=len(sampling_miss),
               seen_lat=seen, seen_along=last.get('seen_al'), hit_cells=last['hit_cells'],
               d_hit=S['d_hit'], d_impact=last['d'])
    return D, out


def plot(D, ev, png):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    R_ = D['recs']
    res, ox, oy = D['map']
    hx, hy, hth = D['box']
    t = np.array([r['t'] for r in R_])
    fig = plt.figure(figsize=(17, 9.5))
    # --- top view around the hit box
    a0 = fig.add_subplot(1, 2, 1)
    H, W = D['occ_static'].shape
    ext = [ox, ox + W * res, oy, oy + H * res]
    img = np.zeros((H, W, 3)) + 1.0
    img[D['occ_static']] = (0.35, 0.35, 0.35)
    img[D['occ_true'] & ~D['occ_static']] = (1.0, 0.75, 0.55)           # true boxes
    img[D['observed']] = (0.85, 0.1, 0.1)                              # observed obstacle cells
    a0.imshow(img, origin='lower', extent=ext, interpolation='nearest')
    xy = np.array([[r['x'], r['y']] for r in R_])
    col = {'mppi': 'tab:green', 'best_sample': 'tab:orange', 'infeasible': 'tab:red'}
    for stt, cc in col.items():
        m_ = np.array([r['status'] == stt for r in R_])
        a0.scatter(xy[m_, 0], xy[m_, 1], s=6, c=cc, label=f'ego ({stt})', zorder=3)
    marks = [('t_detect', 'k', 'o', 'first LiDAR return of hit box'), ('t_avoid', 'b', 's', 'avoid on hit box'),
             ('t_first_infeasible', 'r', 'x', 'first plan w/o feasible sample'), ('t_no_return', 'm', 'D', 'point of no return')]
    for key, cc, mk_, lab in marks:
        if ev.get(key) is not None:
            k = int(np.argmin(np.abs(t - ev[key])))
            a0.plot(xy[k, 0], xy[k, 1], mk_, color=cc, ms=9, mfc='none', mew=2, label=f'{lab} (t {ev[key]:.2f})', zorder=4)
            if key in ('t_first_infeasible', 't_no_return'):
                a0.plot(R_[k]['traj'][:, 0], R_[k]['traj'][:, 1], '-', color=cc, lw=1)
    a0.plot(xy[-1, 0], xy[-1, 1], '*', color='k', ms=14, label=f'end (t {t[-1]:.2f})', zorder=5)
    a0.set_xlim(hx - 3.5, hx + 3.5); a0.set_ylim(hy - 3.5, hy + 3.5); a0.set_aspect('equal')
    a0.legend(fontsize=7, loc='lower left'); a0.set_title(f"layout {ev['layout']}: hit box (orange) / observed cells (red)")
    # --- time series from 1 s before detection
    t0 = (ev['t_detect'] or t[-1] - 3) - 1.0
    k0 = int(np.searchsorted(t, t0))
    tt = t[k0:]
    a1 = fig.add_subplot(3, 2, 2)
    a1.plot(tt, [r['d'] for r in R_[k0:]], label='ego d')
    a1.plot(tt, [r['d_target'] if r['mode'] == 'avoid' else np.nan for r in R_[k0:]], '--', label='avoid d_target')
    a1.axhspan(D['summ']['d_hit'] - 0.25, D['summ']['d_hit'] + 0.25, color='orange', alpha=0.3, label='hit box (true lateral)')
    a1.plot(tt, [r['ds_hit'] for r in R_[k0:]], ':', color='gray', label='distance to box centre along line [m]')
    a1.set_ylim(-1.5, 3); a1.legend(fontsize=7); a1.grid(alpha=.3); a1.set_ylabel('[m]')
    a2 = fig.add_subplot(3, 2, 4, sharex=a1)
    a2.plot(tt, [r['v'] for r in R_[k0:]], label='v'); a2.plot(tt, [r['vprof'] for r in R_[k0:]], ':', label='v profile')
    a2.plot(tt, [r['areq'] for r in R_[k0:]], label='a request', alpha=.6)
    a2.legend(fontsize=7); a2.grid(alpha=.3)
    a3 = fig.add_subplot(3, 2, 6, sharex=a1)
    a3.semilogy(tt, [max(r['n_feas'], 0.5) for r in R_[k0:]], label='planner feasible / 500')
    a3.semilogy(tt, [max(r.get('or_big', np.nan), 0.5) if 'or_big' in r else np.nan for r in R_[k0:]], label='oracle 20000')
    a3.semilogy(tt, [max(r.get('or_wide', np.nan), 0.5) if 'or_wide' in r else np.nan for r in R_[k0:]], label='oracle 20000 noise x2')
    for nm, ls in (('left', '--'), ('right', '-.'), ('normal', ':')):
        a3.semilogy(tt, [max(r['or_alt'].get(nm, np.nan), 0.5) if 'or_alt' in r else np.nan for r in R_[k0:]], ls,
                    label=f'oracle avoid {nm}' if nm != 'normal' else 'oracle no avoid')
    bk = [k for k in range(k0, len(R_)) if R_[k].get('or_brake_keep') or R_[k].get('or_brake_nom')]
    if bk:
        a3.plot(t[bk], [0.7] * len(bk), 'k|', ms=8, label='full brake feasible')
    a3.set_xlabel('t [s]'); a3.legend(fontsize=6, ncol=2); a3.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(png, dpi=80); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', default=os.path.join(HERE, 'failures_full_obstacles.csv'))
    ap.add_argument('--layouts', type=int, nargs='*')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-big', type=int, default=20000)
    ap.add_argument('--n-alt', type=int, default=10000)
    ap.add_argument('--one', type=int, help=argparse.SUPPRESS)
    ap.add_argument('--reuse', action='store_true', help='only re-evaluate / re-plot existing runs')
    a = ap.parse_args()
    lay = load_layouts(a.csv)
    os.makedirs(OUTA, exist_ok=True)
    if a.one is not None:
        run_one(a.one, lay[a.one], a.seed, a.n_big, a.n_alt, os.path.join(OUTA, f'fail_L{a.one}.npy'))
        return
    rows = []
    for L in (a.layouts or sorted(lay)):
        npy = os.path.join(OUTA, f'fail_L{L}.npy')
        if not a.reuse:
            p = subprocess.run([sys.executable, os.path.abspath(__file__), '--csv', a.csv, '--one', str(L), '--seed', str(a.seed),
                                '--n-big', str(a.n_big), '--n-alt', str(a.n_alt)], capture_output=True, text=True)
            if p.returncode != 0:
                print(f'layout {L}: run failed\n{p.stderr[-1500:]}', flush=True)
                continue
        D, ev = evaluate(npy)
        plot(D, ev, os.path.join(OUTA, f'fail_L{L}.png'))
        rows.append(ev)
        f2 = lambda x: '-' if x is None else (f'{x:.2f}' if isinstance(x, float) else str(x))  # noqa: E731
        print(f"L{L:3d} {'COLLISION' if ev['collision'] else 'no collision'} t {ev['t_impact']:.2f}  v_imp {ev['v_impact']:.2f}  "
              f"detect t {f2(ev['t_detect'])} ds {f2(ev['ds_detect'])} v {f2(ev['v_detect'])} | avoid t {f2(ev['t_avoid'])} "
              f"ds {f2(ev['ds_avoid'])} side {ev['side_first']}->{ev['side_last']} flips {ev['side_flips']} | "
              f"1st infeasible t {f2(ev['t_first_infeasible'])} | no-return t {f2(ev['t_no_return'])} ds {f2(ev['ds_no_return'])} "
              f"v {f2(ev['v_no_return'])} | window {ev['cycles_window']} cyc, planner infeasible {ev['cycles_planner_infeasible']}, "
              f"sampling miss {ev['cycles_sampling_miss']} | clear true {ev['clear_true']:.3f} believed {ev['clear_believed']:.3f} "
              f"| seen lat {ev['seen_lat']} along {ev['seen_along']}", flush=True)
    with open(os.path.join(OUTA, 'failure_summary.json'), 'w') as f:
        json.dump(rows, f, indent=1, default=str)
    print(f'-> {OUTA}', flush=True)


if __name__ == '__main__':
    main()
