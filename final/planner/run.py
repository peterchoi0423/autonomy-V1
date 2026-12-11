#!/usr/bin/env python3
"""Final planner in the gym (one run): static boxes and / or a scripted opponent on a map of data/maps/<name>/.

The planner setting is final/config.yaml (= the evaluated setting x08_wpsfg2vw4wacFRG); nothing else needs to be set.
Map folder: map.png + map.yaml (gym map), waypoint_ocp.csv (reference line + speed profile: minimum-time OCP line),
waypoint_nominal_x08.csv (sampling centre line), waypoint.csv (frame of the box coordinates), opp_paths/ (opponent).

    cd final
    python planner/run.py                                        # busan, no obstacles, gym window
    python planner/run.py --map long --obstacles "42.6,1.06;98.4,0.15;141.6,0.43" --no-render
    python planner/run.py --obstacles "26.45,-0.16;27.78,-0.26;31.82,-0.21" --gif out/run.gif --sim-time 12
    python planner/run.py --opponent data/maps/busan/opp_paths/opp_L59.csv --obstacles "..." --s0 3.0

Per control cycle the ego stack is driver.Driver.step (LiDAR -> obstacle cells / distance field -> mode.py decision
-> planner.py / wpsimple.py / follow_ctl.py); this file = simulator, opponent car (opponent_path.py), logging, summary.
Window keys: SPACE pause / resume, while paused  <- / ->  one rendered frame back / forward, SHIFT x10, HOME / END.
Outputs (final/out/): log/out_log[_tag].npy (one record per control cycle), out_sampling[_tag].png, the gif.
"""
import argparse
import collections
import copy
import math
import os
import shutil
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))       # final/planner
FINAL = os.path.dirname(HERE)                           # final/
MAPS = os.path.join(FINAL, 'data', 'maps')
OUT = os.environ.get('FINAL_OUT', os.path.join(FINAL, 'out'))
CWD0 = os.getcwd()
sys.path.insert(0, HERE)
os.makedirs(OUT, exist_ok=True)
os.chdir(OUT)                                            # logs / plots / gif / obstacle map are written here

import gym  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.ndimage import distance_transform_edt  # noqa: E402
from f110_gym.envs.base_classes import Integrator  # noqa: E402

from gym_accel_input import enable_accel_input  # noqa: E402
from driver import Driver  # noqa: E402
from planner import SamplingPlanner, _edt_lookup  # noqa: E402
from reference_line import ReferenceLine  # noqa: E402

BASE_MAP = os.path.join(MAPS, 'busan', 'map')            # set in main() from --map / --waypoint
WAYPOINTS = os.path.join(MAPS, 'busan', 'waypoint_ocp.csv')

def make_obstacle_map(ref, obstacles, out_base):
    """same as examples/sqp_obstacle: draw the boxes into a copy of example_map."""
    with open(BASE_MAP + '.yaml', encoding='utf-8') as f:
        meta = yaml.safe_load(f)
    img0 = np.array(Image.open(BASE_MAP + '.png').convert('L'))
    img = img0.copy()
    H, W = img.shape
    res, ox, oy = float(meta['resolution']), float(meta['origin'][0]), float(meta['origin'][1])
    cols, rows = np.meshgrid(np.arange(W), np.arange(H))
    wx = ox + (cols + 0.5) * res
    wy = oy + (H - 1 - rows + 0.5) * res
    for s, d, ln, wd in obstacles:
        cx, cy = ref.to_cartesian(s, d)
        th = float(ref.yaw(s))
        dx, dy = wx - float(cx), wy - float(cy)
        along = dx * math.cos(th) + dy * math.sin(th)
        lat = -dx * math.sin(th) + dy * math.cos(th)
        img[(np.abs(along) <= ln / 2) & (np.abs(lat) <= wd / 2)] = 0
    os.makedirs(os.path.dirname(out_base), exist_ok=True)
    Image.fromarray(img).save(out_base + '.png')
    with open(out_base + '.yaml', 'w', encoding='utf-8') as f:
        yaml.safe_dump(dict(meta, image=os.path.basename(out_base) + '.png'), f)
    return img, img0, meta


def main():
    ap = argparse.ArgumentParser(description='final planner, one run (see the module docstring)')
    ap.add_argument('--config', default='config.yaml', help='planner settings (relative: current dir, else final/)')
    ap.add_argument('--map', default='busan', help='map folder in data/maps/ (busan | berlin | long)')
    ap.add_argument('--obstacles', default=None, metavar='"s,d[,l,w];..."',
                    help='static boxes at (s, d) in the frame of files.obstacle_frame (waypoint.csv), l x w [m] '
                         '(default 0.5 x 0.5); overrides scenario.obstacles of the config')
    ap.add_argument('--opponent', default=None, metavar='CSV',
                    help='second car on this scripted closed path (csv x;y;v, e.g. data/maps/busan/opp_paths/opp_L59.csv), '
                         'started opponent.gap ahead of the ego on the reference line; without it there is no opponent')
    ap.add_argument('--s0', type=float, default=None, help='start position along the reference line [m] (scenario.ego_s0)')
    ap.add_argument('--seed', type=int, default=None, help='MPPI noise seed (overrides sampling.seed)')
    ap.add_argument('--sim-time', type=float, default=None, help='sim time limit [s] (default scenario.sim_time)')
    ap.add_argument('--stop-after-lap', type=float, default=None,
                    help='end the run this many seconds after the first lap')
    ap.add_argument('--no-render', action='store_true')
    ap.add_argument('--no-plot', action='store_true')
    ap.add_argument('--gif', default='', metavar='PATH')
    ap.add_argument('--gif-fps', type=float, default=20.0)
    ap.add_argument('--gif-t0', type=float, default=0.0, help='start recording the gif at this sim time [s]')
    ap.add_argument('--gif-scale', type=float, default=0.6)
    ap.add_argument('--view', type=float, default=None)
    ap.add_argument('--history', type=int, default=2400,
                    help='rendered frames kept for pause / frame stepping (1 frame = 1 control cycle; 2400 = 60 s)')
    ap.add_argument('--no-hold', action='store_true',
                    help='on a collision close the window and exit right away (default: keep it open for frame browsing '
                         'until you close it)')
    ap.add_argument('--tag', default='', help='suffix for out_log_<tag>.npy / out_sampling_<tag>.png')
    a = ap.parse_args()
    global BASE_MAP, WAYPOINTS
    cfg_path = a.config if os.path.isabs(a.config) else (
        os.path.join(CWD0, a.config) if os.path.exists(os.path.join(CWD0, a.config)) else os.path.join(FINAL, a.config))
    with open(cfg_path, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    fl, stk = cfg['files'], cfg['stack']
    mdir = os.path.join(MAPS, a.map)
    if not os.path.isdir(mdir):
        raise SystemExit(f'map folder {mdir} not found (available: {sorted(os.listdir(MAPS))})')
    BASE_MAP, WAYPOINTS = os.path.join(mdir, 'map'), os.path.join(mdir, fl['reference'])
    cfg['planner']['speed_profile'] = WAYPOINTS             # the map's waypoint file also holds the speed profile
    cfg['planner']['nominal_line'] = os.path.join(mdir, fl['nominal'])
    import wpsimple                    # waypoint nominal for static obstacles: hooks into planner.py / mode.py
    wpsimple.install()
    wpsimple.FIT = stk['wp_fit']
    wpsimple.CHECK = stk['wp_gap_check']
    wpsimple.WARM = stk['wp_warm']
    wpsimple.WARM_ALL = stk['warm_all']
    wpsimple.COMMIT_SHIFT = stk['wp_commit_shift']
    if not a.opponent:
        cfg.pop('opponent', None)                           # the opponent settings apply only with --opponent
    if a.obstacles is not None:
        obs_ = []
        for item in filter(None, (t.strip() for t in a.obstacles.split(';'))):
            v_ = [float(q) for q in item.split(',')]
            obs_.append(v_ + [0.5, 0.5] if len(v_) == 2 else v_)
        cfg['scenario']['obstacles'] = obs_
    print(f'map {a.map}, reference {fl["reference"]}, obstacles {cfg["scenario"]["obstacles"]}', flush=True)
    veh, pl, per, sc = cfg['vehicle'], cfg['planner'], cfg['perception'], cfg['scenario']
    T = a.sim_time or sc['sim_time']
    if a.s0 is not None:
        sc['ego_s0'] = a.s0
    if a.seed is not None:
        cfg['sampling']['seed'] = a.seed
    print(f"nominal line {os.path.basename(pl['nominal_line'])}, speed_clip {cfg['sampling'].get('speed_clip')}",
          flush=True)

    ref = ReferenceLine(WAYPOINTS, BASE_MAP)                     # widths from the known (obstacle-free) map
    oref = ReferenceLine(os.path.join(mdir, fl['obstacle_frame']))   # frame of the box coordinates
    # map + boxes for the gym: temporary folder (own per process), deleted once the gym / window have loaded it
    map_dir = tempfile.mkdtemp(prefix='obstacle_map_')
    map_base = os.path.join(map_dir, 'obstacle_map')
    img_obs, img0, meta = make_obstacle_map(oref, sc['obstacles'], map_base)
    # box positions along the reference line (for the 'passed' count)
    obs_s_ref = [ref.to_frenet(*(float(q) for q in oref.to_cartesian(o[0], o[1])))[0] for o in sc['obstacles']]
    res, ox, oy = float(meta['resolution']), float(meta['origin'][0]), float(meta['origin'][1])
    occ_static = np.flipud(img0 <= 128)
    occ_true = np.flipud(img_obs <= 128)
    wall_dist = np.ascontiguousarray(distance_transform_edt(~occ_static) * res, dtype=float)
    true_edt = np.ascontiguousarray(distance_transform_edt(~occ_true) * res, dtype=float)
    planner = SamplingPlanner(cfg, ref)
    oc = cfg.get('opponent')                                  # opponent car (only with --opponent)
    n_ag = 2 if oc else 1
    env = gym.make('f110_gym:f110-v0', map=map_base, map_ext='.png',
                   num_agents=n_ag, timestep=sc['gym_timestep'], integrator=Integrator.RK4)
    for k in ('lf', 'lr', 'm', 'I', 'mu', 'C_Sf', 'C_Sr', 'h', 'width', 'length', 's_max', 'sv_max'):
        assert abs(env.params[k] - veh[k]) < 1e-9, f'{k} differs from gym default'
    angles = env.sim.agents[0].scan_angles
    driver = Driver(cfg, ref, planner, occ_static, wall_dist, res, ox, oy, angles)   # perception + mode + planner
    modes = driver.modes
    if stk.get('allow_cur_viol'):
        planner.allow_cur_viol = True
    if stk['gap_now']:
        import mode as _md
        _md.GAP_NOW = True
    if stk['opp_pred_rl'] and oc:
        vh = cfg['vehicle']
        driver.tracker.set_line(ref, stk['opp_pred_rl'], math.tan(float(vh['s_max'])) / (float(vh['lf']) + float(vh['lr'])))
    if stk['follow_ctl'] and oc:
        from follow_ctl import FollowCtl
        driver.follow_ctl = FollowCtl(cfg)
    enable_accel_input(env, agent_idx=0)                      # ego only; the opponent keeps the speed input
    x0, y0 = ref.to_cartesian(sc['ego_s0'], 0.0)
    poses = [[float(x0), float(y0), float(ref.yaw(sc['ego_s0']))]]
    if oc:                          # the opponent: scripted path (centre line around the boxes), pure pursuit
        so0 = sc['ego_s0'] + oc['gap']
        xo0, yo0 = ref.to_cartesian(so0, oc.get('d0', 0.0))
        poses.append([float(xo0), float(yo0), float(ref.yaw(so0))])
        from opponent_path import PathOpponent
        opp_file = a.opponent if os.path.isabs(a.opponent) else os.path.join(CWD0, a.opponent)
        P_ = np.loadtxt(opp_file, delimiter=';', comments='#')
        opp_path = PathOpponent(P_[:, 0], P_[:, 1], P_[:, 2], steer_max=veh['s_max'])
        print(f'opponent: scripted path {opp_file}', flush=True)
        u_opp = np.zeros(2)
        driver.s_hint_o = so0
    obs, _, done, _ = env.reset(np.array(poses))

    # ------------------------------------------------------------- render / gif
    vis = {'traj': None, 'status': '', 'vl': []}
    gif_frames, grab = [], {'now': False}
    hist = collections.deque(maxlen=max(1, a.history))      # snapshots of rendered frames for frame stepping
    pb = {'paused': False, 'idx': -1, 'view': None,         # view = snapshot being shown while paused
          'pending': 0}                                     # control cycles still to simulate while paused (->)
    if not a.no_render:
        from pyglet.gl import GL_POINTS
        view = a.view or 600.0          # same view with and without --gif

        def add_pts(e, xy, rgb):
            xy = np.asarray(xy).reshape(-1, 2)
            if len(xy):
                v = np.column_stack([50.0 * xy, np.zeros(len(xy))]).ravel().tolist()
                vis['vl'].append(e.batch.add(len(xy), GL_POINTS, None, ('v3f/stream', v), ('c3B/stream', list(rgb) * len(xy))))

        def render_cb(e):
            if not vis.get('styled'):
                from pyglet import gl
                gl.glPointSize(3.0)
                e.fps_display.draw = lambda: None
                e.score_label.anchor_x, e.score_label.anchor_y = 'left', 'top'
                e.score_label.font_size = 14 * view / 400.0
                vis['styled'] = True
            fr = pb['view'] or vis                       # paused: the stored frame, else the live one
            xs, ys = e.cars[0].vertices[::2], e.cars[0].vertices[1::2]
            w, h = e.get_size()
            cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            e.left, e.right, e.bottom, e.top = cx - view * w / h, cx + view * w / h, cy - view, cy + view
            e.score_label.x, e.score_label.y = e.left + 0.03 * view, e.top - 0.03 * view
            e.score_label.text = fr['status'] + (
                (f"   [COLLISION - run ended  {pb['idx'] + 1}/{len(hist)}  <- -> frame, SHIFT x10, close window to exit]"
                 if pb.get('ended') else
                 f"   [PAUSED {pb['idx'] + 1}/{len(hist)}  SPACE resume, <- -> frame"
                 + (" (-> = simulate next)" if pb['idx'] == len(hist) - 1 else '') + ", SHIFT x10]") if pb['view'] else '')
            for vl in vis['vl']:
                vl.delete()
            vis['vl'] = []
            if fr.get('samples') is not None:
                add_pts(e, fr['samples'] if pb['view'] else fr['samples'][:, ::4], (90, 90, 120))
            if fr.get('nominal') is not None:
                add_pts(e, fr['nominal'][:, :2], (240, 200, 40))
            if fr.get('traj') is not None:
                add_pts(e, fr['traj'][:, :2], (40, 230, 60))
            if fr.get('opp_pred') is not None:                              # predicted opponent centre
                add_pts(e, fr['opp_pred'][::5, :2], (230, 60, 230))
            pts = fr['pts'] if pb['view'] else modes.pts
            if len(pts):
                near = pts[np.hypot(pts[:, 0] - cx / 50, pts[:, 1] - cy / 50) < 15]
                add_pts(e, near, (255, 60, 60))
        env.add_render_callback(render_cb)
        env.render()
        from pyglet.window import key as pkey
        win = type(env.unwrapped).renderer

        def on_key_press(sym, mod):
            if sym == pkey.SPACE:
                if pb.get('ended'):                       # after a collision there is nothing to resume
                    return True
                pb['paused'] = not pb['paused'] and len(hist) > 0
                pb['idx'], pb['pending'] = len(hist) - 1, 0
                pb['fresh'] = pb['paused']                # the frame being rendered now is appended after this
                return True
            if pb['paused']:
                n = 10 if mod & pkey.MOD_SHIFT else 1
                if sym == pkey.LEFT:
                    pb['idx'] = max(0, pb['idx'] - n)
                elif sym == pkey.RIGHT:                 # past the newest kept frame: simulate the missing cycles
                    tgt = pb['idx'] + n
                    pb['idx'] = min(tgt, len(hist) - 1)
                    if not pb.get('ended'):
                        pb['pending'] = max(0, tgt - (len(hist) - 1))
                elif sym == pkey.HOME:
                    pb['idx'] = 0
                elif sym == pkey.END:
                    pb['idx'] = len(hist) - 1
        win.push_handlers(on_key_press=on_key_press)
        print('window: SPACE pause/resume, paused: <- -> frame, SHIFT x10, HOME/END', flush=True)

        def snapshot():                       # what the window shows now (light copies; samples decimated)
            smp = vis.get('samples')
            cp = lambda k: None if vis.get(k) is None else np.array(vis[k], copy=True)  # noqa: E731
            hist.append(dict(obs=copy.deepcopy(env.unwrapped.render_obs), status=vis['status'],
                             traj=cp('traj'), nominal=cp('nominal'), opp_pred=cp('opp_pred'),
                             samples=None if smp is None else np.asarray(smp)[:, ::4].astype(np.float32),
                             pts=np.array(modes.pts, copy=True)))

        def paused_loop():                    # redraw the selected stored frame until SPACE or -> past the newest
            while pb['paused'] and not pb['pending']:
                pb['view'] = hist[pb['idx']]
                win.update_obs(pb['view']['obs'])
                render_cb(win)
                win.dispatch_events()
                win.on_draw()
                win.flip()
                time.sleep(0.02)
            pb['view'] = None

        def hold_window():                    # after a collision: browse the kept frames until the window is closed
            env.render(mode='human')          # the collision step itself (may fall between rendered frames)
            snapshot()
            pb.update(ended=True, paused=True, idx=len(hist) - 1, pending=0)
            print('collision: window kept open (<- -> SHIFT HOME END to browse frames); close it to exit', flush=True)
            try:
                paused_loop()
            except Exception as ex:           # the gym renderer raises on window close
                if 'closed' not in str(ex):
                    raise
        if a.gif:
            from pyglet import gl
            renderer = type(env.unwrapped).renderer
            draw_orig = renderer.on_draw

            def draw_and_grab():
                draw_orig()
                if grab['now']:
                    w, h = (renderer.get_framebuffer_size() if hasattr(renderer, 'get_framebuffer_size') else renderer.get_size())
                    raw = (gl.GLubyte * (w * h * 3))()
                    gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1)
                    gl.glReadPixels(0, 0, w, h, gl.GL_RGB, gl.GL_UNSIGNED_BYTE, raw)
                    im = Image.fromarray(np.frombuffer(raw, np.uint8).reshape(h, w, 3)[::-1].copy())
                    if a.gif_scale != 1.0:
                        im = im.resize((int(im.width * a.gif_scale), int(im.height * a.gif_scale)), Image.BILINEAR)
                    # palette (1 byte / pixel) right away: long runs no longer keep ~0.9 MB RGB per frame in memory
                    gif_frames.append(im.convert('P', palette=Image.ADAPTIVE, colors=128))
                    del raw
                    grab['now'] = False
            renderer.on_draw = draw_and_grab
    elif a.gif:
        raise SystemExit('--gif needs the render window')
    shutil.rmtree(map_dir, ignore_errors=True)          # gym (__init__) and the window (first render) have read it

    # ------------------------------------------------------------- loop
    hsim = sc['gym_timestep']
    ctrl_every = int(round(pl['control_dt'] / hsim))
    gif_every = max(1, int(round(1.0 / (a.gif_fps * hsim))))
    L = veh['lf'] + veh['lr']
    t, step = 0.0, 0
    u_req = np.zeros(2)
    log, first_hit = [], None
    prog_run, t_lap_run, stop_run = 0.0, None, False
    min_true_clear = np.inf
    wall0 = time.time()
    while not done and t < T and not stop_run:
        st = env.sim.agents[0].state          # [x, y, delta, v, psi, yaw_rate, beta]
        X, Y, psi, v = float(st[0]), float(st[1]), float(st[4]), float(st[3])
        if step % ctrl_every == 0:
            x_pl = np.array([X, Y, psi, v, float(st[6]), float(st[5]), float(st[2])])
            pred_err = None
            if log and log[-1].get('pred_next') is not None:      # planner's own 0.025 s prediction vs the gym
                pn = log[-1]['pred_next']
                pred_err = (math.hypot(X - pn[0], Y - pn[1]), v - pn[3])
            u_prev_cycle = u_req.copy()
            opp_pose = (float(obs['poses_x'][1]), float(obs['poses_y'][1]), float(obs['poses_theta'][1])) if oc else None
            out, info = driver.step(t, x_pl, obs['scans'][0], u_req, opp_pose)   # perception -> mode -> plan
            s_e, d_e, i0, mode, orow = info['s'], info['d'], info['i0'], info['mode'], info['opp']
            t_edt, t_mode = info['edt_ms'], info['mode_ms']
            if oc:
                orow['opp_v_true'] = float(env.sim.agents[1].state[3])
                vis['opp_pred'] = info['opp_pred']
            u_req = out['u'][0].copy()
            vis.update(traj=out['traj'], nominal=out['nominal_traj'], samples=out['sample_trajs'],
                       status=f"t={t:5.2f}s v={v:4.2f} mode={out['group'] if oc else mode['name']} {out['status']} "
                              f"{out['ms']:4.0f}ms"
                              + (f"  gap {orow['opp_gap']:+.1f} m" + ('  FOLLOW HOLD' if orow.get('follow_hold') else '')
                                 if oc else ''))
            if a.stop_after_lap is not None:              # progress along the line -> stop after the first lap
                if log:
                    prog_run += float(ref.ds_wrap(s_e, log[-1]['s']))
                if t_lap_run is None and prog_run >= ref.length:
                    t_lap_run = t
                if t_lap_run is not None and t >= t_lap_run + a.stop_after_lap:
                    stop_run = True
            log.append(dict(t=t, x=X, y=Y, v=v, s=s_e, d=d_e, status=out['status'], mode=mode['name'],
                            mode_info=mode['info'], ms=out['ms'], viol=out['viol'], plan_clear=out['clear_min'],
                            ess=out['ess'], n_feasible=out['n_feasible'], dreq=float(u_req[0]), areq=float(u_req[1]),
                            delta=float(st[2]), timing=dict(out['timing'], edt_ms=t_edt, mode_ms=t_mode),
                            plan_call_ms=info['plan_call_ms'], cycle_ms=info['cycle_ms'],
                            J=out['J'], pred_err=pred_err,
                            n_inclip=out.get('n_inclip', 0), n_vclip=out.get('n_vclip', 0),
                            n_vviol=out.get('n_vviol', 0), n_wviol=out.get('n_wviol', 0),
                            pred_next=out['traj'][1].copy(),
                            group=out['group'], **orow))
            if oc:          # opponent: scripted path (its speeds already include the speed factor)
                u_opp = np.array(opp_path.step(float(obs['poses_x'][1]), float(obs['poses_y'][1]),
                                               float(obs['poses_theta'][1]), float(obs['linear_vels_x'][1])))
        action = np.array([[u_req[0], u_req[1]]] + ([list(u_opp)] if oc else []))
        c, s_ = math.cos(psi), math.sin(psi)
        tc = min(_edt_lookup(true_edt, ox, oy, res, X + bx * c - by * s_, Y + bx * s_ + by * c) - 0.5 * res
                 for bx, by in planner.body)
        min_true_clear = min(min_true_clear, tc)
        if tc <= 0.0 and first_hit is None:
            first_hit = t
        obs, r, done, _ = env.step(action)
        t += r
        step += 1
        if not a.no_render and step % ctrl_every == 0:
            if a.gif and step % gif_every == 0 and t >= a.gif_t0 - 1e-9:
                grab['now'] = True
            env.render(mode='human')
            snapshot()
            if pb.pop('fresh', False):            # paused during this render: show this (newest) frame
                pb['idx'] = len(hist) - 1
            if pb['paused']:
                if pb['pending']:                 # stepping forward while paused: one more cycle simulated
                    pb['pending'] -= 1
                    pb['idx'] = len(hist) - 1
                if not pb['pending']:
                    paused_loop()

    # ------------------------------------------------------------- summary
    ms = np.array([r['ms'] for r in log[1:]])
    stat, mstat = {}, {}
    for r in log:
        stat[r['status']] = stat.get(r['status'], 0) + 1
        mstat[r['mode']] = mstat.get(r['mode'], 0) + 1
    dist = float(np.sum(ref.ds_wrap(np.diff([r['s'] for r in log]), 0.0)))
    passed = sum(1 for s_o in obs_s_ref if (s_o - log[0]['s']) % ref.length + 0.5 < dist)
    print('\n===== summary =====')
    print(f"sim {t:.2f}s (wall {time.time() - wall0:.1f}s), gym collision={bool(obs['collisions'][0])}, done={done}")
    print(f"distance driven along the raceline {dist:.1f} m, obstacles passed {passed}/{len(sc['obstacles'])}")
    if stk.get('allow_cur_viol'):
        print(f"current-violation allowance: {getattr(planner, 'n_cur_viol', 0)} planning cycles")
    print(f"speed mean {np.mean([r['v'] for r in log]):.2f} m/s, max {max(r['v'] for r in log):.2f} m/s")
    print(f"plans {len(log)}: modes {mstat}, output {stat}; max constraint violation {max(r['viol'] for r in log):.4f}")
    print(f"plan time ms: mean {ms.mean():.1f}  median {np.median(ms):.1f}  p95 {np.percentile(ms, 95):.1f}  max {ms.max():.1f}"
          f"  (first plan incl. numba JIT {log[0]['ms']:.0f} ms excluded); within {pl['control_dt'] * 1e3:.0f} ms: "
          f"{np.mean(ms <= pl['control_dt'] * 1e3) * 100:.0f} %")
    cyc = np.array([r['cycle_ms'] for r in log[1:]])    # distance field + mode + planning, first cycle (JIT) excluded
    tg = lambda k: np.mean([r['timing'].get(k, 0.0) for r in log[1:]])  # noqa: E731
    print(f"per control cycle (distance field + mode + planning): mean {cyc.mean():.1f}  median {np.median(cyc):.1f}  "
          f"p95 {np.percentile(cyc, 95):.1f}  max {cyc.max():.1f} ms; within {pl['control_dt'] * 1e3:.0f} ms: "
          f"{np.mean(cyc <= pl['control_dt'] * 1e3) * 100:.0f} %")
    print(f"  means: distance field {tg('edt_ms'):.2f}, mode {tg('mode_ms'):.2f}, samples {tg('sample_ms'):.2f}, "
          f"rollouts {tg('rollouts_ms'):.2f}, full re-runs {tg('rerun_ms'):.2f}, weights {tg('weights_ms'):.2f}, "
          f"check {tg('check_ms'):.2f} ms")
    print(f"MPPI effective sample size: median {np.median([r['ess'] for r in log]):.1f}; feasible samples per plan: median "
          f"{np.median([r['n_feasible'] for r in log]):.0f} / {planner.M}, plans with none {sum(r['n_feasible'] == 0 for r in log)}")
    pct = lambda k: 100.0 * np.mean([r[k] for r in log]) / planner.M  # noqa: E731
    print(f"samples per plan (mean %): feasible {pct('n_feasible'):.1f}, speed-bound violated {pct('n_vviol'):.1f}, "
          f"wall/obstacle violated {pct('n_wviol'):.1f}, speed-clipped {pct('n_vclip'):.1f}, input-bound clipped "
          f"{pct('n_inclip'):.1f}")
    print(f"true min clearance body<->walls/obstacles {min_true_clear:.3f} m (required 0.05), first contact: {first_hit}")
    pe = np.array([r['pred_err'] for r in log if r.get('pred_err') is not None])
    ig = getattr(planner, 'integration', {})
    if len(pe):
        print(f"1-step (0.025 s) prediction vs gym [{ig.get('model', 'dynamic')} {ig.get('method', 'rk2')} dt {ig.get('dt', planner.h):g}]: "
              f"position mean {pe[:, 0].mean() * 1e3:.2f} mm, max {pe[:, 0].max() * 1e3:.2f} mm; speed max {np.abs(pe[:, 1]).max():.4f} m/s")
    if planner.vprof.size:
        cum = np.concatenate([[0.0], np.cumsum(ref.ds_wrap(np.diff([r['s'] for r in log]), 0.0))])
        lap_i = np.nonzero(cum >= ref.length)[0]
        lap_t = f"{log[lap_i[0]]['t']:.2f} s (standing start)" if len(lap_i) else 'not completed'
        lap2_i = np.nonzero(cum >= 2 * ref.length)[0]
        if len(lap_i) and len(lap2_i):
            lap_t += f", second lap {log[lap2_i[0]]['t'] - log[lap_i[0]]['t']:.2f} s (flying)"
        vp = np.array([planner.vprof[int(round(r['s'] / ref.grid_ds)) % len(planner.vprof)] for r in log])
        vv = np.array([r['v'] for r in log])
        run = np.array([r['t'] for r in log]) > 3.0               # after the initial acceleration from rest
        print(f"speed profile: first lap {lap_t}; profile point-mass flying lap "
              f"{np.sum(ref.grid_ds / planner.vprof):.2f} s")
        if not run.any():
            run[:] = True                                          # very short run: use all samples
        print(f"  tracking (t > 3 s): v / v_profile mean {np.mean(vv[run] / vp[run]):.3f}, "
              f"v - v_profile mean {np.mean(vv[run] - vp[run]):+.2f} m/s, min {np.min(vv[run] - vp[run]):+.2f}, "
              f"max {np.max(vv[run] - vp[run]):+.2f}; within 0.5 m/s {np.mean(np.abs(vv[run] - vp[run]) < 0.5) * 100:.0f} %")
    ores = {}
    if oc:
        rel = [oc['gap']]                                          # opponent ahead (+) / behind (-) along the raceline
        for r0, r1 in zip(log[:-1], log[1:]):
            rel.append(rel[-1] + float(ref.ds_wrap(r1['opp_s'], r0['opp_s'])) - float(ref.ds_wrap(r1['s'], r0['s'])))
        rel = np.array(rel)
        lvl = np.diff(np.floor(-rel / ref.length))                # +1 each time the ego gets ahead (laps included)
        n_pass = int(np.sum(np.maximum(lvl, 0)))
        n_back = int(np.sum(np.maximum(-lvl, 0)))
        t_pass = [log[k + 1]['t'] for k in np.nonzero(lvl > 0)[0]]
        g = planner.opp_geom
        cc = []
        for r in log:                                              # 3-circle clearance between the two cars
            e = [(r['x'] + q * g[1] * math.cos(r['psi']), r['y'] + q * g[1] * math.sin(r['psi'])) for q in (-1, 0, 1)]
            o = [(r['opp_x'] + q * g[3] * math.cos(r['opp_th']), r['opp_y'] + q * g[3] * math.sin(r['opp_th'])) for q in (-1, 0, 1)]
            cc.append(min(math.hypot(a_[0] - b_[0], a_[1] - b_[1]) for a_ in e for b_ in o) - g[0] - g[2])
        vis_ = np.array([r['opp_visible'] for r in log])
        ope = np.array([r['opp_pos_err'] for r in log if 'opp_pos_err' in r])
        ve = np.array([r['opp_v_est'] - r['opp_v_true'] for r in log if 'opp_v_est' in r])
        he = np.array([r['opp_psi_err'] for r in log if 'opp_psi_err' in r])
        gst = {}
        for r in log:
            gst[r['group']] = gst.get(r['group'], 0) + 1
        if getattr(driver, 'follow_ctl', None) is not None:
            print(f"follow controller: {driver.follow_ctl.stats}")
        print(f"--- opponent (scripted path, speed {oc['speed_factor']} x profile, start {oc['gap']:+.1f} m ahead)")
        print(f"  overtakes completed {n_pass} incl. lapping (at t = {', '.join(f'{x:.2f}' for x in t_pass) or '-'} s), "
              f"re-passed by the opponent {n_back}; final gap opponent - ego {rel[-1]:+.2f} m along the raceline")
        print(f"  min clearance ego <-> opponent (3-circle model, conservative) {min(cc):.3f} m "
              f"(required {oc['clearance']}); opponent visible in {vis_.mean() * 100:.0f} % of the cycles")
        print(f"  chosen groups {gst}")
        if oc.get('pass_gap_factor'):
            gl_ = np.array([r['pass_gap_l'] for r in log if 'pass_gap_l' in r])
            gr_ = np.array([r['pass_gap_r'] for r in log if 'pass_gap_r' in r])
            print(f"  pass-gap check (>= {oc['pass_gap_factor']} x car width = {oc['pass_gap_factor'] * veh['width']:.3f} m): "
                  f"{len(gl_)} checks, left ok {np.mean(gl_ >= oc['pass_gap_factor'] * veh['width']) * 100 if len(gl_) else 0:.0f} %, "
                  f"right ok {np.mean(gr_ >= oc['pass_gap_factor'] * veh['width']) * 100 if len(gr_) else 0:.0f} %; "
                  f"follow holds ({oc['follow_hold']} s) started {driver.overtake.hold['n']}x, cycles in hold "
                  f"{sum(1 for r in log if r.get('follow_hold'))}")
        if len(ope):
            print(f"  estimate vs gym at the plan time: position err mean {ope.mean() * 100:.1f} cm (coasting incl.), "
                  f"speed err mean {np.abs(ve).mean():.3f} m/s max {np.abs(ve).max():.3f}, "
                  f"heading err (velocity dir. vs body yaw) mean {np.degrees(np.abs(he)).mean():.1f} deg")
        print(f"  opponent mean speed {np.mean([r['opp_v_true'] for r in log]):.2f} m/s")
        ores = dict(overtakes=n_pass, repassed=n_back, final_gap=float(rel[-1]), min_opp_clear=float(min(cc)))
    sfx = f'_{a.tag}' if a.tag else ''
    sm = cfg['sampling']
    print(f"[sampling] selection={sm.get('selection', 'mppi')}, sigma_delta={sm['sigma_delta']}, sigma_a={sm['sigma_a']}, "
          f"N={sm['n_samples']}, seed={sm['seed']}")
    os.makedirs('log', exist_ok=True)                      # per-run logs: out/log/out_log[_tag].npy
    np.save(os.path.join('log', f'out_log{sfx}.npy'), log, allow_pickle=True)
    if a.gif and gif_frames:
        pal = gif_frames                                   # already palette images (converted at capture)
        pal[0].save(a.gif, save_all=True, append_images=pal[1:], duration=int(1000 / a.gif_fps), loop=0, optimize=True)
        print(f'gif -> {os.path.abspath(a.gif)}  ({len(pal)} frames, {os.path.getsize(a.gif) / 1e6:.1f} MB)')
    if not a.no_plot:
        plot(log, oref, occ_true, res, ox, oy, sc['obstacles'], path=f'out_sampling{sfx}.png')
    if not a.no_render and not a.no_hold and bool(obs['collisions'][0]):
        hold_window()                         # summary / log / plots are already written
    vv = np.array([r['v'] for r in log])
    return dict(s0=sc['ego_s0'], t=t, collision=bool(obs['collisions'][0]), dist=dist, passed=passed,
                n_obs=len(sc['obstacles']), v_mean=float(vv.mean()), v_max=float(vv.max()), min_clear=float(min_true_clear),
                cyc_mean=float(cyc.mean()), cyc_p95=float(np.percentile(cyc, 95)),
                within=float(np.mean(cyc <= pl['control_dt'] * 1e3)), roll_ms=float(tg('rollouts_ms')),
                infeasible=int(stat.get('infeasible', 0)), plans=len(log),
                pred_pos_max=float(pe[:, 0].max()) if len(pe) else float('nan'),
                pred_pos_mean=float(pe[:, 0].mean()) if len(pe) else float('nan'), **ores)


def plot(log, ref, occ_true, res, ox, oy, obstacles, path='out_sampling.png'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t = np.array([r['t'] for r in log])
    fig = plt.figure(figsize=(15, 9))
    ax = fig.add_subplot(1, 2, 1)
    jj, ii = np.nonzero(occ_true)
    ax.scatter(ox + ii * res, oy + jj * res, s=0.2, c='k')
    ax.plot(ref.gx, ref.gy, 'k:', lw=.6)
    av = np.array([r['mode'] == 'avoid' for r in log])
    xy = np.array([[r['x'], r['y']] for r in log])
    ax.scatter(xy[~av, 0], xy[~av, 1], s=2, c='tab:green', label='ego, normal')
    ax.scatter(xy[av, 0], xy[av, 1], s=2, c='tab:orange', label='ego, avoid')
    if 'opp_x' in log[0]:
        ax.scatter([r['opp_x'] for r in log], [r['opp_y'] for r in log], s=1, c='m', alpha=.5, label='opponent')
        pz = np.array([[r['x'], r['y']] for r in log if r['group'] in ('pass_left', 'pass_right')]).reshape(-1, 2)
        ax.scatter(pz[:, 0], pz[:, 1], s=3, c='tab:blue', label='ego, pass group')
    for s, d, *_ in obstacles:
        cx, cy = ref.to_cartesian(s, d)
        ax.plot(cx, cy, 'rs', ms=4)
    ax.set_aspect('equal'); ax.legend(); ax.set_title('trajectory (red = obstacles)')
    rows = [('v [m/s]', 'v'), ('d from raceline [m]', 'd'), ('delta req / act [rad]', ('dreq', 'delta')),
            ('a req [m/s2]', 'areq'), ('plan time [ms]', 'ms')]
    for i, (lab, k) in enumerate(rows):
        a_ = fig.add_subplot(len(rows), 2, 2 * i + 2)
        for kk in (k if isinstance(k, tuple) else (k,)):
            a_.plot(t, [r[kk] for r in log], label=kk)
        a_.fill_between(t, 0, 1, where=av, color='tab:orange', alpha=.1, transform=a_.get_xaxis_transform())
        a_.set_ylabel(lab); a_.grid(alpha=.3); a_.legend(fontsize=7, loc='upper right')
    a_.set_xlabel('t [s]  (shaded = avoid mode)')
    fig.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)
    print(f'plot -> {os.path.abspath(path)}')


if __name__ == '__main__':
    main()
