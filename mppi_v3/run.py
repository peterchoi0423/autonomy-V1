#!/usr/bin/env python3
"""Sampling (MPPI) planner in the gym: static obstacles / opponent / free racing on a map from maps/<name>/.

map folder (maps/<name>/ of the team repo): map.png + map.yaml (gym map), waypoint csv (reference line + speed profile,
format  s; x; y; psi; kappa; vx; ax ; the planner uses x, y as its reference line and vx as speed target / limit).
Obstacles are 0.5 x 0.5 m boxes (or l x w) placed at (s, d) relative to that reference line.

    cd mppi_v3
    python run.py                                   # busan, OCP line (waypoint_ocp.csv), no obstacles, gym window
    python run.py --map berlin --waypoint waypoint.csv --no-render
    python run.py --waypoint waypoint.csv --obstacles "4.664,-0.015;19.094,0.274;37.932,0.057"
    python run.py --gif run.gif --sim-time 10       # gif / logs / plots -> out/
(config.yaml = planner settings, see there; the evaluated settings are in bench/variants.py, see README.md)
Per control cycle the ego stack is driver.Driver.step (LiDAR -> obstacle cells / distance field -> mode.py decision
-> planner.py); this file = simulator, opponent car (opponent.py), logging, summary, plots.
Window keys: SPACE pause / resume, while paused  <- / ->  one rendered frame (one control cycle) back / forward,
SHIFT + <- / ->  10 frames, HOME / END  oldest / newest kept frame (--history frames are kept);
-> on the newest frame simulates the next control cycle (stays paused), SHIFT + -> there = 10 cycles.
On a collision the window stays open (frames browsable as when paused) until you close it; --no-hold = exit at once.
Outputs (out/): log/out_log[_tag].npy, out_sampling[_tag].png, the gif. The gym map with the boxes is made in a temporary
folder each run and deleted after loading (not saved).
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

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
while not any(os.path.isdir(os.path.join(ROOT, m)) for m in ('maps', 'map')) and os.path.dirname(ROOT) != ROOT:
    ROOT = os.path.dirname(ROOT)                         # nearest folder above with maps/ (team repo) or map/
MAPS = os.path.join(ROOT, 'maps') if os.path.isdir(os.path.join(ROOT, 'maps')) else os.path.join(ROOT, 'map')
OUT = os.path.join(HERE, 'out')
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
from opponent import FollowTheGap  # noqa: E402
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
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='config.yaml', help='planner settings (relative: current dir, else this folder)')
    ap.add_argument('--map', default='busan', help='map folder name in maps/ (busan | berlin | long)')
    ap.add_argument('--waypoint', default='waypoint_ocp.csv',
                    help='reference line + speed profile file in the map folder (busan: waypoint_ocp.csv = OCP line, '
                         'waypoint.csv = FMTC raceline + point-mass profile)')
    ap.add_argument('--obstacles', default=None, metavar='"s,d[,l,w];..."',
                    help='static boxes at (s, d) on the reference line, l x w [m] (default 0.5 x 0.5); '
                         'overrides scenario.obstacles of the config')
    ap.add_argument('--obstacle-frame', default=None, metavar='CSV',
                    help='line file in the map folder in whose frame --obstacles (s, d) are given (default: the '
                         'reference line); e.g. waypoint.csv for the busan set A layouts with another reference')
    ap.add_argument('--nominal', default=None, metavar='CSV',
                    help='separate nominal line + speed profile (file in the map folder) for the sampling centre; '
                         'cost, speed bound and mode frame stay on --waypoint (sets planner.nominal_line)')
    ap.add_argument('--no-speed-clip', action='store_true', help='sampling.speed_clip off (speed-bound violators are discarded)')
    ap.add_argument('--twoscale', action='store_true',
                    help="teammate's TwoScale MPPI (twoscale_nom.py: warm-start group + PP group + other-gap group, "
                         'braking safety layer); uses the nominal line when --nominal is given')
    ap.add_argument('--warm-start', action='store_true',
                    help='textbook warm-started MPPI (warmstart_mppi.py): mean = last applied input sequence shifted, '
                         'one weighted average over all samples, blocks fixed in absolute time')
    ap.add_argument('--steer-delay', type=float, default=None, metavar='S',
                    help='model the simulator steering command delay in the planner rollouts (f1tenth_gym: 0.01 s = '
                         '2 x 5 ms steer_buffer); sets planner.steer_delay')
    ap.add_argument('--pass-warm', action='store_true',
                    help='passwarm.py: once a feasible plan past the obstacle is found (any side), continue it with a '
                         'textbook warm-started MPPI until the obstacle is passed')
    ap.add_argument('--pw-clear', type=float, default=None, metavar='C',
                    help='with --pass-warm: start the warm start only from a passing plan with min clearance >= C [m]')
    ap.add_argument('--pw-tail', choices=['hold', 'coast', 'pp', 'ppbrake'], default='hold',
                    help='with --pass-warm: appended last step of the shifted plan: hold the last input, (steer, 0), '
                         '(nominal pure-pursuit steering at the plan end, 0) or (that steering, full brake)')
    ap.add_argument('--pw-noise', type=float, default=1.0,
                    help='with --pass-warm: noise of the warm-started samples = this x the planner noise')
    ap.add_argument('--pw-sd', type=float, default=None, metavar='S',
                    help='with --pass-warm: steering noise of the warm-started samples [rad] (overrides --pw-noise for steering)')
    ap.add_argument('--stand-pick', action='store_true',
                    help='standpick.py: when the car stands and the chosen plan does not move off, apply the cheapest '
                         'feasible sample that does (speed >= 0.3 m/s after 0.25 s, >= 0.5 m in the 1 s plan)')
    ap.add_argument('--wp-nominal', action='store_true',
                    help='wpnom.py: avoid-mode nominal = pure pursuit on waypoints built from the map + observed obstacle '
                         '(only as much shift as needed, quintic ramps, lateral-acceleration speed caps)')
    ap.add_argument('--wp-path', action='store_true',
                    help='wppath.py: avoid-mode nominal = pure pursuit on a path searched every cycle through the free '
                         'space (DP on a Frenet lattice over the distance field: clearance, line offset, smoothness, '
                         'consistency; side and passing offset come out of the search)')
    ap.add_argument('--wp-simple', action='store_true',
                    help='wpsimple.py: avoid-mode nominal = pure pursuit on heuristic passing waypoints (per seen obstacle '
                         'one lateral requirement, slope-limited ramps from the line, clamped between the walls)')
    ap.add_argument('--wp-gap-check', action='store_true',
                    help='with --wp-simple: if the waypoints for the mode side fail the path check (body clearance < '
                         'planner clearance or curvature > 0.9 x vehicle limit), try the other sides and switch the mode '
                         'to a passing one (kept per obstacle)')
    ap.add_argument('--v-weight', type=float, default=None, metavar='W',
                    help='weight of the speed-tracking cost terms (sets sampling.v_weight; 1 = original cost)')
    ap.add_argument('--wp-cost', action='store_true',
                    help='with --wp-simple: avoid mode: lateral and heading cost terms relative to the waypoints of the '
                         'nominal instead of the reference line')
    ap.add_argument('--wp-cost-pw-off', action='store_true',
                    help='with --wp-cost: the waypoint cost is off in the cycles pass-warm plans itself')
    ap.add_argument('--wp-cost-pw-ey-off', action='store_true',
                    help='with --wp-cost: no lateral-offset cost in the cycles pass-warm plans itself')
    ap.add_argument('--wp-warm', action='store_true',
                    help='with --wp-simple: pass-warm elements in the waypoint planner (near an obstacle after a feasible '
                         'cycle: waypoint samples with half the noise + 30 %% warm-start samples around the shifted last '
                         'plan)')
    ap.add_argument('--warm-all', action='store_true',
                    help='with --wp-simple: warm-start samples (30 %% around the shifted last plan) in every cycle')
    ap.add_argument('--wp-commit-shift', action='store_true',
                    help='with --wp-gap-check: switching distance from the lateral shift the other side needs (the '
                         'waypoint ramp length + half car length + 0.1 m) instead of the fixed 1.5 m')
    ap.add_argument('--wp-opp', action='store_true',
                    help='with --wp-simple: overtake groups get waypoints (opponent prediction projected to one (s, d) '
                         'box; follow = static waypoints + speed cap, pass = static + box on its side, checked)')
    ap.add_argument('--follow-ctl', action='store_true',
                    help='overtake phase: follow = deterministic controller (own waypoints + gap keeping, checked), '
                         'MPPI only for the pass groups (follow_ctl.py)')
    ap.add_argument('--opp-pred-rl', type=float, default=None, metavar='LD',
                    help='opponent prediction: pure pursuit rollout to the reference line point LD [m] ahead at the '
                         'estimated speed (converges to the raceline) instead of CTRV (opponent_est.set_line)')
    ap.add_argument('--allow-cur-viol', action='store_true',
                    help='planner: if the current pose is already inside the static clearance, plans are judged against '
                         'that violation (not deeper) instead of all being infeasible (SamplingPlanner.with_allowance)')
    ap.add_argument('--gap-now', action='store_true',
                    help='pass-gap check: opponent band = its current lateral position +- half width instead of the '
                         'min-max over the 1 s prediction (mode.GAP_NOW)')
    ap.add_argument('--stop-after-lap', type=float, default=None,
                    help='end the run this many seconds after the first lap (overtake evaluation: 1.05)')
    ap.add_argument('--opp-path', default=None,
                    help='opponent follows this scripted closed path (csv x;y;v, absolute path; opponent_path.py, '
                         'analysis/opp_path_gen.py) by pure pursuit instead of follow the gap')
    ap.add_argument('--opp-mppi', action='store_true',
                    help='opponent driven by the same planner stack as the ego (speed profile x opponent.speed_factor, '
                         'its own perception and mode, blind to the ego) instead of follow the gap')
    ap.add_argument('--wp-groups', action='store_true',
                    help='with --wp-simple: two MPPI sample groups around the waypoints of the current sides and of the '
                         'opposite sides; the planner picks the group (side) by feasibility and cost')
    ap.add_argument('--wp-fit', action='store_true',
                    help='with --wp-simple: block steering of the nominal fitted to the waypoints by rollouts '
                         '(5 candidates per block + 2 refinements, this + next block) instead of pure pursuit')
    ap.add_argument('--wp-clothoid', action='store_true',
                    help='with --wp-nominal: wpnom_clo.py, nominal line -> clothoids through the mode\'s gap centre '
                         'beside the obstacle and 0.3 m behind it -> nominal line (made once the obstacle face is seen)')
    ap.add_argument('--wp-clo-noise', type=float, default=1.0, metavar='F',
                    help='with --wp-clothoid: sampling noise x F in the base-planner cycles that use the clothoid path')
    ap.add_argument('--wp-corridor', action='store_true',
                    help='with --wp-nominal: wpnom_side.py without the side check: the mode\'s gap, waypoints clamped '
                         'into its free corridor (walls + observed obstacle cells)')
    ap.add_argument('--wp-side-check', action='store_true',
                    help='with --wp-nominal: wpnom_side.py, the gap is chosen by the body clearance of both sides\' '
                         'waypoints against walls + observed obstacle cells (kept per obstacle)')
    ap.add_argument('--pw-no-slow', action='store_true',
                    help='with --pass-warm: reject low-progress, low-speed or early-braking warm starts (teammate guard)')
    ap.add_argument('--pw-view', action='store_true',
                    help='with --pass-warm: start the warm start only once both ends of the obstacle face (and the walls '
                         'beside them) have been seen (the lock_side view test, latched per obstacle)')
    ap.add_argument('--pw-pass', type=float, default=None, metavar='M',
                    help='with --pass-warm: a plan passes the obstacle only if it ends M [m] beyond the seen obstacle end '
                         '(default: end + mode.s_margin); that point is updated every cycle from the newly seen cells')
    ap.add_argument('--ws-keep', action='store_true',
                    help='with --warm-start: keep the shifted last plan unless the new average is feasible and cheaper; '
                         'no other-gap samples once the side is locked (use with --lock-side)')
    ap.add_argument('--ts-hold-tail', action='store_true',
                    help='with --twoscale: warm-start nominal = last plan shifted, last input repeated (no brake step)')
    ap.add_argument('--lock-side', action='store_true',
                    help='mode.lock_side on: keep the avoid side chosen when the obstacle face and the walls on both '
                         'sides were first seen, until the obstacle is passed')
    ap.add_argument('--no-render', action='store_true')
    ap.add_argument('--no-plot', action='store_true')
    ap.add_argument('--sim-time', type=float, default=None)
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
    ap.add_argument('--compare-sqp', action='store_true',
                    help='each cycle also solve the SQP MPC (examples/sqp_obstacle) from the same state/map/previous '
                         'input and draw its plan in red; the car still drives with the sampling plan')
    ap.add_argument('--s0', type=float, default=None, help='start position along the raceline [m] (overrides scenario.ego_s0)')
    ap.add_argument('--seed', type=int, default=None, help='MPPI noise seed (overrides sampling.seed)')
    ap.add_argument('--fallback-prev', action='store_true',
                    help='no feasible sample: continue the last applied plan shifted by one step (sets sampling.fallback_prev)')
    ap.add_argument('--fallback-brake', action='store_true',
                    help='no feasible sample: also try full braking candidates (sets sampling.fallback_brake)')
    ap.add_argument('--sqp-nominal', action='store_true',
                    help='with --compare-sqp: add the sampling planner\'s mode-based nominal input (pure pursuit on the '
                         'mode line + speed profile) to the SQP initial-guess candidates')
    ap.add_argument('--drive', choices=['sampling', 'sqp'], default='sampling',
                    help='with --compare-sqp: which planner\'s first input is applied to the car (the other one is '
                         'only computed and drawn). Colours stay: green = sampling, red = SQP')
    a = ap.parse_args()
    if getattr(a, 'stand_pick', False):                # sample capture before passwarm (its _rb0 is then this one)
        import standpick
        standpick.install_capture()
    if a.wp_simple:                                    # before passwarm: its base planner is then this one
        import wpsimple
        wpsimple.install()
        wpsimple.FIT = a.wp_fit
        wpsimple.CHECK = a.wp_gap_check
        wpsimple.GROUPS = a.wp_groups
        wpsimple.COST = a.wp_cost
        wpsimple.WARM = a.wp_warm
        wpsimple.WARM_ALL = a.warm_all
        wpsimple.COMMIT_SHIFT = a.wp_commit_shift
        wpsimple.OPP = a.wp_opp
    if a.wp_path:                                      # before passwarm: its base planner is then this one
        import wppath
        wppath.install()
    if a.wp_nominal:                                   # before passwarm: its base planner is then this one
        if getattr(a, 'wp_clothoid', False):
            import wpnom_clo                           # 4-point clothoid path once the obstacle face is seen
            wpnom_clo.NOISE_SCALE = float(getattr(a, 'wp_clo_noise', 1.0))
            wpnom_clo.install()
        elif getattr(a, 'wp_side_check', False) or getattr(a, 'wp_corridor', False):
            import wpnom_side                          # waypoints clamped into the corridor (+ gap chosen by clearance)
            wpnom_side.SIDE_CHECK = bool(getattr(a, 'wp_side_check', False))
            wpnom_side.install()
        else:
            import wpnom
            wpnom.install()
    if a.pass_warm:
        import passwarm
        passwarm.install()
        if getattr(a, 'wp_cost_pw_off', False) or getattr(a, 'wp_cost_pw_ey_off', False):
            import wpsimple
            wpsimple.PW_EY_OFF = bool(getattr(a, 'wp_cost_pw_ey_off', False))
            wpsimple.install_outer()
        passwarm.ACTIVATE_CLEAR = a.pw_clear
        passwarm.TAIL = a.pw_tail
        passwarm.WARM_NOISE = a.pw_noise
        passwarm.WARM_SD = a.pw_sd
        passwarm.REQUIRE_VIEW = a.pw_view
        passwarm.NO_SLOW = a.pw_no_slow
        passwarm.PASS_MARGIN = a.pw_pass
    if a.warm_start:
        import warmstart_mppi
        warmstart_mppi.install()
        warmstart_mppi.KEEP = a.ws_keep
    if a.twoscale:
        import twoscale_nom
        twoscale_nom.install()
        twoscale_nom.HOLD_TAIL = a.ts_hold_tail
    if getattr(a, 'stand_pick', False):                # after every other planner hook: wraps the final selection
        standpick.install_top()
    global BASE_MAP, WAYPOINTS
    mdir = os.path.join(MAPS, a.map)
    if not os.path.isdir(mdir):
        raise SystemExit(f'map folder {mdir} not found (available: {sorted(os.listdir(MAPS))})')
    BASE_MAP, WAYPOINTS = os.path.join(mdir, 'map'), os.path.join(mdir, a.waypoint)
    cfg_path = a.config if os.path.isabs(a.config) else (
        os.path.join(CWD0, a.config) if os.path.exists(os.path.join(CWD0, a.config)) else os.path.join(HERE, a.config))
    with open(cfg_path, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    cfg['planner']['speed_profile'] = WAYPOINTS             # the map's waypoint file also holds the speed profile
    if a.obstacles is not None:
        obs_ = []
        for item in filter(None, (t.strip() for t in a.obstacles.split(';'))):
            v_ = [float(q) for q in item.split(',')]
            obs_.append(v_ + [0.5, 0.5] if len(v_) == 2 else v_)
        cfg['scenario']['obstacles'] = obs_
    print(f'map {a.map}, reference {a.waypoint}, obstacles {cfg["scenario"]["obstacles"]}', flush=True)
    veh, pl, per, sc = cfg['vehicle'], cfg['planner'], cfg['perception'], cfg['scenario']
    T = a.sim_time or sc['sim_time']
    if a.s0 is not None:
        sc['ego_s0'] = a.s0
    if a.seed is not None:
        cfg['sampling']['seed'] = a.seed
    if getattr(a, 'v_weight', None) is not None:
        cfg['sampling']['v_weight'] = a.v_weight
    if a.fallback_prev:
        cfg['sampling']['fallback_prev'] = True
    if a.fallback_brake:
        cfg['sampling']['fallback_brake'] = True
    if a.nominal:
        pl['nominal_line'] = a.nominal
    if pl.get('nominal_line') and not os.path.isabs(pl['nominal_line']):
        pl['nominal_line'] = os.path.join(mdir, pl['nominal_line'])
    if a.no_speed_clip:
        cfg['sampling']['speed_clip'] = False
    if a.lock_side:
        cfg['mode']['lock_side'] = True
    if a.pass_warm and a.pw_view:
        cfg['mode']['view_test'] = True                  # mode.py: latched 'face seen' flag in the avoid mode
    if a.steer_delay is not None:
        cfg['planner']['steer_delay'] = a.steer_delay
    if pl.get('nominal_line'):
        print(f"nominal line {os.path.basename(pl['nominal_line'])}, speed_clip {cfg['sampling'].get('speed_clip')}",
              flush=True)

    ref = ReferenceLine(WAYPOINTS, BASE_MAP)                     # widths from the known (obstacle-free) map
    oref = ReferenceLine(os.path.join(mdir, a.obstacle_frame)) if a.obstacle_frame else ref   # frame of the boxes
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
    if a.drive == 'sqp' and not a.compare_sqp:
        raise SystemExit('--drive sqp needs --compare-sqp')
    planner = SamplingPlanner(cfg, ref)
    sqp = None
    if a.compare_sqp:
        from planner import SQPPlanner
        sqp = SQPPlanner(cfg, ref)            # same cfg -> same model, cost, constraints, speed profile
    oc = cfg.get('opponent')                                  # optional opponent car (follow the gap)
    n_ag = 2 if oc else 1
    env = gym.make('f110_gym:f110-v0', map=map_base, map_ext='.png',
                   num_agents=n_ag, timestep=sc['gym_timestep'], integrator=Integrator.RK4)
    for k in ('lf', 'lr', 'm', 'I', 'mu', 'C_Sf', 'C_Sr', 'h', 'width', 'length', 's_max', 'sv_max'):
        assert abs(env.params[k] - veh[k]) < 1e-9, f'{k} differs from gym default'
    angles = env.sim.agents[0].scan_angles
    driver = Driver(cfg, ref, planner, occ_static, wall_dist, res, ox, oy, angles)   # perception + mode + planner
    modes = driver.modes
    if a.allow_cur_viol:
        planner.allow_cur_viol = True
    if a.gap_now:
        import mode as _md
        _md.GAP_NOW = True
    if a.opp_pred_rl is not None and oc:
        vh = cfg['vehicle']
        driver.tracker.set_line(ref, a.opp_pred_rl, math.tan(float(vh['s_max'])) / (float(vh['lf']) + float(vh['lr'])))
    if a.follow_ctl and oc:
        from follow_ctl import FollowCtl
        driver.follow_ctl = FollowCtl(cfg)
    enable_accel_input(env, agent_idx=0)                      # ego only; the opponent keeps the speed input
    x0, y0 = ref.to_cartesian(sc['ego_s0'], 0.0)
    poses = [[float(x0), float(y0), float(ref.yaw(sc['ego_s0']))]]
    opp_mppi = bool(oc) and (a.opp_mppi or oc.get('driver') == 'mppi')
    if oc:
        so0 = sc['ego_s0'] + oc['gap']
        xo0, yo0 = ref.to_cartesian(so0, oc.get('d0', 0.0))
        poses.append([float(xo0), float(yo0), float(ref.yaw(so0))])
        ftg = FollowTheGap(angles, **oc.get('ftg', {}), steer_max=veh['s_max'])
    opp_path = None
    if oc and a.opp_path:           # the opponent: scripted path (centre line around the boxes), pure pursuit
        from opponent_path import PathOpponent
        P_ = np.loadtxt(a.opp_path, delimiter=';', comments='#')
        opp_path = PathOpponent(P_[:, 0], P_[:, 1], P_[:, 2], steer_max=veh['s_max'])
        print(f'opponent: scripted path {a.opp_path}', flush=True)
        u_opp = np.zeros(2)
        driver.s_hint_o = so0
    if opp_mppi:                    # the opponent: the ego's planner stack at speed_factor x the speed profile
        cfg_o = copy.deepcopy(cfg)
        cfg_o.pop('opponent', None)
        cfg_o['sampling']['seed'] = int(cfg['sampling'].get('seed', 0)) + 1
        opp_planner = SamplingPlanner(cfg_o, ref)
        if len(opp_planner.vprof):
            opp_planner.vprof = np.ascontiguousarray(opp_planner.vprof * float(oc['speed_factor']))
        if opp_planner.nom is not None:
            opp_planner.nom['vprof'] = np.ascontiguousarray(opp_planner.nom['vprof'] * float(oc['speed_factor']))
        opp_driver = Driver(cfg_o, ref, opp_planner, occ_static, wall_dist, res, ox, oy, angles)
        opp_driver.s_hint = so0
        if 'wpsimple' in sys.modules:                         # own waypoint state (not shared with the ego)
            st_o = sys.modules['wpsimple'].new_state()
            opp_planner._wps_state = st_o
            opp_driver.modes._wps_state = st_o
        enable_accel_input(env, agent_idx=1)
        print(f"opponent: same planner stack, speed profile x {oc['speed_factor']}, seed {cfg_o['sampling']['seed']}", flush=True)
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
            if fr.get('sqp') is not None:                                   # SQP MPC plan (comparison only)
                add_pts(e, fr['sqp'][:, :2], (255, 40, 40))
            if fr.get('opp_pred') is not None:                              # predicted opponent centre
                add_pts(e, fr['opp_pred'][::5, :2], (230, 60, 230))
            pts = fr['pts'] if pb['view'] else modes.pts
            if len(pts):
                near = pts[np.hypot(pts[:, 0] - cx / 50, pts[:, 1] - cy / 50) < 15]
                add_pts(e, near, (255, 150, 0) if sqp is not None else (255, 60, 60))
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
                             traj=cp('traj'), nominal=cp('nominal'), sqp=cp('sqp'), opp_pred=cp('opp_pred'),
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
            cmp = {}
            if sqp is not None:
                # SQP from the identical problem: same state, distance field, previous input, speed profile
                sqp.edt, sqp.eo = planner.edt, planner.eo
                ld = max(1.0, 0.3 * v)
                gx_, gy_ = ref.to_cartesian(s_e + ld, 0.0)
                rx, ry = X - veh['lr'] * math.cos(psi), Y - veh['lr'] * math.sin(psi)
                alpha = math.remainder(math.atan2(float(gy_) - ry, float(gx_) - rx) - psi, 2 * math.pi)
                out_q = sqp.plan(x_pl, u_prev_cycle, i0, math.atan2(2 * L * math.sin(alpha), ld),
                                 extra={'mppi_nominal': out['nominal_u']} if a.sqp_nominal else None)
                dev = np.hypot(*(out['traj'][:, :2] - out_q['traj'][:, :2]).T)
                cmp = dict(J_samp=out['J'], J_sqp=out_q['J'], viol_samp=out['viol'], viol_sqp=out_q['viol'],
                           sqp_status=out_q['status'], sqp_start=out_q['start'], sqp_ms=out_q['ms'],
                           traj_dev_max=float(dev.max()),
                           traj_dev_end=float(dev[-1]), du0=(out['u'][0] - out_q['u'][0]).copy(),
                           v_end_samp=float(out['traj'][-1, 3]), v_end_sqp=float(out_q['traj'][-1, 3]))
                vis['sqp'] = out_q['traj']
                if a.drive == 'sqp':
                    u_req = out_q['u'][0].copy()          # SQP drives; the sampling plan is only drawn
            vis.update(traj=out['traj'], nominal=out['nominal_traj'], samples=out['sample_trajs'],
                       status=f"t={t:5.2f}s v={v:4.2f} mode={out['group'] if oc else mode['name']} {out['status']} "
                              f"{out['ms']:4.0f}ms"
                              + (f"  gap {orow['opp_gap']:+.1f} m" + ('  FOLLOW HOLD' if orow.get('follow_hold') else '')
                                 if oc else '')
                              + (f"  J samp {cmp['J_samp']:.2f} / SQP(red) {cmp['J_sqp']:.2f}  driving: {a.drive}"
                                 if cmp else ''))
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
                            J=out['J'], pred_err=pred_err,
                            n_inclip=out.get('n_inclip', 0), n_vclip=out.get('n_vclip', 0),
                            n_vviol=out.get('n_vviol', 0), n_wviol=out.get('n_wviol', 0),
                            pred_next=(out_q if (sqp is not None and a.drive == 'sqp') else out)['traj'][1].copy(),
                            group=out['group'], **cmp, **orow))
            if opp_mppi:    # opponent: own planner on its own scan with the ego's returns removed (blind to the ego)
                so = env.sim.agents[1].state
                x_o = np.array([float(so[0]), float(so[1]), float(so[4]), float(so[3]), float(so[6]), float(so[5]), float(so[2])])
                sc1 = np.array(obs['scans'][1], float)
                hx_ = x_o[0] + sc1 * np.cos(x_o[2] + angles)
                hy_ = x_o[1] + sc1 * np.sin(x_o[2] + angles)
                sc1[np.hypot(hx_ - X, hy_ - Y) < oc['scan_exclude_r']] = 30.0
                out_o, info_o = opp_driver.step(t, x_o, sc1, u_opp, None)
                u_opp = out_o['u'][0].copy()
                log[-1].update(opp_status=out_o['status'], opp_mode=info_o['mode']['name'])
            elif opp_path is not None:      # opponent: scripted path (its speeds already include the factor)
                u_opp = np.array(opp_path.step(float(obs['poses_x'][1]), float(obs['poses_y'][1]),
                                               float(obs['poses_theta'][1]), float(obs['linear_vels_x'][1])))
            elif oc:        # opponent: follow the gap on its own scan, speed = factor x ego speed profile there
                vp_o = planner.vprof[int(round(driver.s_hint_o / ref.grid_ds)) % len(planner.vprof)]
                u_opp = np.array([ftg.plan(obs['scans'][1]), oc['speed_factor'] * vp_o])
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
    if a.allow_cur_viol:
        print(f"current-violation allowance: {getattr(planner, 'n_cur_viol', 0)} planning cycles")
    print(f"speed mean {np.mean([r['v'] for r in log]):.2f} m/s, max {max(r['v'] for r in log):.2f} m/s")
    print(f"plans {len(log)}: modes {mstat}, output {stat}; max constraint violation {max(r['viol'] for r in log):.4f}")
    print(f"plan time ms: mean {ms.mean():.1f}  median {np.median(ms):.1f}  p95 {np.percentile(ms, 95):.1f}  max {ms.max():.1f}"
          f"  (first plan incl. numba JIT {log[0]['ms']:.0f} ms excluded); within {pl['control_dt'] * 1e3:.0f} ms: "
          f"{np.mean(ms <= pl['control_dt'] * 1e3) * 100:.0f} %")
    cyc = np.array([r['ms'] + r['timing']['edt_ms'] + r['timing']['mode_ms'] for r in log[1:]])
    tg = lambda k: np.mean([r['timing'].get(k, 0.0) for r in log[1:]])  # noqa: E731
    print(f"per control cycle (distance field + mode + plan): mean {cyc.mean():.1f}  median {np.median(cyc):.1f}  "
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
        print(f"--- opponent ({'same planner stack' if opp_mppi else ('scripted path' if opp_path is not None else 'follow the gap')}, speed {oc['speed_factor']} x profile, start {oc['gap']:+.1f} m ahead)")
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
    if sqp is not None:
        rows = [r for r in log[1:] if 'J_sqp' in r]
        tol = planner.feas_tol
        fs = np.array([r['viol_samp'] <= tol for r in rows]); fq = np.array([r['viol_sqp'] <= tol for r in rows])
        Js = np.array([r['J_samp'] for r in rows]); Jq = np.array([r['J_sqp'] for r in rows])
        both = fs & fq
        dJ = (Js - Jq)[both]
        dev = np.array([r['traj_dev_max'] for r in rows]); dev_end = np.array([r['traj_dev_end'] for r in rows])
        du = np.array([r['du0'] for r in rows])
        qst = {}
        for r in rows:
            k = r['sqp_status'].split(':')[0]
            qst[k] = qst.get(k, 0) + 1
        roles = ('driving', 'shadow') if a.drive == 'sampling' else ('shadow', 'driving')
        print(f'--- sampling ({roles[0]}, green) vs SQP MPC ({roles[1]}, red): same state / map / previous input / cost')
        if a.drive == 'sqp':
            print('    (the "plans / output / plan time / ESS" lines above describe the sampling planner, which only '
                  'shadowed; speed, distance, clearance and collision are those of the SQP-driven car)')
        print(f'  constraint-satisfying plans: sampling {fs.mean() * 100:.1f} %, SQP {fq.mean() * 100:.1f} %;  SQP outputs {qst}')
        print(f'  cost J (lower = better), cycles where both are feasible ({both.sum()}): SQP lower in {np.mean(dJ > 0) * 100:.0f} %, '
              f'J_samp - J_sqp mean {dJ.mean():+.3f}, median {np.median(dJ):+.3f}  (J_samp mean {Js[both].mean():.3f}, '
              f'J_sqp mean {Jq[both].mean():.3f})')
        for mname in ('normal', 'avoid'):
            msk = np.array([r['mode'] == mname for r in rows]) & both
            if msk.any():
                print(f'    {mname:6s}: SQP lower in {np.mean((Js - Jq)[msk] > 0) * 100:.0f} %, J_samp - J_sqp mean {(Js - Jq)[msk].mean():+.3f}')
        print(f'  plan difference: max position gap over the 1 s horizon mean {dev.mean():.3f} m (p95 {np.percentile(dev, 95):.3f}), '
              f'end-point gap mean {dev_end.mean():.3f} m; first input |d delta| mean {np.abs(du[:, 0]).mean():.3f} rad, '
              f'|d a| mean {np.abs(du[:, 1]).mean():.2f} m/s^2')
        print(f'  planned speed after 1 s: sampling - SQP mean '
              f"{np.mean([r['v_end_samp'] - r['v_end_sqp'] for r in rows]):+.2f} m/s;  SQP plan time mean "
              f"{np.mean([r['sqp_ms'] for r in rows]):.1f} ms")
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
        if sqp is not None:
            plot_compare(log, planner.feas_tol, path=f'out_compare{sfx}.png')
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


def plot_compare(log, tol, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = [r for r in log[1:] if 'J_sqp' in r]
    t = np.array([r['t'] for r in rows])
    av = np.array([r['mode'] == 'avoid' for r in rows])
    fig, ax = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    ax[0].plot(t, [r['J_samp'] for r in rows], 'g', lw=1, label='sampling (driven)')
    ax[0].plot(t, [r['J_sqp'] for r in rows], 'r', lw=1, label='SQP MPC (shadow)')
    ax[0].set_ylabel('cost J'); ax[0].legend(fontsize=8)
    ax[1].plot(t, [r['J_samp'] - r['J_sqp'] if r['viol_samp'] <= tol and r['viol_sqp'] <= tol else np.nan
                   for r in rows], 'k', lw=1)
    ax[1].axhline(0, color='gray', lw=.5)
    ax[1].set_ylabel('J_samp - J_sqp\n(>0: SQP better)')
    ax[2].plot(t, [r['traj_dev_max'] for r in rows], label='max gap over horizon')
    ax[2].plot(t, [r['traj_dev_end'] for r in rows], label='gap at 1 s')
    ax[2].set_ylabel('plan position gap [m]'); ax[2].legend(fontsize=8)
    ax[3].plot(t, [r['du0'][0] for r in rows], label='d delta_req [rad]')
    ax[3].plot(t, [r['du0'][1] / 6.0 for r in rows], label='d a_req / 6')
    ax[3].set_ylabel('first input\nsampling - SQP'); ax[3].legend(fontsize=8); ax[3].set_xlabel('t [s]  (shaded = avoid mode)')
    for a_ in ax:
        a_.grid(alpha=.3)
        a_.fill_between(t, 0, 1, where=av, color='tab:orange', alpha=.1, transform=a_.get_xaxis_transform())
    fig.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)
    print(f'plot -> {os.path.abspath(path)}')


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
