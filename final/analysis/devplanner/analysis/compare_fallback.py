#!/usr/bin/env python3
"""Failure layouts with the no-feasible-sample fallbacks of the planner (sampling.fallback_prev / fallback_brake).

Variants (everything else = config.yaml, seed 0, map ifac_2026 + waypoint_raceline.csv like the original failures):
  base       : least-violating sample (previous behaviour)
  prev       : continue the last applied plan shifted by one step (+ full-brake tail) while it stays feasible
  prev_brake : prev + full-braking candidates (current steering / nominal steering)
  base_wider / prev_wider : base / prev with mode.side_rule = wider (avoid through the wider gap, the old rule)
One run.py process per layout and variant; the summary lines are parsed.

    cd sampling_obstacle/analysis
    python compare_fallback.py                      # all layouts, all variants
    python compare_fallback.py --layouts 8 28 --variants base prev
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from analyze_failures import load_layouts  # noqa: E402

VARIANTS = {'base': dict(fallback_prev=False, fallback_brake=False),
            'prev': dict(fallback_prev=True, fallback_brake=False),
            'prev_brake': dict(fallback_prev=True, fallback_brake=True),
            # *_wider: avoid side = the wider gap (mode.side_rule before 'closer' became the default)
            'base_wider': dict(fallback_prev=False, fallback_brake=False, _mode=dict(side_rule='wider')),
            'prev_wider': dict(fallback_prev=True, fallback_brake=False, _mode=dict(side_rule='wider')),
            # explicit side rules (independent of the config default)
            'prev_closer': dict(fallback_prev=True, fallback_brake=False, _mode=dict(side_rule='closer')),
            'prev_ego': dict(fallback_prev=True, fallback_brake=False, _mode=dict(side_rule='ego')),
            # separate nominal line (2026-11-28): reference / cost / speed bound = optimal OCP line (waypoint.csv),
            # boxes placed by the set A (s, d) on the FMTC raceline (same positions as for the variants above)
            'ocp_base': dict(fallback_prev=True, fallback_brake=False, _mode=dict(side_rule='ego'),
                             _waypoint='waypoint.csv', _args=['--obstacle-frame', 'waypoint_raceline.csv']),
            'ocp_noclip': dict(fallback_prev=True, fallback_brake=False, _mode=dict(side_rule='ego'),
                               _waypoint='waypoint.csv',
                               _args=['--obstacle-frame', 'waypoint_raceline.csv', '--no-speed-clip']),
            'ocp_x08': dict(fallback_prev=True, fallback_brake=False, _mode=dict(side_rule='ego'),
                            _waypoint='waypoint.csv',
                            _args=['--obstacle-frame', 'waypoint_raceline.csv', '--no-speed-clip',
                                   '--nominal', 'waypoint_nominal_x08.csv']),
            'ocp_m1': dict(fallback_prev=True, fallback_brake=False, _mode=dict(side_rule='ego'),
                           _waypoint='waypoint.csv',
                           _args=['--obstacle-frame', 'waypoint_raceline.csv', '--no-speed-clip',
                                  '--nominal', 'waypoint_nominal_m1.csv']),
            # side locked once the obstacle face + both side walls are seen (mode.lock_side, 2026-11-29)
            'prev_ego_lock': dict(fallback_prev=True, fallback_brake=False, _mode=dict(side_rule='ego', lock_side=True)),
            'ocp_x08_lock': dict(fallback_prev=True, fallback_brake=False, _mode=dict(side_rule='ego', lock_side=True),
                                 _waypoint='waypoint.csv',
                                 _args=['--obstacle-frame', 'waypoint_raceline.csv', '--no-speed-clip',
                                        '--nominal', 'waypoint_nominal_x08.csv']),
            # teammate's TwoScale MPPI (twoscale_nom.py) on the v2 line (= their experiment) and on the nominal split
            'ts_v2': dict(fallback_prev=True, fallback_brake=False, _mode=dict(side_rule='ego'), _args=['--twoscale']),
            'ts_x08': dict(fallback_prev=True, fallback_brake=False, _mode=dict(side_rule='ego'), _waypoint='waypoint.csv',
                           _args=['--twoscale', '--obstacle-frame', 'waypoint_raceline.csv', '--no-speed-clip',
                                  '--nominal', 'waypoint_nominal_x08.csv']),
            'ws_x08': dict(fallback_prev=True, fallback_brake=False, _mode=dict(side_rule='ego'), _waypoint='waypoint.csv',
                           _args=['--warm-start', '--obstacle-frame', 'waypoint_raceline.csv', '--no-speed-clip',
                                  '--nominal', 'waypoint_nominal_x08.csv']),
            # step 0 (2026-11-29): the separation alone on the v2 line - cost / speed bound / mode frame = FMTC line
            # (waypoint_raceline.csv, as v2), nominal = same path at 0.8 x its speed, speed clip off
            'fmtc_x08': dict(fallback_prev=True, fallback_brake=False, _mode=dict(side_rule='ego'),
                             _args=['--no-speed-clip', '--nominal', 'waypoint_nominal_fmtc_x08.csv']),
            # x0.8 nominal split + pass-and-keep warm start (passwarm.py, user design 2026-11-29)
            'pw_x08': dict(fallback_prev=True, fallback_brake=False, _mode=dict(side_rule='ego'), _waypoint='waypoint.csv',
                           _args=['--pass-warm', '--obstacle-frame', 'waypoint_raceline.csv', '--no-speed-clip',
                                  '--nominal', 'waypoint_nominal_x08.csv']),
            # pass-warm: start only from a plan with clearance >= 0.07, tail (steer, 0), warm noise x0.5 (no delay model)
            'pw7_x08': dict(fallback_prev=True, fallback_brake=False, _mode=dict(side_rule='ego'), _waypoint='waypoint.csv',
                            _args=['--pass-warm', '--pw-clear', '0.07', '--pw-tail', 'coast', '--pw-noise', '0.5',
                                   '--obstacle-frame', 'waypoint_raceline.csv', '--no-speed-clip',
                                   '--nominal', 'waypoint_nominal_x08.csv']),
            'pw5_x08': dict(fallback_prev=True, fallback_brake=False, _mode=dict(side_rule='ego'), _waypoint='waypoint.csv',
                            _args=['--pass-warm', '--pw-clear', '0.05', '--pw-tail', 'coast', '--pw-noise', '0.5',
                                   '--obstacle-frame', 'waypoint_raceline.csv', '--no-speed-clip',
                                   '--nominal', 'waypoint_nominal_x08.csv']),
            'pw5s_x08': dict(fallback_prev=True, fallback_brake=False, _mode=dict(side_rule='ego'), _waypoint='waypoint.csv',
                             _args=['--pass-warm', '--pw-clear', '0.05', '--pw-tail', 'coast', '--pw-noise', '0.5',
                                    '--pw-sd', '0.05', '--obstacle-frame', 'waypoint_raceline.csv', '--no-speed-clip',
                                    '--nominal', 'waypoint_nominal_x08.csv']),
            # one factor each: pw5s + view requirement only / pw5s + 'passed' = seen end + 1.0 m (updated) only
            'pw5s_view': dict(fallback_prev=True, fallback_brake=False, _mode=dict(side_rule='ego'), _waypoint='waypoint.csv',
                              _args=['--pass-warm', '--pw-clear', '0.05', '--pw-tail', 'coast', '--pw-noise', '0.5',
                                     '--pw-sd', '0.05', '--pw-view', '--obstacle-frame',
                                     'waypoint_raceline.csv', '--no-speed-clip', '--nominal', 'waypoint_nominal_x08.csv']),
            'pw5s_pass': dict(fallback_prev=True, fallback_brake=False, _mode=dict(side_rule='ego'), _waypoint='waypoint.csv',
                              _args=['--pass-warm', '--pw-clear', '0.05', '--pw-tail', 'coast', '--pw-noise', '0.5',
                                     '--pw-sd', '0.05', '--pw-pass', '1.0', '--obstacle-frame',
                                     'waypoint_raceline.csv', '--no-speed-clip', '--nominal', 'waypoint_nominal_x08.csv']),
            'pw5s_pass05': dict(fallback_prev=True, fallback_brake=False, _mode=dict(side_rule='ego'), _waypoint='waypoint.csv',
                                _args=['--pass-warm', '--pw-clear', '0.05', '--pw-tail', 'coast', '--pw-noise', '0.5',
                                       '--pw-sd', '0.05', '--pw-pass', '0.5', '--obstacle-frame',
                                       'waypoint_raceline.csv', '--no-speed-clip', '--nominal', 'waypoint_nominal_x08.csv']),
            'pw5sv05_x08': dict(fallback_prev=True, fallback_brake=False, _mode=dict(side_rule='ego'), _waypoint='waypoint.csv',
                                _args=['--pass-warm', '--pw-clear', '0.05', '--pw-tail', 'coast', '--pw-noise', '0.5',
                                       '--pw-sd', '0.05', '--pw-view', '--pw-pass', '0.5', '--obstacle-frame',
                                       'waypoint_raceline.csv', '--no-speed-clip', '--nominal', 'waypoint_nominal_x08.csv']),
            # 2026-12-03 avoid nominal = waypoint pure pursuit (wpnom.py, --wp-nominal) on v2 / ns / view+0.5 / ns+view+0.5
            'v2_wp': dict(fallback_prev=True, fallback_brake=False, _mode=dict(side_rule='ego'), _args=['--wp-nominal']),
            'pw5s_wp': dict(fallback_prev=True, fallback_brake=False, _mode=dict(side_rule='ego'), _waypoint='waypoint.csv',
                            _args=['--wp-nominal', '--pass-warm', '--pw-clear', '0.05', '--pw-tail', 'coast',
                                   '--pw-noise', '0.5', '--pw-sd', '0.05', '--obstacle-frame', 'waypoint_raceline.csv',
                                   '--no-speed-clip', '--nominal', 'waypoint_nominal_x08.csv']),
            'pw5s_ns_wp': dict(fallback_prev=True, fallback_brake=False, _mode=dict(side_rule='ego'), _waypoint='waypoint.csv',
                               _args=['--wp-nominal', '--pass-warm', '--pw-clear', '0.05', '--pw-tail', 'coast',
                                      '--pw-noise', '0.5', '--pw-sd', '0.05', '--pw-no-slow', '--obstacle-frame',
                                      'waypoint_raceline.csv', '--no-speed-clip', '--nominal', 'waypoint_nominal_x08.csv']),
            'pw5sv05_wp': dict(fallback_prev=True, fallback_brake=False, _mode=dict(side_rule='ego'), _waypoint='waypoint.csv',
                               _args=['--wp-nominal', '--pass-warm', '--pw-clear', '0.05', '--pw-tail', 'coast',
                                      '--pw-noise', '0.5', '--pw-sd', '0.05', '--pw-view', '--pw-pass', '0.5',
                                      '--obstacle-frame', 'waypoint_raceline.csv', '--no-speed-clip', '--nominal',
                                      'waypoint_nominal_x08.csv']),
            'pw5s_nsv05_wp': dict(fallback_prev=True, fallback_brake=False, _mode=dict(side_rule='ego'),
                                  _waypoint='waypoint.csv',
                                  _args=['--wp-nominal', '--pass-warm', '--pw-clear', '0.05', '--pw-tail', 'coast',
                                         '--pw-noise', '0.5', '--pw-sd', '0.05', '--pw-no-slow', '--pw-view', '--pw-pass',
                                         '0.5', '--obstacle-frame', 'waypoint_raceline.csv', '--no-speed-clip',
                                         '--nominal', 'waypoint_nominal_x08.csv']),
            # teammate's --pw-no-slow guard (warm-start branch b869a0a) on pw5s, + view, + view + pass 0.5 m
            'pw5s_ns_x08': dict(fallback_prev=True, fallback_brake=False, _mode=dict(side_rule='ego'), _waypoint='waypoint.csv',
                                _args=['--pass-warm', '--pw-clear', '0.05', '--pw-tail', 'coast', '--pw-noise', '0.5',
                                       '--pw-sd', '0.05', '--pw-no-slow', '--obstacle-frame',
                                       'waypoint_raceline.csv', '--no-speed-clip', '--nominal', 'waypoint_nominal_x08.csv']),
            'pw5s_nsv_x08': dict(fallback_prev=True, fallback_brake=False, _mode=dict(side_rule='ego'), _waypoint='waypoint.csv',
                                 _args=['--pass-warm', '--pw-clear', '0.05', '--pw-tail', 'coast', '--pw-noise', '0.5',
                                        '--pw-sd', '0.05', '--pw-no-slow', '--pw-view', '--obstacle-frame',
                                        'waypoint_raceline.csv', '--no-speed-clip', '--nominal', 'waypoint_nominal_x08.csv']),
            'pw5s_nsv05_x08': dict(fallback_prev=True, fallback_brake=False, _mode=dict(side_rule='ego'), _waypoint='waypoint.csv',
                                   _args=['--pass-warm', '--pw-clear', '0.05', '--pw-tail', 'coast', '--pw-noise', '0.5',
                                          '--pw-sd', '0.05', '--pw-no-slow', '--pw-view', '--pw-pass', '0.5', '--obstacle-frame',
                                          'waypoint_raceline.csv', '--no-speed-clip', '--nominal', 'waypoint_nominal_x08.csv']),
            # pw5sv05 with the appended tail step = nominal PP steering at the plan end (A: accel 0, B: full brake)
            'pw5sv05_pp': dict(fallback_prev=True, fallback_brake=False, _mode=dict(side_rule='ego'), _waypoint='waypoint.csv',
                               _args=['--pass-warm', '--pw-clear', '0.05', '--pw-tail', 'pp', '--pw-noise', '0.5',
                                      '--pw-sd', '0.05', '--pw-view', '--pw-pass', '0.5', '--obstacle-frame',
                                      'waypoint_raceline.csv', '--no-speed-clip', '--nominal', 'waypoint_nominal_x08.csv']),
            'pw5sv05_ppb': dict(fallback_prev=True, fallback_brake=False, _mode=dict(side_rule='ego'), _waypoint='waypoint.csv',
                                _args=['--pass-warm', '--pw-clear', '0.05', '--pw-tail', 'ppbrake', '--pw-noise', '0.5',
                                       '--pw-sd', '0.05', '--pw-view', '--pw-pass', '0.5', '--obstacle-frame',
                                       'waypoint_raceline.csv', '--no-speed-clip', '--nominal', 'waypoint_nominal_x08.csv']),
            # pw5s + start only after the face ends / side walls were seen + 'passed' = seen end + 1.0 m (updated)
            'pw5sv_x08': dict(fallback_prev=True, fallback_brake=False, _mode=dict(side_rule='ego'), _waypoint='waypoint.csv',
                              _args=['--pass-warm', '--pw-clear', '0.05', '--pw-tail', 'coast', '--pw-noise', '0.5',
                                     '--pw-sd', '0.05', '--pw-view', '--pw-pass', '1.0', '--obstacle-frame',
                                     'waypoint_raceline.csv', '--no-speed-clip', '--nominal', 'waypoint_nominal_x08.csv']),
            # the same two with the simulator steering delay (10 ms) modelled in the planner rollouts
            'x08_sd': dict(fallback_prev=True, fallback_brake=False, _mode=dict(side_rule='ego'), _waypoint='waypoint.csv',
                           _args=['--steer-delay', '0.01', '--obstacle-frame', 'waypoint_raceline.csv', '--no-speed-clip',
                                  '--nominal', 'waypoint_nominal_x08.csv']),
            'pw_x08_sd': dict(fallback_prev=True, fallback_brake=False, _mode=dict(side_rule='ego'), _waypoint='waypoint.csv',
                              _args=['--pass-warm', '--steer-delay', '0.01', '--obstacle-frame', 'waypoint_raceline.csv',
                                     '--no-speed-clip', '--nominal', 'waypoint_nominal_x08.csv']),
            # warm start that keeps a found solution + side locked once fully seen (user goal 2026-11-29)
            'wsk_x08': dict(fallback_prev=True, fallback_brake=False, _mode=dict(side_rule='ego', lock_side=True),
                            _waypoint='waypoint.csv',
                            _args=['--warm-start', '--ws-keep', '--obstacle-frame', 'waypoint_raceline.csv',
                                   '--no-speed-clip', '--nominal', 'waypoint_nominal_x08.csv']),
            'ts_x08_hold': dict(fallback_prev=True, fallback_brake=False, _mode=dict(side_rule='ego'),
                                _waypoint='waypoint.csv',
                                _args=['--twoscale', '--ts-hold-tail', '--obstacle-frame', 'waypoint_raceline.csv',
                                       '--no-speed-clip', '--nominal', 'waypoint_nominal_x08.csv']),
            # same + steering noise 0.2 -> 0.1 rad (sampling.sigma_delta)
            'ocp_x08_lock_sd01': dict(fallback_prev=True, fallback_brake=False, sigma_delta=0.1,
                                      _mode=dict(side_rule='ego', lock_side=True), _waypoint='waypoint.csv',
                                      _args=['--obstacle-frame', 'waypoint_raceline.csv', '--no-speed-clip',
                                             '--nominal', 'waypoint_nominal_x08.csv'])}
# 2026-12-06 teammate setting + standstill pick (standpick.py, --stand-pick)
VARIANTS['pw5s_ns_sp'] = dict(VARIANTS['pw5s_ns_x08'], _args=VARIANTS['pw5s_ns_x08']['_args'] + ['--stand-pick'])
# 2026-12-03 waypoint nominal after the ramp re-plan fix (wpnom.REPLAN): same arguments, new result files (_wp2)
for _v in ('pw5s_wp', 'pw5s_ns_wp', 'pw5sv05_wp', 'pw5s_nsv05_wp'):
    VARIANTS[_v + '2'] = VARIANTS[_v]
    # + gap chosen by the waypoints' wall / obstacle clearance (wpnom_side.py, --wp-side-check)
    VARIANTS[_v + 'sc'] = dict(VARIANTS[_v], _args=VARIANTS[_v]['_args'] + ['--wp-side-check'])
    # + corridor clamp only, the mode's gap (--wp-corridor)
    VARIANTS[_v + 'cc'] = dict(VARIANTS[_v], _args=VARIANTS[_v]['_args'] + ['--wp-corridor'])
    # + 4-point clothoid path through the mode's gap centre (--wp-clothoid)
    VARIANTS[_v + 'clo'] = dict(VARIANTS[_v], _args=VARIANTS[_v]['_args'] + ['--wp-clothoid'])
    # + half the sampling noise (steering and accel) around the clothoid (--wp-clo-noise 0.5)
    VARIANTS[_v + 'clon'] = dict(VARIANTS[_v], _args=VARIANTS[_v]['_args'] + ['--wp-clothoid', '--wp-clo-noise', '0.5'])

# 2026-12-06 searched passing path as the avoid-mode nominal (wppath.py, --wp-path) on three bases:
# v2 (FMTC raceline line / cost / bound), fmtc_x08 (+ x0.8 nominal), ocp_x08 (optimal OCP cost line + x0.8 nominal)
for _v in ('prev_ego', 'fmtc_x08', 'ocp_x08'):
    VARIANTS[_v + '_wpp'] = dict(VARIANTS[_v], _args=VARIANTS[_v].get('_args', []) + ['--wp-path'])
VARIANTS['v2_wpp'] = VARIANTS['prev_ego_wpp']

# 2026-12-06 teammate setting pw5s_ns_x08 + heuristic passing waypoints as the avoid nominal (wpsimple.py, --wp-simple)
VARIANTS['pw5s_ns_x08_wps'] = dict(VARIANTS['pw5s_ns_x08'], _args=VARIANTS['pw5s_ns_x08']['_args'] + ['--wp-simple'])
# + block steering fitted to the waypoints by rollouts (C1, --wp-fit) instead of pure pursuit
VARIANTS['pw5s_ns_x08_wpsf'] = dict(VARIANTS['pw5s_ns_x08'], _args=VARIANTS['pw5s_ns_x08']['_args'] + ['--wp-simple', '--wp-fit'])
# + side switched when the waypoints for the mode's side fail the path check (--wp-gap-check)
VARIANTS['pw5s_ns_x08_wpsfg'] = dict(VARIANTS['pw5s_ns_x08_wpsf'],
                                     _args=VARIANTS['pw5s_ns_x08_wpsf']['_args'] + ['--wp-gap-check'])
# 2026-12-06 gap check C: far (> 1 m) fail < planner clearance or kappa >= 2, near: fail < 0.03 or kappa > 1.35,
# pass >= planner clearance (kappa < 2 far / <= 0.9 x 1.35 near), switching only >= max(1.5 m, 0.5 s x v) before
# the obstacle, 'all opposite' first; 2nd+ obstacles: side the path moves less for (no normal-ray wall band test)
VARIANTS['pw5s_ns_x08_wpsfg2'] = dict(VARIANTS['pw5s_ns_x08_wpsfg'])
# 2026-12-06 side picked by MPPI sample groups (current sides / opposite sides, waypoints + C1 each), no gap check
VARIANTS['pw5s_ns_x08_wpsfgr'] = dict(VARIANTS['pw5s_ns_x08_wpsf'],
                                      _args=VARIANTS['pw5s_ns_x08_wpsf']['_args'] + ['--wp-groups'])
# + keep the winning group unless its MPPI average is infeasible (sampling.group_hysteresis huge)
VARIANTS['pw5s_ns_x08_wpsfgrh'] = dict(VARIANTS['pw5s_ns_x08_wpsfgr'], group_hysteresis=1e6)
# gap check C + speed-tracking cost weight x4 (planner opt[15], sampling.v_weight)
VARIANTS['pw5s_ns_x08_wpsfg2vw4'] = dict(VARIANTS['pw5s_ns_x08_wpsfg2'], v_weight=4.0)
# C + vw4 + avoid-mode lateral / heading cost relative to the waypoints (--wp-cost)
VARIANTS['pw5s_ns_x08_wpsfg2vw4c'] = dict(VARIANTS['pw5s_ns_x08_wpsfg2vw4'],
                                          _args=VARIANTS['pw5s_ns_x08_wpsfg2vw4']['_args'] + ['--wp-cost'])
# + waypoint cost off while pass-warm plans (--wp-cost-pw-off)
VARIANTS['pw5s_ns_x08_wpsfg2vw4cp'] = dict(VARIANTS['pw5s_ns_x08_wpsfg2vw4c'],
                                           _args=VARIANTS['pw5s_ns_x08_wpsfg2vw4c']['_args'] + ['--wp-cost-pw-off'])
# + no lateral-offset cost while pass-warm plans (--wp-cost-pw-ey-off)
VARIANTS['pw5s_ns_x08_wpsfg2vw4co'] = dict(VARIANTS['pw5s_ns_x08_wpsfg2vw4c'],
                                           _args=VARIANTS['pw5s_ns_x08_wpsfg2vw4c']['_args'] + ['--wp-cost-pw-ey-off'])


def _no_pw(args):
    """drop the pass-warm options (--pass-warm, --pw-* and their values)."""
    out, skip = [], False
    for i, x in enumerate(args):
        if skip:
            skip = False
            continue
        if x == '--pass-warm' or x == '--pw-no-slow' or x == '--pw-view':
            continue
        if x.startswith('--pw-'):
            skip = True
            continue
        out.append(x)
    return out


# C and C + vw4 without pass-warm (the waypoint nominal alone)
VARIANTS['x08_wpsfg2'] = dict(VARIANTS['pw5s_ns_x08_wpsfg2'], _args=_no_pw(VARIANTS['pw5s_ns_x08_wpsfg2']['_args']))
VARIANTS['x08_wpsfg2vw4'] = dict(VARIANTS['pw5s_ns_x08_wpsfg2vw4'], _args=_no_pw(VARIANTS['pw5s_ns_x08_wpsfg2vw4']['_args']))
# pass-warm elements inside the waypoint planner instead of the pass-warm module (--wp-warm)
VARIANTS['x08_wpsfg2w'] = dict(VARIANTS['x08_wpsfg2'], _args=VARIANTS['x08_wpsfg2']['_args'] + ['--wp-warm'])
VARIANTS['x08_wpsfg2vw4w'] = dict(VARIANTS['x08_wpsfg2vw4'], _args=VARIANTS['x08_wpsfg2vw4']['_args'] + ['--wp-warm'])
# + warm-start samples in every cycle (--warm-all)
VARIANTS['x08_wpsfg2vw4wa'] = dict(VARIANTS['x08_wpsfg2vw4w'], _args=VARIANTS['x08_wpsfg2vw4w']['_args'] + ['--warm-all'])
# + switching distance from the needed lateral shift (--wp-commit-shift)
VARIANTS['x08_wpsfg2vw4wac'] = dict(VARIANTS['x08_wpsfg2vw4wa'], _args=VARIANTS['x08_wpsfg2vw4wa']['_args'] + ['--wp-commit-shift'])
VARIANTS['x08_wpsfg2vw4wacO'] = dict(VARIANTS['x08_wpsfg2vw4wac'], _args=VARIANTS['x08_wpsfg2vw4wac']['_args'] + ['--wp-opp'])
VARIANTS['x08_wpsfg2vw4wacF'] = dict(VARIANTS['x08_wpsfg2vw4wac'], _args=VARIANTS['x08_wpsfg2vw4wac']['_args'] + ['--follow-ctl'])
# + opponent prediction converging to the raceline (pure pursuit, look-ahead 1.5 m) instead of CTRV (2026-12-07)
VARIANTS['x08_wpsfg2vw4wacFR'] = dict(VARIANTS['x08_wpsfg2vw4wacF'], _args=VARIANTS['x08_wpsfg2vw4wacF']['_args'] + ['--opp-pred-rl', '1.5'])
# + plans judged against the current pose's clearance violation (not deeper) instead of all infeasible (2026-12-07)
VARIANTS['x08_wpsfg2vw4wacA'] = dict(VARIANTS['x08_wpsfg2vw4wac'], _args=VARIANTS['x08_wpsfg2vw4wac']['_args'] + ['--allow-cur-viol'])
# + pass-gap check with the opponent's current lateral position +- half width (2026-12-07)
VARIANTS['x08_wpsfg2vw4wacFRG'] = dict(VARIANTS['x08_wpsfg2vw4wacFR'], _args=VARIANTS['x08_wpsfg2vw4wacFR']['_args'] + ['--gap-now'])
VARIANTS['x08_wpsfg2vw4wacFRGA'] = dict(VARIANTS['x08_wpsfg2vw4wacFRG'], _args=VARIANTS['x08_wpsfg2vw4wacFRG']['_args'] + ['--allow-cur-viol'])

def run_case(L, obstacles, variant, seed, gif=None, sim_time=None):
    with open(os.path.join(SO, 'config.yaml'), encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    upd = dict(VARIANTS[variant])
    cfg['mode'].update(upd.pop('_mode', {}))
    waypoint = upd.pop('_waypoint', 'waypoint_raceline.csv')
    extra = list(upd.pop('_args', []))
    cfg['sampling'].update(upd)
    tmp = os.path.join(tempfile.gettempdir(), f'cfg_fallback_{variant}_L{L}.yaml')   # per layout: parallel runs
    with open(tmp, 'w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f)
    obs = ';'.join(f'{s},{d}' for s, d, _ in obstacles)
    cmd = [sys.executable, os.path.join(SO, 'run.py'), '--config', tmp, '--map', 'ifac_2026', '--waypoint',
           waypoint, '--obstacles', obs, '--seed', str(seed), '--no-plot', '--tag', f'fb_{variant}_L{L}'] + extra
    cmd += ['--gif', gif, '--no-hold'] if gif else ['--no-render']     # batch run: never wait for the window
    if sim_time:
        cmd += ['--sim-time', str(sim_time)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    out = p.stdout
    m = re.search(r'sim ([\d.]+)s .*gym collision=(\w+), done=(\w+)', out)
    if not m:
        return dict(error=p.stderr[-800:])
    r = dict(t=float(m.group(1)), collision=m.group(2) == 'True', done=m.group(3) == 'True')
    m = re.search(r'output (\{[^}]*\})', out)
    r['status'] = eval(m.group(1)) if m else {}
    m = re.search(r'true min clearance body<->walls/obstacles ([-\d.]+) m', out)
    r['min_clear'] = float(m.group(1)) if m else None
    m = re.search(r'distance driven along the raceline ([\d.]+) m, obstacles passed (\d+)/(\d+)', out)
    if m:
        r.update(dist=float(m.group(1)), passed=int(m.group(2)))
    m = re.search(r'first lap ([\d.]+) s', out)
    r['lap1'] = float(m.group(1)) if m else None
    m = re.search(r'samples per plan \(mean %\): feasible ([\d.]+), speed-bound violated ([\d.]+), wall/obstacle violated '
                  r'([\d.]+), speed-clipped ([\d.]+), input-bound clipped ([\d.]+)', out)
    if m:
        r['samples'] = dict(zip(('feasible', 'v_viol', 'wall_viol', 'v_clip', 'in_clip'), map(float, m.groups())))
    m = re.search(r'speed mean ([\d.]+) m/s', out)
    r['v_mean'] = float(m.group(1)) if m else None
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', default=os.path.join(HERE, 'failures_full_obstacles.csv'))
    ap.add_argument('--layouts', type=int, nargs='*')
    ap.add_argument('--variants', nargs='*', default=list(VARIANTS))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='fallback_compare.json', help='result file name in out/analysis/')
    a = ap.parse_args()
    lay = load_layouts(a.csv)
    rows = {}
    for L in (a.layouts or sorted(lay)):
        for vname in a.variants:
            r = run_case(L, lay[L], vname, a.seed)
            rows[f'{L}_{vname}'] = r
            if 'error' in r:
                print(f'L{L:3d} {vname:10s} ERROR {r["error"]}', flush=True)
                continue
            res = 'COLLISION' if r['collision'] else ('2 laps done' if r['done'] else 'time limit')
            print(f"L{L:3d} {vname:10s} {res:11s} t {r['t']:6.2f} s  dist {r.get('dist', 0):5.1f} m  passed {r.get('passed')}/3  "
                  f"lap1 {r['lap1']}  min clear {r['min_clear']:.3f}  outputs {r['status']}", flush=True)
    out = os.path.join(SO, 'out', 'analysis', a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as f:
        json.dump(rows, f, indent=1)
    print(f'-> {out}')


if __name__ == '__main__':
    main()
