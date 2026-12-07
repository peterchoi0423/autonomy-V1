#!/usr/bin/env python3
"""Evaluated planner settings (variants) of mppi_v3 and one run.py process per run (run_case).

A variant = config.yaml + sampling / mode overrides + extra run.py options. Names are kept from the development
copy so they match the result files in ../results/:

  x08_wpsfg2vw4wac    static obstacles: reference / cost / speed bound = OCP line (waypoint_ocp.csv), nominal = conservative
                      OCP line x 0.8 (waypoint_nominal_x08.csv), no speed clip, waypoint nominal (wpsimple) + fitted steering,
                      gap check, warm start near obstacles + in every cycle, side switch distance from the needed shift,
                      speed-tracking cost x 4, fallback = previous plan, avoid side rule 'ego'
  x08_wpsfg2vw4wacA   + plans judged against the current pose's clearance violation, shrinking to 0 in 0.5 s
                      (--allow-cur-viol), instead of every plan being infeasible
  x08_wpsfg2vw4wacF   + overtake phase: deterministic follow controller, MPPI only for the pass groups (--follow-ctl)
  x08_wpsfg2vw4wacFR  + opponent prediction converging to the ego reference line (pure pursuit, look-ahead 1.5 m)
  x08_wpsfg2vw4wacFRG + pass-gap check with the opponent's current lateral position (--gap-now)

Set A boxes are (s, d) on maps/busan/waypoint.csv (FMTC raceline) -> --obstacle-frame waypoint.csv.
"""
import os
import re
import subprocess
import sys
import tempfile

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.dirname(HERE)

_STATIC = ['--obstacle-frame', 'waypoint.csv', '--no-speed-clip', '--nominal', 'waypoint_nominal_x08.csv',
           '--wp-simple', '--wp-fit', '--wp-gap-check', '--wp-warm', '--warm-all', '--wp-commit-shift']
_BASE = dict(fallback_prev=True, fallback_brake=False, v_weight=4.0, _mode=dict(side_rule='ego'),
             _waypoint='waypoint_ocp.csv', _args=_STATIC)
VARIANTS = {
    'x08_wpsfg2vw4wac': _BASE,
    'x08_wpsfg2vw4wacA': dict(_BASE, _args=_STATIC + ['--allow-cur-viol']),
    'x08_wpsfg2vw4wacF': dict(_BASE, _args=_STATIC + ['--follow-ctl']),
    'x08_wpsfg2vw4wacFR': dict(_BASE, _args=_STATIC + ['--follow-ctl', '--opp-pred-rl', '1.5']),
    'x08_wpsfg2vw4wacFRG': dict(_BASE, _args=_STATIC + ['--follow-ctl', '--opp-pred-rl', '1.5', '--gap-now']),
}


def variant_config(variant):
    """config.yaml with the variant's overrides -> (cfg dict, waypoint file name, extra run.py args)"""
    with open(os.path.join(SO, 'config.yaml'), encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    upd = dict(VARIANTS[variant])
    cfg['mode'].update(upd.pop('_mode', {}))
    waypoint = upd.pop('_waypoint', 'waypoint.csv')
    extra = list(upd.pop('_args', []))
    cfg['sampling'].update(upd)
    return cfg, waypoint, extra


def run_case(L, obstacles, variant, seed, gif=None, sim_time=None, map_name='busan'):
    """one static-obstacle run (2 laps or collision / time limit) -> summary dict parsed from run.py's printout."""
    cfg, waypoint, extra = variant_config(variant)
    tmp = os.path.join(tempfile.gettempdir(), f'cfg_v3_{variant}_{map_name}_L{L}.yaml')   # per layout: parallel runs
    with open(tmp, 'w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f)
    obs = ';'.join(f'{s},{d}' for s, d, _ in obstacles)
    cmd = [sys.executable, os.path.join(SO, 'run.py'), '--config', tmp, '--map', map_name, '--waypoint',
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


if __name__ == '__main__':
    # python variants.py                                  list the variants
    # python variants.py x08_wpsfg2vw4wacA cfg_A.yaml     write that variant's config + print the run.py options
    import json
    if len(sys.argv) == 3:
        cfg, waypoint, extra = variant_config(sys.argv[1])
        with open(sys.argv[2], 'w', encoding='utf-8') as f:
            yaml.safe_dump(cfg, f)
        print(f'python run.py --config {os.path.abspath(sys.argv[2])} --waypoint {waypoint} ' + ' '.join(extra))
    else:
        for k in VARIANTS:
            print(k, json.dumps(VARIANTS[k]))
