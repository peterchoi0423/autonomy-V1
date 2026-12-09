#!/usr/bin/env python3
"""Overtake evaluation (design doc, test 3): 5 static-obstacle layouts of set A chosen with a fixed seed x 10 start
positions = 50 runs on the map; opponent 5 m ahead along the reference line at 0.5 x the speed profile (follow the
gap driver, does not react to the ego); completion limit 30 s.

Start positions: 10 evenly spaced along the reference line; a position is moved forward in 0.1 m steps until no
obstacle lies between the two cars and both cars are >= 2 m (progress distance) away from every obstacle.
Success: the ego's rear axle gets ahead of the opponent's front axle along the reference line and stays ahead for 1 s
without collision; the success time (first moment ahead) must be within the ego's first lap (if it comes at the lap
end the run continues 1 s for the judgement). Collision = gym contact flag inside the evaluation window
(start -> first lap complete, or success + 1 s if later). Collision cause (heuristic): opponent / static object,
prediction error (opponent estimate error or not visible), path search failure (no feasible sample just before),
failure to give up (in a pass group with the pass gap below the required width).

    cd mppi_v3/bench
    python overtake_eval.py --variant x08_wpsfg2vw4wacFRG --opp path --workers 8
    python overtake_eval.py --variant x08_wpsfg2vw4wacFRG --opp path --summary
Results: mppi_v3/out/bench/overtake_<variant>[_opp<opp>].jsonl (runs already there are skipped).
"""
import argparse
import ast
import csv
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.dirname(HERE)
sys.path.insert(0, SO)
sys.path.insert(0, HERE)
from variants import variant_config  # noqa: E402
from reference_line import ReferenceLine  # noqa: E402

ROOT = os.path.dirname(SO)
MAP = os.environ.get('OT_MAP', 'busan')
MD = os.path.join(ROOT, 'maps', MAP)
CSV = os.environ.get('OT_CSV', os.path.join(ROOT, 'layouts', 'busan', 'set_A_layouts.csv'))
OPP = dict(gap=5.0, d0=0.0, speed_factor=0.5,
           ftg=dict(fov_half=1.5708, max_range=3.0, smooth=1, bubble=0.35, gap_range=1.0, best='farthest',
                    disparity=0.2, half_width=0.25),
           detect_range=10.0, occlusion_tol=0.4, est_window=0.1, coast=0.5, clearance=0.05, scan_exclude_r=0.5,
           overtake_range=10.0, behind=1.0, lat_margin=0.10, pass_gap_factor=1.1, follow_hold=1.0)
T_LIMIT = float(os.environ.get('OT_TLIMIT', '30.0'))
LF, LR = 0.15875, 0.17145


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def choose_layouts(seed=0, n=5):
    rows = list(csv.DictReader(open(CSV)))
    idx = sorted(np.random.default_rng(seed).choice(len(rows), n, replace=False).tolist())
    return [rows[i] for i in idx]


def obstacle_ranges(ref, rr, boxes):
    """s ranges of the boxes on the reference line (box corners projected)."""
    out = []
    for b in boxes:
        x, y = rr.to_cartesian(b[0], b[1])
        th = float(rr.yaw(b[0]))
        c = np.array([[-.25, -.25], [.25, -.25], [.25, .25], [-.25, .25]]) @ np.array(
            [[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]]) + [float(x), float(y)]
        s = np.array([ref.to_frenet(float(px), float(py))[0] for px, py in c])
        s0 = float(s[0])
        rel = np.array([float(ref.ds_wrap(q, s0)) for q in s])
        out.append((float(ref.wrap(s0 + rel.min())), float(ref.wrap(s0 + rel.max()))))
    return out


def start_ok(ref, ranges, s_e, gap):
    s_o = float(ref.wrap(s_e + gap))
    for a, b in ranges:
        la = float(ref.ds_wrap(a, s_e))
        if 0.0 <= la <= gap or 0.0 <= float(ref.ds_wrap(b, s_e)) <= gap:      # obstacle between the cars
            return False
        for p in (s_e, s_o):
            da = float(ref.ds_wrap(a, p))
            db = float(ref.ds_wrap(b, p))
            if da <= 0.0 <= db:                                              # car inside the obstacle's range
                return False
            if min(abs(da), abs(db)) < 2.0:
                return False
    return True


def start_positions(ref, ranges, n=10, gap=5.0, sep=0.5):
    """n start positions spread along the line as evenly as the conditions allow: all valid positions on a 0.05 m
    grid, then for each of n evenly spaced targets the nearest valid position not within sep of a chosen one."""
    L = ref.length
    grid = np.arange(0.0, L, 0.05)
    valid = np.array([s for s in grid if start_ok(ref, ranges, s, gap)])
    out = []
    if len(valid) == 0:
        return [None] * n
    for k in range(n):
        tgt = k * L / n
        dist = np.abs((valid - tgt + L / 2) % L - L / 2)
        for j in np.argsort(dist):
            if all(abs((valid[j] - c + L / 2) % L - L / 2) >= sep for c in out):
                out.append(round(float(valid[j]), 2))
                break
        else:
            out.append(None)
    return out


def run_one(variant, layout, boxes, s0, k, opp='ftg'):
    cfg, waypoint, extra = variant_config(variant)
    cfg['opponent'] = OPP
    tag = f'ot_{"" if MAP == "busan" else MAP + "_"}{variant}{"" if opp == "ftg" else "_" + opp}_L{layout}_{k}'
    tmp = os.path.join(tempfile.gettempdir(), f'cfg_{tag}.yaml')
    with open(tmp, 'w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f)
    obs = ';'.join(f'{b[0]},{b[1]}' for b in boxes)
    cmd = [sys.executable, os.path.join(SO, 'run.py'), '--config', tmp, '--map', MAP, '--waypoint', waypoint,
           '--obstacles', obs, '--s0', str(s0), '--seed', '0', '--no-plot', '--no-render', '--tag', tag,
           '--sim-time', str(T_LIMIT), '--stop-after-lap', '1.05'] + extra + (['--opp-mppi'] if opp == 'mppi' else [])
    if opp == 'path':               # scripted opponent path of this layout (bench/opp_path_gen.py)
        cmd += ['--opp-path', os.path.join(MD, 'opp_paths', f'opp_L{layout}.csv')]
    p = subprocess.run(cmd, capture_output=True, text=True)
    m = re.search(r'sim ([\d.]+)s .*gym collision=(\w+), done=(\w+)', p.stdout)
    if not m:
        return dict(layout=layout, k=k, s0=s0, error=p.stderr[-600:])
    r = dict(layout=layout, k=k, s0=s0, t_end=float(m.group(1)), collision=m.group(2) == 'True')
    m = re.search(r'true min clearance body<->walls/obstacles ([-\d.]+) m', p.stdout)
    r['min_clear_static'] = float(m.group(1)) if m else None
    r['opp'] = opp
    r.update(judge(os.path.join(SO, 'out', 'log', f'out_log_{tag}.npy'), r['collision'], r['t_end']))
    return r


def judge(log_path, collided, t_end):
    ref = ReferenceLine(os.path.join(MD, 'waypoint_ocp.csv'))
    L = ref.length
    D = list(np.load(log_path, allow_pickle=True))
    t = np.array([e['t'] for e in D])
    s = np.array([e['s'] for e in D])
    prog = np.r_[0.0, np.cumsum((np.diff(s) + L / 2) % L - L / 2)]
    lap_i = np.nonzero(prog >= L)[0]
    t_lap = float(t[lap_i[0]]) if len(lap_i) else None
    # rear axle of the ego vs front axle of the opponent, along the reference line (unwrapped difference)
    sh_e, sh_o = float(s[0]), float(D[0]['opp_s'])
    rel = []
    for e in D:
        ex, ey = e['x'] - LR * math.cos(e['psi']), e['y'] - LR * math.sin(e['psi'])
        fx, fy = e['opp_x'] + LF * math.cos(e['opp_th']), e['opp_y'] + LF * math.sin(e['opp_th'])
        se, _ = ref.to_frenet(ex, ey, s_hint=sh_e)
        so, _ = ref.to_frenet(fx, fy, s_hint=sh_o)
        sh_e, sh_o = se, so
        rel.append((se, so))
    rel = np.array(rel)
    pe = np.r_[0.0, np.cumsum((np.diff(rel[:, 0]) + L / 2) % L - L / 2)]
    po = np.r_[0.0, np.cumsum((np.diff(rel[:, 1]) + L / 2) % L - L / 2)]
    d0 = float(ref.ds_wrap(rel[0, 0], rel[0, 1]))
    delta = d0 + pe - po                                   # > 0: ego rear ahead of the opponent front
    t_succ = None
    for i in range(len(t)):
        if delta[i] > 0 and (i == 0 or delta[i - 1] <= 0):
            j = np.nonzero(t >= t[i] + 1.0)[0]
            if len(j) and np.all(delta[i:j[0] + 1] > 0) and not (collided and t_end <= t[i] + 1.0 + 1e-6):
                t_succ = float(t[i])
                break
    within_lap = t_succ is not None and (t_lap is None or t_succ <= t_lap)
    t_win = max(t_lap if t_lap is not None else T_LIMIT, (t_succ + 1.0) if t_succ is not None else 0.0)
    coll_in = bool(collided and t_end <= t_win + 1e-6)
    out = dict(t_lap=t_lap, t_success=t_succ, success=bool(within_lap and (t_lap is not None or t_succ is not None)),
               collision_in_window=coll_in, overtakes_passed_lap1=within_lap)
    if coll_in:                                             # cause (heuristic)
        e = D[-1]
        g = [(e['opp_x'] + q * 0.193 * math.cos(e['opp_th']), e['opp_y'] + q * 0.193 * math.sin(e['opp_th'])) for q in (-1, 0, 1)]
        c = [(e['x'] + q * 0.193 * math.cos(e['psi']), e['y'] + q * 0.193 * math.sin(e['psi'])) for q in (-1, 0, 1)]
        d_opp = min(math.hypot(a[0] - b[0], a[1] - b[1]) for a in g for b in c) - 2 * 0.183
        last = [x for x in D if x['t'] >= T_LIMIT * 0 + e['t'] - 0.5]
        no_feas = any(x['n_feasible'] == 0 for x in last)
        vis = np.mean([x.get('opp_visible', False) for x in last])
        perr = max([x.get('opp_pos_err', 0.0) for x in last] or [0.0])
        in_pass = str(e.get('group', '')).startswith('pass')
        gaps = [min(x.get('pass_gap_l', 9), x.get('pass_gap_r', 9)) for x in last if 'pass_gap_l' in x]
        if d_opp < 0.05:
            obj = 'opponent'
            if vis < 0.5 or perr > 0.10:
                cause = 'prediction error'
            elif in_pass and gaps and max(gaps) < OPP['pass_gap_factor'] * 0.31:
                cause = 'failed to give up'
            elif no_feas:
                cause = 'path search failure'
            else:
                cause = 'prediction error' if perr > 0.05 else 'path search failure'
        else:
            obj = 'static'
            cause = 'path search failure'
        out.update(collision_object=obj, collision_cause=cause, d_opp_at_end=round(d_opp, 3), group_at_end=e.get('group'))
    return out


def summary(rows):
    ok = [r for r in rows if 'error' not in r]
    n = len(ok)
    ks = sum(r['success'] for r in ok)
    kc = sum(r['collision_in_window'] for r in ok)
    lo, hi = wilson(ks, n)
    clo, chi = wilson(kc, n)
    print(f'--- {n} runs (+{len(rows) - n} errors): overtake success {ks}/{n} = {ks / max(n, 1) * 100:.0f} % '
          f'(95 % CI {lo * 100:.0f}-{hi * 100:.0f} %, target >= 80 %), collision {kc}/{n} = {kc / max(n, 1) * 100:.0f} % '
          f'(95 % CI {clo * 100:.0f}-{chi * 100:.0f} %, target <= 10 %)')
    for L in sorted({r['layout'] for r in ok}, key=int):
        rs = [r for r in ok if r['layout'] == L]
        print(f"   L{L}: success {sum(r['success'] for r in rs)}/{len(rs)}, collision {sum(r['collision_in_window'] for r in rs)}, "
              f"lap done {sum(r['t_lap'] is not None for r in rs)}, success times "
              f"{[round(r['t_success'], 2) if r['t_success'] else None for r in sorted(rs, key=lambda q: q['k'])]}")
    for r in ok:
        if r['collision_in_window']:
            print(f"   collision L{r['layout']} start {r['k']} (s0 {r['s0']}): t {r['t_end']:.2f}, {r['collision_object']}, "
                  f"cause {r['collision_cause']}, group {r['group_at_end']}")
        elif not r['success']:
            why = f'no lap within {T_LIMIT:.0f} s' if r['t_lap'] is None else ('overtake after lap 1' if r['t_success'] else 'no overtake')
            print(f"   not successful L{r['layout']} start {r['k']} (s0 {r['s0']}): {why}, t_lap {r['t_lap']}")
    tl = [r['t_lap'] for r in ok if r['t_lap'] is not None]
    if tl:
        print(f'   lap time (standing start, with the opponent): mean {np.mean(tl):.2f} s over {len(tl)} completed laps')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', default='x08_wpsfg2vw4wacFRG')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--summary', action='store_true')
    ap.add_argument('--only-failed', default=None,
                    help='variant whose result file (same opponent) lists the runs to repeat: the unsuccessful ones and '
                         'those with a collision in the window')
    ap.add_argument('--opp', default='path', choices=['ftg', 'mppi', 'path'],
                    help='opponent driver: follow the gap | the same planner stack | scripted path (opp_paths/)')
    a = ap.parse_args()
    out = os.path.join(SO, 'out', 'bench', f'overtake_{"" if MAP == "busan" else MAP + "_"}{a.variant}{"" if a.opp == "ftg" else "_opp" + a.opp}.jsonl')
    done = {}
    if os.path.exists(out):
        for line in open(out):
            d = json.loads(line)
            done[(d['layout'], d['k'])] = d
    fail = None
    if a.only_failed:
        fo_ = os.path.join(SO, 'out', 'bench',
                           f'overtake_{a.only_failed}{"" if a.opp == "ftg" else "_opp" + a.opp}.jsonl')
        fail = {(d['layout'], d['k']) for d in map(json.loads, open(fo_))
                if not d.get('success') or d.get('collision_in_window')}
        done = {k_: v for k_, v in done.items() if k_ in fail}
    if not a.summary:
        ref = ReferenceLine(os.path.join(MD, 'waypoint_ocp.csv'), os.path.join(MD, 'map'))
        rr = ReferenceLine(os.path.join(MD, 'waypoint.csv'))          # frame of the set A boxes (FMTC raceline)
        jobs = []
        for row in choose_layouts():
            boxes = [b[:2] for b in ast.literal_eval(row['obstacles_config'])]
            starts = start_positions(ref, obstacle_ranges(ref, rr, boxes))
            print(f"layout {row['layout']}: boxes {boxes}, starts {starts}", flush=True)
            for k, s0 in enumerate(starts):
                if fail is not None and (row['layout'], k) not in fail:
                    continue
                if s0 is not None and (row['layout'], k) not in done:
                    jobs.append((row['layout'], boxes, s0, k))
        with ThreadPoolExecutor(a.workers) as ex:
            futs = [ex.submit(run_one, a.variant, *j, opp=a.opp) for j in jobs]
            for f in as_completed(futs):
                r = f.result()
                done[(r['layout'], r['k'])] = r
                with open(out, 'a') as fo:
                    fo.write(json.dumps(r) + '\n')
                print(f"L{r['layout']} start {r['k']}: " + ('ERROR' if 'error' in r else
                      f"success {r['success']} (t {r['t_success']}), collision {r['collision_in_window']}, lap {r['t_lap']}"), flush=True)
    summary(list(done.values()))


if __name__ == '__main__':
    main()
