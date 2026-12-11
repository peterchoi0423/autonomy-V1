#!/usr/bin/env python3
"""Evaluation 3, overtaking: 5 static-obstacle layouts per map (chosen with a fixed seed from the map's layout file)
x 10 start positions = 50 runs; the opponent starts 5 m ahead on the reference line and drives a scripted path
(data/maps/<map>/opp_paths/opp_L<id>.csv: centre line around the boxes at 0.5 x the speed profile, eval/opp_path_gen.py).
It does not react to the ego; its path differs from the ego's prediction (reference-line convergence), on purpose.

Start positions: 10 evenly spaced along the reference line, each moved to the nearest position where no box lies
between the two cars and both cars are >= 2 m from every box.
Success: the ego's rear axle gets ahead of the opponent's front axle along the reference line and stays ahead for 1 s
without collision, within the ego's first lap. Collision = gym contact inside the evaluation window (start -> first
lap, or success + 1 s if later). Time limit: busan 30 s, berlin 35.4 s, long 81.8 s.
Targets per map: success >= 80 %, collision <= 10 %. Collision cause: heuristic (see judge()).

    cd final
    python eval/overtake.py                         # all maps -> results/overtake_<map>.jsonl
    python eval/overtake.py --maps busan --baseline # baseline 'wac' (no F, R, G) -> results/overtake_busan_baseline.jsonl
"""
import math
import os
import tempfile

import numpy as np
import yaml

import common as C
from reference_line import ReferenceLine

LF, LR = 0.15875, 0.17145


def choose_layouts(map_name, seed=0, n=C.N_OT_LAYOUTS):
    lay = C.layouts(map_name)
    idx = sorted(np.random.default_rng(seed).choice(len(lay), n, replace=False).tolist())
    return [lay[i] for i in idx]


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
        if 0.0 <= la <= gap or 0.0 <= float(ref.ds_wrap(b, s_e)) <= gap:      # box between the cars
            return False
        for p in (s_e, s_o):
            da = float(ref.ds_wrap(a, p))
            db = float(ref.ds_wrap(b, p))
            if da <= 0.0 <= db:                                              # car inside the box's range
                return False
            if min(abs(da), abs(db)) < 2.0:
                return False
    return True


def start_positions(ref, ranges, n=C.N_OT_STARTS, gap=5.0, sep=0.5):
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


def judge(map_name, log_path, collided, t_end, t_limit, opp_cfg):
    md = os.path.join(C.DATA, 'maps', map_name)
    ref = ReferenceLine(os.path.join(md, 'waypoint_ocp.csv'))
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
    t_win = max(t_lap if t_lap is not None else t_limit, (t_succ + 1.0) if t_succ is not None else 0.0)
    coll_in = bool(collided and t_end <= t_win + 1e-6)
    out = dict(t_lap=t_lap, t_success=t_succ, success=bool(within_lap and (t_lap is not None or t_succ is not None)),
               collision_in_window=coll_in)
    if coll_in:                                             # cause (heuristic)
        e = D[-1]
        g = [(e['opp_x'] + q * 0.193 * math.cos(e['opp_th']), e['opp_y'] + q * 0.193 * math.sin(e['opp_th'])) for q in (-1, 0, 1)]
        c = [(e['x'] + q * 0.193 * math.cos(e['psi']), e['y'] + q * 0.193 * math.sin(e['psi'])) for q in (-1, 0, 1)]
        d_opp = min(math.hypot(a[0] - b[0], a[1] - b[1]) for a in g for b in c) - 2 * 0.183
        last = [x for x in D if x['t'] >= e['t'] - 0.5]
        no_feas = any(x['n_feasible'] == 0 for x in last)
        vis = np.mean([x.get('opp_visible', False) for x in last])
        perr = max([x.get('opp_pos_err', 0.0) for x in last] or [0.0])
        in_pass = str(e.get('group', '')).startswith('pass')
        gaps = [min(x.get('pass_gap_l', 9), x.get('pass_gap_r', 9)) for x in last if 'pass_gap_l' in x]
        if d_opp < 0.05:
            obj = 'opponent'
            if vis < 0.5 or perr > 0.10:
                cause = 'prediction error'
            elif in_pass and gaps and max(gaps) < opp_cfg['pass_gap_factor'] * 0.31:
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


def baseline_config(results):
    """final config without the overtaking elements F, R, G (= variant 'wac')."""
    cfg = yaml.safe_load(open(os.path.join(C.FINAL, 'config.yaml'), encoding='utf-8'))
    cfg['stack'].update(follow_ctl=False, opp_pred_rl=None, gap_now=False)
    path = os.path.join(tempfile.gettempdir(), 'final_config_baseline_wac.yaml')
    with open(path, 'w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f)
    return path


def one(m, L, boxes, k, s0, config, name):
    opp_cfg = yaml.safe_load(open(os.path.join(C.FINAL, 'config.yaml'), encoding='utf-8'))['opponent']
    tl = C.T_LIMIT_OVERTAKE[m]
    r = C.run(m, f'{name}_{m}_L{L}_{k}', obstacles=boxes, s0=s0, sim_time=tl, stop_after_lap=1.05, config=config,
              opponent=os.path.join(C.DATA, 'maps', m, 'opp_paths', f'opp_L{L}.csv'))
    if 'error' in r:
        return r
    r.update(layout=L, start=k, s0=s0)
    r.update(judge(m, r['log'], r['collision'], r['t'], tl, opp_cfg))
    return r


def scenarios(m):
    """[(layout id, boxes, start index, s0)] of the map (50 runs)."""
    md = os.path.join(C.DATA, 'maps', m)
    ref = ReferenceLine(os.path.join(md, 'waypoint_ocp.csv'), os.path.join(md, 'map'))
    rr = ReferenceLine(os.path.join(md, 'waypoint.csv'))          # frame of the layout boxes
    out = []
    for L, boxes, _ in choose_layouts(m):
        for k, s0 in enumerate(start_positions(ref, obstacle_ranges(ref, rr, boxes))):
            if s0 is not None:
                out.append((L, boxes, k, s0))
    return out


def main():
    ap = C.base_args(__doc__.splitlines()[1])
    ap.add_argument('--baseline', action='store_true', help="baseline 'wac': the final setting without F, R, G")
    a = ap.parse_args()
    config = baseline_config(a.results) if a.baseline else None
    name = 'overtake_baseline' if a.baseline else 'overtake'
    for m in a.maps:
        sc = scenarios(m)[:a.n] if a.n else scenarios(m)
        jobs = [(f'L{L}_{k}', (lambda L=L, b=b, k=k, s0=s0, m=m: one(m, L, b, k, s0, config, name)))
                for L, b, k, s0 in sc]
        fn = f'overtake_{m}_baseline.jsonl' if a.baseline else f'overtake_{m}.jsonl'
        C.run_all(jobs, os.path.join(a.results, fn), a.workers)


if __name__ == '__main__':
    main()
