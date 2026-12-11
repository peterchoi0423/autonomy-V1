"""Report 3.3 numbers of the two overtake collisions (Berlin L26 start 2, Long L26 start 2), read from the per-cycle
logs the overtake evaluation leaves in final/out/log/ (eval/overtake.py -> planner/run.py --tag overtake_<map>_L26_2).

    python facts_overtake.py            (after the overtake evaluation of reproduce.py)
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FINAL = os.path.dirname(os.path.dirname(HERE))
OUT = os.environ.get('FINAL_OUT', os.path.join(FINAL, 'out'))
CASES = [('berlin', 26, 2), ('long', 26, 2)]


def runs(flags):
    """longest run of consecutive True"""
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        best = max(best, cur)
    return best


def main():
    miss = 0
    for m, L, st in CASES:
        p = os.path.join(OUT, 'log', f'out_log_overtake_{m}_L{L}_{st}.npy')
        if not os.path.exists(p):
            print(f'{m} L{L} start {st}: no log {p}')
            miss += 1
            continue
        d = np.load(p, allow_pickle=True)
        grp = [str(r.get('group')) for r in d]
        passes = [g for g in grp if g.startswith('pass_')]
        alt = sum(a != b for a, b in zip(passes, passes[1:]))
        # last change into the follow group before the end of the run
        idx = [i for i in range(1, len(d)) if grp[i] == 'follow' and grp[i - 1] != 'follow']
        print(f"== {m} L{L} start {st}: {len(d)} cycles, end t {d[-1]['t']:.2f} s; pass groups used "
              f"{dict((g, passes.count(g)) for g in sorted(set(passes)))}, left/right changes {alt}")
        if not idx:
            print('   no switch into follow')
            continue
        i = idx[-1]
        r = d[i]
        lead = -float(r['opp_gap'])                     # opp_gap = s_opp - s_ego along the line; > 0: ego ahead
        ctr = math.hypot(r['x'] - r['opp_x'], r['y'] - r['opp_y'])
        dv = r['v'] - r.get('opp_v_true', float('nan'))
        lat = abs(r['d'] - r['opp_d'])
        tail = d[i:]
        nofeas = runs([int(q['n_feasible']) == 0 for q in tail])
        lat_end = abs(tail[-1]['d'] - tail[-1]['opp_d'])
        print(f"   switch into follow at t {r['t']:.2f} s (switches into follow: {len(idx)}, first {d[idx[0]]['t']:.2f} s)")
        print(f"   ego ahead along the line {lead:+.2f} m, centre distance {ctr:.2f} m, ego faster by {dv:+.2f} m/s, "
              f"lateral offset {lat:.2f} m")
        print(f"   after the switch: longest run of cycles with no valid sample {nofeas}; lateral offset "
              f"{lat:.2f} -> {lat_end:.2f} m (min {min(abs(q['d'] - q['opp_d']) for q in tail):.2f}); "
              f"min accel request {min(q['areq'] for q in tail):+.2f} m/s^2; statuses {sorted({str(q['status']) for q in tail})}")
    if miss:
        print('some logs are missing: run the overtake evaluation first (python reproduce.py --fresh)')


if __name__ == '__main__':
    main()
