"""Report 3.2 (table 7) numbers read from the planner run of L112 (step planner_L112):
first sighting of B2, the side switch, cycles where the side change was blocked, valid samples at the stop.

    python facts_L112.py        (after: lossdec.py normal 112 with VARIANT=x08_wpsfg2vw4wac NO_ALIGN=1 WPLOG=1
                                 ALIGN_TAG=_wac)
"""
import os
import pickle
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_A = os.path.dirname(HERE)
LOG = os.path.join(_A, 'devplanner', 'out', 'log', 'out_log_lossdec_normal_L112_wac.npy')
PKL = os.path.join(HERE, 'lossdec_normal_L112_wac.pkl')

d = np.load(LOG, allow_pickle=True)
side = lambda r: str(r['mode_info']).split(' ')[0] if r['mode'] == 'avoid' else r['mode']
dist = lambda r: float(re.search(r'obstacle at \+?([-\d.]+) m', str(r['mode_info'])).group(1))

# B2: the avoid phase that starts after B1 (the first avoid phase from the start is B1)
first_av = next(i for i, r in enumerate(d) if r['mode'] == 'avoid')
gap = next(i for i in range(first_av, len(d)) if d[i]['mode'] != 'avoid')
i_b2 = next(i for i in range(gap, len(d)) if d[i]['mode'] == 'avoid')
r = d[i_b2]
print(f"B2 first seen: t {r['t']:.2f} s, side {side(r)}, obstacle at +{dist(r):.1f} m  ({r['mode_info']})")

i_sw = next(i for i in range(i_b2, len(d)) if side(d[i]) != side(d[i_b2]))
a, b = d[i_sw - 1], d[i_sw]
print(f"side switch {side(a)} -> {side(b)} at t {b['t']:.2f} s: obstacle at +{dist(a):.2f} m (last {side(a)} cycle) / "
      f"+{dist(b):.2f} m (first {side(b)} cycle), ego d {a['d']:+.2f} -> {b['d']:+.2f} m")

W = pickle.load(open(PKL, 'rb'))['wplog']
fail = [w for w in W if not w['ok']]
blocked = [w for w in fail if not w['tried']]          # check failed, no side change tried: obstacle too close
cl = sorted({w['cl'] for w in fail})
print(f"waypoint checks {len(W)}, failed {len(fail)}, side change blocked (too close to change) {len(blocked)}; "
      f"clearance of the failed {cl[0]:+.3f} .. {cl[-1]:+.3f} m")

i_stop = next(i for i in range(i_sw, len(d)) if d[i]['v'] < 0.03)
s = d[i_stop]
nf = [int(q['n_feasible']) for q in d[i_stop:]]
print(f"stopped (v < 0.03 m/s) from t {s['t']:.2f} s: valid samples {s['n_feasible']} at that cycle, "
      f"{min(nf)}..{max(nf)} afterwards; status {sorted({str(q['status']) for q in d[i_stop:]})}")
print(f"run end t {d[-1]['t']:.2f} s, s {d[-1]['s']:.2f} m, min speed after stop {min(q['v'] for q in d[i_stop:]):.3f} m/s")
