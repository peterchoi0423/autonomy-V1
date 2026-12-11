#!/usr/bin/env python3
"""Print the avoid-side decisions of a run.py log (out/log/out_log[_tag].npy): one line whenever the mode / side / reason
changes, plus the state then (and every --every s while it stays the same).

    python show_modes.py ../out/log/out_log_L48.npy
    python show_modes.py E:/autonomy-V1/mppi_dev/out/log/out_log_L48.npy --t0 15 --t1 19 --every 0.25
"""
import argparse
import re

import numpy as np

PAT = re.compile(r'^(left|right) gap ([\d.]+) m \(other ([\d.]+); (.*)\), obstacle at \+(-?[\d.]+)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('log', help='out_log[_tag].npy written by run.py')
    ap.add_argument('--t0', type=float, default=0.0)
    ap.add_argument('--t1', type=float, default=1e9)
    ap.add_argument('--every', type=float, default=0.0, help='also print every this many seconds (0 = changes only)')
    a = ap.parse_args()
    R = np.load(a.log, allow_pickle=True)
    print(f'{a.log}: {len(R)} cycles, end t {R[-1]["t"]:.2f} s, v {R[-1]["v"]:.2f} m/s')
    print('    t      s      d     v  status       feas | mode    side   gap  other  obstacle  reason')
    prev, t_last = None, -1e9
    for r in R:
        if not a.t0 <= r['t'] <= a.t1:
            continue
        m = PAT.match(r['mode_info'])
        side, gap, oth, why, dist = (m.group(1), float(m.group(2)), float(m.group(3)), m.group(4), float(m.group(5))) \
            if m else ('-', None, None, '', None)
        why_key = why.split(' dist')[0] if 'dist' in why else why          # ego/closer distances change every cycle
        key = (r['mode'], side, why_key)
        if key != prev or (a.every and r['t'] - t_last >= a.every - 1e-9):
            g = f'{gap:4.2f}  {oth:4.2f}  {dist:+6.1f} m' if m else ' ' * 21
            print(f"{r['t']:6.2f} {r['s']:6.2f} {r['d']:+5.2f} {r['v']:5.2f}  {r['status'][:11]:11s} {r['n_feasible']:4d} | "
                  f"{r['mode']:6s}  {side:5s}  {g}  {why}")
            prev, t_last = key, r['t']


if __name__ == '__main__':
    main()
