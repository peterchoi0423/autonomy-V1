#!/usr/bin/env python3
"""Re-run only the overtaking evaluation with the corrected computation-time measurement, then rebuild the tables:

    cd final
    python reproduce_overtake.py            # results/overtake_*.jsonl, results/tables.md, results/summary.json
    python reproduce_overtake.py --quick    # 2 runs per map -> results_quick/ (checks the pipeline)

Why: until this commit the computation time of a cycle did not include the opponent prediction and the
overtake / follow decision. One control cycle is now timed as (design document 1.4)
    distance field update + mode selection (static mode, opponent prediction, overtake / follow decision)
    + planning call (MPPI or follow controller, incl. re-plans);
perception (LiDAR -> obstacle cells, ego pose, opponent visibility and state estimate) is not counted.
Two pure-python parts of the opponent handling were made faster without changing the computation
(planner/opponent_est.py: the 1 s raceline-convergence prediction in numba, 6 -> 0.2 ms;
 planner/reference_line.py to_frenet_many: the 11-point projection of the gap check on arrays, 6 -> 0.6 ms,
 bitwise identical; the numba prediction differs by <= 2e-15 m).
Without an opponent nothing changed, so the free-driving and static results stay as they are.

Steps:
  0. overtake result files measured the old way (rows without timer == eval.common.TIMER) are moved to
     <results>/old_timer/ (kept, not deleted); files already measured the new way are continued, not redone
  1. eval/overtake.py             3 overtaking          3 maps x 50 runs
  2. eval/overtake.py --baseline  baseline 'wac', busan 50 runs
  3. eval/tables.py               results/tables.md, results/summary.json
All runs go one at a time (--workers 1). GIFs are not redone (python eval/gifs.py if needed).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

FINAL = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(FINAL, 'eval'))
import common as C   # noqa: E402


def old_timer(path):
    """True if any row of the result file was timed before the current TIMER."""
    with open(path, encoding='utf-8') as f:
        return any(json.loads(l).get('timer') != C.TIMER for l in f if l.strip())


def main():
    ap = argparse.ArgumentParser(description='overtaking evaluation with the corrected timing + tables')
    ap.add_argument('--quick', action='store_true', help='2 runs per map, into results_quick/')
    ap.add_argument('--maps', nargs='*', default=list(C.MAPS), choices=C.MAPS)
    a = ap.parse_args()
    res = os.path.join(FINAL, 'results_quick' if a.quick else 'results')
    os.makedirs(res, exist_ok=True)
    q = ['--n', '2'] if a.quick else []

    files = [f'overtake_{m}.jsonl' for m in a.maps] + (['overtake_busan_baseline.jsonl'] if 'busan' in a.maps else [])
    keep = os.path.join(res, 'old_timer', time.strftime('%Y%m%d_%H%M%S'))
    for fn in files:
        p = os.path.join(res, fn)
        if os.path.exists(p) and old_timer(p):
            os.makedirs(keep, exist_ok=True)
            shutil.move(p, os.path.join(keep, fn))
            print(f'moved {fn} (old timing) -> {os.path.relpath(keep, FINAL)}/', flush=True)

    steps = [('overtaking', ['eval/overtake.py', '--workers', '1', '--results', res, '--maps', *a.maps, *q])]
    if 'busan' in a.maps:
        steps.append(('overtaking baseline', ['eval/overtake.py', '--baseline', '--workers', '1',
                                              '--results', res, '--maps', 'busan', *q]))
    steps.append(('tables', ['eval/tables.py', '--results', res, '--maps', *a.maps]))
    t0 = time.time()
    for name, cmd in steps:
        print(f'\n===== {name}: {" ".join(cmd)}', flush=True)
        r = subprocess.run([sys.executable, *cmd], cwd=FINAL)
        if r.returncode:
            raise SystemExit(f'{name} failed (exit {r.returncode})')
        print(f'===== {name} done ({(time.time() - t0) / 60:.1f} min so far)', flush=True)
    print(f'\nall done in {(time.time() - t0) / 60:.1f} min -> {res}/tables.md')


if __name__ == '__main__':
    main()
