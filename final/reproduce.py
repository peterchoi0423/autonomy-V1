#!/usr/bin/env python3
"""One command for every table and GIF of the report (final planner = config.yaml):

    cd final
    python reproduce.py                 # full: results/*.jsonl, results/tables.md, results/gifs/*.gif + analysis
    python reproduce.py --fresh         # same, but into an empty results_fresh/ (the committed results/ are kept)
    python reproduce.py --quick         # a few runs per evaluation -> results_quick/ (checks the pipeline, ~10 min)
    python reproduce.py --skip-analysis # evaluations, tables and GIFs only

Steps (each script can also be run on its own, see eval/):
  1. eval/free_drive.py           1 free driving        3 maps x 100 MPPI seeds
  2. eval/static.py               2 static obstacles    3 maps x 100 layouts
  3. eval/overtake.py             3 overtaking          3 maps x 50 runs
  4. eval/overtake.py --baseline  baseline 'wac' (final setting without F, R, G), busan 50 runs
  5. eval/tables.py               results/tables.md, results/summary.json
                                  (computation time = every control cycle of steps 1-3)
  6. eval/gifs.py                 results/gifs/ (needs a display)
  7. analysis/run_analysis.py     report section 3 (L97 / L112 analysis): analysis/logs/, analysis/figs/
                                  (development planner in analysis/devplanner, see analysis/README.md; hours)
All runs go one at a time (--workers 1), so the computation time of every cycle is valid;
with --workers > 1 the tables mark the computation time invalid.
Runs already in a result file are skipped: an interrupted reproduce.py continues where it stopped. On a clean
checkout results/ already holds the submitted runs, so use --fresh to run every evaluation again.
"""
import argparse
import os
import subprocess
import sys
import time

FINAL = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description='all tables and GIFs of the report')
    ap.add_argument('--quick', action='store_true', help='a few runs per evaluation, into results_quick/')
    ap.add_argument('--workers', type=int, default=1,
                    help='parallel runs (default 1; computation time is only valid with 1)')
    ap.add_argument('--maps', nargs='*', default=['busan', 'berlin', 'long'])
    ap.add_argument('--skip-gifs', action='store_true')
    ap.add_argument('--skip-analysis', action='store_true', help='skip analysis/run_analysis.py (report section 3)')
    ap.add_argument('--fresh', action='store_true', help='write into an empty results_fresh/ instead of results/')
    a = ap.parse_args()
    res = os.path.join(FINAL, 'results_quick' if a.quick else ('results_fresh' if a.fresh else 'results'))
    q = (lambda n: ['--n', str(n)]) if a.quick else (lambda n: [])
    common = ['--results', res, '--maps', *a.maps]
    steps = [
        ('free driving', ['eval/free_drive.py', '--workers', str(a.workers), *q(2)]),
        ('static obstacles', ['eval/static.py', '--workers', str(a.workers), *q(3)]),
        ('overtaking', ['eval/overtake.py', '--workers', str(a.workers), *q(2)]),
        ('overtaking baseline', ['eval/overtake.py', '--baseline', '--workers', str(a.workers), *q(2)]),
        ('tables', ['eval/tables.py']),
    ] + ([] if a.skip_gifs else [('gifs', ['eval/gifs.py'])]) \
      + ([] if (a.skip_analysis or a.quick) else [('analysis', ['analysis/run_analysis.py'])])
    t0 = time.time()
    for name, cmd in steps:
        args = common if not (name == 'overtaking baseline') else ['--results', res, '--maps', 'busan']
        if name == 'analysis':
            args = []
        if name == 'overtaking baseline' and 'busan' not in a.maps:
            continue
        print(f'\n===== {name}: {" ".join(cmd + args)}', flush=True)
        r = subprocess.run([sys.executable, *cmd, *args], cwd=FINAL)
        if r.returncode:
            raise SystemExit(f'{name} failed (exit {r.returncode})')
        print(f'===== {name} done ({(time.time() - t0) / 60:.1f} min so far)', flush=True)
    print(f'\nall done in {(time.time() - t0) / 60:.1f} min -> {res}/tables.md' + ('' if a.skip_gifs else f', {res}/gifs/'))


if __name__ == '__main__':
    main()
