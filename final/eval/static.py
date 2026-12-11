#!/usr/bin/env python3
"""Evaluation 2, static obstacles: 100 layouts per map (3 boxes 0.5 x 0.5 m, data/layouts/<map>/layouts.csv),
MPPI seed 0, standing start at s = 0, one lap.

Completed = lap within the time limit (centre line / 2 m/s) without collision; collision = gym contact.
Targets per map: collision rate <= 5 %, mean lap-time ratio (completed runs) <= 1.4.

    cd final
    python eval/static.py                          # all maps -> results/static_<map>.jsonl
    python eval/static.py --maps long --n 5        # quick check
"""
import os

import common as C


def main():
    a = C.base_args(__doc__.splitlines()[1]).parse_args()
    for m in a.maps:
        lay = C.layouts(m)[:a.n or C.N_STATIC]
        jobs = [(f'L{L}', (lambda L=L, boxes=boxes, m=m: C.run(m, f'static_{m}_L{L}', obstacles=boxes,
                                                              sim_time=C.T_LIMIT[m])))
                for L, boxes, _ in lay]
        C.run_all(jobs, os.path.join(a.results, f'static_{m}.jsonl'), a.workers)


if __name__ == '__main__':
    main()
