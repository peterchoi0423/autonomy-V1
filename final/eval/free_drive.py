#!/usr/bin/env python3
"""Evaluation 1, free driving: no obstacles, standing start at s = 0, one lap, MPPI seeds 0-99 per map.

Completed = lap within the time limit (centre line / 2 m/s) without collision. Lap-time ratio = lap / standing-start
OCP lap of the empty track. Targets per map: completion 100 %, mean ratio <= 1.3.

    cd final
    python eval/free_drive.py                      # all maps, 100 seeds each -> results/free_<map>.jsonl
    python eval/free_drive.py --maps busan --n 5   # quick check
"""
import os

import common as C


def main():
    a = C.base_args(__doc__.splitlines()[1]).parse_args()
    for m in a.maps:
        n = a.n or C.N_FREE
        jobs = [(f'seed{k}', (lambda k=k, m=m: C.run(m, f'free_{m}_s{k}', seed=k, sim_time=C.T_LIMIT[m])))
                for k in range(n)]
        C.run_all(jobs, os.path.join(a.results, f'free_{m}.jsonl'), a.workers)


if __name__ == '__main__':
    main()
