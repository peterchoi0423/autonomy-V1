#!/usr/bin/env python3
"""Computation time: one run at a time (no parallel runs; close other programs), per map the 5 overtake layouts once
without and once with the opponent (start 0) = 10 runs. Time per control cycle = distance field + mode decision +
plan (first cycle with the numba JIT compile excluded). Target per map: <= 1 % of the cycles over 25 ms.

Measured on the machine that runs it (recorded in the result file): the values depend on the CPU.

    cd final
    python eval/timing.py                  # -> results/timing_<map>.jsonl
"""
import os
import platform

import numpy as np

import common as C
import overtake as OT


def cycles(log_path):
    log = list(np.load(log_path, allow_pickle=True))[1:]
    return [round(r['ms'] + r['timing']['edt_ms'] + r['timing']['mode_ms'], 2) for r in log]


def machine():
    cpu = platform.processor()
    try:
        if platform.system() == 'Windows':
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0')
            cpu = winreg.QueryValueEx(k, 'ProcessorNameString')[0].strip()
        else:
            cpu = next((ln.split(':', 1)[1].strip() for ln in open('/proc/cpuinfo') if ln.startswith('model name')), cpu)
    except Exception:
        pass
    return dict(system=f'{platform.system()} {platform.release()}', cpu=cpu, logical_cpus=os.cpu_count(),
                python=platform.python_version())


def one(m, L, boxes, k, s0, with_opp):
    if with_opp:
        r = C.run(m, f'timing_{m}_L{L}_opp', obstacles=boxes, s0=s0, sim_time=C.T_LIMIT_OVERTAKE[m],
                  stop_after_lap=1.05, opponent=os.path.join(C.DATA, 'maps', m, 'opp_paths', f'opp_L{L}.csv'))
    else:
        r = C.run(m, f'timing_{m}_L{L}', obstacles=boxes, sim_time=C.T_LIMIT[m])
    if 'error' in r:
        return r
    r.update(layout=L, opponent=with_opp, cycles=cycles(r['log']), machine=machine())
    return r


def main():
    a = C.base_args(__doc__.splitlines()[1]).parse_args()
    for m in a.maps:
        first = {}
        for L, b, k, s0 in OT.scenarios(m):
            first.setdefault(L, (b, k, s0))
        jobs = []
        for L, (b, k, s0) in list(first.items())[:a.n or None]:
            jobs.append((f'L{L}', lambda L=L, b=b, m=m: one(m, L, b, None, None, False)))
            jobs.append((f'L{L}_opp', lambda L=L, b=b, k=k, s0=s0, m=m: one(m, L, b, k, s0, True)))
        C.run_all(jobs, os.path.join(a.results, f'timing_{m}.jsonl'), 1)       # never in parallel


if __name__ == '__main__':
    main()
