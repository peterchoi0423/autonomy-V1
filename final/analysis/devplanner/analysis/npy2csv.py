#!/usr/bin/env python3
"""run.py log (out_log[_tag].npy, a list of per-cycle dicts) -> csv next to it (scalar fields only; arrays such as
pred_next are dropped, the timing dict becomes timing_<key> columns). Open the csv in VS Code (Data Wrangler /
Rainbow CSV) or Excel.

    python npy2csv.py ../out/log/out_log_L48.npy               # -> ../out/log/out_log_L48.csv
    python npy2csv.py E:/autonomy-V1/mppi_dev/out/*.npy    # several files
"""
import csv
import glob
import os
import sys

import numpy as np


def flat(r):
    row = {}
    for k, v in r.items():
        if isinstance(v, dict):
            for k2, v2 in v.items():
                if np.isscalar(v2):
                    row[f'{k}_{k2}'] = v2
        elif np.isscalar(v) or v is None:
            row[k] = v
        elif isinstance(v, (list, tuple, np.ndarray)) and np.size(v) == 1:
            row[k] = np.asarray(v).item()
    return row


def main():
    files = [f for p in sys.argv[1:] for f in (glob.glob(p) or [p])]
    if not files:
        raise SystemExit(__doc__)
    for f in files:
        R = np.load(f, allow_pickle=True)
        rows = [flat(r) for r in R]
        cols = list(dict.fromkeys(k for r in rows for k in r))
        out = os.path.splitext(f)[0] + '.csv'
        with open(out, 'w', newline='', encoding='utf-8-sig') as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            for r in rows:
                w.writerow({k: (f'{v:.4f}' if isinstance(v, float) else v) for k, v in r.items()})
        print(f'{out}: {len(rows)} rows, {len(cols)} columns')


if __name__ == '__main__':
    main()
